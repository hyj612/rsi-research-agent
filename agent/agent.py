# -*- coding: utf-8 -*-
"""阶段 3：Research Agent —— 按 Harness 渲染 prompt、调用工具、提交 JSON 答案。

职责边界（对应 ARCHITECTURE §3）
--------------------------------
- Agent **只**消费 Harness（`agent/harness/*.json`）里的 prompt 与协议，不把提示词写死在代码中；
  阶段 4 的 RSI 优化的正是 Harness 文件，不是模型权重，也不是本文件。
- 每轮：模型输出一个 JSON 动作 → 沙箱执行（若为 python） → 观察结果回喂 → 直到 final 或耗尽预算。
- 预算：`budget.max_model_calls_per_task` 次模型调用（含最后一次提交答案）。
- 失败一律如实记录（no_final / 预算耗尽 / 截断），绝不伪造答案。
"""
from __future__ import annotations

import json
import re

from agent.tools import PythonSandbox


def render(template: str, mapping: dict) -> str:
    """逐键替换 {placeholder}；用 replace 而非 str.format，避免 JSON 花括号冲突。"""
    out = template
    for key, val in mapping.items():
        out = out.replace("{" + key + "}", str(val))
    return out


def extract_json(text: str):
    """从模型输出中取出第一个完整 JSON 对象；失败返回 None。"""
    if not text:
        return None
    s = text.strip()
    # 去掉 ```json ... ``` 围栏
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and obj:
            return obj
    except Exception:
        pass
    # 兜底：扫描第一个平衡的 {...}
    start = s.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(s[start:i + 1])
                        if isinstance(obj, dict) and obj:
                            return obj
                    except Exception:
                        pass
                    break
        start = s.find("{", start + 1)
    return None


def csv_preview(csv_path: str, n_head: int = 8) -> tuple:
    """返回 (header, 前 n 行文本, 总行数)，供 prompt 展示数据形态。"""
    with open(csv_path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]
    header = lines[0] if lines else ""
    body = lines[1:]
    return header, "\n".join(body[:n_head]), len(body)


class ResearchAgent:
    def __init__(self, llm, harness: dict, sandbox_root: str, budget: dict):
        self.llm = llm
        self.harness = harness
        self.sandbox_root = sandbox_root
        self.max_calls = int(budget.get("max_model_calls_per_task", 4))
        self.sandbox_timeout = int(budget.get("sandbox_timeout_seconds", 30))

    # ------------------------------------------------------------------ prompt
    def build_messages(self, task: dict, csv_path: str) -> list:
        header, preview, n_rows = csv_preview(csv_path)
        mapping = {
            "task_id": task["task_id"],
            "task_type": task["task_type"],
            "scenario": task["scenario"],
            "question": task["question"],
            "required_fields": ", ".join(task.get("required_fields", [])),
            "header": header,
            "preview": preview,
            "n_rows": n_rows,
            "tool_docs": self.harness["tool_docs"],
            "max_tool_calls": max(1, self.max_calls - 1),
            "guidance": self.harness.get("guidance", ""),
        }
        return [
            {"role": "system", "content": self.harness["system_prompt"]},
            {"role": "user", "content": render(self.harness["task_prompt_template"], mapping)},
        ]

    # ------------------------------------------------------------------ 主循环
    def run(self, task: dict, csv_path: str, initial_messages: list | None = None,
            max_calls: int | None = None) -> dict:
        """跑一条任务。

        initial_messages: 从既有对话继续（B 组自我反思用）；None 时重新构造 prompt。
        max_calls: 本次最多允许的模型调用次数；None 时用预算上限。
        """
        task_id = task["task_id"]
        sandbox = PythonSandbox(
            workdir=f"{self.sandbox_root}/{task_id}", task_id=task_id,
            timeout=self.sandbox_timeout,
        ).prepare(csv_path)

        messages = list(initial_messages) if initial_messages else self.build_messages(task, csv_path)
        limit = int(max_calls or self.max_calls)
        trace, usage = [], {"model_calls": 0, "prompt_tokens": 0,
                            "completion_tokens": 0, "seconds": 0.0}
        final_answer, status = None, "no_final"

        for step in range(1, limit + 1):
            resp = self.llm.chat(messages)
            usage["model_calls"] += 1
            usage["prompt_tokens"] += resp["prompt_tokens"]
            usage["completion_tokens"] += resp["completion_tokens"]
            usage["seconds"] = round(usage["seconds"] + resp["seconds"], 2)
            text = resp["text"]
            action = extract_json(text)

            if action is None:
                trace.append({"step": step, "action": "unparsable",
                              "seconds": resp["seconds"], "truncated": resp.get("truncated"),
                              "output": text[-400:]})
                messages.append({"role": "assistant", "content": text})
                if resp.get("truncated"):
                    hint = ("你的回复超过长度上限被截断了，JSON 不完整。"
                            "请把 code 精简到 30 行以内，只计算当前任务需要的字段再 print。")
                else:
                    hint = ("你上一条回复不是合法 JSON。请只输出一个 JSON 对象："
                            '{"action": "python", "code": "..."} 或 '
                            '{"action": "final", "answer": {...}}，不要任何解释文字。')
                messages.append({"role": "user", "content": hint})
                continue

            kind = action.get("action")

            # 模型直接给答案（省略 action 包装）也接受
            if kind is None and any(f in action for f in task.get("required_fields", [])):
                kind = "final"
                action = {"action": "final", "answer": action}

            if kind == "final":
                answer = action.get("answer", action.get("result"))
                if isinstance(answer, dict):
                    final_answer, status = answer, "ok"
                    trace.append({"step": step, "action": "final",
                                  "seconds": resp["seconds"], "answer_keys": sorted(answer)})
                    break
                trace.append({"step": step, "action": "final_bad_payload",
                              "seconds": resp["seconds"], "output": text[:400]})
                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content":
                                 "final 的 answer 必须是 JSON 对象（不是字符串）。请重新提交。"})
                continue

            if kind == "python":
                code = action.get("code", "")
                result = sandbox.run(code)
                observation = PythonSandbox.observe(result)
                trace.append({"step": step, "action": "python", "seconds": resp["seconds"],
                              "code": code, "sandbox_ok": result["ok"],
                              "blocked": result.get("blocked", False),
                              "reason": result.get("reason"),
                              "stdout": result["stdout"][-600:]})
                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content":
                                 f"工具观察结果（第 {step} 步）：\n{observation}\n\n"
                                 "请继续：需要再算就再给 python 动作，否则给 final 答案。"})
                continue

            # 未知 action
            trace.append({"step": step, "action": "unknown", "seconds": resp["seconds"],
                          "output": text[:300]})
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content":
                             'action 只能是 "python" 或 "final"。请重新输出合法 JSON。'})

        if final_answer is None and status != "ok":
            status = "budget_exhausted" if usage["model_calls"] >= limit else "no_final"

        return {"task_id": task_id, "status": status, "output": final_answer,
                "trace": trace, "usage": usage, "messages": messages}
