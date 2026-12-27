# -*- coding: utf-8 -*-
"""阶段 5：Group B —— Self-Refine（任务内自我反思，Harness 固定 v0）。

与 A/C 的唯一区别
-----------------
A：一次作答（最多 4 次模型调用），失败就失败。
B：作答 → 自动评估 → 若低于阈值，把**结构化问题清单**（只讲哪里错、不讲标准答案）
   回喂给同一段对话，允许重新计算并重交一次（≤1 次反思）。
C：跨任务改 Harness，模型权重不变。

预算公平性：单任务上限同样是 `budget.max_model_calls_per_task`（4 次），
B 把它拆成 2+2（两次都可能重算），A 的 4 次可全部用于一次作答。
反思反馈**绝不包含** Ground Truth 的 expected 值，避免把答案喂回去。
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluator.evaluator import evaluate                       # noqa: E402
from optimizer.failure_analysis import ERROR_CN                # noqa: E402


def build_feedback(rec: dict, max_items: int = 6, status: str = "ok") -> str:
    """把评分器的结构化错误转成"只讲问题、不给答案"的反思提示。"""
    if status != "ok":
        head = ("你上一次没有提交完整的最终答案（可能是在工具调用上耗尽了次数）。"
                "请基于已经得到的观察结果直接提交 final 答案；如果缺数据，再补一次计算。")
    else:
        head = "你上一次提交的答案没有通过自动检查。问题清单（只列问题，不给标准答案）："
    lines = [head]
    shown = 0
    for err in rec.get("errors", []):
        if err["type"] in ("empty_output", "timeout", "exec_failed"):
            continue
        label = ERROR_CN.get(err["type"], err["type"])
        item = f"- {label}"
        if "field" in err:
            item += f"（字段 {err['field']}）"
        if "got" in err:
            item += f"，你写的是 {str(err['got'])[:60]}"
        lines.append(item)
        shown += 1
        if shown >= max_items:
            break
    lines.append("请重新检查数据（去重、缺失、并列规则、样本量），然后提交一份完整的 final 答案。")
    return "\n".join(lines)


def b_task_runner(agent, task, gt, csv_path, cfg):
    """(res, rec)：先作答，必要时反思重做一次，取两次中更好的结果。"""
    max_calls = int(cfg["budget"]["max_model_calls_per_task"])
    per_attempt = max(1, max_calls // 2)
    threshold = float(cfg["scoring"]["accuracy_threshold"])

    first = agent.run(task, csv_path, max_calls=per_attempt)
    rec1 = (evaluate(first["output"], task, gt) if first["status"] == "ok"
            else evaluate(None, task, gt, external_status="empty_output"))
    attempts = [{"attempt": 1, "score": rec1["score"], "status": first["status"],
                 "usage": first["usage"], "errors": [e["type"] for e in rec1["errors"]]}]
    res, rec, trace, messages = first, rec1, list(first["trace"]), list(first["messages"])

    remaining = max_calls - first["usage"]["model_calls"]
    # 只要没达标且还有预算就触发反思：包括"第一次没提交答案"的情况
    if rec1["score"] < threshold and remaining > 0:
        feedback = build_feedback(rec1, status=first["status"])
        msgs = first["messages"] + [{"role": "user", "content": feedback}]
        second = agent.run(task, csv_path, initial_messages=msgs,
                           max_calls=min(per_attempt, remaining))
        rec2 = (evaluate(second["output"], task, gt) if second["status"] == "ok"
                else evaluate(None, task, gt, external_status="empty_output"))
        attempts.append({"attempt": 2, "score": rec2["score"], "status": second["status"],
                         "usage": second["usage"], "errors": [e["type"] for e in rec2["errors"]],
                         "feedback": feedback})
        trace = trace + list(second["trace"])
        messages = second["messages"]
        if rec2["score"] > rec1["score"]:
            res, rec = second, rec2

    usage = {k: first["usage"][k] + (attempts[1]["usage"][k] if len(attempts) > 1 else 0)
             for k in ("model_calls", "prompt_tokens", "completion_tokens", "seconds")}
    usage["seconds"] = round(usage["seconds"], 2)
    res = dict(res)
    res["usage"] = usage
    res["trace"] = trace
    res["messages"] = messages
    res["extra"] = {"attempts": attempts, "n_attempts": len(attempts),
                    "first_score": rec1["score"],
                    "reflected": len(attempts) > 1}
    return res, rec


def main(argv=None) -> int:
    """B 组入口：仍走 runner 的落盘/预算/超时逻辑，只替换单任务执行器。"""
    from experiments import runner

    ap = runner.build_parser("B", "agent/harness/v0.json")
    args = ap.parse_args(argv)
    return runner.run_experiment(args, task_runner=b_task_runner)


if __name__ == "__main__":
    sys.exit(main())
