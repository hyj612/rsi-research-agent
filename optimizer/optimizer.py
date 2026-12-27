# -*- coding: utf-8 -*-
"""阶段 4：Optimizer —— 读失败归纳，让模型改写 Harness，再做硬校验。

为什么"卡得很死"
----------------
RSI 的风险不是改不动，而是**改出作弊**：把答案写死、把 GT 路径写进 prompt、
针对 test 集调参。所以候选 Harness 必须通过三层检查才允许进入 val 评估：

1. schema 检查：字段齐全、类型正确、长度合理、占位符不丢不增、确有改动；
2. 白名单检查：不得出现 `data/gt`、任务 id、GT 期望值等泄漏物；
3. 数值泄漏检查：任何 ≥3 位小数的字面量，若与数据集中真实 GT 数值相同，判为背答案。

通过后保存为 `vN`，并留档与父版本的逐字段 diff（阶段 4 验收要求）。
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
from pathlib import Path

from agent.agent import extract_json

MUTABLE_FIELDS = ("system_prompt", "task_prompt_template", "tool_docs", "guidance", "max_rounds")
ALLOWED_PLACEHOLDERS = {
    "task_id", "task_type", "scenario", "question", "required_fields",
    "header", "preview", "n_rows", "tool_docs", "max_tool_calls", "guidance",
}
LENGTH_CAPS = {"system_prompt": 4000, "task_prompt_template": 8000,
               "tool_docs": 3000, "guidance": 6000}
FORBIDDEN_SUBSTRINGS = ("data/gt", "/gt/", "ground truth", "ground-truth",
                        "opt_t", "val_t", "test_t", "正确答案", "标准答案")
NUM_LITERAL = re.compile(r"\b\d+\.\d{3,}\b")

OPTIMIZER_SYSTEM = (
    "你是一个 Agent Harness 优化器。你会看到当前 Harness（给大模型的分析助手提示词配置）"
    "以及它在训练数据上的失败归纳。你的任务是修改 Harness 的文本，让同一个模型下次少犯同类错误。\n"
    "硬性规则：\n"
    "1. 只能修改这 5 个字段：system_prompt、task_prompt_template、tool_docs、guidance、max_rounds。\n"
    "2. task_prompt_template 里必须原样保留已有的占位符（如 {question}、{preview}），只能新增 "
    "{task_id} {task_type} {scenario} {question} {required_fields} {header} {preview} {n_rows} "
    "{tool_docs} {max_tool_calls} {guidance} 这些占位符，不能发明新的。\n"
    "3. 严禁写入任何具体题目的答案、具体数值、任务编号、文件路径（尤其 data/gt）、"
    "\"标准答案\"之类字样；严禁针对某一道题写特殊规则。\n"
    "4. 改动要可解释：每条新规则都对应失败归纳里的一类错误；不要大改结构、不要重写全部文本。\n"
    "5. 只输出**补丁**，不要复述没有改动的字段。输出必须是单个 JSON 对象，格式：\n"
    "{\"reason\": \"为什么这样改（引用失败类型）\", \"change_summary\": \"一句话概括改动\", "
    "\"patch\": {\"guidance\": \"该字段修改后的完整新文本\"}}\n"
    "patch 里只放要改的 1–3 个字段，值是修改后的完整文本（不是 diff）；总输出控制在 1200 token 内。\n"
    "注意：harness 里如果出现花括号，只能用于上述占位符；不要写 Markdown 代码块。"
)

OPTIMIZER_USER = """【当前 Harness（{version}）】
{harness_json}

【失败归纳】
{failure_text}

【已被 val 否决的历史尝试】
{history_text}

【本次要求】
请针对上面的失败模式，对 Harness 做**最小必要修改**（通常只改 guidance 或 system_prompt 里的 1–3 条规则）。
如果历史里有被否决的尝试，必须换一个方向，不要重复相同或高度相似的改法。
修改后仍然要求：单次代码不超过 30 行；输出扁平 JSON；数值保留 6 位小数；不得写死答案。
只输出一个 JSON 对象，键为 reason / change_summary / patch；patch 里只包含你改动的字段。
不要复述未改动的字段，否则输出会被截断。"""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def harness_sha256(harness: dict) -> str:
    payload = json.dumps({k: harness.get(k) for k in MUTABLE_FIELDS},
                         ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def collect_gt_numbers(index: dict, project_root: Path) -> set:
    """收集数据集中所有 GT 数值（6 位小数），用于检测候选 Harness 是否背答案。"""
    nums = set()

    def walk(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            nums.add(round(float(obj), 6))

    for case in index["cases"]:
        gt = json.loads((project_root / case["gt_file"]).read_text(encoding="utf-8"))
        walk(gt.get("expected", {}))
    return nums


def extract_placeholders(text: str) -> set:
    return set(re.findall(r"\{([a-z_]+)\}", text or ""))


def merge_candidate(current: dict, part: dict) -> dict:
    merged = {k: current.get(k) for k in current}
    for k in MUTABLE_FIELDS:
        if k in part:
            merged[k] = part[k]
    if "version" not in merged:
        merged["version"] = current.get("version")
    return merged


def validate_candidate(cand: dict, current: dict, gt_numbers: set) -> list:
    """返回问题列表；空列表表示通过。"""
    problems = []

    for field in MUTABLE_FIELDS:
        if field not in cand:
            problems.append(f"缺少字段 {field}")
            continue
        val = cand[field]
        if field == "max_rounds":
            if not isinstance(val, int) or not 1 <= val <= 3:
                problems.append("max_rounds 必须是 1–3 的整数")
            continue
        if not isinstance(val, str) or not val.strip():
            problems.append(f"{field} 必须是非空字符串")
            continue
        cap = LENGTH_CAPS[field]
        if len(val) > cap:
            problems.append(f"{field} 超过长度上限 {cap}（实际 {len(val)}）")

    tpl = cand.get("task_prompt_template") or ""
    current_ph = extract_placeholders(current.get("task_prompt_template", ""))
    cand_ph = extract_placeholders(tpl)
    unknown = cand_ph - ALLOWED_PLACEHOLDERS
    if unknown:
        problems.append(f"出现未知占位符：{sorted(unknown)}")
    missing = current_ph - cand_ph
    if missing:
        problems.append(f"丢失原有占位符：{sorted(missing)}")

    # 只追究"新引入"的泄漏：父版本里原本就有的词（例如 tool_docs 里的“禁止访问 data/gt”）
    # 不算候选的过错，否则所有候选都会被误杀。
    leaked = []
    for field in MUTABLE_FIELDS:
        if field == "max_rounds":
            continue
        new_text = str(cand.get(field, ""))
        old_text = str(current.get(field, ""))
        for bad in FORBIDDEN_SUBSTRINGS:
            if new_text.lower().count(bad.lower()) > old_text.lower().count(bad.lower()):
                problems.append(f"{field} 新增禁止内容：{bad}")
        old_nums = set(NUM_LITERAL.findall(old_text))
        for literal in NUM_LITERAL.findall(new_text):
            if literal in old_nums:
                continue
            if round(float(literal), 6) in gt_numbers:
                leaked.append(f"{field}:{literal}")
    if leaked:
        problems.append(f"疑似写入 GT 数值：{sorted(set(leaked))[:5]}")

    if harness_sha256(cand) == harness_sha256(current):
        problems.append("候选与当前 Harness 完全相同（没有改动）")

    return problems


def diff_harness(old: dict, new: dict) -> dict:
    changed = []
    diffs = []
    for field in MUTABLE_FIELDS:
        a, b = old.get(field), new.get(field)
        if a == b:
            continue
        changed.append(field)
        if isinstance(a, str) and isinstance(b, str):
            diffs.extend(difflib.unified_diff(
                a.splitlines(), b.splitlines(),
                fromfile=f"v{old.get('version')}/{field}", tofile=f"v{new.get('version')}/{field}",
                lineterm="", n=1))
        else:
            diffs.append(f"--- {field}: {a!r}  ->  {b!r}")
    return {"changed_fields": changed, "diff": "\n".join(diffs),
            "added_chars": sum(len(str(new.get(f, ""))) - len(str(old.get(f, "")))
                               for f in changed),
            "old_sha256": harness_sha256(old), "new_sha256": harness_sha256(new)}


def format_history(history: list | None, max_chars: int = 1800) -> str:
    """把被拒绝的候选压成一段文本，避免优化器在贪心解码下重复同一改法。"""
    if not history:
        return "（无）"
    lines = []
    for h in history:
        lines.append(f"- {h.get('version')}（改动字段：{'、'.join(h.get('changed_fields') or []) or '未知'}）")
        if h.get("change_summary"):
            lines.append(f"    自述：{h['change_summary']}")
        if h.get("rejected_reasons"):
            lines.append(f"    被拒绝原因：{'；'.join(h['rejected_reasons'])}")
        if h.get("patch_excerpt"):
            lines.append(f"    主要改动片段：{h['patch_excerpt'][:300]}")
    return "\n".join(lines)[:max_chars]


def propose_candidate(llm, current: dict, failure_text: str, version: str,
                      history: list | None = None) -> dict:
    """调用模型产出候选 Harness 补丁；解析失败时追问一次（只输出补丁）。"""
    messages = [
        {"role": "system", "content": OPTIMIZER_SYSTEM},
        {"role": "user", "content": OPTIMIZER_USER.format(
            version=current.get("version"),
            harness_json=json.dumps({k: current.get(k) for k in MUTABLE_FIELDS},
                                    ensure_ascii=False, indent=2),
            failure_text=failure_text,
            history_text=format_history(history))},
    ]
    usage = {"model_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
             "seconds": 0.0, "truncated": False}
    attempts, parsed = [], None
    for attempt in range(2):
        resp = llm.chat(messages, max_new_tokens=1100)
        usage["model_calls"] += 1
        usage["prompt_tokens"] += resp["prompt_tokens"]
        usage["completion_tokens"] += resp["completion_tokens"]
        usage["seconds"] = round(usage["seconds"] + resp["seconds"], 2)
        usage["truncated"] = usage["truncated"] or resp.get("truncated", False)
        attempts.append(resp["text"])
        parsed = extract_json(resp["text"])
        if isinstance(parsed, dict) and (
                isinstance(parsed.get("patch"), dict) or isinstance(parsed.get("harness"), dict)
                or any(k in parsed for k in MUTABLE_FIELDS)):
            break
        hint = ("你上一条输出不是合法 JSON 或被截断。请只输出一个 JSON 对象："
                '{"reason": "...", "change_summary": "...", "patch": {"guidance": "<修改后的完整文本>"}}，'
                "patch 里只放改动的字段，不要重复未改动内容。")
        messages = messages + [{"role": "assistant", "content": resp["text"]},
                               {"role": "user", "content": hint}]
        parsed = None
    return {"raw": "\n\n===== 第2次尝试 =====\n\n".join(attempts) if len(attempts) > 1 else attempts[0],
            "parsed": parsed, "usage": usage, "target_version": version,
            "attempts": len(attempts)}


def candidate_from_response(resp_parsed: dict, current: dict) -> dict:
    """从模型输出里取出候选 Harness 补丁并补齐缺失字段。"""
    if not isinstance(resp_parsed, dict):
        return None
    part = resp_parsed.get("patch")
    if not isinstance(part, dict):
        part = resp_parsed.get("harness")
    if not isinstance(part, dict):
        # 容忍模型直接给出字段本身
        part = {k: v for k, v in resp_parsed.items() if k in MUTABLE_FIELDS}
    if not part:
        return None
    return merge_candidate(current, part)


def save_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
