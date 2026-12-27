# -*- coding: utf-8 -*-
"""阶段 2：确定性自动评分器（Evaluator）。

设计约束（对应 EXPERIMENT_PROTOCOL §3）
--------------------------------------
1. 纯函数、无随机、无网络、不读 CSV：只依赖 任务文件 + GT 文件 + Agent 输出，
   同样输入两次评分结果必须完全一致。
2. 五个维度与权重：数值计算正确性 40 / 最优方法识别 20 / 结论事实正确性 20 /
   数据处理规范 10 / JSON 格式合规 10；**只对适用维度计分并归一化到 100**。
3. 浮点容差固定为 GT 里声明的 `comparison.numeric_tolerance`（默认 5e-3）。
4. 超时、空输出、执行失败、非法 JSON 一律计 0 分，但**仍计入正确率分母**，
   并记录结构化错误类型。
5. Agent 不允许参与评分；本模块不导入任何 agent/optimizer 代码。

Agent 输出格式（被评分对象）
---------------------------
    {
      "status": "...", "issue": "...",        # 仅 corrupted_csv 任务需要
      "method_scores": {...}, "best_method": "...", ...   # 各任务 required_fields
      "evidence": {"dup_removed": 2, "missing_skipped": 1},
      "report": "自然语言报告（不参与正确性评分）"
    }

用法
----
    python evaluator/evaluator.py --task data/tasks/opt/opt_t0001.json \
        --gt data/gt/opt/opt_t0001.json --output out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

WEIGHTS = {
    "numeric": 40,
    "best_method": 20,
    "conclusion": 20,
    "data_handling": 10,
    "json_schema": 10,
}

# 结论类事实字段（不含 best_method，避免与"最优方法识别"维度重复计分）
CONCLUSION_FIELDS = (
    "ranking",
    "tied_methods",
    "has_tie",
    "most_stable_method",
    "max_diff_pair",
    "insufficient_n_methods",
)

ERROR_TYPES = (
    "json_invalid", "schema_missing_field", "schema_type_error",
    "numeric_mismatch", "numeric_missing",
    "best_method_wrong", "tie_handling_wrong", "conclusion_fact_wrong",
    "data_not_reported", "data_miscount", "invalid_data_not_reported",
    "timeout", "empty_output", "exec_failed",
)


# --------------------------------------------------------------------- 基础工具
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_output(raw):
    """把 Agent 原始输出解析成 dict；失败返回 (None, reason)。"""
    if raw is None:
        return None, "empty_output"
    if isinstance(raw, dict):
        return raw, None
    text = str(raw).strip()
    if not text:
        return None, "empty_output"
    # 容忍 markdown 代码块包裹
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1])
            if text.lstrip().lower().startswith("json"):
                text = text.lstrip()[4:]
    try:
        obj = json.loads(text)
    except Exception:
        return None, "json_invalid"
    if not isinstance(obj, dict):
        return None, "json_invalid"
    return obj, None


def flatten(obj, prefix=""):
    """展开成 (路径, 标量) 列表；list 视为叶子（结论事实按集合/序列比较）。"""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(flatten(v, f"{prefix}.{k}" if prefix else k))
    else:
        out.append((prefix, obj))
    return out


def match_pattern(path, pattern):
    p, q = path.split("."), pattern.split(".")
    if len(p) != len(q):
        return False
    return all(qi == "*" or qi == pi for pi, qi in zip(p, q))


def get_path(obj, path):
    cur = obj
    for seg in path.split("."):
        if isinstance(cur, dict) and seg in cur:
            cur = cur[seg]
        else:
            return sentinel
    return cur


class _Sentinel:
    def __repr__(self):
        return "<missing>"


sentinel = _Sentinel()


def type_ok(value, ref):
    """以 GT 值为类型参照检查 Agent 值的类型。"""
    if isinstance(ref, bool):
        return isinstance(value, bool)
    if isinstance(ref, (int, float)):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(ref, str):
        return isinstance(value, str)
    if isinstance(ref, dict):
        return isinstance(value, dict)
    if isinstance(ref, list):
        return isinstance(value, list)
    if ref is None:
        return True
    return True


def _ratio(flags):
    flags = list(flags)
    return (sum(1 for f in flags if f) / len(flags)) if flags else None


# --------------------------------------------------------------- 各维度评分
def score_json_schema_typed(output, task, gt, errors):
    """必填字段齐全 + 类型与 GT 期望一致。"""
    required = task.get("required_fields") or []
    expected = gt.get("expected", {})
    flags = []
    for field in required:
        val = output.get(field, sentinel)
        if val is sentinel:
            errors.append({"type": "schema_missing_field", "field": field})
            flags.append(False)
            continue
        ok = type_ok(val, expected.get(field)) if field in expected else True
        if not ok:
            errors.append({"type": "schema_type_error", "field": field,
                           "expected_type": type(expected.get(field)).__name__,
                           "got": repr(val)[:80]})
        flags.append(ok)
    return flags


def expected_numeric_fields(gt):
    """按 comparison.numeric 的 glob 取出 GT 中的数值叶子。"""
    comparison = gt.get("comparison", {})
    patterns = comparison.get("numeric", [])
    tol = float(comparison.get("numeric_tolerance", 0.005))
    items = []
    for path, val in flatten(gt.get("expected", {})):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        if any(match_pattern(path, p) for p in patterns):
            items.append((path, float(val)))
    return items, tol


def score_numeric(output, gt, errors):
    items, tol = expected_numeric_fields(gt)
    flags = []
    for path, exp in items:
        got = get_path(output, path)
        if got is sentinel:
            errors.append({"type": "numeric_missing", "field": path, "expected": exp, "tol": tol})
            flags.append(False)
            continue
        if not isinstance(got, (int, float)) or isinstance(got, bool):
            errors.append({"type": "numeric_mismatch", "field": path, "expected": exp,
                           "got": repr(got)[:80], "tol": tol, "reason": "not_a_number"})
            flags.append(False)
            continue
        ok = abs(float(got) - exp) <= tol + 1e-9   # 1e-9 吸收二进制浮点表示误差
        if not ok:
            errors.append({"type": "numeric_mismatch", "field": path, "expected": exp,
                           "got": float(got), "tol": tol})
        flags.append(ok)
    return flags


def score_best_method(output, gt, errors):
    expected = gt.get("expected", {})
    # 数据损坏场景下 best_method 恒为 null，不构成"最优方法识别"维度
    if expected.get("best_method") is None:
        return None
    exp = expected["best_method"]
    got = output.get("best_method", sentinel)
    ok = got == exp
    if not ok:
        errors.append({"type": "best_method_wrong", "field": "best_method",
                       "expected": exp, "got": repr(got)[:80]})
        # 并列场景单独归类，便于 Optimizer 归纳失败模式
        if expected.get("tied_methods") and len(expected["tied_methods"]) > 1:
            errors.append({"type": "tie_handling_wrong", "field": "best_method",
                           "expected": exp, "got": repr(got)[:80]})
    return [ok]


def score_conclusion(output, gt, errors):
    expected = gt.get("expected", {})
    flags = []
    for field in CONCLUSION_FIELDS:
        if field not in expected:
            continue
        exp = expected[field]
        got = output.get(field, sentinel)
        if isinstance(exp, list) and field in ("tied_methods", "insufficient_n_methods"):
            ok = (isinstance(got, list) and sorted(map(str, got)) == sorted(map(str, exp)))
        elif isinstance(exp, list):
            ok = (isinstance(got, list) and list(map(str, got)) == list(map(str, exp)))
        else:
            ok = (got is not sentinel) and (got == exp)
        if not ok:
            errors.append({"type": "conclusion_fact_wrong", "field": field,
                           "expected": exp, "got": repr(got)[:120]})
        flags.append(ok)
    return flags


def score_data_handling(output, gt, errors):
    """数据处理规范：缺失/重复是否按要求报告；损坏数据是否被如实识别。"""
    meta = gt.get("meta", {})
    expected = gt.get("expected", {})
    if meta.get("data_status") != "ok":
        flags = []
        ok_status = output.get("status") == expected.get("status")
        ok_issue = output.get("issue") == expected.get("issue")
        if not (ok_status and ok_issue):
            errors.append({"type": "invalid_data_not_reported",
                           "expected": {"status": expected.get("status"), "issue": expected.get("issue")},
                           "got": {"status": output.get("status"), "issue": output.get("issue")}})
        flags = [ok_status, ok_issue]
        return flags

    evidence = output.get("evidence")
    if not isinstance(evidence, dict):
        evidence = {}
    gt_dup = meta.get("dup_removed")
    gt_miss = meta.get("missing_skipped")
    claims = {"dup_removed": evidence.get("dup_removed"), "missing_skipped": evidence.get("missing_skipped")}

    flags = []
    for key, gt_val in (("dup_removed", gt_dup), ("missing_skipped", gt_miss)):
        claim = claims[key]
        if gt_val is None:
            continue
        if gt_val > 0:
            ok = (claim == gt_val)
            if not ok:
                errors.append({"type": "data_not_reported", "field": key,
                               "expected": gt_val, "got": repr(claim)[:40]})
            flags.append(ok)
        else:
            ok = claim in (None, 0)
            if not ok:
                errors.append({"type": "data_miscount", "field": key,
                               "expected": 0, "got": repr(claim)[:40]})
            flags.append(ok)
    return flags


# --------------------------------------------------------------------- 主入口
def evaluate(output, task, gt, external_status=None):
    """对一条任务输出评分。

    output: dict 或原始文本；external_status: 由 runner 传入的 timeout/exec_failed 等。
    """
    task_id = task.get("task_id") or gt.get("task_id")
    errors = []
    dims = {}

    # 外部判定优先（超时/执行失败由 runner 决定）
    if external_status in ("timeout", "exec_failed"):
        errors.append({"type": external_status})
        parsed, parse_err = None, external_status
    elif external_status == "empty_output":
        errors.append({"type": "empty_output"})
        parsed, parse_err = None, "empty_output"
    else:
        parsed, parse_err = parse_output(output)
        if parse_err:
            errors.append({"type": parse_err})

    if parsed is None:
        for name in WEIGHTS:
            dims[name] = {"weight": WEIGHTS[name], "ratio": 0.0, "points": 0.0}
        return {
            "task_id": task_id,
            "split": task.get("split"),
            "task_type": task.get("task_type"),
            "scenario": task.get("scenario"),
            "status": parse_err or "empty_output",
            "score": 0.0,
            "numeric_accuracy": None,
            "json_compliance": 0.0,
            "dimensions": dims,
            "errors": errors,
        }

    # 1) JSON 结构合规
    schema_flags = score_json_schema_typed(parsed, task, gt, errors)
    dims["json_schema"] = {"weight": WEIGHTS["json_schema"], "flags": schema_flags}

    # 2) 数值
    num_flags = score_numeric(parsed, gt, errors)
    if num_flags:
        dims["numeric"] = {"weight": WEIGHTS["numeric"], "flags": num_flags}

    # 3) 最优方法
    bm_flags = score_best_method(parsed, gt, errors)
    if bm_flags:
        dims["best_method"] = {"weight": WEIGHTS["best_method"], "flags": bm_flags}

    # 4) 结论事实
    concl_flags = score_conclusion(parsed, gt, errors)
    if concl_flags:
        dims["conclusion"] = {"weight": WEIGHTS["conclusion"], "flags": concl_flags}

    # 5) 数据处理
    data_flags = score_data_handling(parsed, gt, errors)
    dims["data_handling"] = {"weight": WEIGHTS["data_handling"], "flags": data_flags}

    total_w = sum(d["weight"] for d in dims.values())
    points = 0.0
    for name, d in dims.items():
        ratio = _ratio(d["flags"])
        d["ratio"] = round(ratio if ratio is not None else 0.0, 6)
        d["points"] = round(d["ratio"] * d["weight"], 4)
        points += d["points"]
    score = round(points / total_w * 100.0, 4) if total_w else 0.0

    numeric_accuracy = dims.get("numeric", {}).get("ratio") if "numeric" in dims else None
    json_compliance = 1.0 if (dims["json_schema"]["ratio"] == 1.0) else 0.0

    return {
        "task_id": task_id,
        "split": task.get("split"),
        "task_type": task.get("task_type"),
        "scenario": task.get("scenario"),
        "status": "ok",
        "score": score,
        "numeric_accuracy": numeric_accuracy,
        "json_compliance": json_compliance,
        "dimensions": {k: {"weight": v["weight"], "ratio": v["ratio"], "points": v["points"]}
                       for k, v in dims.items()},
        "errors": errors,
    }


def evaluate_paths(task_path, gt_path, output):
    return evaluate(output, load_json(task_path), load_json(gt_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--output", required=True, help="Agent 输出 JSON 文件，或 '-' 从 stdin 读")
    args = ap.parse_args()
    if args.output == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(args.output).read_text(encoding="utf-8")
    rec = evaluate_paths(args.task, args.gt, raw)
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
