# -*- coding: utf-8 -*-
"""阶段 4：失败归纳（Optimizer 的输入）。

原则
----
1. **不把 Ground Truth 的期望值喂给模型**。这里只保留：错误类型、出错字段、
   以及 Agent 自己的输出片段。这样优化器改进的是"方法与流程"，而不是把答案背下来。
2. 归纳粒度：错误类型 × 任务类型，附带出现次数与典型字段，便于模型改 prompt 时对准病灶。
3. 纯函数、无随机、无模型调用，便于单元测试。
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

ERROR_CN = {
    "numeric_mismatch": "数值算错",
    "numeric_missing": "缺少数值字段",
    "best_method_wrong": "最优方法选错",
    "tie_handling_wrong": "并列处理错误",
    "conclusion_fact_wrong": "结论事实错误",
    "data_not_reported": "未上报数据处理数量",
    "data_miscount": "数据处理数量报错",
    "invalid_data_not_reported": "未识别损坏数据",
    "schema_missing_field": "缺少必填字段",
    "schema_type_error": "字段类型错误",
    "json_invalid": "输出不是合法 JSON",
    "empty_output": "没有提交答案",
    "timeout": "任务超时",
    "exec_failed": "执行失败",
}

TASK_TYPE_CN = {
    "T1_mean_rank": "均值排名",
    "T2_std_stability": "稳定性(标准差)",
    "T3_diff_compare": "两两差异比较",
    "T4_best_method": "最优方法与并列",
    "T5_seed_stability": "最优/最差种子与极差",
    "T6_conclusion": "实验结论与领先幅度",
}

SCENARIO_CN = {
    "normal": "正常数据",
    "missing_values": "含缺失值",
    "duplicates": "含重复行",
    "unbalanced_seeds": "各方法种子数不等",
    "ties": "存在并列",
    "single_valid_sample": "某方法仅 1 个有效样本",
    "corrupted_csv": "表头损坏",
}


def sanitize_error(err: dict) -> dict:
    """去掉 expected（GT 期望值），只保留诊断所需的类型/字段/模型输出。"""
    out = {"type": err.get("type")}
    if "field" in err:
        out["field"] = err["field"]
    if "reason" in err:
        out["reason"] = err["reason"]
    if "got" in err:
        out["got"] = str(err["got"])[:120]
    return out


def build_failure_report(records: list, threshold: float = 80.0) -> dict:
    n = len(records)
    scores = [r["score"] for r in records] or [0.0]
    failed = [r for r in records if r["score"] < threshold]

    error_counter = Counter()
    by_type = defaultdict(lambda: {"n": 0, "scores": []})
    pattern = defaultdict(lambda: {"count": 0, "fields": Counter(), "examples": []})

    for r in records:
        bucket = by_type[r["task_type"]]
        bucket["n"] += 1
        bucket["scores"].append(r["score"])
        for err in r["errors"]:
            error_counter[err["type"]] += 1
            key = (err["type"], r["task_type"])
            p = pattern[key]
            p["count"] += 1
            if "field" in err:
                p["fields"][err["field"]] += 1
            if len(p["examples"]) < 2:
                p["examples"].append({"task_id": r["task_id"], "scenario": r["scenario"],
                                      "got": str(err.get("got"))[:80]})

    patterns = []
    for (etype, ttype), p in sorted(pattern.items(), key=lambda kv: (-kv[1]["count"], kv[0])):
        patterns.append({
            "error_type": etype,
            "error_cn": ERROR_CN.get(etype, etype),
            "task_type": ttype,
            "task_type_cn": TASK_TYPE_CN.get(ttype, ttype),
            "count": p["count"],
            "fields": dict(p["fields"]),
            "examples": p["examples"],
        })

    failed_tasks = []
    for r in failed:
        failed_tasks.append({
            "task_id": r["task_id"],
            "task_type": r["task_type"],
            "scenario": r["scenario"],
            "score": r["score"],
            "agent_status": r["agent_status"],
            "error_types": sorted({e["type"] for e in r["errors"]}),
            "errors": [sanitize_error(e) for e in r["errors"]],
            "answer_excerpt": json.dumps(r.get("output"), ensure_ascii=False)[:400]
                              if r.get("output") is not None else None,
        })

    return {
        "n_tasks": n,
        "n_failed": len(failed),
        "mean_score": round(sum(scores) / len(scores), 2),
        "threshold": threshold,
        "error_counts": dict(sorted(error_counter.items(), key=lambda kv: -kv[1])),
        "by_task_type": {k: {"n": v["n"],
                             "mean_score": round(sum(v["scores"]) / v["n"], 2)}
                         for k, v in sorted(by_type.items())},
        "patterns": patterns,
        "failed_tasks": failed_tasks,
        "note": "已剔除 Ground Truth 期望值，只含错误类型、出错字段与 Agent 自身输出片段。",
    }


def render_for_optimizer(report: dict, max_chars: int = 4500) -> str:
    """把失败报告压成一段中文文本，直接塞进 Optimizer 的 prompt。"""
    lines = [f"本批共 {report['n_tasks']} 题，平均 {report['mean_score']} 分，"
             f"低于 {report['threshold']} 分的有 {report['n_failed']} 题。", ""]
    if report["by_task_type"]:
        lines.append("分任务类型平均分：")
        for k, v in report["by_task_type"].items():
            lines.append(f"- {k}（{TASK_TYPE_CN.get(k, k)}）：{v['n']} 题，平均 {v['mean_score']}")
        lines.append("")

    if report["error_counts"]:
        lines.append("错误类型统计：")
        for k, v in report["error_counts"].items():
            lines.append(f"- {ERROR_CN.get(k, k)}（{k}）：{v} 次")
        lines.append("")

    if report["patterns"]:
        lines.append("失败模式（错误类型 × 任务类型）：")
        for p in report["patterns"]:
            fields = "、".join(f"{f}×{c}" for f, c in p["fields"].items()) or "无具体字段"
            lines.append(f"- {p['task_type_cn']} 的「{p['error_cn']}」出现 {p['count']} 次；"
                         f"涉及字段：{fields}")
            for ex in p["examples"]:
                lines.append(f"    · {ex['task_id']}（{SCENARIO_CN.get(ex['scenario'], ex['scenario'])}）"
                             f"模型给出：{ex['got']}")
        lines.append("")

    if report["failed_tasks"]:
        lines.append("未达标任务的原始记录（摘要）：")
        for t in report["failed_tasks"][:6]:
            lines.append(f"- {t['task_id']}｜{t['task_type']}｜"
                         f"{SCENARIO_CN.get(t['scenario'], t['scenario'])}｜{t['score']} 分｜"
                         f"状态 {t['agent_status']}｜错误 {','.join(t['error_types'])}")
            for e in t["errors"][:3]:
                detail = f"{ERROR_CN.get(e['type'], e['type'])}"
                if e.get("field"):
                    detail += f"（字段 {e['field']}"
                    detail += f"，模型给出 {e['got']}）" if e.get("got") else "）"
                lines.append(f"    · {detail}")
            if t["answer_excerpt"]:
                lines.append(f"    · 答案片段：{t['answer_excerpt'][:220]}")
    text = "\n".join(lines)
    return text[:max_chars]
