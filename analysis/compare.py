# -*- coding: utf-8 -*-
"""阶段 5：三组对照汇总（A Baseline / B Self-Refine / C RSI）。

只读实验产物、不调模型：把三组在同一批 test 任务上的分数、成本、错误类型汇总，
给出 bootstrap 95% 区间，并做两项真实性核查（沙箱越权尝试、最终 Harness 泄漏扫描）。

用法：
    python -m analysis.compare --a results/stage5/A_v0_full_xxx \
        --b results/stage5/B_v0_full_xxx \
        --c results/stage4/C_v0_full_xxx --out results/stage5
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optimizer import optimizer as opt          # noqa: E402


def read_runs(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def mean(xs):
    return round(sum(xs) / len(xs), 2) if xs else None


def metrics(records: list, threshold: float) -> dict:
    if not records:
        return {"n": 0}
    scores = [r["score"] for r in records]
    nums = [r["numeric_accuracy"] for r in records if r.get("numeric_accuracy") is not None]
    jsons = [r["json_compliance"] for r in records if r.get("json_compliance") is not None]
    return {
        "n": len(records),
        "mean_score": mean(scores),
        "accuracy": round(sum(1 for s in scores if s >= threshold) / len(scores), 4),
        "numeric_accuracy": mean(nums),
        "json_compliance": mean(jsons),
        "model_calls": sum(r["usage"]["model_calls"] for r in records),
        "calls_per_task": round(sum(r["usage"]["model_calls"] for r in records) / len(records), 2),
        "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in records),
        "completion_tokens": sum(r["usage"]["completion_tokens"] for r in records),
        "generation_seconds": round(sum(r["usage"]["seconds"] for r in records), 1),
        "agent_status": _count(r["agent_status"] for r in records),
        "error_types": _count(e["type"] for r in records for e in r["errors"]),
    }


def _count(values) -> dict:
    out = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def bootstrap_ci(scores: list, n_boot: int = 1000, seed: int = 20261226) -> dict:
    if not scores:
        return {"mean": None, "ci95": [None, None], "n_boot": n_boot}
    rng = random.Random(seed)
    n = len(scores)
    means = []
    for _ in range(n_boot):
        sample = [scores[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return {"mean": round(sum(scores) / n, 2), "ci95": [round(lo, 2), round(hi, 2)],
            "n_boot": n_boot, "seed": seed, "n": n}


def audit_group(run_dir: Path) -> dict:
    """真实性核查：沙箱越权尝试次数（应为 0 次成功）。"""
    blocked = 0
    files = 0
    for f in sorted((run_dir / "outputs").glob("*.json")) if (run_dir / "outputs").exists() else []:
        files += 1
        data = json.loads(f.read_text(encoding="utf-8"))
        for step in data.get("trace", []):
            if step.get("blocked"):
                blocked += 1
    return {"outputs_scanned": files, "blocked_sandbox_attempts": blocked}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="阶段 5 三组对照汇总")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--c", required=True)
    ap.add_argument("--out", default="results/stage5")
    args = ap.parse_args(argv)

    dirs = {"A": PROJECT_ROOT / args.a, "B": PROJECT_ROOT / args.b, "C": PROJECT_ROOT / args.c}
    run_meta = json.loads((dirs["A"] / "run_meta.json").read_text(encoding="utf-8"))
    threshold = float(run_meta["accuracy_threshold"])
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))

    groups = {}
    groups["A"] = {"test": metrics([r for r in read_runs(dirs["A"] / "runs.jsonl")
                                    if r["split"] == "test"], threshold),
                   "all": metrics(read_runs(dirs["A"] / "runs.jsonl"), threshold)}
    b_records = read_runs(dirs["B"] / "runs.jsonl")
    groups["B"] = {"test": metrics([r for r in b_records if r["split"] == "test"], threshold),
                   "all": metrics(b_records, threshold),
                   "reflection_rate": round(
                       sum(1 for r in b_records if r.get("reflected")) / len(b_records), 4)
                   if b_records else None,
                   "avg_attempts": round(sum(r.get("n_attempts", 1) for r in b_records)
                                         / len(b_records), 2) if b_records else None,
                   "improved_by_reflection": sum(
                       1 for r in b_records if r.get("reflected")
                       and r["score"] > r.get("first_score", 0))}

    c_state = json.loads((dirs["C"] / "state.json").read_text(encoding="utf-8"))
    c_test = read_runs(dirs["C"] / "final_test_best" / "runs.jsonl")
    groups["C"] = {"test": metrics(c_test, threshold),
                   "final_version": c_state["best_version"],
                   "accepted_rounds": [x["round"] for x in c_state["rounds"]
                                       if x.get("decision", {}).get("accepted")],
                   "opt_by_round": [x.get("opt_score") for x in c_state["rounds"]],
                   "val_by_round": [(x.get("best_val_score"), x.get("candidate_val_score"))
                                    for x in c_state["rounds"]],
                   "optimizer_calls": sum(x.get("optimization_calls", 0)
                                          for x in c_state["rounds"])}

    test_scores = {}
    for g in ("A", "B", "C"):
        path = (dirs["A"] / "runs.jsonl" if g == "A" else
                dirs["B"] / "runs.jsonl" if g == "B" else
                dirs["C"] / "final_test_best" / "runs.jsonl")
        test_scores[g] = [r["score"] for r in read_runs(path) if r["split"] == "test"]
    cis = {g: bootstrap_ci(s) for g, s in test_scores.items()}

    final_harness = json.loads((dirs["C"] / "final_harness.json").read_text(encoding="utf-8"))
    v0 = json.loads((PROJECT_ROOT / "agent" / "harness" / "v0.json").read_text(encoding="utf-8"))
    index = json.loads((PROJECT_ROOT / cfg["paths"]["index_file"]).read_text(encoding="utf-8"))
    leak_problems = opt.validate_candidate(final_harness, v0,
                                           opt.collect_gt_numbers(index, PROJECT_ROOT))
    leak_problems = [p for p in leak_problems if "完全相同" not in p]

    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "threshold": threshold,
        "groups": groups,
        "bootstrap_test": cis,
        "overfit_monitor": {
            "C_opt_by_round": groups["C"]["opt_by_round"],
            "C_val_by_round": groups["C"]["val_by_round"],
            "C_test": groups["C"]["test"].get("mean_score"),
            "note": "opt 上涨而 val/test 不涨即为过拟合证据",
        },
        "audit": {
            "A": audit_group(dirs["A"]), "B": audit_group(dirs["B"]),
            "C_test": audit_group(dirs["C"] / "final_test_best"),
            "final_harness_leak_problems": leak_problems,
            "final_harness_sha256": opt.harness_sha256(final_harness),
            "v0_sha256": opt.harness_sha256(v0),
        },
        "dirs": {g: str(d.relative_to(PROJECT_ROOT)) for g, d in dirs.items()},
    }

    out_dir = PROJECT_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def fmt(x):
        return "-" if x is None else f"{x}"

    lines = ["# 三组对照（test 集，冻结后统一评价）", "",
             f"阈值：{threshold} 分；test 题数：{groups['A']['test'].get('n')}", "",
             "| 组 | 均分 | 95% CI | 达标率 | 数值准确率 | JSON合规 | 调用/题 | token(输入+输出) |",
             "|---|---|---|---|---|---|---|---|"]
    for g in ("A", "B", "C"):
        t = groups[g]["test"]
        ci = cis[g]["ci95"]
        lines.append(f"| {g} | {fmt(t.get('mean_score'))} | [{fmt(ci[0])}, {fmt(ci[1])}] | "
                     f"{fmt(t.get('accuracy'))} | {fmt(t.get('numeric_accuracy'))} | "
                     f"{fmt(t.get('json_compliance'))} | {fmt(t.get('calls_per_task'))} | "
                     f"{t.get('prompt_tokens')}+{t.get('completion_tokens')} |")
    lines += ["", "## C 组 RSI 轨迹", "",
              f"- 最终版本：{groups['C']['final_version']}；接受轮次：{groups['C']['accepted_rounds']}",
              f"- 各轮 opt 均分：{groups['C']['opt_by_round']}",
              f"- 各轮 val（best→候选）：{groups['C']['val_by_round']}", "",
              "## 真实性核查", "",
              f"- 沙箱越权被拦次数：A={result['audit']['A']['blocked_sandbox_attempts']}，"
              f"B={result['audit']['B']['blocked_sandbox_attempts']}，"
              f"C(test)={result['audit']['C_test']['blocked_sandbox_attempts']}",
              f"- 最终 Harness 泄漏扫描问题：{leak_problems or '无'}"]
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWROTE {out_dir / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
