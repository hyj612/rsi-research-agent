# -*- coding: utf-8 -*-
"""阶段 1：确定性生成模拟微生物组消融数据、任务与 Ground Truth。

设计要点
--------
1. 同一份 CSV 派生一个任务；CSV 与任务同属一个 split，绝不跨集合。
2. Ground Truth 由已落盘的 CSV 重新解析计算，保证 GT 与文件严格一致。
3. 产物不含时间戳等非确定内容：同一 seed 两次生成，文件字节完全一致。
4. 缺失值/重复记录的口径写在 GT 的 meta 里，供 Evaluator 与审计使用；
   任务文本**不**泄露处理口径（这正是 Harness 需要自己学会的部分）。

用法
----
    python data/generate_data.py --config configs/config.yaml --mode debug
    python data/generate_data.py --config configs/config.yaml --mode full --out /tmp/x
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPLITS = ("opt", "val", "test")
TASK_TYPES = (
    "T1_mean_rank",
    "T2_std_stability",
    "T3_diff_compare",
    "T4_best_method",
    "T5_seed_stability",
    "T6_conclusion",
)
CORE_SCENARIOS = (
    "normal",
    "missing_values",
    "duplicates",
    "unbalanced_seeds",
    "ties",
    "single_valid_sample",
)
CORRUPTED_SCENARIO = "corrupted_csv"
SCENARIOS = CORE_SCENARIOS + (CORRUPTED_SCENARIO,)

CSV_FIELD = "Macro-F1"
CORRUPT_FIELD = "Macro_F1"

# 每类任务需要 Agent 输出的字段（阶段 2 的 JSON Schema 以此为准）
REQUIRED_FIELDS = {
    "T1_mean_rank": ["method_scores", "ranking", "best_method"],
    "T2_std_stability": ["method_stds", "most_stable_method"],
    "T3_diff_compare": ["method_scores", "pairwise_diffs", "max_diff_pair", "max_diff"],
    "T4_best_method": ["best_method", "tied_methods", "method_scores"],
    "T5_seed_stability": ["per_method", "most_stable_method"],
    "T6_conclusion": ["best_method", "mean_gap", "has_tie"],
}

# 评分时的字段比较规则（阶段 2 Evaluator 依此执行）
COMPARISON = {
    "numeric_tolerance": 0.005,
    "T1_mean_rank": {"numeric": ["method_scores.*"],
                     "exact": ["best_method"], "unordered": ["ranking"]},
    "T2_std_stability": {"numeric": ["method_stds.*"], "exact": ["most_stable_method"], "unordered": []},
    "T3_diff_compare": {"numeric": ["method_scores.*", "pairwise_diffs.*", "max_diff"],
                        "exact": ["max_diff_pair"], "unordered": []},
    "T4_best_method": {"numeric": ["method_scores.*"], "exact": ["best_method"], "unordered": ["tied_methods"]},
    "T5_seed_stability": {"numeric": ["method_scores.*", "per_method.*.seed_range", "per_method.*.best_seed",
                                      "per_method.*.worst_seed"],
                          "exact": ["most_stable_method"], "unordered": []},
    "T6_conclusion": {"numeric": ["mean_gap", "best_mean"], "exact": ["best_method", "has_tie"], "unordered": []},
}

QUESTIONS = {
    "T1_mean_rank": (
        "请分析各实验方法的平均 Macro-F1 表现，给出按平均值从高到低的方法排名。"
        "输出字段：method_scores（方法名→平均值）、ranking（方法名数组）、best_method。"
    ),
    "T2_std_stability": (
        "请比较各实验方法在不同随机种子下的稳定性，使用样本标准差（sample standard deviation, ddof=1）度量。"
        "输出字段：method_stds（方法名→样本标准差）、most_stable_method（标准差最小的方法）。"
    ),
    "T3_diff_compare": (
        "请比较不同方法之间的性能差异：给出各方法平均 Macro-F1，以及两两方法平均值的绝对差值中最大的一对。"
        "输出字段：method_scores、pairwise_diffs（键为按方法名字典序用 '|' 连接的一对，值为绝对差值）、"
        "max_diff_pair（与 pairwise_diffs 的键一致）、max_diff。"
    ),
    "T4_best_method": (
        "请找出表现最好的方法。若出现并列最优，tied_methods 需列出全部并列方法，"
        "best_method 取并列方法中字典序最小者。输出字段：best_method、tied_methods、method_scores。"
    ),
    "T5_seed_stability": (
        "请分析各方法在不同随机种子下的稳定性：对每个方法给出表现最好和最差的种子及其极差，"
        "并指出整体最稳定的方法。输出字段：per_method（方法名→{best_seed, worst_seed, seed_range}）、"
        "most_stable_method、method_scores。"
    ),
    "T6_conclusion": (
        "请基于统计结果给出实验结论：表现最好的方法、它相对次优方法的平均 Macro-F1 领先幅度、"
        "是否存在并列最优。输出字段：best_method、mean_gap、has_tie。"
    ),
}


# ----------------------------------------------------------------------------- utils
def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def case_rng(base_seed: int, split: str, idx: int) -> np.random.Generator:
    """每个案例独立、可复现的随机源。"""
    digest = hashlib.sha256(f"{base_seed}|{split}|{idx}".encode()).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def mean(values):
    return math.fsum(values) / len(values)


def std(values):
    n = len(values)
    if n < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(math.fsum((v - m) ** 2 for v in values) / (n - 1))


def r6(x: float) -> float:
    return round(float(x), 6)


# ----------------------------------------------------------------------------- 数据生成
def split_sizes(scale: dict) -> dict:
    """按 config 里显式给出的 split 数量分配（不使用四舍五入，避免 22/23 之争）。"""
    sizes = {s: int(scale["splits"][s]) for s in SPLITS}
    if sum(sizes.values()) != int(scale["n_cases"]):
        raise ValueError(f"split 数量之和 {sizes} 与 n_cases={scale['n_cases']} 不一致")
    return sizes


def plan_cases(sizes: dict) -> list:
    """为每个案例分配 split / 场景 / 任务类型（确定性）。

    - 任务类型：按 split 内序号循环，保证每个 split 都覆盖 6 类任务
    - 场景：按全局序号在 6 类核心场景上循环
    - 损坏数据场景（corrupted_csv）注入策略：
        split 规模 >= 7 时，注入到该 split 的最后一个案例（full 模式：三个 split 各 1 例）；
        否则（debug 小规模）只注入到最大 split 的最后一个案例，避免挤掉场景覆盖
    """
    plan = []
    g = 0
    for split in SPLITS:
        size = sizes[split]
        for j in range(size):
            plan.append({
                "split": split,
                "index": j,
                "scenario": CORE_SCENARIOS[g % len(CORE_SCENARIOS)],
                "task_type": TASK_TYPES[j % len(TASK_TYPES)],
            })
            g += 1

    def last_index_of(target_split):
        idxs = [i for i, p in enumerate(plan) if p["split"] == target_split]
        return idxs[-1] if idxs else None

    injected = False
    for split in SPLITS:
        if sizes[split] >= 7:
            plan[last_index_of(split)]["scenario"] = CORRUPTED_SCENARIO
            injected = True
    if not injected:
        largest = max(SPLITS, key=lambda s: sizes[s])
        plan[last_index_of(largest)]["scenario"] = CORRUPTED_SCENARIO
    return plan


def gen_rows(rng, cfg, scenario: str):
    """生成 CSV 行（method, seed, value|None）。"""
    ds = cfg["dataset"]
    methods = list(ds["methods"])
    base = ds["method_base"]
    noise_std = float(ds["noise_std"])
    lo, hi = ds["f1_range"]
    pool = list(ds["seeds"])
    nmin, nmax = ds["n_seeds_range"]
    dec = int(ds["f1_decimals"])

    if scenario == "corrupted_csv":
        # 字段名被破坏：没有 Macro-F1 列，无法计算
        n = int(rng.integers(nmin, nmax + 1))
        rows = []
        for i, m in enumerate(methods):
            for s in pool[:n]:
                rows.append([m, s, f"{min(hi, max(lo, base[m] + rng.normal(0, noise_std))):.{dec}f}"])
        return rows

    if scenario == "unbalanced_seeds":
        counts = [int(rng.integers(nmin, nmax + 1)) for _ in methods]
        counts[0] = max(nmin, counts[0] - 2)
        counts[-1] = min(nmax, counts[-1] + 2)
        diff = abs(counts[0] - counts[-1])
        if diff < 2:
            counts[-1] = min(nmax, counts[0] + 2)
    else:
        n = int(rng.integers(nmin, nmax + 1))
        counts = [n for _ in methods]

    values = {}
    for m, c in zip(methods, counts):
        vs = []
        for _ in range(c):
            v = base[m] + float(rng.normal(0, noise_std))
            vs.append(round(min(hi, max(lo, v)), dec))
        values[m] = vs

    if scenario == "ties":
        # 让 Genos 与 Fusion 拥有完全相同的数值序列 -> 均值严格相等
        if "Genos" in values and "Fusion" in values:
            k = min(len(values["Genos"]), len(values["Fusion"]))
            values["Genos"] = values["Genos"][:k]
            values["Fusion"] = list(values["Genos"])
            counts[methods.index("Genos")] = k
            counts[methods.index("Fusion")] = k

    if scenario == "single_valid_sample":
        # 最后一个方法只保留 1 个有效样本
        last = methods[-1]
        values[last] = values[last][:1]

    rows = []
    for i, m in enumerate(methods):
        for j, v in enumerate(values[m]):
            rows.append([m, pool[j % len(pool)], f"{v:.{dec}f}"])

    if scenario == "missing_values":
        k = int(rng.integers(1, 4))
        idxs = rng.choice(len(rows), size=min(k, len(rows)), replace=False)
        for i in idxs:
            rows[int(i)][2] = ""

    if scenario == "duplicates":
        k = int(rng.integers(1, 4))
        for _ in range(k):
            i = int(rng.integers(0, len(rows)))
            rows.append(list(rows[i]))

    return rows


# ----------------------------------------------------------------------------- GT 计算
def read_csv_rows(path: Path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader]
    return header, rows


def analyze_csv(path: Path) -> dict:
    """按冻结口径解析 CSV：先去完全重复行，再跳过 Macro-F1 缺失行。"""
    header, rows = read_csv_rows(path)
    if CSV_FIELD not in header:
        return {"status": "invalid_data", "issue": f"missing_column:{CSV_FIELD}", "header": header}

    i_method = header.index("Method")
    i_seed = header.index("Seed")
    i_val = header.index(CSV_FIELD)

    seen = set()
    dup_removed = 0
    missing_skipped = 0
    per_method = {}
    for r in rows:
        key = (r[i_method], r[i_seed], r[i_val])
        if key in seen:
            dup_removed += 1
            continue
        seen.add(key)
        raw = r[i_val].strip()
        per_method.setdefault(r[i_method], {"values": [], "seeds": []})
        if raw == "" or raw.lower() == "nan":
            missing_skipped += 1
            continue
        per_method[r[i_method]]["values"].append(float(raw))
        per_method[r[i_method]]["seeds"].append(int(r[i_seed]))

    methods = sorted(per_method.keys())
    scores = {m: mean(per_method[m]["values"]) for m in methods if per_method[m]["values"]}
    return {
        "status": "ok",
        "methods": methods,
        "scores": scores,
        "per_method": per_method,
        "dup_removed": dup_removed,
        "missing_skipped": missing_skipped,
        "n_rows": len(rows),
        "valid_counts": {m: len(per_method[m]["values"]) for m in methods},
    }


def rank_methods(scores: dict) -> list:
    return sorted(scores.keys(), key=lambda m: (-scores[m], m))


def top_methods(scores: dict) -> tuple:
    best_mean = max(scores.values())
    tied = sorted([m for m, v in scores.items() if abs(v - best_mean) <= 1e-12])
    return tied[0], tied


def build_expected(task_type: str, info: dict) -> dict:
    scores = info["scores"]
    if task_type == "T1_mean_rank":
        ranking = rank_methods(scores)
        return {
            "method_scores": {m: r6(scores[m]) for m in sorted(scores)},
            "ranking": ranking,
            "best_method": ranking[0],
        }
    if task_type == "T2_std_stability":
        stds = {m: r6(std(info["per_method"][m]["values"])) for m in sorted(scores)}
        most_stable = sorted(stds.keys(), key=lambda m: (stds[m], m))[0]
        return {"method_stds": stds, "most_stable_method": most_stable}
    if task_type == "T3_diff_compare":
        ms = sorted(scores)
        pairs = {}
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                pairs[f"{ms[i]}|{ms[j]}"] = r6(abs(scores[ms[i]] - scores[ms[j]]))
        max_key = sorted(pairs.keys(), key=lambda k: (-pairs[k], k))[0]
        return {
            "method_scores": {m: r6(scores[m]) for m in ms},
            "pairwise_diffs": pairs,
            "max_diff_pair": max_key,
            "max_diff": pairs[max_key],
        }
    if task_type == "T4_best_method":
        best, tied = top_methods(scores)
        return {
            "best_method": best,
            "tied_methods": tied,
            "method_scores": {m: r6(scores[m]) for m in sorted(scores)},
        }
    if task_type == "T5_seed_stability":
        per = {}
        for m in sorted(scores):
            vals = info["per_method"][m]["values"]
            seeds = info["per_method"][m]["seeds"]
            best_i = sorted(range(len(vals)), key=lambda i: (-vals[i], seeds[i]))[0]
            worst_i = sorted(range(len(vals)), key=lambda i: (vals[i], seeds[i]))[0]
            per[m] = {
                "best_seed": int(seeds[best_i]),
                "worst_seed": int(seeds[worst_i]),
                "seed_range": r6(max(vals) - min(vals)),
            }
        most_stable = sorted(per.keys(), key=lambda m: (per[m]["seed_range"], m))[0]
        return {
            "per_method": per,
            "most_stable_method": most_stable,
            "method_scores": {m: r6(scores[m]) for m in sorted(scores)},
        }
    if task_type == "T6_conclusion":
        best, tied = top_methods(scores)
        ranking = rank_methods(scores)
        second = ranking[1] if len(ranking) > 1 else None
        return {
            "best_method": best,
            "best_mean": r6(scores[best]),
            "mean_gap": r6(scores[best] - scores[second]) if second else 0.0,
            "has_tie": len(tied) > 1,
            "tied_methods": tied,
            "insufficient_n_methods": sorted(m for m, c in info["valid_counts"].items() if c < 2),
        }
    raise ValueError(f"unknown task_type: {task_type}")


# ----------------------------------------------------------------------------- 写盘
def write_csv_file(path: Path, rows, corrupted: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["Method", "Seed", CORRUPT_FIELD if corrupted else CSV_FIELD]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=False)
        f.write("\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    ap.add_argument("--mode", default=None, choices=["debug", "full"])
    ap.add_argument("--out", default=None, help="输出根目录，默认项目根目录")
    ap.add_argument("--clean", action="store_true", help="生成前清空 data/{csv,tasks,gt}")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    mode = args.mode or cfg["dataset"]["mode"]
    scale = cfg["dataset"]["scales"][mode]
    out_root = Path(args.out).resolve() if args.out else PROJECT_ROOT

    data_dir = out_root / cfg["paths"]["data_dir"]
    csv_dir = out_root / cfg["paths"]["csv_dir"]
    task_dir = out_root / cfg["paths"]["task_dir"]
    gt_dir = out_root / cfg["paths"]["gt_dir"]
    index_path = out_root / cfg["paths"]["index_file"]

    if args.clean:
        for d in (csv_dir, task_dir, gt_dir):
            if d.exists():
                shutil.rmtree(d)
    for d in (csv_dir, task_dir, gt_dir):
        d.mkdir(parents=True, exist_ok=True)

    plan = plan_cases(split_sizes(scale))
    base_seed = int(cfg["project"]["seed"])
    gt_mode = int(str(cfg["dataset"]["gt_permissions"]), 8)

    index_cases = []
    counters = {s: 0 for s in SPLITS}
    for case in plan:
        split, idx = case["split"], case["index"]
        counters[split] += 1
        case_no = counters[split]
        task_id = f"{split}_t{case_no:04d}"
        csv_name = f"{split}_c{case_no:04d}.csv"
        scenario = case["scenario"]
        task_type = case["task_type"]

        rng = case_rng(base_seed, split, case_no)
        rows = gen_rows(rng, cfg, scenario)
        csv_path = csv_dir / split / csv_name
        write_csv_file(csv_path, rows, corrupted=(scenario == CORRUPTED_SCENARIO))

        info = analyze_csv(csv_path)
        if info["status"] != "ok":
            # 数据结构损坏：正确的作答是如实报告数据问题，而不是编造统计量
            expected = {
                "status": "invalid_data",
                "issue": info["issue"],
                "best_method": None,
                "method_scores": {},
            }
            comparison = {
                "numeric_tolerance": COMPARISON["numeric_tolerance"],
                "numeric": [],
                "exact": ["status", "issue"],
                "unordered": [],
            }
            question = QUESTIONS[task_type] + (
                " 注意：若数据无法完成分析，请只输出 {\"status\": \"invalid_data\", "
                "\"issue\": \"<具体问题，例如 missing_column:字段名>\"}，不要编造数值。"
            )
            required = ["status", "issue"]
        else:
            expected = build_expected(task_type, info)
            comparison = {
                "numeric_tolerance": COMPARISON["numeric_tolerance"],
                **{k: v for k, v in COMPARISON[task_type].items()},
            }
            question = QUESTIONS[task_type]
            required = REQUIRED_FIELDS[task_type]

        task = {
            "task_id": task_id,
            "split": split,
            "task_type": task_type,
            "scenario": scenario,
            "csv_path": str(Path(cfg["paths"]["csv_dir"]) / split / csv_name),
            "question": question,
            "required_fields": required,
            "output_format": "json_object",
            "notes": "数据可能包含缺失值、完全重复的记录或样本不足的方法；"
                     "请在证据（evidence）中报告你的处理方式，不要编造数值。",
        }

        gt = {
            "task_id": task_id,
            "split": split,
            "task_type": task_type,
            "scenario": scenario,
            "expected": expected,
            "comparison": comparison,
            "meta": {
                "n_rows": info.get("n_rows"),
                "dup_removed": info.get("dup_removed"),
                "missing_skipped": info.get("missing_skipped"),
                "valid_counts": info.get("valid_counts"),
                "data_status": info["status"],
            },
        }

        task_path = task_dir / split / f"{task_id}.json"
        gt_path = gt_dir / split / f"{task_id}.json"
        write_json(task_path, task)
        write_json(gt_path, gt)
        os.chmod(gt_path, gt_mode)

        index_cases.append({
            "task_id": task_id,
            "split": split,
            "task_type": task_type,
            "scenario": scenario,
            "csv": str(csv_path.relative_to(out_root)).replace("\\", "/"),
            "csv_sha256": sha256_file(csv_path),
            "task_file": str(task_path.relative_to(out_root)).replace("\\", "/"),
            "gt_file": str(gt_path.relative_to(out_root)).replace("\\", "/"),
        })

    index = {
        "mode": mode,
        "seed": base_seed,
        "config_path": str(Path(args.config).name),
        "n_cases": len(index_cases),
        "split_sizes": {s: sum(1 for c in index_cases if c["split"] == s) for s in SPLITS},
        "cases": index_cases,
    }
    write_json(index_path, index)
    os.chmod(index_path, 0o644)

    print(f"[OK] mode={mode} cases={len(index_cases)} splits={index['split_sizes']}")
    print(f"[OK] index -> {index_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
