# -*- coding: utf-8 -*-
"""阶段 1：数据集一致性 / 隔离性 / 覆盖度校验。

检查项
------
1. index.json 与磁盘上的 CSV / 任务 / GT 三方一致（数量、sha256、路径）
2. 每个 CSV 只被一个任务使用，且 CSV 所在 split 与任务一致（无跨集合）
3. 任务文件不泄露 GT（无 expected 键、GT 数值不出现在任务文本中）
4. 场景与任务类型覆盖度满足 config 要求
5. GT 文件权限为 600，且结构完整（expected / comparison / meta）
6. GT 数值口径可复算（按冻结口径重算均值并与 GT 比对）

用法： python data/validate_dataset.py --config configs/config.yaml [--out DIR] [--mode debug|full]
"""
from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.generate_data import (  # noqa: E402
    CORRUPTED_SCENARIO, PROJECT_ROOT, SCENARIOS, SPLITS, TASK_TYPES,
    analyze_csv, build_expected, load_config, r6,
)


class Report:
    def __init__(self):
        self.errors = []
        self.checks = []

    def check(self, name, ok, detail=""):
        self.checks.append((name, bool(ok), detail))
        if not ok:
            self.errors.append(f"{name}: {detail}")
        return ok

    def summary(self):
        n = len(self.checks)
        bad = len(self.errors)
        print(f"\n=== 校验结果：{n - bad}/{n} 通过，{bad} 失败 ===")
        for name, ok, detail in self.checks:
            print(("  [PASS] " if ok else "  [FAIL] ") + name + (f"  ({detail})" if detail else ""))
        return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--mode", default=None)
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    root = Path(args.out).resolve() if args.out else PROJECT_ROOT
    index_path = root / cfg["paths"]["index_file"]
    rep = Report()

    if not rep.check("index 存在", index_path.exists(), str(index_path)):
        return rep.summary()

    index = json.loads(index_path.read_text(encoding="utf-8"))
    cases = index["cases"]
    mode = args.mode or index["mode"]
    cov_cfg = cfg["dataset"]["coverage"][mode]

    # 1. 三方一致
    missing = []
    hash_bad = []
    for c in cases:
        for key in ("csv", "task_file", "gt_file"):
            if not (root / c[key]).exists():
                missing.append(c[key])
        csv_p = root / c["csv"]
        if csv_p.exists():
            from data.generate_data import sha256_file
            if sha256_file(csv_p) != c["csv_sha256"]:
                hash_bad.append(c["csv"])
    rep.check("CSV/任务/GT 文件齐全", not missing, f"缺失 {len(missing)} 个: {missing[:3]}")
    rep.check("CSV sha256 与 index 一致", not hash_bad, f"不一致 {len(hash_bad)} 个")

    # 2. 隔离性
    csv_use = {}
    split_mismatch = []
    for c in cases:
        csv_use.setdefault(c["csv"], []).append(c["task_id"])
        if not c["csv"].startswith(f"{cfg['paths']['csv_dir']}/{c['split']}/"):
            split_mismatch.append(c["task_id"])
        if c["task_file"].split("/")[-2] != c["split"] or c["gt_file"].split("/")[-2] != c["split"]:
            split_mismatch.append(c["task_id"])
    rep.check("每个 CSV 只被一个任务使用", all(len(v) == 1 for v in csv_use.values()),
              f"重复使用 {[k for k, v in csv_use.items() if len(v) > 1][:3]}")
    rep.check("CSV/任务/GT 与 split 一致（无跨集合）", not split_mismatch, str(split_mismatch[:3]))

    # 3. 泄漏检查
    leaks = []
    for c in cases:
        task = json.loads((root / c["task_file"]).read_text(encoding="utf-8"))
        gt = json.loads((root / c["gt_file"]).read_text(encoding="utf-8"))
        if "expected" in task or "comparison" in task or "meta" in task:
            leaks.append(f"{c['task_id']}:任务文件含 GT 键")
            continue
        text = json.dumps(task, ensure_ascii=False)
        for key, val in _numeric_values(gt["expected"]):
            if isinstance(val, float) and f"{val:.6f}" in text:
                leaks.append(f"{c['task_id']}:任务文本泄露 {key}={val}")
        if gt["expected"].get("best_method") and gt["expected"]["best_method"] in text:
            leaks.append(f"{c['task_id']}:任务文本泄露 best_method")
    rep.check("任务文件不泄露 GT", not leaks, str(leaks[:3]))

    # 4. 覆盖度
    per_split_types = {s: set() for s in SPLITS}
    per_split_scen = {s: set() for s in SPLITS}
    for c in cases:
        per_split_types[c["split"]].add(c["task_type"])
        per_split_scen[c["split"]].add(c["scenario"])
    if cov_cfg.get("require_per_split"):
        ok = all(len(per_split_types[s]) >= cov_cfg["task_types"] for s in SPLITS)
        rep.check(f"每个 split 至少 {cov_cfg['task_types']} 类任务", ok,
                  str({s: len(per_split_types[s]) for s in SPLITS}))
        ok = all(len(per_split_scen[s]) >= cov_cfg["scenarios"] for s in SPLITS)
        rep.check(f"每个 split 至少 {cov_cfg['scenarios']} 类场景", ok,
                  str({s: len(per_split_scen[s]) for s in SPLITS}))
    else:
        all_types = set().union(*per_split_types.values())
        all_scen = set().union(*per_split_scen.values())
        rep.check(f"整体覆盖 {cov_cfg['task_types']} 类任务", len(all_types) >= cov_cfg["task_types"],
                  f"{len(all_types)} 类")
        rep.check(f"整体覆盖 {cov_cfg['scenarios']} 类场景", len(all_scen) >= cov_cfg["scenarios"],
                  f"{len(all_scen)} 类")

    # 5. GT 权限与结构
    bad_perm, bad_struct = [], []
    mode_bits = int(str(cfg["dataset"]["gt_permissions"]), 8)
    for c in cases:
        p = root / c["gt_file"]
        perm = stat.S_IMODE(p.stat().st_mode)
        if perm != mode_bits:
            bad_perm.append(f"{c['task_id']}:{oct(perm)}")
        gt = json.loads(p.read_text(encoding="utf-8"))
        if not {"task_id", "expected", "comparison", "meta"} <= set(gt):
            bad_struct.append(c["task_id"])
    rep.check("GT 权限为 " + oct(mode_bits), not bad_perm, str(bad_perm[:3]))
    rep.check("GT 结构完整", not bad_struct, str(bad_struct[:3]))

    # 6. GT 可复算
    recompute_bad = []
    for c in cases:
        gt = json.loads((root / c["gt_file"]).read_text(encoding="utf-8"))
        csv_p = root / c["csv"]
        if not csv_p.exists():
            recompute_bad.append(f"{c['task_id']}:csv 缺失")
            continue
        info = analyze_csv(csv_p)
        if info["status"] != gt["meta"]["data_status"]:
            recompute_bad.append(f"{c['task_id']}:status")
            continue
        if info["status"] == "ok":
            expected = build_expected(gt["task_type"], info)
            if json.dumps(expected, sort_keys=True) != json.dumps(gt["expected"], sort_keys=True):
                recompute_bad.append(f"{c['task_id']}:expected")
            if info["dup_removed"] != gt["meta"]["dup_removed"] or \
               info["missing_skipped"] != gt["meta"]["missing_skipped"]:
                recompute_bad.append(f"{c['task_id']}:meta")
    rep.check("GT 可由 CSV 复算一致", not recompute_bad, str(recompute_bad[:3]))

    # 7. 场景与任务类型取值合法
    bad_enum = [c["task_id"] for c in cases
                if c["task_type"] not in TASK_TYPES or c["scenario"] not in SCENARIOS]
    rep.check("任务类型/场景枚举合法", not bad_enum, str(bad_enum[:3]))

    return rep.summary()


def _numeric_values(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _numeric_values(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _numeric_values(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


if __name__ == "__main__":
    sys.exit(main())
