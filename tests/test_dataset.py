# -*- coding: utf-8 -*-
"""阶段 1 单元测试：数据生成确定性、隔离性、GT 正确性与校验器有效性。

运行： python -m unittest tests.test_dataset -v
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.generate_data import analyze_csv, build_expected  # noqa: E402

CONFIG = str(ROOT / "configs" / "config.yaml")


def run_gen(out_dir: str, mode: str = "debug"):
    cmd = [sys.executable, str(ROOT / "data" / "generate_data.py"),
           "--config", CONFIG, "--mode", mode, "--out", out_dir, "--clean"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"generate failed: {r.stdout}\n{r.stderr}")
    return r


def run_validate(out_dir: str, mode: str = "debug"):
    cmd = [sys.executable, str(ROOT / "data" / "validate_dataset.py"),
           "--config", CONFIG, "--out", out_dir, "--mode", mode]
    return subprocess.run(cmd, capture_output=True, text=True)


def tree_hashes(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="rsi_ds_")
        cls.dir = os.path.join(cls.tmp, "a")
        run_gen(cls.dir, "debug")
        cls.index = json.loads((Path(cls.dir) / "data" / "index.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # 1. 确定性
    def test_01_determinism_same_bytes(self):
        other = os.path.join(self.tmp, "b")
        run_gen(other, "debug")
        h1 = {k: v for k, v in tree_hashes(Path(self.dir)).items()}
        h2 = {k: v for k, v in tree_hashes(Path(other)).items()}
        self.assertEqual(sorted(h1), sorted(h2), "两次生成的文件列表不一致")
        diff = [k for k in h1 if h1[k] != h2[k]]
        self.assertEqual(diff, [], f"以下文件字节不一致: {diff[:5]}")

    # 2. 规模与划分
    def test_02_split_sizes(self):
        self.assertEqual(self.index["n_cases"], 12)
        self.assertEqual(self.index["split_sizes"], {"opt": 6, "val": 3, "test": 3})

    # 3. 无跨集合（每个 CSV 只属于一个 split，且唯一）
    def test_03_no_cross_split(self):
        csvs = [c["csv"] for c in self.index["cases"]]
        self.assertEqual(len(csvs), len(set(csvs)), "存在被多个任务复用的 CSV")
        for c in self.index["cases"]:
            self.assertIn(f"/{c['split']}/", c["csv"])
            self.assertIn(f"/{c['split']}/", c["task_file"])
            self.assertIn(f"/{c['split']}/", c["gt_file"])

    # 4. GT 不可从任务文件推出（无泄漏）
    def test_04_task_file_has_no_gt(self):
        for c in self.index["cases"]:
            task = json.loads((Path(self.dir) / c["task_file"]).read_text(encoding="utf-8"))
            gt = json.loads((Path(self.dir) / c["gt_file"]).read_text(encoding="utf-8"))
            self.assertNotIn("expected", task)
            self.assertNotIn("comparison", task)
            self.assertNotIn(gt["expected"].get("best_method") or "___none___",
                             json.dumps(task, ensure_ascii=False))

    # 5. GT 权限 600
    def test_05_gt_permissions(self):
        for c in self.index["cases"]:
            p = Path(self.dir) / c["gt_file"]
            self.assertEqual(oct(p.stat().st_mode & 0o777), "0o600", str(p))

    # 6. GT 数值与独立复算一致（T1 均值手算）
    def test_06_gt_means_are_correct(self):
        checked = 0
        for c in self.index["cases"]:
            if c["task_type"] != "T1_mean_rank":
                continue
            gt = json.loads((Path(self.dir) / c["gt_file"]).read_text(encoding="utf-8"))
            if gt["meta"]["data_status"] != "ok":
                continue
            with open(Path(self.dir) / c["csv"], encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            seen, acc = set(), {}
            for r in rows:
                key = (r["Method"], r["Seed"], r["Macro-F1"])
                if key in seen:
                    continue
                seen.add(key)
                if r["Macro-F1"].strip() == "":
                    continue
                acc.setdefault(r["Method"], []).append(float(r["Macro-F1"]))
            for m, vals in acc.items():
                expect = round(sum(vals) / len(vals), 6)
                self.assertAlmostEqual(gt["expected"]["method_scores"][m], expect, places=6)
            ranking = gt["expected"]["ranking"]
            self.assertEqual(ranking[0], gt["expected"]["best_method"])
            checked += 1
        self.assertGreater(checked, 0, "没有可校验的 T1 任务")

    # 7. 校验器对正常数据放行
    def test_07_validator_passes(self):
        r = run_validate(self.dir, "debug")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    # 8. 校验器能捕获被篡改的 GT
    def test_08_validator_catches_tampered_gt(self):
        tmp2 = os.path.join(self.tmp, "tampered")
        shutil.copytree(self.dir, tmp2)
        target = None
        for c in self.index["cases"]:
            gt = json.loads((Path(tmp2) / c["gt_file"]).read_text(encoding="utf-8"))
            if gt["meta"]["data_status"] == "ok" and gt["task_type"] == "T1_mean_rank":
                target = (Path(tmp2) / c["gt_file"], gt)
                break
        self.assertIsNotNone(target, "找不到可篡改的 GT")
        path, gt = target
        first = sorted(gt["expected"]["method_scores"])[0]
        gt["expected"]["method_scores"][first] += 0.05
        path.chmod(0o600)
        path.write_text(json.dumps(gt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        path.chmod(0o600)
        r = run_validate(tmp2, "debug")
        self.assertNotEqual(r.returncode, 0, "篡改 GT 后校验器仍通过")
        self.assertIn("GT 可由 CSV 复算一致", r.stdout)

    # 9. 校验器能捕获跨 split 的 CSV（把 CSV 物理移动到别的 split 目录）
    def test_09_validator_catches_split_violation(self):
        tmp3 = os.path.join(self.tmp, "leak")
        shutil.copytree(self.dir, tmp3)
        idx_path = Path(tmp3) / "data" / "index.json"
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        opt_case = next(c for c in idx["cases"] if c["split"] == "opt")
        src = Path(tmp3) / opt_case["csv"]
        dst = (Path(tmp3) / "data" / "csv" / "val" / src.name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        opt_case["csv"] = str(dst.relative_to(Path(tmp3))).replace("\\", "/")
        idx_path.write_text(json.dumps(idx, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        r = run_validate(tmp3, "debug")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("无跨集合", r.stdout)

    # 10. 场景/类型覆盖
    def test_10_coverage(self):
        scen = {c["scenario"] for c in self.index["cases"]}
        types = {c["task_type"] for c in self.index["cases"]}
        self.assertEqual(len(scen), 7, f"场景覆盖不足: {sorted(scen)}")
        self.assertEqual(len(types), 6, f"任务类型覆盖不足: {sorted(types)}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
