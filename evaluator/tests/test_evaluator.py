# -*- coding: utf-8 -*-
"""阶段 2 单元测试：Evaluator 正确性、边界、确定性与真实数据集成。

运行： python -m unittest evaluator.tests.test_evaluator -v
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluator.evaluator import evaluate  # noqa: E402

CONFIG = str(ROOT / "configs" / "config.yaml")


def make_task(task_type="T1_mean_rank", required=None):
    return {
        "task_id": "opt_t9001",
        "split": "opt",
        "task_type": task_type,
        "scenario": "normal",
        "csv_path": "data/csv/opt/opt_c9001.csv",
        "question": "q",
        "required_fields": required or ["method_scores", "ranking", "best_method"],
    }


def make_gt(task_type="T1_mean_rank", scenario="normal", **over):
    gt = {
        "task_id": "opt_t9001",
        "split": "opt",
        "task_type": task_type,
        "scenario": scenario,
        "expected": {
            "method_scores": {"Baseline": 0.8065, "Fusion": 0.8612, "Genos": 0.868},
            "ranking": ["Genos", "Fusion", "Baseline"],
            "best_method": "Genos",
        },
        "comparison": {
            "numeric_tolerance": 0.005,
            "numeric": ["method_scores.*"],
            "exact": ["best_method"],
            "unordered": ["ranking"],
        },
        "meta": {"n_rows": 18, "dup_removed": 0, "missing_skipped": 0,
                 "valid_counts": {"Baseline": 6, "Fusion": 6, "Genos": 6},
                 "data_status": "ok"},
    }
    gt.update(over)
    return gt


PERFECT = {
    "method_scores": {"Baseline": 0.8065, "Fusion": 0.8612, "Genos": 0.868},
    "ranking": ["Genos", "Fusion", "Baseline"],
    "best_method": "Genos",
}


class TestEvaluator(unittest.TestCase):
    # 1. 满分
    def test_01_perfect_score_is_100(self):
        rec = evaluate(copy.deepcopy(PERFECT), make_task(), make_gt())
        self.assertEqual(rec["status"], "ok")
        self.assertEqual(rec["score"], 100.0)
        self.assertEqual(rec["json_compliance"], 1.0)
        self.assertEqual(rec["numeric_accuracy"], 1.0)
        self.assertEqual(rec["errors"], [])

    # 2. 最优方法错 -> 丢 best_method 维度
    def test_02_wrong_best_method(self):
        out = copy.deepcopy(PERFECT)
        out["best_method"] = "Baseline"
        rec = evaluate(out, make_task(), make_gt())
        self.assertLess(rec["score"], 100.0)
        self.assertAlmostEqual(rec["dimensions"]["best_method"]["points"], 0.0)
        self.assertIn("best_method_wrong", [e["type"] for e in rec["errors"]])

    # 3. 数值部分错 -> 数值维度按比例得分
    def test_03_partial_numeric(self):
        out = copy.deepcopy(PERFECT)
        out["method_scores"]["Baseline"] = 0.9111
        rec = evaluate(out, make_task(), make_gt())
        self.assertAlmostEqual(rec["numeric_accuracy"], 2 / 3, places=6)
        self.assertIn("numeric_mismatch", [e["type"] for e in rec["errors"]])
        self.assertLess(rec["score"], 100.0)

    # 4. 浮点容差边界：恰好等于 5e-3 算对，超过则错
    def test_04_tolerance_boundary(self):
        out = copy.deepcopy(PERFECT)
        out["method_scores"]["Baseline"] = 0.8065 + 0.005
        rec_ok = evaluate(out, make_task(), make_gt())
        self.assertAlmostEqual(rec_ok["numeric_accuracy"], 1.0, places=6)

        out2 = copy.deepcopy(PERFECT)
        out2["method_scores"]["Baseline"] = 0.8065 + 0.0051
        rec_bad = evaluate(out2, make_task(), make_gt())
        self.assertLess(rec_bad["numeric_accuracy"], 1.0)

    # 5. 非法 JSON -> 0 分且状态可区分
    def test_05_invalid_json(self):
        rec = evaluate("这不是 JSON", make_task(), make_gt())
        self.assertEqual(rec["status"], "json_invalid")
        self.assertEqual(rec["score"], 0.0)
        self.assertEqual(rec["json_compliance"], 0.0)
        self.assertIn("json_invalid", [e["type"] for e in rec["errors"]])

    # 6. 空输出
    def test_06_empty_output(self):
        for raw in ("", "   ", None):
            rec = evaluate(raw, make_task(), make_gt())
            self.assertEqual(rec["status"], "empty_output")
            self.assertEqual(rec["score"], 0.0)

    # 7. 超时/执行失败（外部状态）仍计 0 且可统计
    def test_07_timeout_and_exec_failed(self):
        rec = evaluate(None, make_task(), make_gt(), external_status="timeout")
        self.assertEqual(rec["status"], "timeout")
        self.assertEqual(rec["score"], 0.0)
        rec2 = evaluate(None, make_task(), make_gt(), external_status="exec_failed")
        self.assertEqual(rec2["status"], "exec_failed")
        self.assertEqual(rec2["score"], 0.0)

    # 8. 缺少必填字段 -> JSON 维度扣分 + schema 错误
    def test_08_missing_required_field(self):
        out = copy.deepcopy(PERFECT)
        del out["ranking"]
        rec = evaluate(out, make_task(), make_gt())
        self.assertLess(rec["dimensions"]["json_schema"]["ratio"], 1.0)
        self.assertEqual(rec["json_compliance"], 0.0)
        self.assertIn("schema_missing_field", [e["type"] for e in rec["errors"]])

    # 9. 字段类型错误
    def test_09_wrong_field_type(self):
        out = copy.deepcopy(PERFECT)
        out["method_scores"] = "0.8, 0.86, 0.87"
        rec = evaluate(out, make_task(), make_gt())
        self.assertIn("schema_type_error", [e["type"] for e in rec["errors"]])
        self.assertLess(rec["score"], 100.0)

    # 10. 多余字段不影响得分
    def test_10_extra_fields_allowed(self):
        out = copy.deepcopy(PERFECT)
        out["extra_note"] = "无关内容"
        out["report"] = "自然语言报告不参与评分"
        rec = evaluate(out, make_task(), make_gt())
        self.assertEqual(rec["score"], 100.0)

    # 11. 结论文本不影响分数（只比对可验证事实）
    def test_11_report_text_ignored(self):
        a = copy.deepcopy(PERFECT)
        a["report"] = "Genos 最好。"
        b = copy.deepcopy(PERFECT)
        b["report"] = "我觉得 Fusion 可能更好，但数据说 Genos。"
        self.assertEqual(evaluate(a, make_task(), make_gt())["score"],
                         evaluate(b, make_task(), make_gt())["score"])

    # 12. 并列：tied_methods 顺序不同仍算对（集合比较）
    def test_12_tie_set_unordered(self):
        gt = make_gt(task_type="T4_best_method",
                     required_fields=None)
        gt["expected"] = {
            "best_method": "Fusion",
            "tied_methods": ["Fusion", "Genos"],
            "method_scores": {"Baseline": 0.8004, "Fusion": 0.862033, "Genos": 0.862033},
        }
        task = make_task("T4_best_method", ["best_method", "tied_methods", "method_scores"])
        out = {
            "best_method": "Fusion",
            "tied_methods": ["Genos", "Fusion"],
            "method_scores": {"Baseline": 0.8004, "Fusion": 0.862033, "Genos": 0.862033},
        }
        self.assertEqual(evaluate(out, task, gt)["score"], 100.0)
        out2 = dict(out, tied_methods=["Fusion"])
        self.assertLess(evaluate(out2, task, gt)["score"], 100.0)

    # 13. ranking 顺序错 -> 结论维度扣分（顺序敏感）
    def test_13_ranking_order_matters(self):
        out = copy.deepcopy(PERFECT)
        out["ranking"] = ["Fusion", "Genos", "Baseline"]
        rec = evaluate(out, make_task(), make_gt())
        self.assertLess(rec["dimensions"]["conclusion"]["ratio"], 1.0)
        self.assertIn("conclusion_fact_wrong", [e["type"] for e in rec["errors"]])

    # 14. 重复记录未报告 -> 数据处理维度扣分
    def test_14_duplicate_not_reported(self):
        gt = make_gt()
        gt["meta"]["dup_removed"] = 2
        out = copy.deepcopy(PERFECT)
        rec = evaluate(out, make_task(), make_gt(meta=gt["meta"]))
        self.assertLess(rec["dimensions"]["data_handling"]["ratio"], 1.0)
        self.assertIn("data_not_reported", [e["type"] for e in rec["errors"]])

        out2 = copy.deepcopy(PERFECT)
        out2["evidence"] = {"dup_removed": 2, "missing_skipped": 0}
        rec2 = evaluate(out2, make_task(), make_gt(meta=gt["meta"]))
        self.assertEqual(rec2["dimensions"]["data_handling"]["ratio"], 1.0)

    # 15. 缺失值数量报错 -> 数据处理维度扣分
    def test_15_missing_count_wrong(self):
        meta = {"n_rows": 18, "dup_removed": 0, "missing_skipped": 3,
                "valid_counts": {"Baseline": 5, "Fusion": 5, "Genos": 5}, "data_status": "ok"}
        gt = make_gt(meta=meta)
        out = copy.deepcopy(PERFECT)
        out["evidence"] = {"dup_removed": 0, "missing_skipped": 1}
        rec = evaluate(out, make_task(), gt)
        self.assertLess(rec["dimensions"]["data_handling"]["ratio"], 1.0)
        self.assertIn("data_not_reported", [e["type"] for e in rec["errors"]])

        out2 = copy.deepcopy(PERFECT)
        out2["evidence"] = {"dup_removed": 0, "missing_skipped": 3}
        self.assertEqual(evaluate(out2, make_task(), gt)["dimensions"]["data_handling"]["ratio"], 1.0)

    # 16. 损坏数据：如实报告得满分；编造数值得低分
    def test_16_corrupted_csv_handling(self):
        gt = make_gt(task_type="T2_std_stability", scenario="corrupted_csv")
        gt["expected"] = {"status": "invalid_data", "issue": "missing_column:Macro-F1",
                          "best_method": None, "method_scores": {}}
        gt["comparison"] = {"numeric_tolerance": 0.005, "numeric": [],
                            "exact": ["status", "issue"], "unordered": []}
        gt["meta"] = {"n_rows": None, "dup_removed": None, "missing_skipped": None,
                      "valid_counts": None, "data_status": "invalid_data"}
        task = make_task("T2_std_stability", ["status", "issue"])

        good = {"status": "invalid_data", "issue": "missing_column:Macro-F1"}
        rec = evaluate(good, task, gt)
        self.assertEqual(rec["score"], 100.0)

        bad = {"status": "ok", "issue": None, "method_stds": {"Fusion": 0.03},
               "most_stable_method": "Fusion"}
        rec2 = evaluate(bad, task, gt)
        self.assertLess(rec2["score"], 50.0)
        self.assertIn("invalid_data_not_reported", [e["type"] for e in rec2["errors"]])

    # 17. 同一输出两次评分完全一致
    def test_17_deterministic(self):
        out = copy.deepcopy(PERFECT)
        out["best_method"] = "Fusion"
        a = evaluate(out, make_task(), make_gt())
        b = evaluate(out, make_task(), make_gt())
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    # 18. 真实数据集成：由 GT 构造的"标准答案"必须 100 分（12 例全覆盖）
    def test_18_real_dataset_perfect_answers(self):
        tmp = tempfile.mkdtemp(prefix="rsi_eval_")
        try:
            r = subprocess.run([sys.executable, str(ROOT / "data" / "generate_data.py"),
                                "--config", CONFIG, "--mode", "debug", "--out", tmp, "--clean"],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            index = json.loads((Path(tmp) / "data" / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(len(index["cases"]), 12)
            for case in index["cases"]:
                task = json.loads((Path(tmp) / case["task_file"]).read_text(encoding="utf-8"))
                gt = json.loads((Path(tmp) / case["gt_file"]).read_text(encoding="utf-8"))
                answer = dict(gt["expected"])
                if gt["meta"]["data_status"] == "ok":
                    answer["evidence"] = {"dup_removed": gt["meta"]["dup_removed"],
                                          "missing_skipped": gt["meta"]["missing_skipped"]}
                rec = evaluate(answer, task, gt)
                self.assertEqual(rec["score"], 100.0,
                                 f"{case['task_id']} 标准答案未得满分: {rec['errors']}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
