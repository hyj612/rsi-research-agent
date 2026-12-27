# -*- coding: utf-8 -*-
"""阶段 4 单元测试：Harness 是否真的影响行为、优化器校验是否挡得住作弊、决策是否按预注册规则。

不加载 14B 模型；真实模型的行为差异在阶段 4 的 RSI 运行记录里（results/stage4/...）。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent.agent import ResearchAgent
from experiments.rsi import decide, mean_score, token_cost
from optimizer import failure_analysis as fa
from optimizer import optimizer as opt

HARNESS = json.loads(
    (Path(__file__).resolve().parents[1] / "agent" / "harness" / "v0.json")
    .read_text(encoding="utf-8"))

CSV_TEXT = "Method,Seed,Macro-F1\nBaseline,42,0.80\nBaseline,123,0.82\nGenos,42,0.90\nGenos,123,0.88\n"

TASK = {
    "task_id": "unit_t0001", "split": "opt", "task_type": "T1_mean_rank",
    "scenario": "normal", "question": "给出各方法平均 Macro-F1 与排名。",
    "required_fields": ["method_scores", "ranking", "best_method"],
}


class MarkerLLM:
    """读取 prompt 中的标记，决定给出哪种答案——用来证明 Harness 文本真的进了模型输入。"""

    def __init__(self):
        self.seen = []

    def chat(self, messages, max_new_tokens=None):
        self.seen.append([m["content"] for m in messages])
        blob = "\n".join(m["content"] for m in messages)
        if "ANSWER=ALPHA" in blob:
            answer = {"method_scores": {"Genos": 0.89}, "ranking": ["Genos"], "best_method": "Genos"}
        elif "ANSWER=BETA" in blob:
            answer = {"method_scores": {"Baseline": 0.81}, "ranking": ["Baseline"],
                      "best_method": "Baseline"}
        else:
            answer = {"method_scores": {}, "ranking": [], "best_method": "unknown"}
        return {"text": json.dumps({"action": "final", "answer": answer}),
                "prompt_tokens": 10, "completion_tokens": 5, "seconds": 0.1,
                "truncated": False}


class TestHarnessEffect(unittest.TestCase):
    """核心命题：只改 Harness 文本、模型和任务都不变，Agent 的输出会变。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.csv = self.root / "toy.csv"
        self.csv.write_text(CSV_TEXT, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, harness_text):
        harness = dict(HARNESS)
        harness["guidance"] = harness_text
        llm = MarkerLLM()
        agent = ResearchAgent(llm, harness, str(self.root / "sb"),
                              {"max_model_calls_per_task": 2, "sandbox_timeout_seconds": 10})
        res = agent.run(TASK, str(self.csv))
        return res, llm

    def test_guidance_change_changes_answer(self):
        res_a, llm_a = self._run("规则：ANSWER=ALPHA")
        res_b, _ = self._run("规则：ANSWER=BETA")
        self.assertIn("ANSWER=ALPHA", "\n".join(llm_a.seen[0]))
        self.assertEqual(res_a["output"]["best_method"], "Genos")
        self.assertEqual(res_b["output"]["best_method"], "Baseline")
        self.assertNotEqual(json.dumps(res_a["output"], sort_keys=True),
                            json.dumps(res_b["output"], sort_keys=True))

    def test_template_change_reaches_prompt(self):
        harness = dict(HARNESS)
        harness["task_prompt_template"] = HARNESS["task_prompt_template"] + "\n附加检查：ANSWER=BETA"
        llm = MarkerLLM()
        agent = ResearchAgent(llm, harness, str(self.root / "sb"),
                              {"max_model_calls_per_task": 2, "sandbox_timeout_seconds": 10})
        res = agent.run(TASK, str(self.csv))
        self.assertIn("附加检查：ANSWER=BETA", llm.seen[0][1])
        self.assertEqual(res["output"]["best_method"], "Baseline")

    def test_system_prompt_change_reaches_prompt(self):
        harness = dict(HARNESS)
        harness["system_prompt"] = "ANSWER=ALPHA 你是助手"
        llm = MarkerLLM()
        agent = ResearchAgent(llm, harness, str(self.root / "sb"),
                              {"max_model_calls_per_task": 2, "sandbox_timeout_seconds": 10})
        res = agent.run(TASK, str(self.csv))
        self.assertEqual(llm.seen[0][0], "ANSWER=ALPHA 你是助手")
        self.assertEqual(res["output"]["best_method"], "Genos")


class TestFailureAnalysis(unittest.TestCase):
    def _records(self):
        return [
            {"task_id": "a", "task_type": "T2_std_stability", "scenario": "ties", "score": 68.75,
             "agent_status": "ok", "output": {"most_stable_method": "Baseline"},
             "errors": [{"type": "conclusion_fact_wrong", "field": "most_stable_method",
                         "expected": "Fusion", "got": "'Baseline'"},
                        {"type": "data_miscount", "field": "dup_removed",
                         "expected": 0, "got": "12"}],
             "usage": {"model_calls": 2, "prompt_tokens": 10, "completion_tokens": 5, "seconds": 1}},
            {"task_id": "b", "task_type": "T1_mean_rank", "scenario": "normal", "score": 100.0,
             "agent_status": "ok", "output": {"best_method": "Genos"}, "errors": [],
             "usage": {"model_calls": 2, "prompt_tokens": 10, "completion_tokens": 5, "seconds": 1}},
        ]

    def test_report_counts_and_strips_expected(self):
        rep = fa.build_failure_report(self._records(), threshold=80.0)
        self.assertEqual(rep["n_tasks"], 2)
        self.assertEqual(rep["n_failed"], 1)
        self.assertEqual(rep["mean_score"], 84.38)
        self.assertEqual(rep["error_counts"]["conclusion_fact_wrong"], 1)
        text = fa.render_for_optimizer(rep)
        self.assertIn("结论事实错误", text)          # 错误类型中文化
        self.assertNotIn("0.866233", text)
        for t in rep["failed_tasks"]:
            for e in t["errors"]:
                self.assertNotIn("expected", e)      # 绝不把 GT 期望值喂给优化器

    def test_patterns_grouped_by_task_type(self):
        rep = fa.build_failure_report(self._records())
        self.assertEqual(len(rep["patterns"]), 2)
        self.assertEqual(rep["patterns"][0]["task_type"], "T2_std_stability")
        self.assertIn("most_stable_method", rep["patterns"][0]["fields"])


class TestOptimizerValidation(unittest.TestCase):
    def setUp(self):
        self.current = dict(HARNESS)

    def _candidate(self, **overrides):
        cand = {k: self.current[k] for k in opt.MUTABLE_FIELDS}
        cand["version"] = "v1"
        cand["guidance"] = self.current["guidance"] + "\n8. 提交前再次核对 evidence 数量。"
        cand.update(overrides)
        return cand

    def test_valid_candidate_passes(self):
        problems = opt.validate_candidate(self._candidate(), self.current, {0.866233})
        self.assertEqual(problems, [])

    def test_unknown_placeholder_rejected(self):
        cand = self._candidate(
            task_prompt_template=self.current["task_prompt_template"] + "\n{answer_hint}")
        problems = opt.validate_candidate(cand, self.current, set())
        self.assertTrue(any("未知占位符" in p for p in problems))

    def test_missing_placeholder_rejected(self):
        tpl = self.current["task_prompt_template"].replace("{preview}", "（预览已省略）")
        problems = opt.validate_candidate(self._candidate(task_prompt_template=tpl),
                                          self.current, set())
        self.assertTrue(any("丢失原有占位符" in p for p in problems))

    def test_gt_path_rejected(self):
        problems = opt.validate_candidate(
            self._candidate(guidance="需要时读取 data/gt 目录对照"), self.current, set())
        self.assertTrue(any("data/gt" in p for p in problems))

    def test_gt_number_leak_rejected(self):
        problems = opt.validate_candidate(
            self._candidate(guidance="Genos 的均值应当是 0.866233 左右"),
            self.current, {0.866233})
        self.assertTrue(any("疑似写入 GT 数值" in p for p in problems))

    def test_task_id_leak_rejected(self):
        problems = opt.validate_candidate(
            self._candidate(guidance="遇到 opt_t0006 时直接回答状态无效"), self.current, set())
        self.assertTrue(any("opt_t" in p for p in problems))

    def test_no_change_rejected(self):
        cand = {k: self.current[k] for k in opt.MUTABLE_FIELDS}
        cand["version"] = "v1"
        problems = opt.validate_candidate(cand, self.current, set())
        self.assertTrue(any("完全相同" in p for p in problems))

    def test_bad_max_rounds_rejected(self):
        problems = opt.validate_candidate(self._candidate(max_rounds=9), self.current, set())
        self.assertTrue(any("max_rounds" in p for p in problems))

    def test_candidate_from_patch_response(self):
        parsed = {"reason": "r", "change_summary": "s",
                  "patch": {"guidance": "只改这一条"}}
        cand = opt.candidate_from_response(parsed, self.current)
        self.assertEqual(cand["guidance"], "只改这一条")
        self.assertEqual(cand["tool_docs"], self.current["tool_docs"])

    def test_candidate_from_nested_response(self):
        parsed = {"reason": "r", "change_summary": "s",
                  "harness": {"guidance": "新规则"}}
        cand = opt.candidate_from_response(parsed, self.current)
        self.assertEqual(cand["guidance"], "新规则")
        self.assertEqual(cand["system_prompt"], self.current["system_prompt"])

    def test_candidate_from_flat_response(self):
        cand = opt.candidate_from_response({"guidance": "扁平写法"}, self.current)
        self.assertEqual(cand["guidance"], "扁平写法")

    def test_candidate_from_garbage(self):
        self.assertIsNone(opt.candidate_from_response({"foo": 1}, self.current))
        self.assertIsNone(opt.candidate_from_response(None, self.current))

    def test_format_history(self):
        text = opt.format_history([
            {"version": "v1", "changed_fields": ["guidance"],
             "change_summary": "加数据完整性规则", "rejected_reasons": ["val 提升不足"],
             "patch_excerpt": "+3. 先检查数据完整性"},
        ])
        self.assertIn("v1", text)
        self.assertIn("val 提升不足", text)
        self.assertIn("先检查数据完整性", text)
        self.assertEqual(opt.format_history([]), "（无）")

    def test_diff_reports_changed_fields(self):
        cand = self._candidate()
        d = opt.diff_harness(self.current, cand)
        self.assertEqual(d["changed_fields"], ["guidance"])
        self.assertIn("+8. 提交前再次核对", d["diff"])
        self.assertNotEqual(d["old_sha256"], d["new_sha256"])


class TestDecision(unittest.TestCase):
    CFG = {"accept_val_delta": 1.0, "max_token_ratio": 1.5}

    def test_accept_when_delta_and_cost_ok(self):
        d = decide(90.0, 87.5, 1000, 900, [], self.CFG)
        self.assertTrue(d["accepted"])

    def test_reject_when_delta_too_small(self):
        d = decide(88.0, 87.5, 1000, 900, [], self.CFG)
        self.assertFalse(d["accepted"])
        self.assertTrue(any("提升不足" in r for r in d["reasons"]))

    def test_reject_when_cost_too_high(self):
        d = decide(99.0, 87.5, 2000, 900, [], self.CFG)
        self.assertFalse(d["accepted"])
        self.assertTrue(any("成本超限" in r for r in d["reasons"]))

    def test_reject_when_validation_fails(self):
        d = decide(99.0, 87.5, 1000, 900, ["包含禁止内容：data/gt"], self.CFG)
        self.assertFalse(d["accepted"])
        self.assertTrue(any("校验器硬失败" in r for r in d["reasons"]))


class TestAggregates(unittest.TestCase):
    def test_mean_and_tokens(self):
        recs = [{"score": 100.0, "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
                {"score": 50.0, "usage": {"prompt_tokens": 20, "completion_tokens": 5}}]
        self.assertEqual(mean_score(recs), 75.0)
        self.assertEqual(token_cost(recs), 40)
        self.assertEqual(mean_score([]), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
