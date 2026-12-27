# -*- coding: utf-8 -*-
"""阶段 5 单元测试：B 组反思反馈与两次取优、bootstrap 区间、指标聚合。"""
from __future__ import annotations

import unittest

from analysis.compare import bootstrap_ci, metrics
from experiments.self_refine import b_task_runner, build_feedback

TASK = {"task_id": "u1", "split": "opt", "task_type": "T1_mean_rank",
        "scenario": "normal", "question": "q",
        "required_fields": ["method_scores", "best_method"]}
GT = {"task_id": "u1", "expected": {"method_scores": {"A": 0.8}, "best_method": "A"},
      "comparison": {"numeric": ["method_scores.*"], "numeric_tolerance": 0.005,
                     "exact": ["best_method"]},
      "meta": {"data_status": "ok", "dup_removed": 0, "missing_skipped": 0}}
CFG = {"budget": {"max_model_calls_per_task": 4}, "scoring": {"accuracy_threshold": 80.0}}


class FakeAgent:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def run(self, task, csv_path, initial_messages=None, max_calls=None):
        self.calls.append({"initial_messages": initial_messages, "max_calls": max_calls})
        answer = self.outputs.pop(0)
        return {"task_id": task["task_id"], "status": "ok", "output": answer,
                "trace": [{"step": 1, "action": "final"}],
                "usage": {"model_calls": 2, "prompt_tokens": 10,
                          "completion_tokens": 5, "seconds": 1.0},
                "messages": (initial_messages or []) + [{"role": "assistant",
                                                         "content": "first"}]}


class TestFeedback(unittest.TestCase):
    def test_feedback_has_field_but_no_expected(self):
        rec = {"errors": [{"type": "best_method_wrong", "field": "best_method",
                           "expected": "A", "got": "'B'"}], "score": 0.0}
        text = build_feedback(rec)
        self.assertIn("best_method", text)
        self.assertIn("'B'", text)
        self.assertNotIn("应为", text)
        self.assertNotIn("expected", text)


class FakeTimeoutAgent(FakeAgent):
    """第一次不交答案（budget_exhausted），第二次提交正确答案。"""

    def __init__(self):
        super().__init__([])

    def run(self, task, csv_path, initial_messages=None, max_calls=None):
        self.calls.append({"initial_messages": initial_messages, "max_calls": max_calls})
        if len(self.calls) == 1:
            return {"task_id": task["task_id"], "status": "budget_exhausted", "output": None,
                    "trace": [{"step": 1, "action": "python"}],
                    "usage": {"model_calls": 2, "prompt_tokens": 10,
                              "completion_tokens": 5, "seconds": 1.0},
                    "messages": [{"role": "system", "content": "s"},
                                 {"role": "user", "content": "q"},
                                 {"role": "user", "content": "观察"}]}
        return {"task_id": task["task_id"], "status": "ok",
                "output": {"method_scores": {"A": 0.8}, "best_method": "A"},
                "trace": [{"step": 1, "action": "final"}],
                "usage": {"model_calls": 2, "prompt_tokens": 10,
                          "completion_tokens": 5, "seconds": 1.0},
                "messages": (initial_messages or []) + [{"role": "assistant", "content": "x"}]}


class TestBTaskRunner(unittest.TestCase):
    def test_retry_takes_better_answer(self):
        agent = FakeAgent([{"method_scores": {"A": 0.5}, "best_method": "B"},
                           {"method_scores": {"A": 0.8}, "best_method": "A"}])
        res, rec = b_task_runner(agent, TASK, GT, "unused.csv", CFG)
        self.assertEqual(rec["score"], 100.0)
        self.assertEqual(res["extra"]["n_attempts"], 2)
        self.assertLess(res["extra"]["first_score"], 100.0)
        self.assertEqual(len(agent.calls), 2)
        self.assertEqual(agent.calls[1]["max_calls"], 2)          # 4 次预算拆成 2+2
        self.assertIsNotNone(agent.calls[1]["initial_messages"])  # 反思发生在同一段对话里
        self.assertEqual(res["usage"]["model_calls"], 4)

    def test_no_retry_when_first_is_correct(self):
        agent = FakeAgent([{"method_scores": {"A": 0.8}, "best_method": "A"}])
        res, rec = b_task_runner(agent, TASK, GT, "unused.csv", CFG)
        self.assertEqual(rec["score"], 100.0)
        self.assertEqual(res["extra"]["n_attempts"], 1)
        self.assertFalse(res["extra"]["reflected"])
        self.assertEqual(len(agent.calls), 1)

    def test_retry_when_first_attempt_submitted_nothing(self):
        agent = FakeTimeoutAgent()
        res, rec = b_task_runner(agent, TASK, GT, "unused.csv", CFG)
        self.assertEqual(res["extra"]["n_attempts"], 2)
        self.assertEqual(rec["score"], 100.0)
        self.assertEqual(res["usage"]["model_calls"], 4)
        self.assertIn("没有提交", res["extra"]["attempts"][1]["feedback"])

    def test_keeps_first_when_retry_worse(self):
        agent = FakeAgent([{"method_scores": {"A": 0.7}, "best_method": "A"},
                           {"method_scores": {"A": 0.1}, "best_method": "B"}])
        res, rec = b_task_runner(agent, TASK, GT, "unused.csv", CFG)
        self.assertEqual(res["extra"]["n_attempts"], 2)
        self.assertEqual(rec["score"], res["extra"]["first_score"])


class TestBootstrap(unittest.TestCase):
    def test_deterministic_and_bounds(self):
        scores = [100.0, 93.75, 68.75]
        a = bootstrap_ci(scores, n_boot=200, seed=7)
        b = bootstrap_ci(scores, n_boot=200, seed=7)
        self.assertEqual(a, b)
        lo, hi = a["ci95"]
        self.assertLessEqual(lo, hi)
        self.assertGreaterEqual(lo, min(scores))
        self.assertLessEqual(hi, max(scores))
        self.assertEqual(a["n"], 3)

    def test_empty(self):
        self.assertIsNone(bootstrap_ci([])["mean"])


class TestMetrics(unittest.TestCase):
    def test_metrics(self):
        recs = [
            {"score": 100.0, "numeric_accuracy": 1.0, "json_compliance": 1.0,
             "agent_status": "ok", "errors": [],
             "usage": {"model_calls": 2, "prompt_tokens": 10, "completion_tokens": 5,
                       "seconds": 1.0}},
            {"score": 50.0, "numeric_accuracy": 0.5, "json_compliance": 0.0,
             "agent_status": "ok", "errors": [{"type": "best_method_wrong"}],
             "usage": {"model_calls": 3, "prompt_tokens": 10, "completion_tokens": 5,
                       "seconds": 2.0}},
        ]
        m = metrics(recs, 80.0)
        self.assertEqual(m["n"], 2)
        self.assertEqual(m["mean_score"], 75.0)
        self.assertEqual(m["accuracy"], 0.5)
        self.assertEqual(m["calls_per_task"], 2.5)
        self.assertEqual(m["error_types"], {"best_method_wrong": 1})
        self.assertEqual(metrics([], 80.0), {"n": 0})


if __name__ == "__main__":
    unittest.main(verbosity=2)
