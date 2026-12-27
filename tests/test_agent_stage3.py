# -*- coding: utf-8 -*-
"""阶段 3 单元测试：不加载 14B 模型，用 FakeLLM 验证 Agent 协议、沙箱与日志逻辑。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent.agent import ResearchAgent, extract_json, render
from agent.tools import PythonSandbox
from experiments import runner

HARNESS = json.loads(
    (Path(__file__).resolve().parents[1] / "agent" / "harness" / "v0.json")
    .read_text(encoding="utf-8")
)

TASK = {
    "task_id": "unit_t0001", "split": "opt", "task_type": "T1_mean_rank",
    "scenario": "normal",
    "question": "给出各方法平均 Macro-F1 与排名。",
    "required_fields": ["method_scores", "ranking", "best_method"],
}

CSV_TEXT = "Method,Seed,Macro-F1\nBaseline,42,0.80\nBaseline,123,0.82\nGenos,42,0.90\nGenos,123,0.88\n"


class FakeLLM:
    """按脚本顺序返回预置文本，并模拟 token 统计。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, max_new_tokens=None):
        self.seen.append(list(messages))
        text = self.replies.pop(0)
        return {"text": text, "prompt_tokens": 100, "completion_tokens": 20,
                "seconds": 0.5, "truncated": False}


class TestProtocol(unittest.TestCase):
    def test_extract_plain_json(self):
        self.assertEqual(extract_json('{"action": "final", "answer": {"a": 1}}'),
                         {"action": "final", "answer": {"a": 1}})

    def test_extract_fenced_json(self):
        text = '好的，答案如下：\n```json\n{"action": "python", "code": "print(1)"}\n```\n'
        self.assertEqual(extract_json(text)["action"], "python")

    def test_extract_with_preamble_and_nested(self):
        text = '思考一下 {"action":"final","answer":{"method_scores":{"A":0.8},"ranking":["A"]}} 完毕'
        obj = extract_json(text)
        self.assertEqual(obj["answer"]["method_scores"], {"A": 0.8})

    def test_extract_invalid(self):
        self.assertIsNone(extract_json("完全不是 JSON"))
        self.assertIsNone(extract_json(""))
        self.assertIsNone(extract_json("[1,2,3]"))

    def test_render_keeps_json_braces(self):
        out = render("问题：{question} 例子：{\"action\": \"python\"}", {"question": "Q"})
        self.assertIn("问题：Q", out)
        self.assertIn('{"action": "python"}', out)
        self.assertNotIn("{question}", out)


class TestSandbox(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.csv = self.root / "toy.csv"
        self.csv.write_text(CSV_TEXT, encoding="utf-8")
        self.sb = PythonSandbox(self.root / "work", "t1", timeout=20).prepare(self.csv)

    def tearDown(self):
        self.tmp.cleanup()

    def test_runs_pandas_on_preloaded_df(self):
        res = self.sb.run("print(df.groupby('Method')['Macro-F1'].mean().round(4).to_dict())")
        self.assertTrue(res["ok"], res)
        self.assertIn("Genos", res["stdout"])
        self.assertIn("0.89", res["stdout"])

    def test_blocks_file_read_and_imports(self):
        for code in ("open('input.csv').read()",
                     "import os\nprint(os.listdir('.'))",
                     "df = pd.read_csv('input.csv')",
                     "print(open('../input.csv').read())"):
            res = self.sb.run(code)
            self.assertTrue(res["blocked"], code)
            self.assertFalse(res["ok"])

    def test_blocks_gt_access(self):
        for code in ("x = 'data/gt/opt/y.json'",
                     "p = '../gt/opt_t0001.json'",
                     "q = '/home/test1/rsi_research_agent/data/gt'"):
            res = self.sb.run(code)
            self.assertTrue(res["blocked"], code)
            self.assertIn("Ground Truth", res["reason"])

    def test_comment_with_gt_keyword_is_not_blocked(self):
        res = self.sb.run("# 这里不访问 data/gt\nprint(int(df.shape[0]))")
        self.assertTrue(res["ok"], res)
        self.assertIn("4", res["stdout"])

    def test_captures_runtime_error(self):
        res = self.sb.run("print(df['不存在的列'].mean())")
        self.assertFalse(res["ok"])
        self.assertIn("KeyError", res["stderr"])

    def test_observe_messages(self):
        blocked = self.sb.run("open('x')")
        self.assertIn("拒绝", PythonSandbox.observe(blocked))
        ok = self.sb.run("print(1+1)")
        self.assertIn("2", PythonSandbox.observe(ok))


class TestAgentLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.csv = self.root / "toy.csv"
        self.csv.write_text(CSV_TEXT, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _agent(self, replies):
        llm = FakeLLM(replies)
        return llm, ResearchAgent(llm, HARNESS, str(self.root / "sandbox"),
                                  {"max_model_calls_per_task": 4,
                                   "sandbox_timeout_seconds": 20})

    def test_prompt_contains_task_and_preview(self):
        _, agent = self._agent([])
        msgs = agent.build_messages(TASK, str(self.csv))
        self.assertEqual(msgs[0]["role"], "system")
        body = msgs[1]["content"]
        self.assertIn(TASK["task_id"], body)
        self.assertIn("method_scores", body)
        self.assertIn("Baseline,42,0.80", body)
        self.assertIn("表头：Method,Seed,Macro-F1", body)
        self.assertNotIn("{question}", body)
        self.assertNotIn("{guidance}", body)

    def test_python_then_final(self):
        replies = [
            json.dumps({"action": "python", "code":
                        "print(df.groupby('Method')['Macro-F1'].mean().round(6).to_dict())"}),
            json.dumps({"action": "final", "answer":
                        {"method_scores": {"Baseline": 0.81, "Genos": 0.89},
                         "ranking": ["Genos", "Baseline"], "best_method": "Genos",
                         "evidence": {"dup_removed": 0, "missing_skipped": 0}}}),
        ]
        llm, agent = self._agent(replies)
        res = agent.run(TASK, str(self.csv))
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["output"]["best_method"], "Genos")
        self.assertEqual(res["usage"]["model_calls"], 2)
        self.assertEqual(len(res["trace"]), 2)
        # 第二步的 prompt 里必须带上了工具观察结果
        self.assertIn("工具观察结果", llm.seen[1][-1]["content"])
        self.assertIn("0.89", llm.seen[1][-1]["content"])

    def test_unparsable_then_final(self):
        replies = ["我想先看看数据结构", json.dumps({"action": "final", "answer": {"ok": 1}})]
        _, agent = self._agent(replies)
        res = agent.run(TASK, str(self.csv))
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["usage"]["model_calls"], 2)
        self.assertEqual(res["trace"][0]["action"], "unparsable")

    def test_direct_answer_without_action(self):
        replies = [json.dumps({"method_scores": {"A": 1.0}, "ranking": ["A"],
                               "best_method": "A"})]
        _, agent = self._agent(replies)
        res = agent.run(TASK, str(self.csv))
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["output"]["best_method"], "A")

    def test_budget_exhausted_is_honest(self):
        replies = [json.dumps({"action": "python", "code": "print(1)"})] * 4
        _, agent = self._agent(replies)
        res = agent.run(TASK, str(self.csv))
        self.assertEqual(res["status"], "budget_exhausted")
        self.assertIsNone(res["output"])
        self.assertEqual(res["usage"]["model_calls"], 4)


class TestRunnerPersistence(unittest.TestCase):
    def test_append_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "runs.jsonl"
            runner.append_jsonl(p, {"task_id": "a", "score": 1})
            runner.append_jsonl(p, {"task_id": "b", "score": 2})
            self.assertEqual(runner.done_task_ids(p), {"a", "b"})
            self.assertEqual(len(p.read_text(encoding="utf-8").splitlines()), 2)

    def test_summarize(self):
        meta = {"group": "A", "harness_version": "v0", "mode": "debug",
                "accuracy_threshold": 80.0, "model": {"name": "m"},
                "started_at": "t0", "wall_seconds": 1.0}
        recs = [
            {"task_id": "a", "split": "opt", "task_type": "T1", "scenario": "normal",
             "score": 100.0, "agent_status": "ok",
             "usage": {"model_calls": 2, "prompt_tokens": 10, "completion_tokens": 5,
                       "seconds": 1.0}},
            {"task_id": "b", "split": "opt", "task_type": "T1", "scenario": "normal",
             "score": 0.0, "agent_status": "budget_exhausted",
             "usage": {"model_calls": 3, "prompt_tokens": 10, "completion_tokens": 5,
                       "seconds": 1.0}},
        ]
        s = runner.summarize(recs, meta)
        self.assertEqual(s["overall"]["n"], 2)
        self.assertEqual(s["overall"]["mean_score"], 50.0)
        self.assertEqual(s["overall"]["above_threshold"], 1)
        self.assertEqual(s["cost"]["model_calls"], 5)
        self.assertEqual(s["agent_status_counts"]["ok"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
