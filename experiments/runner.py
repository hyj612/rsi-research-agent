# -*- coding: utf-8 -*-
"""阶段 3：实验 Runner（预算 / 超时 / 重试 / 增量日志 / 断点恢复）。

一组实验 = 一个 Harness × 一批任务 × 一次完整记录。产出目录：

    results/stage3/<group>_<harness>_<mode>_<时间戳>/
        run_meta.json      运行参数快照（含 harness 的 sha256）
        runs.jsonl         每完成一条任务就追加一行（flush，崩溃不丢）
        scores.csv         与 runs.jsonl 同步追加，便于直接看表
        outputs/<id>.json  该任务的原始输出 + 完整 trace（审计用）
        summary.json       汇总（总分、分任务类型、分场景、成本）
        run.log            控制台日志副本

断点恢复：`--run-dir <已有目录>`，已出现在 runs.jsonl 里的 task_id 会被跳过。
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent import ResearchAgent            # noqa: E402
from agent.llm import LocalLLM                   # noqa: E402
from evaluator.evaluator import evaluate, load_json  # noqa: E402

SCORE_FIELDS = ["task_id", "split", "task_type", "scenario", "score",
                "numeric_accuracy", "json_compliance", "status", "agent_status",
                "model_calls", "prompt_tokens", "completion_tokens", "seconds",
                "error_types"]


class TaskTimeout(Exception):
    pass


@contextlib.contextmanager
def time_limit(seconds: int):
    """整条任务的硬超时（仅主线程可用）。"""
    def _handler(signum, frame):
        raise TaskTimeout(f"超过 {seconds}s")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def append_jsonl(path: Path, obj: dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def append_csv(path: Path, row: dict, header_needed: bool):
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SCORE_FIELDS, extrasaction="ignore")
        if header_needed:
            w.writeheader()
        w.writerow(row)
        f.flush()


def done_task_ids(runs_jsonl: Path) -> set:
    ids = set()
    if runs_jsonl.exists():
        for line in runs_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["task_id"])
            except Exception:
                continue
    return ids


def summarize(records: list, meta: dict) -> dict:
    def agg(rows):
        if not rows:
            return {}
        scores = [r["score"] for r in rows]
        return {
            "n": len(rows),
            "mean_score": round(sum(scores) / len(scores), 2),
            "min_score": round(min(scores), 2),
            "max_score": round(max(scores), 2),
            "above_threshold": sum(1 for s in scores if s >= meta["accuracy_threshold"]),
        }

    by_type, by_scenario, by_split = {}, {}, {}
    for key, bucket in (("task_type", by_type), ("scenario", by_scenario), ("split", by_split)):
        for r in records:
            bucket.setdefault(r[key], []).append(r)

    return {
        "group": meta["group"],
        "harness_version": meta["harness_version"],
        "mode": meta["mode"],
        "n_tasks": len(records),
        "overall": agg(records),
        "by_task_type": {k: agg(v) for k, v in sorted(by_type.items())},
        "by_scenario": {k: agg(v) for k, v in sorted(by_scenario.items())},
        "by_split": {k: agg(v) for k, v in sorted(by_split.items())},
        "agent_status_counts": _count(r["agent_status"] for r in records),
        "cost": {
            "model_calls": sum(r["usage"]["model_calls"] for r in records),
            "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in records),
            "completion_tokens": sum(r["usage"]["completion_tokens"] for r in records),
            "generation_seconds": round(sum(r["usage"]["seconds"] for r in records), 2),
            "wall_seconds": meta.get("wall_seconds"),
        },
        "model": meta["model"],
        "started_at": meta["started_at"],
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }


def _count(values) -> dict:
    out = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def run_cases(llm, harness: dict, cases: list, cfg: dict, out_dir,
              phase: str | None = None, resume: bool = True,
              task_runner=None) -> list:
    """在给定 Harness 下跑一批任务并落盘，返回该目录下全部记录（含历史）。

    phase=None 时文件直接写在 out_dir 根下（Group A 的布局）；
    指定 phase 时写到 out_dir/<phase>/（RSI 每轮每集合一个子目录）。
    task_runner: 自定义"一条任务怎么跑"，签名 (agent, task, gt, csv_path, cfg) -> (res, rec)。
                 默认单次作答；Group B 传入带任务内反思的实现。
    """
    base = Path(out_dir) / phase if phase else Path(out_dir)
    base = base.resolve()   # 必须是绝对路径：沙箱子进程以它为 cwd，相对路径会拼出双路径
    base.mkdir(parents=True, exist_ok=True)
    runs_jsonl = base / "runs.jsonl"
    scores_csv = base / "scores.csv"
    out_path = base / "outputs"
    sandbox_root = base / "sandbox"
    out_path.mkdir(exist_ok=True)
    sandbox_root.mkdir(exist_ok=True)

    agent = ResearchAgent(llm, harness, str(sandbox_root), cfg["budget"])
    skip = done_task_ids(runs_jsonl) if resume else set()
    threshold = float(cfg["scoring"]["accuracy_threshold"])
    total_budget = int(cfg["budget"].get("max_total_model_calls", 10 ** 9))
    header_needed = not scores_csv.exists()
    label = phase or harness.get("version")

    for i, case in enumerate(cases, 1):
        tid = case["task_id"]
        if tid in skip:
            print(f"[{label}] {tid} 已存在，跳过")
            continue
        if llm.n_calls >= total_budget:
            print(f"[{label}] 已达全局模型调用上限 {total_budget}，停止")
            break

        task = load_json(PROJECT_ROOT / case["task_file"])
        gt = load_json(PROJECT_ROOT / case["gt_file"])
        print(f"[{label}] {i}/{len(cases)} {tid} | {case['task_type']} | "
              f"{case['scenario']} ... ", end="", flush=True)
        t0 = time.time()
        csv_path = str(PROJECT_ROOT / case["csv"])
        try:
            with time_limit(int(cfg["budget"]["wall_timeout_seconds"])):
                if task_runner is None:
                    res = agent.run(task, csv_path)
                    if res["status"] == "ok":
                        rec = evaluate(res["output"], task, gt)
                    else:
                        external = "timeout" if res["status"] == "timeout" else "empty_output"
                        rec = evaluate(None, task, gt, external_status=external)
                else:
                    res, rec = task_runner(agent, task, gt, csv_path, cfg)
            wall = round(time.time() - t0, 1)
        except TaskTimeout as exc:
            wall = round(time.time() - t0, 1)
            res = {"status": "timeout", "output": None, "trace": [], "messages": [],
                   "usage": {"model_calls": 0, "prompt_tokens": 0,
                             "completion_tokens": 0, "seconds": 0.0},
                   "error": str(exc)}
            rec = evaluate(None, task, gt, external_status="timeout")
        except Exception as exc:  # 单条任务崩溃不终止整组实验
            wall = round(time.time() - t0, 1)
            res = {"status": "exec_failed", "output": None, "trace": [], "messages": [],
                   "usage": {"model_calls": 0, "prompt_tokens": 0,
                             "completion_tokens": 0, "seconds": 0.0},
                   "error": repr(exc)}
            rec = evaluate(None, task, gt, external_status="exec_failed")

        record = {
            "task_id": tid,
            "split": case["split"],
            "task_type": case["task_type"],
            "scenario": case["scenario"],
            "group": harness.get("label", "n/a"),
            "harness_version": harness.get("version"),
            "agent_status": res["status"],
            "status": rec["status"],
            "score": rec["score"],
            "numeric_accuracy": rec["numeric_accuracy"],
            "json_compliance": rec["json_compliance"],
            "dimensions": rec["dimensions"],
            "errors": rec["errors"],
            "output": res["output"],
            "usage": res["usage"],
            "wall_seconds": wall,
            **res.get("extra", {}),
        }
        append_jsonl(runs_jsonl, record)
        append_csv(scores_csv, {
            "task_id": record["task_id"],
            "split": record["split"],
            "task_type": record["task_type"],
            "scenario": record["scenario"],
            "score": record["score"],
            "numeric_accuracy": record["numeric_accuracy"],
            "json_compliance": record["json_compliance"],
            "status": record["status"],
            "agent_status": record["agent_status"],
            "model_calls": record["usage"]["model_calls"],
            "prompt_tokens": record["usage"]["prompt_tokens"],
            "completion_tokens": record["usage"]["completion_tokens"],
            "seconds": record["usage"]["seconds"],
            "error_types": ";".join(sorted({e["type"] for e in rec["errors"]})),
        }, header_needed)
        header_needed = False
        (out_path / f"{tid}.json").write_text(json.dumps(
            {"record": record, "trace": res["trace"],
             "raw_messages": res.get("messages", []),
             "error": res.get("error")},
            ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        flag = "OK " if record["score"] >= threshold else "LOW"
        print(f"score={record['score']:<7} [{flag}] calls={res['usage']['model_calls']} "
              f"{wall}s")

    if not runs_jsonl.exists():
        return []
    return [json.loads(l) for l in runs_jsonl.read_text(encoding="utf-8").splitlines()
            if l.strip()]


def run_experiment(args, task_runner=None) -> int:
    cfg = yaml.safe_load((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    harness_path = PROJECT_ROOT / args.harness
    harness = json.loads(harness_path.read_text(encoding="utf-8"))
    index = load_json(PROJECT_ROOT / cfg["paths"]["index_file"])

    if args.mode and index.get("mode") != args.mode:
        print(f"[错误] index.json 的数据规模是 {index.get('mode')}，与 --mode {args.mode} 不一致。")
        print("       请先运行：python data/generate_data.py --config configs/config.yaml "
              f"--mode {args.mode} --clean")
        return 2

    cases = index["cases"]
    if args.split != "all":
        cases = [c for c in cases if c["split"] == args.split]
    if args.task_id:
        cases = [c for c in cases if c["task_id"] in set(args.task_id)]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print("[错误] 没有匹配的任务。")
        return 2

    # ---------------------------------------------------------------- 输出目录
    if args.run_dir:
        run_dir = Path(args.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        meta_path = run_dir / "run_meta.json"
        if not meta_path.exists():
            print(f"[错误] {run_dir} 缺少 run_meta.json，不能作为恢复目录。")
            return 2
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"[恢复] {run_dir}（已完成 {len(done_task_ids(run_dir / 'runs.jsonl'))} 条）")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = f"_{args.tag}" if args.tag else ""
        root = PROJECT_ROOT / cfg["paths"]["results_dir"] / args.stage
        run_dir = root / f"{args.group}_{harness['version']}_{index['mode']}_{stamp}{tag}"
        run_dir.mkdir(parents=True, exist_ok=False)
        meta = {
            "group": args.group,
            "harness_path": args.harness,
            "harness_version": harness["version"],
            "harness_sha256": file_sha256(harness_path),
            "mode": index["mode"],
            "index_seed": index.get("seed"),
            "n_index_cases": len(index["cases"]),
            "split_filter": args.split,
            "task_ids": [c["task_id"] for c in cases],
            "accuracy_threshold": float(cfg["scoring"]["accuracy_threshold"]),
            "model": {"name": cfg["model"]["name"], "path": cfg["model"]["path"],
                      "dtype": cfg["model"]["dtype"], "do_sample": cfg["model"]["do_sample"],
                      "max_new_tokens": cfg["model"]["max_new_tokens"],
                      "device_map": cfg["model"]["device_map"]},
            "budget": cfg["budget"],
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "wall_seconds": None,
            "notes": args.note or "",
        }
        (run_dir / "run_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- 模型与 Agent
    print(f"[信息] 模型加载中：{cfg['model']['path']}")
    llm = LocalLLM(cfg["model"])
    t_load = time.time()
    llm.load()
    print(f"[信息] 模型加载完成 {time.time() - t_load:.1f}s，"
          f"显存 {_gpu_mem()}")

    t_start = time.time()
    all_records = run_cases(llm, harness, cases, cfg, run_dir, phase=None, resume=True,
                            task_runner=task_runner)
    meta["wall_seconds"] = round(time.time() - t_start, 1)
    summary = summarize(all_records, meta)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 64)
    ov = summary["overall"]
    if ov:
        print(f"组={summary['group']} harness={summary['harness_version']} "
              f"n={ov['n']} 平均分={ov['mean_score']} "
              f"达标(>={meta['accuracy_threshold']})={ov['above_threshold']}/{ov['n']}")
    print(f"调用={summary['cost']['model_calls']} "
          f"tokens={summary['cost']['prompt_tokens']}+{summary['cost']['completion_tokens']} "
          f"生成耗时={summary['cost']['generation_seconds']}s")
    print("\n分任务类型：")
    for k, v in summary["by_task_type"].items():
        print(f"  {k:<18} n={v['n']} mean={v['mean_score']}")
    print("\n分场景：")
    for k, v in summary["by_scenario"].items():
        print(f"  {k:<20} n={v['n']} mean={v['mean_score']}")
    print(f"\n产出目录：{run_dir}")
    print("=" * 64)
    return 0


def _gpu_mem() -> str:
    try:
        import torch
        used = torch.cuda.max_memory_allocated(0) / 1024 ** 3
        return f"{used:.1f}GB (device0 peak)"
    except Exception:
        return "n/a"


def build_parser(default_group="A", default_harness="agent/harness/v0.json"):
    ap = argparse.ArgumentParser(description="阶段 3 实验 Runner")
    ap.add_argument("--group", default=default_group, help="实验组标签：A/B/C")
    ap.add_argument("--harness", default=default_harness, help="Harness JSON 路径")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--mode", default=None, choices=["debug", "full"])
    ap.add_argument("--split", default="all", choices=["all", "opt", "val", "test"])
    ap.add_argument("--task-id", nargs="*", default=None, help="只跑指定 task_id")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 条（冒烟用）")
    ap.add_argument("--tag", default=None, help="输出目录后缀标签")
    ap.add_argument("--stage", default="stage3", help="结果目录（stage3/stage5 等）")
    ap.add_argument("--note", default=None)
    ap.add_argument("--run-dir", default=None, help="已有运行目录，断点恢复")
    return ap


def main(argv=None, default_group="A", default_harness="agent/harness/v0.json") -> int:
    args = build_parser(default_group, default_harness).parse_args(argv)
    return run_experiment(args)


if __name__ == "__main__":
    sys.exit(main())
