# -*- coding: utf-8 -*-
"""阶段 4：Group C —— RSI 闭环（opt 找错 → 改 Harness → val 裁决 → 接受/回滚）。

一天流程（严格按 EXPERIMENT_PROTOCOL §4）
-----------------------------------------
每轮：
  1. 用当前 best Harness 在 **opt** 集跑 Agent 并打分；
  2. 失败归纳（只给错误类型/字段/模型输出，不含 GT 期望值）；
  3. Optimizer 生成候选 Harness → schema/白名单/GT 泄漏校验；
  4. 候选在 **val** 集跑一遍；
  5. 预注册接受准则三条同时满足才接受：
       val_avg(candidate) ≥ val_avg(best) + 1.0
       candidate token ≤ 1.5 × best token
       校验器无硬失败
     否则拒绝并保留 best（回滚），记录理由。
- **test 集全程不碰**，留给阶段 5 的三组对照。

产物目录 `results/stage4/C_v0_<mode>_<时间戳>/`
  run_meta.json  state.json（每轮增量写入，可断点恢复）
  r0_val_best/ r1_opt_best/ r1_val_cand/ ...   每阶段独立 runs.jsonl / scores.csv / outputs
  rounds/r1/{failure_report.json, candidate_raw.txt, candidate_harness.json,
             validation.json, decision.json, diff.txt}
  harness/v1.json ...  final_harness.json
  summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.llm import LocalLLM                                   # noqa: E402
from experiments.runner import (run_cases, load_json, file_sha256,  # noqa: E402
                                _gpu_mem)
from optimizer import failure_analysis as fa                      # noqa: E402
from optimizer import optimizer as opt                            # noqa: E402

RUN_ROOT = PROJECT_ROOT / "results" / "stage4"


def mean_score(records: list) -> float:
    if not records:
        return 0.0
    return round(sum(r["score"] for r in records) / len(records), 2)


def token_cost(records: list) -> int:
    return sum(r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] for r in records)


def decide(cand_val: float, best_val: float, cand_tokens: int, best_tokens: int,
           problems: list, rsi_cfg: dict) -> dict:
    """预注册接受准则；纯函数，便于单测。"""
    delta = float(rsi_cfg["accept_val_delta"])
    ratio = float(rsi_cfg["max_token_ratio"])
    reasons, accepted = [], True

    if problems:
        accepted = False
        reasons.append("校验器硬失败：" + "；".join(problems))
    if cand_val < best_val + delta:
        accepted = False
        reasons.append(f"val 提升不足：{cand_val} < {best_val} + {delta}")
    if best_tokens > 0 and cand_tokens > ratio * best_tokens:
        accepted = False
        reasons.append(f"成本超限：{cand_tokens} > {ratio} × {best_tokens}")
    if accepted:
        reasons.append(f"val 从 {best_val} 提升到 {cand_val}（≥ +{delta}），成本与校验均通过")
    return {"accepted": accepted, "reasons": reasons}


def write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def run_rsi(args) -> int:
    cfg = yaml.safe_load((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    index = load_json(PROJECT_ROOT / cfg["paths"]["index_file"])
    if index.get("mode") != args.mode:
        print(f"[错误] data/index.json 是 {index.get('mode')}，与 --mode {args.mode} 不一致。")
        print(f"       先运行 python data/generate_data.py --config configs/config.yaml "
              f"--mode {args.mode} --clean")
        return 2

    rsi_cfg = cfg["rsi"]
    rounds = int(args.rounds or rsi_cfg["rounds"])
    harness_path = PROJECT_ROOT / args.harness
    v0 = json.loads(harness_path.read_text(encoding="utf-8"))
    opt_cases = [c for c in index["cases"] if c["split"] == "opt"]
    val_cases = [c for c in index["cases"] if c["split"] == "val"]
    if not opt_cases or not val_cases:
        print("[错误] opt 或 val 为空，无法进行 RSI。")
        return 2

    # ------------------------------------------------------------ 运行目录
    if args.run_dir:
        run_dir = Path(args.run_dir)
        if not run_dir.is_absolute():
            run_dir = PROJECT_ROOT / run_dir      # 相对路径必须解析成绝对路径，否则沙箱 cwd 出错
        if not (run_dir / "run_meta.json").exists():
            print(f"[错误] {run_dir} 缺少 run_meta.json")
            return 2
        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        print(f"[恢复] {run_dir}")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = f"_{args.tag}" if args.tag else ""
        run_dir = PROJECT_ROOT / "results" / args.stage / \
            f"C_{v0['version']}_{index['mode']}_{stamp}{tag}"
        run_dir.mkdir(parents=True, exist_ok=False)
        meta = {
            "group": "C",
            "experiment": "rsi",
            "mode": index["mode"],
            "initial_harness": args.harness,
            "initial_harness_sha256": file_sha256(harness_path),
            "rsi": rsi_cfg,
            "rounds": rounds,
            "n_opt": len(opt_cases),
            "n_val": len(val_cases),
            "test_split_touched": False,
            "model": {k: cfg["model"][k] for k in
                      ("name", "path", "dtype", "do_sample", "max_new_tokens", "device_map")},
            "budget": cfg["budget"],
            "accuracy_threshold": float(cfg["scoring"]["accuracy_threshold"]),
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "wall_seconds": None,
            "notes": args.note or "",
        }
        write_json(run_dir / "run_meta.json", meta)

    state_path = run_dir / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {
        "best_version": v0["version"],
        "best_harness_sha256": opt.harness_sha256(v0),
        "best_val_score": None,
        "best_val_tokens": None,
        "rounds": [],
    }

    # ------------------------------------------------------------ 模型
    print(f"[信息] 加载模型 {cfg['model']['path']}")
    llm = LocalLLM(cfg["model"])
    t_load = time.time()
    llm.load()
    print(f"[信息] 加载完成 {time.time() - t_load:.1f}s，{_gpu_mem()}")
    t_start = time.time()
    calls_before = llm.n_calls

    # ------------------------------------------------------------ 基线 val（只跑一次）
    base_val_records = run_cases(llm, v0, val_cases, cfg, run_dir, phase="r0_val_best")
    if state["best_val_score"] is None:
        state["best_val_score"] = mean_score(base_val_records)
        state["best_val_tokens"] = token_cost(base_val_records)
        write_json(state_path, state)
    best_harness = dict(v0)
    best_val = float(state["best_val_score"])
    best_tokens = int(state["best_val_tokens"])
    print(f"[基线] v0 在 val（{len(val_cases)} 题）平均 {best_val} 分，"
          f"token {best_tokens}")

    gt_numbers = opt.collect_gt_numbers(index, PROJECT_ROOT)
    done_rounds = {r["round"] for r in state["rounds"]}
    total_optimizer_calls = sum(int(x.get("optimizer_calls") or 0)
                               for x in state["rounds"])

    for r in range(1, rounds + 1):
        if r in done_rounds:
            print(f"[第 {r} 轮] 已完成，跳过")
            last = [x for x in state["rounds"] if x["round"] == r][-1]
            if last["decision"]["accepted"]:
                best_harness = json.loads(
                    (run_dir / last["candidate_path"]).read_text(encoding="utf-8"))
                best_val = last["candidate_val_score"]
                best_tokens = last["candidate_val_tokens"]
            continue

        print(f"\n===== 第 {r} 轮开始（当前 best {best_harness['version']}，"
              f"val {best_val} 分）=====")
        round_dir = run_dir / "rounds" / f"r{r}"
        round_dir.mkdir(parents=True, exist_ok=True)

        # 1) opt 集跑当前 best，找失败
        opt_records = run_cases(llm, best_harness, opt_cases, cfg, run_dir,
                                phase=f"r{r}_opt_best")
        opt_score = mean_score(opt_records)
        report = fa.build_failure_report(
            opt_records, threshold=float(cfg["scoring"]["accuracy_threshold"]))
        write_json(round_dir / "failure_report.json", report)
        write_text(round_dir / "failure_report.txt", fa.render_for_optimizer(report))
        print(f"[第 {r} 轮] opt 平均 {opt_score} 分，未达标 {report['n_failed']} 题；"
              f"错误类型 {report['error_counts']}")

        # 2) Optimizer 生成候选（带上被否决的历史，避免重复同一改法）
        history = [{k: x.get(k) for k in ("version", "candidate", "changed_fields",
                                          "change_summary", "diff_excerpt")} |
                   {"version": x.get("candidate"), "rejected_reasons":
                    x.get("decision", {}).get("reasons")}
                   for x in state["rounds"]
                   if x.get("candidate") and not x.get("decision", {}).get("accepted")]
        write_json(round_dir / "history.json", history)
        cand_version = f"v{r}"
        opt_calls_start = llm.n_calls
        resp = opt.propose_candidate(llm, best_harness,
                                     fa.render_for_optimizer(report), cand_version,
                                     history=history)
        write_text(round_dir / "candidate_raw.txt", resp["raw"])

        # 3) 预算熔断：只统计"自我修改"调用；评测调用规模由数据集固定，不计入
        optimizer_calls = llm.n_calls - opt_calls_start
        total_optimizer_calls += optimizer_calls
        cap = int(rsi_cfg["max_optimizer_calls_per_round"])
        cap_total = int(rsi_cfg["max_optimizer_calls_total"])
        if optimizer_calls > cap or total_optimizer_calls > cap_total:
            entry = {"round": r, "status": "budget_exhausted",
                     "optimizer_calls": optimizer_calls,
                     "optimizer_calls_total": total_optimizer_calls,
                     "budget_cap": cap, "budget_cap_total": cap_total,
                     "opt_score": opt_score, "best_val_score": best_val,
                     "decision": {"accepted": False, "reasons": [
                         f"优化器调用 {optimizer_calls} 次（累计 {total_optimizer_calls}）"
                         f"超过上限 {cap}/{cap_total}，中止该轮"]}}
            state["rounds"].append(entry)
            write_json(state_path, state)
            print(f"[第 {r} 轮] 预算熔断：优化器 {optimizer_calls} 次"
                  f"（累计 {total_optimizer_calls}）> {cap}/{cap_total}，中止该轮")
            continue
        parsed = resp["parsed"] or {}
        cand = opt.candidate_from_response(parsed, best_harness)
        if cand is None:
            problems = ["模型没有输出可解析的 harness 字段"]
            cand = dict(best_harness)
        else:
            cand["version"] = cand_version
            cand["created_by"] = "optimizer"
            cand["parent_version"] = best_harness["version"]
            problems = opt.validate_candidate(cand, best_harness, gt_numbers)
        write_json(round_dir / "authority_meta.json",
                   {"version": cand_version, "parent": best_harness["version"],
                    "reason": parsed.get("reason"), "change_summary": parsed.get("change_summary"),
                    "usage": resp["usage"]})
        write_json(round_dir / "candidate_harness.json", cand)
        diff = opt.diff_harness(best_harness, cand)
        write_text(round_dir / "diff.txt", diff["diff"] or "（无差异）")
        write_json(round_dir / "validation.json", {"problems": problems,
                                                   "passed": not problems})
        print(f"[第 {r} 轮] 候选 {cand_version} 改动字段 {diff['changed_fields']}；"
              f"校验 {'通过' if not problems else '未通过：' + '；'.join(problems)}")
        if parsed.get("change_summary"):
            print(f"[第 {r} 轮] 优化器自述：{parsed['change_summary']}")

        # 4) 候选在 val 上评估；校验已硬失败则直接拒绝，避免浪费评估预算
        if problems:
            cand_val = None
            cand_tokens = None
            decision = {"accepted": False,
                        "reasons": ["校验器硬失败：" + "；".join(problems)]}
            print(f"[第 {r} 轮] 校验失败，未进入 val 评估，直接拒绝")
        else:
            cand_val_records = run_cases(llm, cand, val_cases, cfg, run_dir,
                                         phase=f"r{r}_val_cand")
            cand_val = mean_score(cand_val_records)
            cand_tokens = token_cost(cand_val_records)
            decision = decide(cand_val, best_val, cand_tokens, best_tokens,
                              problems, rsi_cfg)
        entry = {
            "round": r,
            "status": "ok",
            "best_before": best_harness["version"],
            "candidate": cand_version,
            "candidate_path": str((round_dir / "candidate_harness.json")
                                  .relative_to(run_dir)),
            "opt_score": opt_score,
            "opt_failed": report["n_failed"],
            "error_counts": report["error_counts"],
            "best_val_score": best_val,
            "candidate_val_score": cand_val,
            "best_val_tokens": best_tokens,
            "candidate_val_tokens": cand_tokens,
            "changed_fields": diff["changed_fields"],
            "diff_excerpt": "\n".join(l for l in diff["diff"].splitlines()
                                      if l.startswith("+") and not l.startswith("+++"))[:400],
            "reason": parsed.get("reason"),
            "change_summary": parsed.get("change_summary"),
            "validation_problems": problems,
            "optimization_calls": resp["usage"]["model_calls"],
            "optimizer_calls": optimizer_calls,
            "decision": decision,
        }
        state["rounds"].append(entry)
        if decision["accepted"]:
            best_harness = cand
            best_val, best_tokens = cand_val, cand_tokens
            state["best_version"] = cand_version
            state["best_harness_sha256"] = opt.harness_sha256(cand)
            state["best_val_score"] = cand_val
            state["best_val_tokens"] = cand_tokens
            print(f"[第 {r} 轮] ✅ 接受 {cand_version}：val {cand_val} 分；"
                  f"{'；'.join(decision['reasons'])}")
        else:
            print(f"[第 {r} 轮] ❌ 拒绝 {cand_version}，保留 {best_harness['version']}："
                  f"{'；'.join(decision['reasons'])}")
        write_json(round_dir / "decision.json", decision)
        write_json(state_path, state)

        # 每版 Harness 都留档（被拒绝的也留，便于事后审计）
        write_json(run_dir / "harness" / f"{cand_version}.json", cand)

    # ------------------------------------------------------------ 收尾
    write_json(run_dir / "final_harness.json", best_harness)
    write_json(PROJECT_ROOT / "agent" / "harness" / "v_best.json", best_harness)

    # test 集在全部迭代结束后才解封，只评一次、不回流
    test_summary = None
    if args.eval_test:
        test_cases = [c for c in index["cases"] if c["split"] == "test"]
        print(f"\n[解封] test 集 {len(test_cases)} 题，用最终 Harness "
              f"{best_harness['version']} 评一次")
        test_records = run_cases(llm, best_harness, test_cases, cfg, run_dir,
                                 phase="final_test_best")
        test_summary = {
            "n": len(test_records),
            "mean_score": mean_score(test_records),
            "accuracy": round(sum(1 for r in test_records
                                  if r["score"] >= meta["accuracy_threshold"])
                              / len(test_records), 4) if test_records else None,
            "model_calls": sum(r["usage"]["model_calls"] for r in test_records),
            "tokens": token_cost(test_records),
            "wall_seconds": round(sum(r["wall_seconds"] for r in test_records), 1),
            "harness_version": best_harness["version"],
        }
        meta["test_split_touched"] = True
        meta["test_evaluated_after_all_rounds"] = True
    meta["wall_seconds"] = round(time.time() - t_start, 1)
    meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
    write_json(run_dir / "run_meta.json", meta)

    summary = {
        "group": "C", "experiment": "rsi", "mode": index["mode"],
        "initial_version": v0["version"],
        "final_version": best_harness["version"],
        "final_val_score": best_val,
        "baseline_val_score": next((x["best_val_score"] for x in state["rounds"]
                                    if x.get("best_val_score") is not None), None),
        "accepted_rounds": [x["round"] for x in state["rounds"]
                            if x.get("decision", {}).get("accepted")],
        "rejected_rounds": [x["round"] for x in state["rounds"]
                            if not x.get("decision", {}).get("accepted")],
        "rounds": [{k: x.get(k) for k in
                    ("round", "status", "opt_score", "best_val_score", "candidate_val_score",
                     "changed_fields", "change_summary", "validation_problems")} |
                   {"accepted": x.get("decision", {}).get("accepted"),
                    "reasons": x.get("decision", {}).get("reasons")}
                   for x in state["rounds"]],
        "total_model_calls": llm.n_calls,
        "total_tokens": {"prompt": llm.total_prompt_tokens,
                         "completion": llm.total_completion_tokens},
        "wall_seconds": meta["wall_seconds"],
        "test_split_touched": bool(test_summary),
        "test": test_summary,
    }
    summary["optimization_calls"] = sum(
        x.get("optimization_calls", 0) for x in state["rounds"])
    write_json(run_dir / "summary.json", summary)

    print("\n" + "=" * 64)
    print(f"RSI 结束：{v0['version']} → {best_harness['version']}，val {best_val} 分")
    for x in state["rounds"]:
        mark = "接受" if x.get("decision", {}).get("accepted") else "拒绝"
        print(f"  第{x['round']}轮 {mark}：opt {x.get('opt_score')} / "
              f"val {x.get('best_val_score')} → {x.get('candidate_val_score')}")
    print(f"总调用 {llm.n_calls} 次（其中优化器 {summary['optimization_calls']} 次），"
          f"墙钟 {meta['wall_seconds']}s")
    print(f"产物：{run_dir}")
    print("=" * 64)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="阶段 4：Group C RSI 闭环")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--harness", default="agent/harness/v0.json")
    ap.add_argument("--mode", default="debug", choices=["debug", "full"])
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--note", default=None)
    ap.add_argument("--run-dir", default=None, help="已有运行目录，断点恢复")
    ap.add_argument("--stage", default="stage4", help="结果目录（stage4/stage5 等）")
    ap.add_argument("--eval-test", action="store_true",
                    help="全部轮次结束后解封 test 评一次（阶段 5 正式用）")
    return run_rsi(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
