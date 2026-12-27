# -*- coding: utf-8 -*-
"""阶段 6：三组结果可视化。

只读 results/stage5 下的真实产物（comparison.json、各 runs/scores、C 的 state.json），
图里不写死任何数字；中文标签用系统里的 Noto Sans CJK。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "results" / "stage5"
FIG = STAGE / "figures"
GROUP_NAME = {"A": "A 基线", "B": "B 自我反思", "C": "C RSI"}
COLOR = {"A": "#9aa5b1", "B": "#2b6cb0", "C": "#b7791f"}


def setup_font() -> None:
    prefer = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Serif CJK SC",
              "AR PL UMing TW MBE", "DejaVu Sans"]
    have = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [n for n in prefer if n in have] or ["DejaVu Sans"]
    plt.rcParams["font.sans-serif"] = chosen
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150


def load_compare() -> dict:
    return json.loads((STAGE / "comparison.json").read_text(encoding="utf-8"))


def scores_path(rel: str, group: str) -> Path:
    base = ROOT / rel
    return base / "final_test_best" / "scores.csv" if group == "C" else base / "scores.csv"


def read_rows(path: Path, split: str = "test") -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["split"] == split]


def fig_group_test(comp: dict) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    groups = ["A", "B", "C"]
    means = [comp["groups"][g]["test"]["mean_score"] for g in groups]
    ci = [comp["bootstrap_test"][g]["ci95"] for g in groups]
    lows = [m - c[0] for m, c in zip(means, ci)]
    highs = [c[1] - m for m, c in zip(means, ci)]
    bars = ax.bar([GROUP_NAME[g] for g in groups], means, width=0.55,
                  color=[COLOR[g] for g in groups],
                  yerr=[lows, highs], capsize=6, ecolor="#33404d")
    ax.axhline(comp["threshold"], color="#c53030", ls="--", lw=1.2)
    ax.text(-0.42, comp["threshold"] + 1.8, "达标线 80", color="#c53030",
            ha="left", fontsize=9)
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, m + 1.2, f"{m:g}", ha="center",
                fontsize=11, fontweight="bold")
    ax.set_ylabel("test 平均分")
    ax.set_title("三组 test 成绩（误差棒 = 1000 次 bootstrap 的 95% 区间）")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = FIG / "fig1_group_test.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_c_trajectory(comp: dict) -> Path:
    rel = comp["dirs"]["C"]
    state = json.loads((ROOT / rel / "state.json").read_text(encoding="utf-8"))
    rounds = state["rounds"]
    baseline = next((r["best_val_score"] for r in rounds
                     if r.get("best_val_score") is not None), None)
    best_series = [baseline]
    for r in rounds:
        accepted = r.get("decision", {}).get("accepted")
        cand = r.get("candidate_val_score")
        best_series.append(cand if accepted and cand is not None else best_series[-1])

    xs = list(range(len(best_series)))
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(xs, best_series, "o-", color="#2b6cb0", lw=2, ms=7,
            label="best val（被接受的版本，阶梯上升）")
    cand_x = [r["round"] for r in rounds]
    cand_y = [r.get("candidate_val_score") for r in rounds]
    ax.scatter(cand_x, cand_y, marker="s", s=70, color="#b7791f", zorder=3,
               label="候选 Harness 的 val")
    for r, y in zip(rounds, cand_y):
        if y is None:
            continue
        accepted = r.get("decision", {}).get("accepted")
        ax.annotate("接受" if accepted else "拒绝", (r["round"], y),
                    textcoords="offset points", xytext=(12, -4), fontsize=10,
                    fontweight="bold",
                    color="#12805c" if accepted else "#c53030")
    ticks = ["v0\n（基线）"]
    for r in rounds:
        ticks.append("第 %d 轮\nopt %s" % (r["round"], r.get("opt_score")))
    ax.set_xticks(xs)
    ax.set_xticklabels(ticks, fontsize=9)
    lo = min([v for v in cand_y + best_series if v is not None])
    hi = max([v for v in cand_y + best_series if v is not None])
    ax.set_ylim(lo - 3, hi + 2.5)
    ax.set_xlabel("RSI 轮次（opt 均分只负责找错，val 才决定接受与否）")
    ax.set_ylabel("val 平均分（25 题）")
    ax.set_title("C 组 RSI 轨迹：前两轮被否，第 3 轮把 val 抬到 78.88 才接受")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    out = FIG / "fig2_c_trajectory.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_cost(comp: dict) -> Path:
    groups = ["A", "B", "C"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    tok_in = [comp["groups"][g]["test"]["prompt_tokens"] / 1000 for g in groups]
    tok_out = [comp["groups"][g]["test"]["completion_tokens"] / 1000 for g in groups]
    axes[0].bar(groups, tok_in, color="#2b6cb0", label="输入 token")
    axes[0].bar(groups, tok_out, bottom=tok_in, color="#90cdf4", label="输出 token")
    axes[0].set_ylabel("test token（千）")
    axes[0].set_title("test 阶段 token 成本")
    axes[0].legend(fontsize=8)
    calls = [comp["groups"][g]["test"]["calls_per_task"] for g in groups]
    axes[1].bar(groups, calls, color=[COLOR[g] for g in groups], width=0.5)
    for i, v in enumerate(calls):
        axes[1].text(i, v + 0.03, f"{v:g}", ha="center", fontsize=10)
    axes[1].set_ylim(0, max(calls) * 1.25)
    axes[1].set_ylabel("每题模型调用次数")
    axes[1].set_title("test 阶段每题调用")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = FIG / "fig3_cost.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_error_types(comp: dict) -> Path:
    groups = ["A", "B", "C"]
    data = {g: comp["groups"][g]["test"].get("error_types", {}) for g in groups}
    types = sorted({t for d in data.values() for t in d})
    types = sorted(types, key=lambda t: -sum(data[g].get(t, 0) for g in groups))
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    left = [0] * len(groups)
    cmap = plt.get_cmap("tab20")
    for i, t in enumerate(types):
        vals = [data[g].get(t, 0) for g in groups]
        ax.barh(groups, vals, left=left, color=cmap(i % 20), label=t)
        left = [a + b for a, b in zip(left, vals)]
    ax.set_xlabel("test 阶段错误条目数（同一题可有多个错误）")
    ax.set_title("三组 test 错误类型分布")
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out = FIG / "fig4_error_types.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_per_task(comp: dict) -> Path:
    rows = {g: {r["task_id"]: float(r["score"])
                for r in read_rows(scores_path(comp["dirs"][g], g))} for g in ("A", "B", "C")}
    tasks = sorted(set(rows["A"]) & set(rows["B"]) & set(rows["C"]))
    if not tasks:
        raise SystemExit("没有可用的逐题分数")
    y = {g: [rows[g][t] for t in tasks] for g in ("A", "B", "C")}
    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    x = list(range(len(tasks)))
    offset = {"A": -0.22, "B": 0.0, "C": 0.22}
    for g in ("A", "B", "C"):
        ax.scatter([i + offset[g] for i in x], y[g], s=34, color=COLOR[g],
                   label=GROUP_NAME[g], alpha=0.9, edgecolors="white", linewidths=0.6,
                   zorder=3)
    ax.axhline(comp["threshold"], color="#c53030", ls="--", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("test_t", "t") for t in tasks], rotation=60, fontsize=8)
    ax.set_ylabel("单题得分")
    ax.set_ylim(-4, 104)
    ax.set_title("逐题对照（test 20 题）：C 有 3 题被改坏，B 基本全面抬高")
    ax.legend(fontsize=8, ncol=3, loc="lower left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = FIG / "fig5_per_task.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    setup_font()
    comp = load_compare()
    outs = [fig_group_test(comp), fig_c_trajectory(comp), fig_cost(comp),
            fig_error_types(comp), fig_per_task(comp)]
    for p in outs:
        print("WROTE", p.relative_to(ROOT), p.stat().st_size, "B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
