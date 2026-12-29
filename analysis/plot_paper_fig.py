# -*- coding: utf-8 -*-
"""为正式稿生成竖排逐题对照图（横向条形，20 题 × 3 组，字号适配 A4 排版）。

用法：python analysis/plot_paper_fig.py [--paper]
读取 results/stage5 下三组正式运行的 scores.csv，输出 paper 版图。
"""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "A 基线": ("A_v0_full_20261226_193212_full", "scores.csv", "#7D8896"),
    "B 自我反思": ("B_v0_full_20261226_203808_full", "scores.csv", "#2E6DB4"),
    "C 递归自我改进": ("C_v0_full_20261226_235630_budgetfix/final_test_best", "scores.csv", "#C9861F"),
}


def pick_font() -> str:
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


def load(path: Path) -> dict[str, float]:
    rows = csv.DictReader(io.open(path, encoding="utf-8"))
    return {r["task_id"]: float(r["score"]) for r in rows if r["split"] == "test"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "stage5" / "figures"
                                         / "fig5_per_task_paper.png"))
    args = ap.parse_args(argv)

    data, colors = {}, {}
    for label, (sub, name, color) in RUNS.items():
        data[label] = load(ROOT / "results" / "stage5" / sub / name)
        colors[label] = color
    tasks = sorted(data["A 基线"])
    labels = list(RUNS)

    plt.rcParams["font.sans-serif"] = [pick_font()]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(8.2, 6.9), dpi=220)
    h = 0.26
    ys = range(len(tasks))
    for k, label in enumerate(labels):
        vals = [data[label][t] for t in tasks]
        pos = [y + (k - 1) * h for y in ys]
        bars = ax.barh(pos, vals, height=h, color=colors[label], label=label,
                       edgecolor="white", linewidth=0.4)
        for p, v in zip(bars, vals):
            if v == 0:
                ax.text(1.5, p.get_y() + p.get_height() / 2, "0", va="center",
                        fontsize=7, color="#B03A2E")
    ax.set_yticks(list(ys))
    ax.set_yticklabels([t.replace("test_", "") for t in tasks], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("测试集得分（满分 100）", fontsize=10)
    ax.axvline(80, color="#B03A2E", linestyle="--", linewidth=0.9)
    ax.text(80.8, -0.75, "达标线 80", color="#B03A2E", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.11), ncol=3,
              fontsize=9, frameon=False)
    ax.set_title("20 道测试题的逐题得分（C 组有 3 题低于 A 组）", fontsize=11)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), bbox_inches="tight")
    print("WROTE", out, out.stat().st_size, "B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
