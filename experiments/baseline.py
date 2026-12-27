# -*- coding: utf-8 -*-
"""阶段 3：Group A —— Baseline（人工 Harness，无反思、无迭代）。

流程与 B/C 组完全一致（同一模型、同一批任务、同一预算、同一 Evaluator），
区别仅在 Harness 固定为 `agent/harness/v0.json` 且不做任何改进循环：

    A组：v0 harness → 12 例任务 → 打分            （本文件）
    B组：v0 harness → 输出 → 自我反思重写 → 重答   （阶段 5）
    C组：v0 harness → 失败分析 → 改写 harness → 迭代 3 轮（阶段 4）

用法：
    python -m experiments.baseline --split all --limit 1 --tag smoke
    python -m experiments.baseline --split all
"""
from __future__ import annotations

import sys

from experiments.runner import main as runner_main


def main(argv=None) -> int:
    return runner_main(argv, default_group="A", default_harness="agent/harness/v0.json")


if __name__ == "__main__":
    sys.exit(main())
