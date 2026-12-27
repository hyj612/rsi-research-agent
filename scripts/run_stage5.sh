#!/bin/bash
# 阶段 5 一键执行：单测 -> A/B/C 三组（同模型、同任务、同预算）-> 汇总与真实性核查
# 用法：bash scripts/run_stage5.sh [debug|full] [--limit N]
set -u
PY=/home/test1/.conda/envs/rsi_agent/bin/python
cd /home/test1/rsi_research_agent || exit 1
MODE=${1:-debug}
shift || true

echo "===== [1/4] 阶段5单元测试 ====="
"$PY" -m unittest tests.test_stage5 -v 2>&1 | tail -20
[ ${PIPESTATUS[0]} -ne 0 ] && exit 1

echo
echo "===== [2/4] Group A baseline ====="
A_LOG=$(mktemp)
"$PY" -m experiments.baseline --mode "$MODE" --stage stage5 "$@" 2>&1 | tee "$A_LOG" | tail -12
A_DIR=$(grep -o 'results/stage5/[^ ]*' "$A_LOG" | tail -1)

echo
echo "===== [3/4] Group B self-refine ====="
B_LOG=$(mktemp)
"$PY" -m experiments.self_refine --mode "$MODE" --stage stage5 "$@" 2>&1 | tee "$B_LOG" | tail -12
B_DIR=$(grep -o 'results/stage5/[^ ]*' "$B_LOG" | tail -1)

echo
echo "===== [4/5] Group C RSI（3 轮 + test 解封）====="
C_LOG=$(mktemp)
"$PY" -m experiments.rsi --mode "$MODE" --stage stage5 --eval-test "$@" 2>&1 | tee "$C_LOG" | tail -14
C_DIR=$(grep -o 'results/stage5/[^ ]*' "$C_LOG" | tail -1)

echo
echo "===== [5/5] 三组对照与真实性核查 ====="
"$PY" -m analysis.compare --a "$A_DIR" --b "$B_DIR" --c "$C_DIR" --out results/stage5 \
  2>&1 | tee logs/stage5_compare.log
echo
echo "A=$A_DIR"
echo "B=$B_DIR"
echo "C=$C_DIR"
