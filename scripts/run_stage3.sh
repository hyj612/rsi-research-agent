#!/bin/bash
# 阶段 3 一键执行：单元测试 -> 数据准备 -> 单条真实冒烟 -> 全量 debug 12 例（Group A）
# 用法：bash scripts/run_stage3.sh [debug|full]
set -u
PY=/home/test1/.conda/envs/rsi_agent/bin/python
cd /home/test1/rsi_research_agent || exit 1
MODE=${1:-debug}
shift || true

echo "===== [1/4] 阶段3单元测试（不加载模型） ====="
"$PY" -m unittest tests.test_agent_stage3 -v 2>&1 | tail -25
[ ${PIPESTATUS[0]} -ne 0 ] && exit 1

echo
echo "===== [2/4] 数据准备 mode=$MODE ====="
if [ ! -f "data/index.json" ] || ! grep -q "\"mode\": \"$MODE\"" data/index.json; then
  "$PY" data/generate_data.py --config configs/config.yaml --mode "$MODE" --clean || exit 1
  "$PY" data/validate_dataset.py --config configs/config.yaml --mode "$MODE" || exit 1
else
  echo "data/index.json 已是 mode=$MODE，跳过重新生成"
fi

echo
echo "===== [3/4] 单条真实冒烟（1 个任务，验证链路与显存） ====="
"$PY" -m experiments.baseline --mode "$MODE" --limit 1 --tag smoke || exit 1

echo
echo "===== [4/4] Group A 全量（mode=$MODE） ====="
"$PY" -m experiments.baseline --mode "$MODE" "$@"
