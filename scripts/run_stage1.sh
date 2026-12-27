#!/bin/bash
# 阶段 1 一键执行：生成数据集 -> 校验 -> 单元测试
set -u
PY=/home/test1/.conda/envs/rsi_agent/bin/python
cd /home/test1/rsi_research_agent || exit 1
MODE=${1:-debug}
OUT=${2:-}

echo "===== [1/3] generate mode=$MODE ====="
if [ -n "$OUT" ]; then
  "$PY" data/generate_data.py --config configs/config.yaml --mode "$MODE" --out "$OUT" --clean
else
  "$PY" data/generate_data.py --config configs/config.yaml --mode "$MODE" --clean
fi
rc=$?
[ $rc -ne 0 ] && exit $rc

echo "===== [2/3] validate mode=$MODE ====="
if [ -n "$OUT" ]; then
  "$PY" data/validate_dataset.py --config configs/config.yaml --out "$OUT" --mode "$MODE"
else
  "$PY" data/validate_dataset.py --config configs/config.yaml --mode "$MODE"
fi
rc=$?
[ $rc -ne 0 ] && exit $rc

echo "===== [3/3] unit tests ====="
"$PY" -m unittest tests.test_dataset -v 2>&1 | tail -25
exit $?
