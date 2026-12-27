#!/bin/bash
# 阶段 5 正式三组：full 规模（90 题），组间串行，全部写 results/stage5
set -u
PY=/home/test1/.conda/envs/rsi_agent/bin/python
cd /home/test1/rsi_research_agent || exit 1
rm -f /tmp/stage5_done
echo "=== $(date '+%F %T') 生成 full 数据 ==="
$PY data/generate_data.py --config configs/config.yaml --mode full --clean || exit 1
$PY data/validate_dataset.py --config configs/config.yaml --mode full || exit 1

echo "=== $(date '+%F %T') Group A ==="
$PY -m experiments.baseline --mode full --stage stage5 --tag full > logs/stage5_A_full.log 2>&1
A=$(ls -dt results/stage5/A_v0_full_*_full 2>/dev/null | head -1)

echo "=== $(date '+%F %T') Group B ==="
$PY -m experiments.self_refine --mode full --stage stage5 --tag full > logs/stage5_B_full.log 2>&1
B=$(ls -dt results/stage5/B_v0_full_*_full 2>/dev/null | head -1)

echo "=== $(date '+%F %T') Group C ==="
$PY -m experiments.rsi --mode full --stage stage5 --tag full --eval-test > logs/stage5_C_full.log 2>&1
C=$(ls -dt results/stage5/C_v0_full_*_full 2>/dev/null | head -1)

echo "A=$A" > logs/stage5_dirs.txt
echo "B=$B" >> logs/stage5_dirs.txt
echo "C=$C" >> logs/stage5_dirs.txt
cat logs/stage5_dirs.txt

echo "=== $(date '+%F %T') 三组对照 ==="
$PY -m analysis.compare --a "$A" --b "$B" --c "$C" --out results/stage5 > logs/stage5_compare.log 2>&1
tail -25 logs/stage5_compare.log
touch /tmp/stage5_done
echo "=== $(date '+%F %T') ALL DONE ==="
