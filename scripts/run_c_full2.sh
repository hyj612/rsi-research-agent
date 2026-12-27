#!/bin/bash
# 阶段 5 补跑：只重跑 Group C（修正单轮预算口径后），然后重新做三组对照
set -u
PY=/home/test1/.conda/envs/rsi_agent/bin/python
cd /home/test1/rsi_research_agent || exit 1
rm -f /tmp/stage5_done

echo "=== $(date '+%F %T') Group C 重跑 ==="
$PY -m experiments.rsi --mode full --stage stage5 --tag budgetfix --eval-test > logs/stage5_C_full2.log 2>&1
C=$(ls -dt results/stage5/C_v0_full_*_budgetfix 2>/dev/null | head -1)

A=$(grep '^A=' logs/stage5_dirs.txt | sed 's/^A=//')
B=$(grep '^B=' logs/stage5_dirs.txt | sed 's/^B=//')

echo "A=$A" > logs/stage5_dirs.txt
echo "B=$B" >> logs/stage5_dirs.txt
echo "C=$C" >> logs/stage5_dirs.txt
cat logs/stage5_dirs.txt

echo "=== $(date '+%F %T') 三组对照 ==="
$PY -m analysis.compare --a "$A" --b "$B" --c "$C" --out results/stage5 > logs/stage5_compare.log 2>&1
tail -30 logs/stage5_compare.log
touch /tmp/stage5_done
echo "=== $(date '+%F %T') C 重跑 + 对照 DONE ==="
