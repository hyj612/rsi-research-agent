#!/bin/bash
# 阶段 4 一键执行：单元测试 -> 3 轮 RSI 闭环（opt 找错 / val 裁决）
# 用法：bash scripts/run_stage4.sh [debug|full]
set -u
PY=/home/test1/.conda/envs/rsi_agent/bin/python
cd /home/test1/rsi_research_agent || exit 1
MODE=${1:-debug}
shift || true

echo "===== [1/3] 阶段4单元测试（Harness 生效性 / 优化器校验 / 接受决策）====="
"$PY" -m unittest tests.test_harness_effect -v 2>&1 | tail -32
[ ${PIPESTATUS[0]} -ne 0 ] && exit 1

echo
echo "===== [2/3] 数据与配置检查 ====="
"$PY" - <<'PY'
import json, yaml
cfg = yaml.safe_load(open('configs/config.yaml', encoding='utf-8'))
idx = json.load(open('data/index.json', encoding='utf-8'))
print('index mode =', idx['mode'], '| rounds =', cfg['rsi']['rounds'],
      '| accept delta =', cfg['rsi']['accept_val_delta'],
      '| token ratio =', cfg['rsi']['max_token_ratio'],
      '| 单轮调用上限 =', cfg['rsi']['max_calls_per_round'])
assert idx['mode'] == 'debug' or idx['mode'] == 'full'
PY

echo
echo "===== [3/3] RSI 3 轮闭环（test 集不参与）====="
"$PY" -m experiments.rsi --mode "$MODE" "$@"
