#!/bin/bash
# 从零一键跑通：环境检查 -> 单测 -> 数据 + A/B/C + 三组对照 -> 出图 -> 出报告
set -u
PY=${PY:-/home/test1/.conda/envs/rsi_agent/bin/python}
cd "$(dirname "$0")/.." || exit 1

echo "=== $(date '+%F %T') 环境检查 ==="
$PY -c "import torch, transformers, yaml; print('torch', torch.__version__,
      'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())" || exit 1
$PY -c "import yaml; c = yaml.safe_load(open('configs/config.yaml'));
print('model.path =', c['model']['path'])"

echo "=== $(date '+%F %T') 单元测试 ==="
$PY -m unittest discover -s tests -q || exit 1

echo "=== $(date '+%F %T') 数据 + 三组（内部会重新生成 full 数据） ==="
bash scripts/run_full_three.sh || exit 1

echo "=== $(date '+%F %T') 出图 ==="
$PY analysis/plot_results.py || exit 1

echo "=== $(date '+%F %T') 出报告 ==="
$PY analysis/build_report.py || exit 1

echo "=== $(date '+%F %T') ALL DONE ==="
