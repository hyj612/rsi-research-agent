#!/bin/bash
set -u
CONDA=/home/test1/mgm2_crc/yes/bin/conda
ENVDIR=/home/test1/.conda/envs/rsi_agent
LOG=/home/test1/rsi_research_agent/logs
mkdir -p "$LOG"
echo "=== [1/3] conda create $(date -Is) ==="
$CONDA create -p "$ENVDIR" python=3.11 pip -y 2>&1 | tail -5
PY="$ENVDIR/bin/python"
echo "=== [2/3] pip base $(date -Is) ==="
$PY -m pip install -q --upgrade pip setuptools wheel 2>&1 | tail -3
echo "=== [3/3] pip install deps $(date -Is) ==="
$PY -m pip install torch transformers accelerate pandas numpy scipy pydantic jsonschema matplotlib tabulate 2>&1 | tail -15
echo "=== versions $(date -Is) ==="
$PY - <<'PY'
import torch, transformers, pandas, numpy, scipy, pydantic, jsonschema, matplotlib
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available(), 'ndev', torch.cuda.device_count())
print('transformers', transformers.__version__)
print('pandas', pandas.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)
print('pydantic', pydantic.VERSION, 'jsonschema', jsonschema.__version__, 'matplotlib', matplotlib.__version__)
PY
echo "=== DONE $(date -Is) ==="
