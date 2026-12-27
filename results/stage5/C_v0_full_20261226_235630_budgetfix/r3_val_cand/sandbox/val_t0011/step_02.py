# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

import json
# Convert seed_range from np.float64 to float
for method in per_method:
    per_method[method]['seed_range'] = float(per_method[method]['seed_range'])
# Prepare the final answer
answer = {
    'per_method': per_method,
    'most_stable_method': most_stable_method,
    'method_scores': method_scores,
    'method_stds': method_stds,
    'insufficient_n_methods': insufficient_n_methods,
    'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
    'best_mean': max(method_scores.values()),
    'tied_methods': tied_methods,
    'ranking': ranking
}
print(json.dumps(answer, indent=2))
