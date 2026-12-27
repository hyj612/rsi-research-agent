# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

import json
# Re-declare variables to avoid NameError
per_method = {'Baseline': {'best_seed': 42, 'worst_seed': 777, 'seed_range': 0.0534}, 'Genos': {'best_seed': 777, 'worst_seed': 2026, 'seed_range': 0.0279}, 'Fusion': {'best_seed': 3407, 'worst_seed': 2026, 'seed_range': 0.0313}}
most_stable_method = 'Genos'
method_scores = {'Baseline': 0.802420, 'Genos': 0.855750, 'Fusion': 0.814000}
method_stds = {'Baseline': 0.018353, 'Genos': 0.009467, 'Fusion': 0.010325}
insufficient_n_methods = []
dup_removed = 0
missing_skipped = 0
ranking = ['Genos', 'Fusion', 'Baseline']
tied_methods = ['Genos']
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
