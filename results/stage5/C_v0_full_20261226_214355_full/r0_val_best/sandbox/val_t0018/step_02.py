# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

import pandas as pd
import numpy as np
# Continue from previous step
ranking = [m[0] for m in sorted(method_scores.items(), key=lambda item: (-item[1], item[0]))]
per_method = {}
for method in ranking:
    seeds = df[df['Method'] == method]['Seed'].unique()
    best_seed = df[(df['Method'] == method) & (df['Macro-F1'] == method_scores[method])]['Seed'].values[0]
    worst_seed = df[(df['Method'] == method) & (df['Macro-F1'] == min(df[df['Method'] == method]['Macro-F1']))]['Seed'].values[0]
    seed_range = max(seeds) - min(seeds)
    per_method[method] = {'best_seed': best_seed, 'worst_seed': worst_seed, 'seed_range': seed_range}
answer = {
    'best_method': best_method,
    'mean_gap': mean_gap,
    'has_tie': has_tie,
    'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
    'method_scores': method_scores,
    'method_stds': method_stds,
    'ranking': ranking,
    'per_method': per_method,
    'best_mean': best_mean,
    'tied_methods': tied_methods,
    'insufficient_n_methods': insufficient_n_methods
}
print(answer)
