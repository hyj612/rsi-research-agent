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
# Reinitialize variables from previous steps
original_length = len(df)
df = df.drop_duplicates()
dup_removed = original_length - len(df)
missing_skipped = df['Macro-F1'].isna().sum()
df = df.dropna(subset=['Macro-F1'])
method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
method_stds = df.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
insufficient_n_methods = [m for m, n in df.groupby('Method').size().items() if n < 2]
best_method = min(method_scores.keys(), key=lambda x: (method_scores[x], x))
best_mean = method_scores[best_method]
methods_sorted = sorted(method_scores.items(), key=lambda item: (-item[1], item[0]))
tied_methods = [methods_sorted[0][0]] + [m for m, s in methods_sorted[1:] if round(s, 6) == round(methods_sorted[0][1], 6)]
next_best_mean = min([method_scores[m] for m in tied_methods[1:]]) if len(tied_methods) > 1 else methods_sorted[1][1]
mean_gap = round(best_mean - next_best_mean, 6)
has_tie = len(tied_methods) > 1
ranking = [m[0] for m in methods_sorted]
per_method = {}
for method in ranking:
    seeds = df[df['Method'] == method]['Seed'].unique()
    best_seed = df[(df['Method'] == method) & (df['Macro-F1'] == method_scores[method])]['Seed'].values[0] if df[(df['Method'] == method) & (df['Macro-F1'] == method_scores[method])].shape[0] > 0 else None
    worst_seed = df[(df['Method'] == method) & (df['Macro-F1'] == min(df[df['Method'] == method]['Macro-F1']))]['Seed'].values[0] if df[(df['Method'] == method) & (df['Macro-F1'] == min(df[df['Method'] == method]['Macro-F1']))].shape[0] > 0 else None
    seed_range = max(seeds) - min(seeds) if len(seeds) > 1 else None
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
