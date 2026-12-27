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
# Remove duplicates
original_length = len(df)
df = df.drop_duplicates()
dup_removed = original_length - len(df)
# Skip rows with missing Macro-F1 values
df = df.dropna(subset=['Macro-F1'])
missing_skipped = original_length - dup_removed - len(df)
# Group by Method and calculate mean and std of Macro-F1
method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
method_stds = df.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
# Filter methods with at least 2 valid samples
valid_methods = {m: s for m, s in method_scores.items() if len(df[df['Method'] == m]) >= 2}
insufficient_n_methods = [m for m, s in method_scores.items() if len(df[df['Method'] == m]) < 2]
# Find the best method
best_method = min(valid_methods.keys(), key=lambda x: (x, -valid_methods[x]))
best_mean = valid_methods[best_method]
tied_methods = [m for m in valid_methods.keys() if valid_methods[m] == best_mean]
ranking = sorted(tied_methods, key=lambda x: (-valid_methods[x], x))
# Calculate gap between best and second-best
second_best_mean = valid_methods[ranking[1]] if len(ranking) > 1 else None
mean_gap = round(best_mean - second_best_mean, 6) if second_best_mean is not None else None
# Prepare per-method details
per_method = {}
for method in valid_methods:
    seeds = df[df['Method'] == method]['Seed'].tolist()
    best_seed = seeds[np.argmax(df[df['Method'] == method]['Macro-F1'])]
    worst_seed = seeds[np.argmin(df[df['Method'] == method]['Macro-F1'])]
    seed_range = max(df[df['Method'] == method]['Macro-F1']) - min(df[df['Method'] == method]['Macro-F1'])
    per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
print(f'best_method: {best_method}, mean_gap: {mean_gap}, has_tie: {len(tied_methods) > 1}, dup_removed: {dup_removed}, missing_skipped: {missing_skipped}, method_scores: {method_scores}, method_stds: {method_stds}, insufficient_n_methods: {insufficient_n_methods}, per_method: {per_method}')
