# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

import numpy as np
import pandas as pd

df['Macro-F1'] = pd.to_numeric(df['Macro-F1'], errors='coerce')
evidence = {'dup_removed': 0, 'missing_skipped': sum(df['Macro-F1'].isnull())}
groups = df.dropna(subset=['Macro-F1']).drop_duplicates().groupby('Method')
method_scores = {}
method_stds = {}
per_method = {}
for name, group in groups:
    mean = group['Macro-F1'].mean()
    std = group['Macro-F1'].std(ddof=1)
    method_scores[name] = round(mean, 6)
    method_stds[name] = round(std, 6)
    per_method[name] = {'best_seed': group.loc[group['Macro-F1'].idxmax(), 'Seed'], 'worst_seed': group.loc[group['Macro-F1'].idxmin(), 'Seed'], 'seed_range': group['Macro-F1'].max() - group['Macro-F1'].min()}
ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
best_mean = method_scores[ranking[0]]
tied_methods = [m for m in ranking if method_scores[m] == best_mean]
most_stable_method = min(tied_methods)
insufficient_n_methods = [name for name, group in groups if len(group) < 2]
print(f'method_scores: {method_scores}')
print(f'method_stds: {method_stds}')
print(f'ranking: {ranking}')
print(f'best_mean: {best_mean}')
print(f'tied_methods: {tied_methods}')
print(f'most_stable_method: {most_stable_method}')
print(f'evidence: {evidence}')
print(f'insufficient_n_methods: {insufficient_n_methods}')
print(f'per_method: {per_method}')
