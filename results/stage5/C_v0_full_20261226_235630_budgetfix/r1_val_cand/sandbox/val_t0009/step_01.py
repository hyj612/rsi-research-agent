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
# Check if the necessary column exists
if 'Macro-F1' not in df.columns:
    print('status: invalid_data')
    print('issue: missing_column:Macro-F1')
df['Macro-F1'] = pd.to_numeric(df['Macro-F1'], errors='coerce')
df.dropna(subset=['Macro-F1'], inplace=True)
dup_count = df.duplicated().sum()
df.drop_duplicates(inplace=True)
skipped_count = dup_count + (len(df) - len(df.dropna()))
grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std', 'count'])
valid_methods = grouped[grouped['count'] >= 2].index.tolist()
method_scores = {m: round(grouped.loc[m, 'mean'], 6) for m in valid_methods}
method_stds = {m: round(grouped.loc[m, 'std'], 6) for m in valid_methods}
per_method = {}
for method in valid_methods:
    seeds = df[df['Method'] == method]['Seed'].tolist()
    per_method[method] = {'best_seed': seeds[np.argmax(df[df['Method'] == method]['Macro-F1'])],
                           'worst_seed': seeds[np.argmin(df[df['Method'] == method]['Macro-F1'])],
                           'seed_range': round(np.max(df[df['Method'] == method]['Macro-F1']) - np.min(df[df['Method'] == method]['Macro-F1']), 6)}
ranking = sorted(valid_methods, key=lambda x: (-method_scores[x], x))
best_mean = method_scores[ranking[0]]
tied_methods = [m for m in valid_methods if method_scores[m] == best_mean]
best_method = min(tied_methods)
insufficient_n_methods = list(set(grouped.index) - set(valid_methods))
pairwise_diffs = {}
for i in range(len(ranking)):
    for j in range(i + 1, len(ranking)):
        diff = abs(method_scores[ranking[i]] - method_scores[ranking[j]])
        pair_key = '|'.join(sorted([ranking[i], ranking[j]]))
        pairwise_diffs[pair_key] = round(diff, 6)
max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
max_diff = pairwise_diffs[max_diff_pair]
evidence = {'dup_removed': int(dup_count), 'missing_skipped': int(skipped_count)}
print(f'method_scores: {method_scores}')
print(f'method_stds: {method_stds}')
print(f'per_method: {per_method}')
print(f'ranking: {ranking}')
print(f'best_mean: {best_mean}')
print(f'tied_methods: {tied_methods}')
print(f'best_method: {best_method}')
print(f'insufficient_n_methods: {insufficient_n_methods}')
print(f'pairwise_diffs: {pairwise_diffs}')
print(f'max_diff_pair: {max_diff_pair}')
print(f'max_diff: {max_diff}')
print(f'evidence: {evidence}')
