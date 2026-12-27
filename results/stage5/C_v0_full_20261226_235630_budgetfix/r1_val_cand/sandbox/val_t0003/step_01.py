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
method_scores = {m: round(grouped.loc[m]['mean'], 6) for m in valid_methods}
method_stds = {m: round(grouped.loc[m]['std'], 6) for m in valid_methods}
per_method = {}
for method in valid_methods:
    seeds = df[df['Method'] == method]['Seed'].unique()
    macro_f1_values = df[df['Method'] == method]['Macro-F1'].values
    best_seed = seeds[np.argmax(macro_f1_values)]
    worst_seed = seeds[np.argmin(macro_f1_values)]
    per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': max(macro_f1_values) - min(macro_f1_values)}
sorted_methods = sorted(valid_methods, key=lambda x: (-method_scores[x], x))
best_method = sorted_methods[0]
tied_methods = [m for m in sorted_methods if method_scores[m] == method_scores[best_method]]
insufficient_n_methods = list(set(grouped.index) - set(valid_methods))
pairwise_diffs = {}
for i in range(len(sorted_methods)):
    for j in range(i + 1, len(sorted_methods)):
        diff = abs(method_scores[sorted_methods[i]] - method_scores[sorted_methods[j]])
        pair_key = '|'.join(sorted([sorted_methods[i], sorted_methods[j]], reverse=True))
        pairwise_diffs[pair_key] = round(diff, 6)
max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
max_diff = pairwise_diffs[max_diff_pair]
print(f'method_scores: {method_scores}')
print(f'method_stds: {method_stds}')
print(f'per_method: {per_method}')
print(f'sorted_methods: {sorted_methods}')
print(f'best_method: {best_method}')
print(f'tied_methods: {tied_methods}')
print(f'insufficient_n_methods: {insufficient_n_methods}')
print(f'pairwise_diffs: {pairwise_diffs}')
print(f'max_diff_pair: {max_diff_pair}')
print(f'max_diff: {max_diff}')
print(f'dup_removed: {dup_count}')
print(f'missing_skipped: {skipped_count}')
