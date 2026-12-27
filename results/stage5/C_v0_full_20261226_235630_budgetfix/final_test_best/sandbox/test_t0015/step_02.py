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
elif df['Macro-F1'].isnull().any():
    # Remove rows with missing Macro-F1 values
    df = df.dropna(subset=['Macro-F1'])
    missing_skipped = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
else:
    missing_skipped = 0
# Remove duplicate rows
original_shape = df.shape[0]
df = df.drop_duplicates()
dup_removed = original_shape - df.shape[0]
# Group by Method and calculate mean and count of Macro-F1
method_stats = df.groupby('Method')['Macro-F1'].agg(['mean', 'count']).reset_index()
# Filter out methods with less than 2 samples
valid_methods = method_stats[method_stats['count'] >= 2]
insufficient_n_methods = list(set(method_stats['Method']) - set(valid_methods['Method']))
# Calculate method scores and standard deviations
method_scores = valid_methods.set_index('Method')['mean'].to_dict()
method_stds = valid_methods.set_index('Method').apply(lambda x: np.std(x, ddof=1), axis=1).to_dict()
# Find the method with the highest mean score
best_method = max(method_scores, key=lambda k: (method_scores[k], k))
# Find tied methods
mean_values = list(method_scores.values())
tied_methods = [k for k, v in method_scores.items() if v == method_scores[best_method]]
# Sort methods by mean score descending, then alphabetically
sorted_methods = sorted(tied_methods, key=lambda x: (-method_scores[x], x))
ranking = sorted_methods
# Calculate pairwise differences
pairwise_diffs = {}
for i in range(len(sorted_methods)):
    for j in range(i + 1, len(sorted_methods)):
        diff = abs(method_scores[sorted_methods[i]] - method_scores[sorted_methods[j]])
        pair_key = '|'.join(sorted([sorted_methods[i], sorted_methods[j]], reverse=True))
        pairwise_diffs[pair_key] = diff
# Find the maximum difference pair
if pairwise_diffs:
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
else:
    max_diff_pair = None
    max_diff = None
print(f'method_scores: {method_scores}')
print(f'method_stds: {method_stds}')
print(f'best_method: {best_method}')
print(f'tied_methods: {tied_methods}')
print(f'ranking: {ranking}')
print(f'pairwise_diffs: {pairwise_diffs}')
print(f'max_diff_pair: {max_diff_pair}')
print(f'max_diff: {max_diff}')
print(f'dup_removed: {dup_removed}')
print(f'missing_skipped: {missing_skipped}')
print(f'insufficient_n_methods: {insufficient_n_methods}')
