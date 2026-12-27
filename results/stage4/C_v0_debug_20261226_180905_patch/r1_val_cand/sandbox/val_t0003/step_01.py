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
# Check for missing or duplicate rows
missing_rows = df['Macro-F1'].isna().sum()
duplicate_rows = df.duplicated(subset=['Method', 'Seed', 'Macro-F1']).sum()
print(f'Missing rows due to NaN in Macro-F1: {missing_rows}')
print(f'Duplicate rows removed: {duplicate_rows}')
# Remove duplicates and rows with missing Macro-F1 values
filtered_df = df.drop_duplicates(subset=['Method', 'Seed', 'Macro-F1']).dropna(subset=['Macro-F1'])
# Group by Method and calculate mean Macro-F1
method_scores = filtered_df.groupby('Method')['Macro-F1'].mean().to_dict()
sorted_methods = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
best_method = sorted_methods[0]
best_mean = method_scores[best_method]
tied_methods = [m for m in sorted_methods if method_scores[m] == best_mean]
insufficient_n_methods = []
for method in set(df['Method']):
    if len(filtered_df[filtered_df['Method'] == method]) < 2:
        insufficient_n_methods.append(method)
# Calculate pairwise differences
pairwise_diffs = {}
for i, method1 in enumerate(sorted_methods):
    for j, method2 in enumerate(sorted_methods):
        if i < j:
            diff = abs(method_scores[method1] - method_scores[method2])
            key = '|'.join(sorted([method1, method2]))
            pairwise_diffs[key] = diff
max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
max_diff = pairwise_diffs[max_diff_pair]
evidence = {'dup_removed': duplicate_rows, 'missing_skipped': missing_rows}
answer = {
    'method_scores': method_scores,
    'pairwise_diffs': pairwise_diffs,
    'max_diff_pair': max_diff_pair,
    'max_diff': max_diff,
    'evidence': evidence,
    'best_mean': best_mean,
    'tied_methods': tied_methods,
    'insufficient_n_methods': insufficient_n_methods
}
print(answer)
