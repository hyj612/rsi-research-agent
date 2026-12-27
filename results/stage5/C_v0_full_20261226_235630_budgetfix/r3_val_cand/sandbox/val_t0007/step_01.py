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
elif df['Macro-F1'].isna().any():
    # Remove rows with missing Macro-F1 values
    df = df.dropna(subset=['Macro-F1'])
    missing_skipped = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
else:
    missing_skipped = 0
# Remove duplicate rows
original_shape = df.shape[0]
df = df.drop_duplicates()
dup_removed = original_shape - df.shape[0]
# Group by Method and calculate mean and std for each method
method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
method_stds = df.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
# Find the best method based on mean score
best_method = min(method_scores.keys(), key=lambda x: (-method_scores[x], x))
tied_methods = [method for method in method_scores.keys() if method_scores[method] == method_scores[best_method]]
insufficient_n_methods = [method for method, count in df['Method'].value_counts().items() if count < 2]
# Calculate per-method statistics
per_method = {}
for method in method_scores.keys():
    if method not in insufficient_n_methods:
        seeds = df[df['Method'] == method]['Seed'].tolist()
        best_seed = seeds[np.argmax(df[df['Method'] == method]['Macro-F1'])]
        worst_seed = seeds[np.argmin(df[df['Method'] == method]['Macro-F1'])]
        seed_range = max(df[df['Method'] == method]['Macro-F1']) - min(df[df['Method'] == method]['Macro-F1'])
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
# Sort methods by mean score (descending) and then alphabetically
sorted_methods = sorted(method_scores.items(), key=lambda x: (-x[1], x[0]))
ranking = [method[0] for method in sorted_methods]
best_mean = method_scores[best_method]
print(f'method_scores: {method_scores}')
print(f'method_stds: {method_stds}')
print(f'ranking: {ranking}')
print(f'best_method: {best_method}')
print(f'tied_methods: {tied_methods}')
print(f'insufficient_n_methods: {insufficient_n_methods}')
print(f'evidence: {{"dup_removed": {dup_removed}, "missing_skipped": {missing_skipped}}}')
