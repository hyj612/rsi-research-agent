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
original_len = len(df)
df = df.drop_duplicates()
dup_removed = original_len - len(df)
# Skip rows with missing Macro-F1 values
valid_df = df.dropna(subset=['Macro-F1'])
missing_skipped = len(df) - len(valid_df)
# Group by Method and calculate mean and std of Macro-F1
method_stats = valid_df.groupby('Method')['Macro-F1'].agg(['mean', 'std']).reset_index()
method_stats.columns = ['Method', 'mean', 'std']
# Find the best method based on mean Macro-F1
best_method = method_stats.sort_values(by=['mean', 'Method'], ascending=[False, True]).iloc[0]['Method']
# Methods with insufficient samples
insufficient_n_methods = df['Method'].unique()[np.sum(df['Method'].values[:, None] == method_stats['Method'].values, axis=0) < 2]
insufficient_n_methods = list(insufficient_n_methods)
# Methods tied for the best score
best_mean = round(method_stats[method_stats['Method'] == best_method]['mean'].iloc[0], 6)
tied_methods = list(method_stats[method_stats['mean'] >= best_mean]['Method'])
tied_methods.sort()
best_method = tied_methods[0]
# Calculate per-method scores
method_scores = valid_df.groupby('Method')['Macro-F1'].mean().round(6).to_dict()
method_stds = valid_df.groupby('Method')['Macro-F1'].std(ddof=1).round(6).to_dict()
per_method = {}
for method in method_scores.keys():
    seeds = valid_df[valid_df['Method'] == method]['Seed'].tolist()
    best_seed = seeds[np.argmax([method_scores[method]] * len(seeds))]
    worst_seed = seeds[np.argmin([method_scores[method]] * len(seeds))]
    seed_range = max(seeds) - min(seeds)
    per_method[method] = {'best_seed': best_seed, 'worst_seed': worst_seed, 'seed_range': seed_range}
print(f'best_method: {best_method}, tied_methods: {tied_methods}, method_scores: {method_scores}, evidence: {{"dup_removed": {dup_removed}, "missing_skipped": {missing_skipped}}}')
