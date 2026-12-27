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
df.drop_duplicates(inplace=False)
dup_removed = original_len - len(df)
# Filter out rows with missing Macro-F1 values
missing_filtered_df = df.dropna(subset=['Macro-F1'])
missing_skipped = len(df) - len(missing_filtered_df)
# Group by Method and calculate mean and std of Macro-F1
method_stats = missing_filtered_df.groupby('Method')['Macro-F1'].agg(['mean', 'std']).reset_index()
method_stats.columns = ['Method', 'mean', 'std']
# Round the mean and std to 6 decimal places
method_stats['mean'] = method_stats['mean'].round(6)
method_stats['std'] = method_stats['std'].round(6)
# Sort methods by mean in descending order, then alphabetically if means are equal
sorted_methods = method_stats.sort_values(by=['mean', 'Method'], ascending=[False, True])
# Determine the best method and its mean score
best_method = sorted_methods.iloc[0]['Method']
best_mean = sorted_methods.iloc[0]['mean']
# Find tied methods (if any)
tied_methods = [method for method, group in sorted_methods.groupby('mean') if group['mean'].iloc[0] == best_mean]
# Calculate gaps between the best method and others
other_methods = sorted_methods[sorted_methods['Method'] != best_method]
gaps = other_methods['mean'] - best_mean
mean_gap = gaps.mean().round(6) if not other_methods.empty else None
# Identify methods with insufficient samples
insufficient_n_methods = list(missing_filtered_df.groupby('Method').filter(lambda x: len(x) < 2).Method.unique())
# Prepare per-method details
method_scores = dict(zip(sorted_methods.Method, sorted_methods['mean']))
method_stds = dict(zip(sorted_methods.Method, sorted_methods['std']))
per_method_details = {method: {'best_seed': missing_filtered_df[missing_filtered_df.Method == method].sort_values(by='Macro-F1', ascending=False)['Seed'].iloc[0], 'worst_seed': missing_filtered_df[missing_filtered_df.Method == method].sort_values(by='Macro-F1', ascending=True)['Seed'].iloc[0], 'seed_range': missing_filtered_df[missing_filtered_df.Method == method]['Seed'].max() - missing_filtered_df[missing_filtered_df.Method == method]['Seed'].min()} for method in sorted_methods.Method}
print(f'best_method: {best_method}, mean_gap: {mean_gap}, has_tie: {len(tied_methods) > 1 or (len(tied_methods) == 1 and tied_methods[0] != best_method)}, dup_removed: {dup_removed}, missing_skipped: {missing_skipped}, method_scores: {method_scores}, best_mean: {best_mean}, tied_methods: {tied_methods}, insufficient_n_methods: {insufficient_n_methods}, per_method_details: {per_method_details}')
