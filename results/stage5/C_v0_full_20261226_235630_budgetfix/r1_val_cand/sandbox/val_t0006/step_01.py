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
df.drop_duplicates(inplace=True)
dup_removed = original_len - len(df)
# Filter out rows with missing Macro-F1 values
missing_filtered_df = df.dropna(subset=['Macro-F1'])
missing_skipped = len(df) - len(missing_filtered_df)
# Group by Method and calculate mean and std of Macro-F1
method_grouped = missing_filtered_df.groupby('Method')['Macro-F1'].agg(['mean', 'std', 'count']).reset_index()
evidence = {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
method_scores = method_grouped.set_index('Method')['mean'].to_dict()
method_stds = method_grouped.set_index('Method')['std'].to_dict()
counts = method_grouped.set_index('Method')['count'].to_dict()
# Find the best method
best_method = min(method_scores.keys(), key=lambda x: (x, -method_scores[x]))
best_mean = method_scores[best_method]
tied_methods = [m for m in method_scores if method_scores[m] == best_mean]
# Calculate gaps between the best method and others
other_methods = [m for m in method_scores if m != best_method]
gaps = [(method_scores[m] - best_mean) for m in other_methods]
mean_gap = np.mean(gaps)
# Check for insufficient samples
insufficient_n_methods = [m for m in counts if counts[m] < 2]
# Ranking methods
ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
# Per-method details
per_method_details = {}
for method in method_scores:
    seeds = missing_filtered_df[missing_filtered_df['Method'] == method]['Seed'].tolist()
    per_method_details[method] = {
        'best_seed': max(seeds),
        'worst_seed': min(seeds),
        'seed_range': max(seeds) - min(seeds)
    }
print(f'best_method: {best_method}, mean_gap: {mean_gap:.6f}, has_tie: {len(tied_methods) > 1}')
