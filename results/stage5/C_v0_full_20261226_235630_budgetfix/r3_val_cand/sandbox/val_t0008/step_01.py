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
    print('status: invalid_data, issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and Seed to calculate means and stds
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].mean().reset_index()
    # Calculate per-method means and stds
    method_means = grouped.groupby('Method')['Macro-F1'].mean().to_dict()
    method_stds = grouped.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
    # Find the method with the highest mean
    best_method = min([k for k, v in method_means.items() if v == max(method_means.values())])
    # Methods with insufficient samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Methods with tied highest mean
    tied_methods = [k for k, v in method_means.items() if v == max(method_means.values())]
    # Per-method seed ranges
    per_method = {}
    for method in method_means.keys():
        seeds = grouped[grouped['Method'] == method]['Seed'].unique()
        best_seed = seeds[np.argmax(grouped[grouped['Method'] == method]['Macro-F1'])]
        worst_seed = seeds[np.argmin(grouped[grouped['Method'] == method]['Macro-F1'])]
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': max(grouped[grouped['Method'] == method]['Macro-F1']) - min(grouped[grouped['Method'] == method]['Macro-F1'])}
    # Print results for verification
    print(f'method_stds: {method_stds}')
    print(f'most_stable_method: {best_method}')
    print(f'evidence: {{"dup_removed": {len(df) - len(grouped)}, "missing_skipped": {len(df[df.isnull().any(axis=1)])}}}')
    print(f'method_scores: {method_means}')
    print(f'best_mean: {max(method_means.values())}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'per_method: {per_method}')
