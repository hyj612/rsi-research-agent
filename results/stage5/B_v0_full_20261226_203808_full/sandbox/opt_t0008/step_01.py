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
# Check if the necessary column 'Macro-F1' exists
if 'Macro-F1' not in df.columns:
    print('status: invalid_data, issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    original_shape = df.shape[0]
    df.drop_duplicates(inplace=True)
    dup_removed = original_shape - df.shape[0]
    # Skip rows with missing Macro-F1 values
    df = df.dropna(subset=['Macro-F1'])
    missing_skipped = original_shape - df.shape[0] + dup_removed
    # Calculate means and standard deviations
    method_stats = df.groupby('Method')['Macro-F1'].agg(['mean', 'std', lambda x: x.max() - x.min()])
    method_stats.columns = ['mean', 'std', 'range']
    method_stds = method_stats['std'].to_dict()
    method_scores = method_stats['mean'].to_dict()
    method_ranges = method_stats['range'].to_dict()
    # Find the method with the lowest standard deviation
    most_stable_method = min(method_stds.keys(), key=lambda x: (method_stds[x], x))
    best_mean = round(method_scores[most_stable_method], 6)
    tied_methods = [m for m in method_scores.keys() if round(method_scores[m], 6) == best_mean]
    insufficient_n_methods = [m for m in df['Method'].unique() if df[df['Method'] == m].shape[0] < 2]
    # Prepare per-method details
    per_method_details = {}
    for method in method_scores.keys():
        best_seed = df[(df['Method'] == method) & (df['Macro-F1'] == df[df['Method'] == method]['Macro-F1'].max())]['Seed'].values[0]
        worst_seed = df[(df['Method'] == method) & (df['Macro-F1'] == df[df['Method'] == method]['Macro-F1'].min())]['Seed'].values[0]
        seed_range = max(df[df['Method'] == method]['Seed']) - min(df[df['Method'] == method]['Seed'])
        per_method_details[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': float(seed_range)}
    # Print results for verification
    print(f'method_stds: {method_stds}')
    print(f'most_stable_method: {most_stable_method}')
    print(f'evidence: {{"dup_removed": {dup_removed}, "missing_skipped": {missing_skipped}}}')
    print(f'method_scores: {method_scores}')
    print(f'best_mean: {best_mean}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'per_method_details: {per_method_details}')
    print(f'method_ranges: {method_ranges}')
