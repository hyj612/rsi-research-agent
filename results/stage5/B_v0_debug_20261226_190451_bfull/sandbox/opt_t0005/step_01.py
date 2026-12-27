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
else:
    # Remove duplicates and rows with missing Macro-F1 values
    df_cleaned = df.drop_duplicates().dropna(subset=['Macro-F1'])
    dup_removed = len(df) - len(df_cleaned)
    missing_skipped = 0
    # Group by Method and calculate statistics
    grouped = df_cleaned.groupby('Method')
    method_stats = {}
    insufficient_n_methods = []
    for method, group in grouped:
        macro_f1_values = group['Macro-F1'].values
        if len(macro_f1_values) < 2:
            insufficient_n_methods.append(method)
            continue
        mean = np.mean(macro_f1_values)
        std = np.std(macro_f1_values, ddof=1)
        best_seed = group.loc[group['Macro-F1'].idxmax(), 'Seed']
        worst_seed = group.loc[group['Macro-F1'].idxmin(), 'Seed']
        seed_range = max(macro_f1_values) - min(macro_f1_values)
        method_stats[method] = {'mean': round(mean, 6), 'std': round(std, 6), 'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    # Determine the most stable method based on standard deviation
    most_stable_method = min(method_stats, key=lambda x: (method_stats[x]['std'], x))
    # Sort methods by mean score
    sorted_methods = sorted(method_stats, key=lambda x: (-method_stats[x]['mean'], x))
    # Find tied methods
    tied_methods = [sorted_methods[0]]
    for i in range(1, len(sorted_methods)):
        if method_stats[sorted_methods[i]]['mean'] == method_stats[tied_methods[0]]['mean']:
            tied_methods.append(sorted_methods[i])
        else:
            break
    # Prepare the final answer
    per_method = {method: {'best_seed': method_stats[method]['best_seed'], 'worst_seed': method_stats[method]['worst_seed'], 'seed_range': method_stats[method]['seed_range']} for method in method_stats}
    method_scores = {method: method_stats[method]['mean'] for method in method_stats}
    method_stds = {method: method_stats[method]['std'] for method in method_stats}
    best_mean = method_stats[tied_methods[0]]['mean']
    print(f'per_method: {per_method}')
    print(f'most_stable_method: {most_stable_method}')
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_mean: {best_mean}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: {missing_skipped}')
