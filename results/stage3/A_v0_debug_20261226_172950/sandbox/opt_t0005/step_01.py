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
    # Remove duplicates and rows with missing Macro-F1 values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method to calculate statistics
    grouped = df.groupby('Method')
    method_stats = {}
    insufficient_n_methods = []
    for name, group in grouped:
        if len(group) < 2:
            insufficient_n_methods.append(name)
            continue
        macro_f1_values = group['Macro-F1'].values
        mean = np.mean(macro_f1_values)
        std = np.std(macro_f1_values, ddof=1)
        best_seed = group.loc[group['Macro-F1'].idxmax(), 'Seed']
        worst_seed = group.loc[group['Macro-F1'].idxmin(), 'Seed']
        seed_range = max(macro_f1_values) - min(macro_f1_values)
        method_stats[name] = {'mean': round(mean, 6), 'std': round(std, 6), 'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    # Determine the most stable method
    most_stable_method = min(method_stats.keys(), key=lambda x: (method_stats[x]['std'], x))
    # Prepare the answer
    per_method = {name: {'best_seed': stats['best_seed'], 'worst_seed': stats['worst_seed'], 'seed_range': stats['seed_range']} for name, stats in method_stats.items()}
    method_scores = {name: stats['mean'] for name, stats in method_stats.items()}
    method_stds = {name: stats['std'] for name, stats in method_stats.items()}
    best_mean = method_stats[most_stable_method]['mean']
    tied_methods = [name for name, stats in method_stats.items() if stats['std'] == method_stats[most_stable_method]['std']]
    # Print results for verification
    print(f'per_method: {per_method}')
    print(f'most_stable_method: {most_stable_method}')
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_mean: {best_mean}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
