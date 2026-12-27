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
    dup_removed = df.shape[0] - len(df)
    df.reset_index(drop=True, inplace=True)
    missing_skipped = 0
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
        max_val = np.max(macro_f1_values)
        min_val = np.min(macro_f1_values)
        best_seed = group[group['Macro-F1'] == max_val]['Seed'].iloc[0]
        worst_seed = group[group['Macro-F1'] == min_val]['Seed'].iloc[0]
        seed_range = max_val - min_val
        method_stats[name] = {'mean': round(mean, 6), 'std': round(std, 6), 'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    # Determine the most stable method based on standard deviation
    most_stable_method = min(method_stats, key=lambda x: (method_stats[x]['std'], x))
    # Calculate method scores
    method_scores = {name: stats['mean'] for name, stats in method_stats.items()}
    # Sort methods by mean score
    sorted_methods = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
    # Identify tied methods
    tied_methods = [sorted_methods[0]]
    for i in range(1, len(sorted_methods)):
        if method_scores[sorted_methods[i]] == method_scores[tied_methods[0]]:
            tied_methods.append(sorted_methods[i])
        else:
            break
    # Print results for verification
    print(f'method_stats: {method_stats}')
    print(f'most_stable_method: {most_stable_method}')
    print(f'method_scores: {method_scores}')
    print(f'sorted_methods: {sorted_methods}')
    print(f'tied_methods: {tied_methods}')
    print(f'dup_removed: {dup_removed}, missing_skipped: {missing_skipped}, insufficient_n_methods: {insufficient_n_methods}')
