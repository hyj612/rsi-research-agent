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
        method_stats[name] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
        method_stats[name]['mean'] = round(mean, 6)
        method_stats[name]['std'] = round(std, 6)
    # Determine the most stable method based on standard deviation
    most_stable_method = min(method_stats.keys(), key=lambda x: (method_stats[x]['std'], x))
    # Sort methods by mean score
    sorted_methods = sorted(method_stats.keys(), key=lambda x: (-method_stats[x]['mean'], x))
    # Extract required fields
    per_method = {name: method_stats[name] for name in method_stats}
    method_scores = {name: method_stats[name]['mean'] for name in method_stats}
    method_stds = {name: method_stats[name]['std'] for name in method_stats}
    best_mean = method_stats[most_stable_method]['mean']
    tied_methods = [name for name in sorted_methods if method_stats[name]['mean'] == method_stats[sorted_methods[0]]['mean']]
    # Print results for verification
    print('per_method:', per_method)
    print('most_stable_method:', most_stable_method)
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('best_mean:', best_mean)
    print('tied_methods:', tied_methods)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('dup_removed:', dup_removed)
    print('missing_skipped:', missing_skipped)
