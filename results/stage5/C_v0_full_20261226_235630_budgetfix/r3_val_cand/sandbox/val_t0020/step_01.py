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
    print('status: invalid_data')
    print('issue: missing_column:Macro-F1')
else:
    # Initialize variables for tracking
    dup_removed = 0
    missing_skipped = 0
    method_scores = {}
    method_stds = {}
    per_method = {}
    insufficient_n_methods = []
    # Group by Method and Seed to remove duplicates
    df = df.drop_duplicates()
    # Remove rows with missing Macro-F1 values
    df = df.dropna(subset=['Macro-F1'])
    # Count missing skipped due to NaN
    missing_skipped = len(df[df['Macro-F1'].isna()])
    # Group by Method and calculate mean and std
    grouped = df.groupby('Method')['Macro-F1']
    for method, group in grouped:
        values = group.values
        if len(values) < 2:
            insufficient_n_methods.append(method)
            continue
        mean = np.mean(values)
        std = np.std(values, ddof=1)
        method_scores[method] = round(mean, 6)
        method_stds[method] = round(std, 6)
        best_seed = df.loc[group.idxmax(), 'Seed']
        worst_seed = df.loc[group.idxmin(), 'Seed']
        seed_range = max(values) - min(values)
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    # Sort methods by mean score descending, then alphabetically
    sorted_methods = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
    # Determine the best method
    best_method = sorted_methods[0]
    # Find tied methods
    tied_methods = [m for m in sorted_methods if method_scores[m] == method_scores[best_method]]
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_method: {best_method}')
    print(f'tied_methods: {tied_methods}')
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: {missing_skipped}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
