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
    # Remove duplicates and handle missing values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    dup_removed = df.shape[0] - len(df)
    df.reset_index(drop=True, inplace=True)
    missing_skipped = 0
    methods = df['Method'].unique()
    method_scores = {}
    method_stds = {}
    per_method = {}
    insufficient_n_methods = []
    for method in methods:
        method_df = df[df['Method'] == method]
        if method_df.shape[0] < 2:
            insufficient_n_methods.append(method)
            continue
        macro_f1_values = method_df['Macro-F1'].values
        method_scores[method] = round(np.mean(macro_f1_values), 6)
        method_stds[method] = round(np.std(macro_f1_values, ddof=1), 6)
        seed_values = method_df['Seed'].values
        best_seed = seed_values[np.argmax(macro_f1_values)]
        worst_seed = seed_values[np.argmin(macro_f1_values)]
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(max(seed_values) - min(seed_values), 6)}
    # Calculate pairwise differences
    pairwise_diffs = {}
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            diff = abs(method_scores[methods[i]] - method_scores[methods[j]])
            key = '|'.join(sorted([methods[i], methods[j]]))
            pairwise_diffs[key] = round(diff, 6)
    # Find the maximum difference pair
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    # Determine the best method
    best_mean = max(method_scores.values())
    tied_methods = [method for method, score in method_scores.items() if score == best_mean]
    best_method = min(tied_methods)
    # Ranking
    ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'per_method: {per_method}')
    print(f'ranking: {ranking}')
    print(f'best_method: {best_method}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: {missing_skipped}')
    print(f'max_diff_pair: {max_diff_pair}')
    print(f'max_diff: {max_diff}')
