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
    print('{\"status\": \"invalid_data\", \"issue\": \"missing_column:Macro-F1\"}')
else:
    # Remove duplicates and missing values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    dup_removed = df.shape[0] - len(df)
    df.reset_index(drop=True, inplace=True)
    # Group by Method and calculate mean Macro-F1
    method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Calculate pairwise differences
    methods = list(method_scores.keys())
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
    best_method = min(method_scores, key=lambda k: (-method_scores[k], k))
    # Calculate standard deviations
    method_stds = {m: round(df[df['Method'] == m]['Macro-F1'].std(ddof=1), 6) for m in method_scores}
    # Calculate per-method seed ranges
    per_method = {m: {'best_seed': df[df['Method'] == m]['Macro-F1'].idxmax(), 'worst_seed': df[df['Method'] == m]['Macro-F1'].idxmin(), 'seed_range': round(df[df['Method'] == m]['Macro-F1'].max() - df[df['Method'] == m]['Macro-F1'].min(), 6)} for m in method_scores}
    # Identify tied methods
    tied_methods = [k for k, v in method_scores.items() if v == method_scores[best_method]]
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'pairwise_diffs: {pairwise_diffs}')
    print(f'max_diff_pair: {max_diff_pair}')
    print(f'max_diff: {max_diff}')
    print(f'best_method: {best_method}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: 0')
    print(f'evidence: {{\"dup_removed\": {dup_removed}, \"missing_skipped\": 0}}')
