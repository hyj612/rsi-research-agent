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
    print('{'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'}')
else:
    # Remove duplicates and missing values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    dup_removed = df.shape[0] - len(df)
    df.reset_index(drop=True, inplace=True)
    # Group by Method to calculate means and standard deviations
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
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
    best_method = min(method_scores, key=lambda k: (method_scores[k], k))
    # Ranking methods by their mean scores
    ranking = sorted(method_scores, key=lambda x: (-method_scores[x], x))
    # Identify tied methods
    tied_methods = [ranking[0]]
    for method in ranking[1:]:
        if method_scores[method] == method_scores[tied_methods[0]]:
            tied_methods.append(method)
        else:
            break
    # Insufficient sample size methods
    insufficient_n_methods = []
    for method in methods:
        if df[df['Method'] == method].shape[0] < 2:
            insufficient_n_methods.append(method)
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
