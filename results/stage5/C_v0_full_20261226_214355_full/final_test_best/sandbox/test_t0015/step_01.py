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
    # Remove duplicates and handle missing values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    dup_removed = df.shape[0] - len(df)
    missing_skipped = df[df['Macro-F1'].isnull()].shape[0]
    
    # Group by Method and calculate mean and standard deviation
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    
    # Calculate the best method based on mean score
    best_method = min(method_scores, key=lambda k: (method_scores[k], k))
    best_mean = method_scores[best_method]
    
    # Find methods with insufficient samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    
    # Calculate pairwise differences
    methods = list(method_scores.keys())
    pairwise_diffs = {}
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            diff = abs(method_scores[methods[i]] - method_scores[methods[j]])
            pair_key = '|'.join(sorted([methods[i], methods[j]]))
            pairwise_diffs[pair_key] = diff
    
    # Find the maximum difference pair
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    
    # Determine tied methods
    tied_methods = [m for m in methods if method_scores[m] == best_mean]
    
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_method: {best_method}')
    print(f'best_mean: {best_mean:.6f}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'pairwise_diffs: {pairwise_diffs}')
    print(f'max_diff_pair: {max_diff_pair}')
    print(f'max_diff: {max_diff:.6f}')
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: {missing_skipped}')
