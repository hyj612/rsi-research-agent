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
    # Remove duplicates and handle missing values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    dup_removed = df.shape[0] - len(df)
    missing_skipped = df[df['Macro-F1'].isnull()].shape[0]
    
    # Group by Method and calculate mean and std for each method
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    
    # Find the best method based on mean score
    best_method = min(method_scores, key=lambda k: (method_scores[k], k))
    best_mean = method_scores[best_method]
    
    # Identify tied methods
    tied_methods = [m for m in method_scores.keys() if method_scores[m] == best_mean]
    
    # Insufficient sample size methods
    insufficient_n_methods = [m for m in set(df['Method']) if df[df['Method'] == m].shape[0] < 2]
    
    # Pairwise differences
    pairwise_diffs = {}
    for i, method1 in enumerate(method_scores.keys()):
        for j, method2 in enumerate(method_scores.keys()):
            if i < j:
                diff = abs(method_scores[method1] - method_scores[method2])
                pairwise_diffs[f'{method1}|{method2}'] = diff
    
    # Max difference pair
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_method: {best_method}')
    print(f'best_mean: {best_mean}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'pairwise_diffs: {pairwise_diffs}')
    print(f'max_diff_pair: {max_diff_pair}')
    print(f'max_diff: {max_diff}')
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: {missing_skipped}')
