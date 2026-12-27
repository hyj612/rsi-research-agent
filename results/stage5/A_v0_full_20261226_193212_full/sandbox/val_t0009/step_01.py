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
    print('{"status": "invalid_data", "issue": "missing_column:Macro-F1"}')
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
    
    # Find methods with insufficient samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    
    # Calculate pairwise differences
    methods = list(method_scores.keys())
    pairwise_diffs = {}
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            diff = abs(method_scores[methods[i]] - method_scores[methods[j]])
            key = '|'.join(sorted([methods[i], methods[j]]))
            pairwise_diffs[key] = round(diff, 6)
    
    # Find the pair with maximum difference
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    
    # Determine the best method
    best_method = min(method_scores, key=lambda k: (method_scores[k], k))
    best_mean = method_scores[best_method]
    tied_methods = [k for k, v in method_scores.items() if v == best_mean]
    
    # Ranking methods by their mean scores
    ranking = sorted(method_scores, key=lambda x: (-method_scores[x], x))
    
    # Per-method details
    per_method = {}
    for method in method_scores.keys():
        seeds = df[df['Method'] == method]['Seed'].unique()
        best_seed = seeds[np.argmax(df[(df['Method'] == method)]['Macro-F1'])]
        worst_seed = seeds[np.argmin(df[(df['Method'] == method)]['Macro-F1'])]
        seed_range = max(df[(df['Method'] == method)]['Macro-F1']) - min(df[(df['Method'] == method)]['Macro-F1'])
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    
    # Print results for verification
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('best_method:', best_method)
    print('best_mean:', best_mean)
    print('tied_methods:', tied_methods)
    print('ranking:', ranking)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('per_method:', per_method)
    print('pairwise_diffs:', pairwise_diffs)
    print('max_diff_pair:', max_diff_pair)
    print('max_diff:', max_diff)
    print('dup_removed:', dup_removed)
    print('missing_skipped:', missing_skipped)
