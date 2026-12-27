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
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate mean and count of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'count'])
    # Filter out methods with less than 2 samples
    sufficient_n_methods = grouped[grouped['count'] >= 2].index.tolist()
    insufficient_n_methods = list(set(grouped.index) - set(sufficient_n_methods))
    # Calculate method scores and standard deviations
    method_scores = {method: round(grouped.loc[method]['mean'], 6) for method in sufficient_n_methods}
    method_stds = {method: round(np.std(df[df['Method'] == method]['Macro-F1'], ddof=1), 6) for method in sufficient_n_methods}
    # Find the best method based on mean score
    best_method = min(sufficient_n_methods, key=lambda x: (-method_scores[x], x))
    # Calculate pairwise differences
    pairwise_diffs = {}
    for i in range(len(sufficient_n_methods)):
        for j in range(i + 1, len(sufficient_n_methods)):
            diff = abs(method_scores[sufficient_n_methods[i]] - method_scores[sufficient_n_methods[j]])
            pair_key = '|'.join(sorted([sufficient_n_methods[i], sufficient_n_methods[j]]))
            pairwise_diffs[pair_key] = round(diff, 6)
    # Find the maximum difference pair
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    # Determine tied methods
    tied_methods = [method for method in sufficient_n_methods if method_scores[method] == method_scores[best_method]]
    # Calculate per-method seed ranges
    per_method = {}
    for method in sufficient_n_methods:
        seeds = df[df['Method'] == method]['Seed'].unique()
        best_seed = seeds[np.argmax(df[df['Method'] == method]['Macro-F1'])]
        worst_seed = seeds[np.argmin(df[df['Method'] == method]['Macro-F1'])]
        seed_range = max(df[df['Method'] == method]['Macro-F1']) - min(df[df['Method'] == method]['Macro-F1'])
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    # Print results for verification
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('best_method:', best_method)
    print('tied_methods:', tied_methods)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('per_method:', per_method)
    print('pairwise_diffs:', pairwise_diffs)
    print('max_diff_pair:', max_diff_pair)
    print('max_diff:', max_diff)
