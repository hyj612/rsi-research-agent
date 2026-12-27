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
    removed_rows = df.shape[0] - df.drop_duplicates().shape[0]
    skipped_rows = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
    # Group by Method and calculate mean and standard deviation
    method_scores = df.groupby('Method')['Macro-F1'].mean().round(6).to_dict()
    method_stds = df.groupby('Method')['Macro-F1'].std(ddof=1).round(6).to_dict()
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
    ranking = sorted(method_scores.items(), key=lambda x: (-x[1], x[0]))
    # Identify tied methods
    tied_methods = [k for k, v in method_scores.items() if v == method_scores[ranking[0][0]]]
    # Insufficient sample size methods
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Print results for verification
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('pairwise_diffs:', pairwise_diffs)
    print('max_diff_pair:', max_diff_pair)
    print('max_diff:', max_diff)
    print('best_method:', best_method)
    print('ranking:', ranking)
    print('tied_methods:', tied_methods)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('evidence:', {'dup_removed': removed_rows, 'missing_skipped': skipped_rows})
