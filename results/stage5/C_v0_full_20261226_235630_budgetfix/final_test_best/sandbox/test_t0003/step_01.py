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
    # Count removed duplicates and skipped due to missing Macro-F1
    dup_removed = df.shape[0] - df.dropna(subset=['Macro-F1']).drop_duplicates().shape[0]
    missing_skipped = df[df['Macro-F1'].isnull()].shape[0]
    # Group by Method and calculate mean and std for each method
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    # Find the best method based on mean score
    best_method = min(method_scores.keys(), key=lambda x: (method_scores[x], x))
    # Identify tied methods
    tied_methods = [m for m in method_scores.keys() if method_scores[m] == method_scores[best_method]]
    # Insufficient sample size methods
    insufficient_n_methods = [m for m in method_scores.keys() if df[df['Method'] == m].shape[0] < 2]
    # Calculate pairwise differences
    pairwise_diffs = {}
    for i, method1 in enumerate(method_scores.keys()):
        for j, method2 in list(enumerate(method_scores.keys()))[i+1:]:
            diff = abs(method_scores[method1] - method_scores[method2])
            pair_key = '|'.join(sorted([method1, method2]))
            pairwise_diffs[pair_key] = diff
    # Find the maximum difference pair
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    # Print results for verification
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('best_method:', best_method)
    print('tied_methods:', tied_methods)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('pairwise_diffs:', pairwise_diffs)
    print('max_diff_pair:', max_diff_pair)
    print('max_diff:', max_diff)
    print('dup_removed:', dup_removed)
    print('missing_skipped:', missing_skipped)
