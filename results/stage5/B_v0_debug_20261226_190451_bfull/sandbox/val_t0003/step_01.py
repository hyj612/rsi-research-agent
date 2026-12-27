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
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    # Group by Method and calculate mean and count of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'count'])
    # Filter out methods with less than 2 samples
    sufficient_n_methods = grouped[grouped['count'] >= 2].index.tolist()
    insufficient_n_methods = list(set(grouped.index) - set(sufficient_n_methods))
    # Calculate method scores and standard deviations
    method_scores = grouped.loc[sufficient_n_methods]['mean'].to_dict()
    method_stds = {method: np.std(df[df['Method'] == method]['Macro-F1'], ddof=1) for method in sufficient_n_methods}
    # Find the best method based on mean score
    best_method = min(sufficient_n_methods, key=lambda x: (-method_scores[x], x))
    best_mean = method_scores[best_method]
    # Calculate pairwise differences
    pairwise_diffs = {}
    for i in range(len(sufficient_n_methods)):
        for j in range(i + 1, len(sufficient_n_methods)):
            diff = abs(method_scores[sufficient_n_methods[i]] - method_scores[sufficient_n_methods[j]])
            pair_key = '|'.join(sorted([sufficient_n_methods[i], sufficient_n_methods[j]]))
            pairwise_diffs[pair_key] = diff
    # Find the maximum difference pair
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    # Determine tied methods
    tied_methods = [method for method in sufficient_n_methods if method_scores[method] == best_mean]
    # Print results for verification
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('best_method:', best_method)
    print('best_mean:', best_mean)
    print('tied_methods:', tied_methods)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('pairwise_diffs:', pairwise_diffs)
    print('max_diff_pair:', max_diff_pair)
    print('max_diff:', max_diff)
    print('dup_removed:', dup_removed)
    print('missing_skipped:', missing_skipped)
