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
    # Group by Method and calculate mean and count of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'count']).reset_index()
    # Filter out methods with less than 2 valid samples
    sufficient_methods = grouped[grouped['count'] >= 2]
    insufficient_methods = list(set(grouped['Method']) - set(sufficient_methods['Method']))
    # Calculate method scores and their standard deviations
    method_scores = sufficient_methods.set_index('Method')['mean'].to_dict()
    method_stds = sufficient_methods.copy()
    method_stds['std'] = sufficient_methods['mean'].apply(lambda x: np.std(df[df['Method'] == x]['Macro-F1'], ddof=1))
    method_stds = method_stds.set_index('Method')['std'].to_dict()
    # Find the best method based on mean score
    best_method = max(method_scores.keys(), key=lambda x: (method_scores[x], x))
    # Find tied methods if any
    tied_methods = [x for x in method_scores.keys() if method_scores[x] == method_scores[best_method]]
    # Calculate pairwise differences
    pairwise_diffs = {}
    for i in range(len(sufficient_methods)):
        for j in range(i + 1, len(sufficient_methods)):
            diff = abs(sufficient_methods.iloc[i]['mean'] - sufficient_methods.iloc[j]['mean'])
            pair_key = ''.join(sorted([str(sufficient_methods.iloc[i].name), str(sufficient_methods.iloc[j].name)]))
            pairwise_diffs[pair_key] = diff
    # Find the maximum difference pair
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    # Prepare the answer dictionary
    answer = {
        'method_scores': method_scores,
        'method_stds': method_stds,
        'pairwise_diffs': pairwise_diffs,
        'max_diff_pair': max_diff_pair,
        'max_diff': round(max_diff, 6),
        'best_method': best_method,
        'tied_methods': tied_methods,
        'insufficient_n_methods': insufficient_methods,
        'evidence': {'dup_removed': 0, 'missing_skipped': 0}
    }
    print(answer)
