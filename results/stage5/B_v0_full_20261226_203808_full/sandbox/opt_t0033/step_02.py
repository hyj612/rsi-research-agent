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
from itertools import combinations
# Check if the necessary column exists
if 'Macro-F1' not in df.columns:
    print('status: invalid_data')
    print('issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate mean Macro-F1
    method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
    # Calculate standard deviation for each method
    method_stds = df.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
    # Find methods with insufficient samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Calculate pairwise differences
    pairwise_diffs = {}
    for i, (m1, m2) in enumerate([(x[0], x[1]) for x in list(combinations(method_scores.keys(), 2))]):
        diff = abs(method_scores[m1] - method_scores[m2])
        pairwise_diffs[f'{m1}|{m2}'] = diff
    # Find the maximum difference pair
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    # Determine the best method
    best_method = min([k for k, v in method_scores.items() if v == max(method_scores.values())])
    # Find tied methods
    tied_methods = [k for k, v in method_scores.items() if v == method_scores[best_method]]
    # Sort methods by their mean scores
    sorted_methods = sorted(method_scores, key=lambda x: (-method_scores[x], x))
    # Prepare the answer
    answer = {
        'method_scores': method_scores,
        'method_stds': method_stds,
        'best_mean': round(max(method_scores.values()), 6),
        'best_method': best_method,
        'tied_methods': tied_methods,
        'ranking': sorted_methods,
        'insufficient_n_methods': insufficient_n_methods,
        'evidence': {'dup_removed': df.shape[0] - df.drop_duplicates().shape[0], 'missing_skipped': df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]},
        'pairwise_diffs': pairwise_diffs,
        'max_diff_pair': max_diff_pair,
        'max_diff': round(max_diff, 6)
    }
    print(answer)
