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
    print({'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'})
else:
    # Remove duplicates and handle missing values
    df = df.drop_duplicates()
    df = df.dropna(subset=['Macro-F1'])
    removed_dup = df.shape[0] - len(df)
    skipped_missing = df[df['Macro-F1'].isnull()].shape[0]
    # Group by Method and calculate mean and std for each method
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    # Find methods with less than 2 valid samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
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
    best_mean = max(method_scores.values())
    tied_methods = [m for m, score in method_scores.items() if round(score, 6) == best_mean]
    if tied_methods:
        best_method = min(tied_methods)
    else:
        best_method = None
    # Prepare the answer
    answer = {
        'method_scores': method_scores,
        'method_stds': method_stds,
        'pairwise_diffs': pairwise_diffs,
        'max_diff_pair': max_diff_pair,
        'max_diff': max_diff,
        'best_method': best_method,
        'ranking': sorted(method_scores, key=lambda x: (-method_scores[x], x)),
        'tied_methods': tied_methods,
        'insufficient_n_methods': insufficient_n_methods,
        'evidence': {'dup_removed': removed_dup, 'missing_skipped': skipped_missing}
    }
    print(answer)
