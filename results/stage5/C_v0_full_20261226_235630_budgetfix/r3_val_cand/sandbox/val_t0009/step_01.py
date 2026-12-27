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
    print('status: invalid_data, issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate mean and count of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'count'])
    # Filter out methods with less than 2 valid samples
    sufficient_methods = grouped[grouped['count'] >= 2].copy()
    # Calculate standard deviation for each method
    sufficient_methods['std'] = df[df['Method'].isin(sufficient_methods.index)].groupby('Method')['Macro-F1'].std(ddof=1)
    # Find the best method based on mean Macro-F1
    best_method = sufficient_methods['mean'].idxmax()
    # Find tied methods if any
    tied_methods = [method for method in sufficient_methods[sufficient_methods['mean'] == sufficient_methods['mean'].max()].index]
    # Methods with less than 2 valid samples
    insufficient_n_methods = list(set(df['Method'].unique()) - set(sufficient_methods.index))
    # Calculate pairwise differences
    pairwise_diffs = {}
    for i in range(len(sufficient_methods.index)):
        for j in range(i + 1, len(sufficient_methods.index)):
            method_i = sufficient_methods.index[i]
            method_j = sufficient_methods.index[j]
            diff = abs(sufficient_methods.loc[method_i, 'mean'] - sufficient_methods.loc[method_j, 'mean'])
            key = '|'.join(sorted([method_i, method_j]))
            pairwise_diffs[key] = round(diff, 6)
    # Find the maximum difference pair
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    # Prepare the answer dictionary
    answer = {
        'method_scores': dict(zip(sufficient_methods.index, sufficient_methods['mean'].round(6))),
        'method_stds': dict(zip(sufficient_methods.index, sufficient_methods['std'].round(6))),
        'best_mean': round(sufficient_methods.loc[best_method, 'mean'], 6),
        'best_method': best_method,
        'tied_methods': sorted(tied_methods),
        'insufficient_n_methods': insufficient_n_methods,
        'ranking': sorted(sufficient_methods.index, key=lambda x: (-sufficient_methods.loc[x, 'mean'], x)),
        'pairwise_diffs': pairwise_diffs,
        'max_diff_pair': max_diff_pair,
        'max_diff': max_diff,
        'evidence': {'dup_removed': df.duplicated().sum(), 'missing_skipped': df['Macro-F1'].isna().sum()}
    }
    print(answer)
