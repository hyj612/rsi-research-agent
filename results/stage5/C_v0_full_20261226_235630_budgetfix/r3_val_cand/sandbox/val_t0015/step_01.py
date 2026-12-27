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
    # Filter out rows with missing Macro-F1 values
    df_filtered = df.dropna(subset=['Macro-F1'])
    # Group by Method and calculate mean and standard deviation
    grouped = df_filtered.groupby('Method')['Macro-F1'].agg(['mean', 'std', 'count'])
    # Calculate pairwise differences
    methods = sorted(grouped.index)
    pairwise_diffs = {}
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            diff = abs(grouped.loc[methods[i], 'mean'] - grouped.loc[methods[j], 'mean'])
            key = '|'.join(sorted([methods[i], methods[j]]))
            pairwise_diffs[key] = round(diff, 6)
    # Find the maximum difference pair
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    # Prepare the answer
    method_scores = dict(zip(grouped.index, grouped['mean']))
    best_mean = max(method_scores.values())
    tied_methods = [m for m, score in method_scores.items() if np.isclose(score, best_mean)]
    best_method = min(tied_methods)
    insufficient_n_methods = [m for m, n in grouped['count'].items() if n < 2]
    per_method = {m: {'best_seed': df_filtered[df_filtered['Method'] == m]['Seed'].max(), 'worst_seed': df_filtered[df_filtered['Method'] == m]['Seed'].min(), 'seed_range': df_filtered[df_filtered['Method'] == m]['Seed'].max() - df_filtered[df_filtered['Method'] == m]['Seed'].min()} for m in method_scores.keys()}
    # Print results for verification
    print('method_scores:', method_scores)
    print('pairwise_diffs:', pairwise_diffs)
    print('max_diff_pair:', max_diff_pair)
    print('max_diff:', max_diff)
    print('evidence:', {'dup_removed': dup_removed, 'missing_skipped': missing_skipped})
    print('best_mean:', best_mean)
    print('tied_methods:', tied_methods)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('per_method:', per_method)
