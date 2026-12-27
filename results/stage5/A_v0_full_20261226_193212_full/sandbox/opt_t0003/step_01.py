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
    # Group by Method and calculate mean Macro-F1
    method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
    # Calculate standard deviation for each method
    method_stds = df.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
    # Find the best method based on mean Macro-F1
    best_method = min(method_scores.keys(), key=lambda x: (-method_scores[x], x))
    # Find methods with insufficient samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Calculate pairwise differences
    pairwise_diffs = {}
    for i, j in [(i, j) for i in method_scores.keys() for j in method_scores.keys() if i != j]:
        diff = abs(method_scores[i] - method_scores[j])
        pairwise_diffs[f'{i}|{j}'] = diff
    # Find the maximum difference pair
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    # Print results for verification
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('best_method:', best_method)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('pairwise_diffs:', pairwise_diffs)
    print('max_diff_pair:', max_diff_pair)
    print('max_diff:', max_diff)
