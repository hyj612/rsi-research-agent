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
    print('Status: invalid_data, issue: missing_column:Macro-F1')
else:
    # Remove duplicates based on Method and Seed
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Calculate the number of removed duplicates and skipped missing values
    dup_removed = df.shape[0] - df.drop_duplicates().shape[0]
    missing_skipped = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
    # Find methods with insufficient samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Filter out methods with insufficient samples from the grouped data
    sufficient_grouped = grouped.drop(index=insufficient_n_methods)
    # Sort methods by mean Macro-F1 in descending order
    sorted_methods = sufficient_grouped.sort_values(by='mean', ascending=False).index.tolist()
    # Determine the best method and check for ties
    best_method = sorted_methods[0]
    tied_methods = [sorted_methods[0]] + [m for m in sorted_methods[1:] if sufficient_grouped.loc[m, 'mean'] == sufficient_grouped.loc[sorted_methods[0], 'mean']]
    tied_methods = sorted(tied_methods)
    best_method = tied_methods[0]
    # Calculate the mean gap between the best method and the next best method
    if len(sufficient_grouped) > 1:
        mean_gap = round(sufficient_grouped.loc[sorted_methods[0], 'mean'] - sufficient_grouped.loc[sorted_methods[1], 'mean'], 6)
    else:
        mean_gap = None
    # Prepare the answer dictionary
    answer = {
        'best_method': best_method,
        'mean_gap': mean_gap,
        'has_tie': len(tied_methods) > 1,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
        'method_scores': dict(sufficient_grouped['mean']),
        'method_stds': dict(sufficient_grouped['std']),
        'best_mean': round(sufficient_grouped.loc[best_method, 'mean'], 6),
        'tied_methods': tied_methods,
        'insufficient_n_methods': insufficient_n_methods
    }
    print(answer)
