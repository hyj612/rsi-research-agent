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
    print('{'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'}')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Filter out methods with less than 2 valid samples
    sufficient_methods = grouped[grouped['mean'].notna()].reset_index()
    insufficient_n_methods = list(set(df['Method']) - set(sufficient_methods['Method']))
    # Sort methods by mean (descending), then alphabetically
    sorted_methods = sufficient_methods.sort_values(by=['mean', 'Method'], ascending=[False, True])
    # Determine the best method and check for ties
    best_method = sorted_methods.iloc[0]['Method']
    tied_methods = [sorted_methods.iloc[0]['Method']] + list(sorted_methods[sorted_methods['mean'] == sorted_methods.iloc[0]['mean']]['Method'])
    tied_methods = sorted(tied_methods)
    best_mean = round(sorted_methods.iloc[0]['mean'], 6)
    # Calculate gaps between the best method and others
    gaps = sorted_methods['mean'] - best_mean
    mean_gap = round(gaps.mean(), 6)
    has_tie = len(tied_methods) > 1
    # Prepare the answer dictionary
    answer = {
        'best_method': best_method,
        'mean_gap': mean_gap,
        'has_tie': has_tie,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
        'method_scores': dict(zip(sorted_methods['Method'], round(sorted_methods['mean'], 6))),
        'method_stds': dict(zip(sorted_methods['Method'], round(sorted_methods['std'], 6))),
        'insufficient_n_methods': insufficient_n_methods
    }
    print(answer)
