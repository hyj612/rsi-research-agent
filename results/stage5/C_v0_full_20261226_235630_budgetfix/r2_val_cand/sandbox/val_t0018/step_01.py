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
# Check if the necessary column 'Macro-F1' exists
if 'Macro-F1' not in df.columns:
    print('{'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'}')
else:
    # Remove duplicates based on Method and Seed
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    grouped['std'] = grouped['std'].fillna(0)
    # Calculate the number of removed duplicates and skipped missing values
    dup_removed = df.shape[0] - df.drop_duplicates(subset=['Method', 'Seed']).shape[0]
    missing_skipped = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
    # Find methods with less than 2 valid samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Sort methods by mean Macro-F1 in descending order
    sorted_methods = grouped.sort_values(by='mean', ascending=False).index.tolist()
    # Determine the best method and check for ties
    best_method = sorted_methods[0]
    tied_methods = []
    if len(sorted_methods) > 1 and grouped.loc[sorted_methods[0], 'mean'] == grouped.loc[sorted_methods[1], 'mean']:
        tied_methods.append(sorted_methods[0])
        tied_methods.append(sorted_methods[1])
        best_method = min(tied_methods)
    else:
        tied_methods.append(best_method)
    # Calculate the mean gap between the best method and the second-best method
    if len(sorted_methods) > 1:
        mean_gap = grouped.loc[sorted_methods[0], 'mean'] - grouped.loc[sorted_methods[1], 'mean']
    else:
        mean_gap = None
    # Prepare the answer dictionary
    answer = {
        'best_method': best_method,
        'mean_gap': round(mean_gap, 6) if mean_gap is not None else None,
        'has_tie': len(tied_methods) > 1,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
        'method_scores': dict(grouped['mean']),
        'method_stds': dict(grouped['std']),
        'best_mean': round(grouped.loc[best_method, 'mean'], 6),
        'tied_methods': tied_methods,
        'insufficient_n_methods': insufficient_n_methods
    }
    print(answer)
