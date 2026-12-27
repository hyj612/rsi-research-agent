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
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Calculate the best method based on mean Macro-F1
    best_method = grouped['mean'].idxmax()
    # Find methods with the same mean score as the best method
    tied_methods = [m for m in grouped.index if grouped.loc[m, 'mean'] == grouped.loc[best_method, 'mean']]
    # Sort methods by mean score (descending) and name (ascending)
    sorted_methods = sorted(grouped.index, key=lambda x: (-grouped.loc[x, 'mean'], x))
    # Calculate the gap between the best method and the second-best method
    if len(sorted_methods) > 1:
        mean_gap = round(grouped.loc[sorted_methods[0], 'mean'] - grouped.loc[sorted_methods[1], 'mean'], 6)
    else:
        mean_gap = None
    # Determine if there is a tie
    has_tie = len(tied_methods) > 1 or (len(tied_methods) == 1 and tied_methods[0] != best_method)
    # Collect evidence
    dup_removed = df.shape[0] - df.drop_duplicates().shape[0]
    missing_skipped = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
    # Prepare the answer
    answer = {
        'best_method': best_method,
        'mean_gap': mean_gap,
        'has_tie': has_tie,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
        'method_scores': dict(round(grouped['mean'], 6)),
        'method_stds': dict(round(grouped['std'], 6)),
        'ranking': sorted_methods,
        'best_mean': round(grouped.loc[best_method, 'mean'], 6),
        'tied_methods': tied_methods,
        'insufficient_n_methods': []
    }
    # Print the answer for verification
    print(answer)
