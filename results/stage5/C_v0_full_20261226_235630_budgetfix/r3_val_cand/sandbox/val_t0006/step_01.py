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
    # Sort by mean in descending order
    sorted_grouped = grouped.sort_values(by='mean', ascending=False)
    # Get the best method
    best_method = sorted_grouped.index[0]
    # Calculate the gap between the best method and the second best method
    if len(sorted_grouped) > 1:
        mean_gap = round(sorted_grouped.iloc[0]['mean'] - sorted_grouped.iloc[1]['mean'], 6)
    else:
        mean_gap = None
    # Check for ties
    tied_methods = []
    if len(sorted_grouped) > 1 and sorted_grouped.iloc[0]['mean'] == sorted_grouped.iloc[1]['mean']:
        tied_methods.append(sorted_grouped.index[0])
        tied_methods.append(sorted_grouped.index[1])
    # Get methods with insufficient samples
    insufficient_n_methods = list(set(df['Method']) - set(grouped.index))
    # Prepare the answer
    answer = {
        'best_method': best_method,
        'mean_gap': mean_gap,
        'has_tie': bool(tied_methods),
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
        'method_scores': dict(round(grouped['mean'], 6)),
        'method_stds': dict(round(grouped['std'], 6)),
        'insufficient_n_methods': insufficient_n_methods,
        'tied_methods': tied_methods
    }
    print(answer)
