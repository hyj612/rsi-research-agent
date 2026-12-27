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
    dup_removed = len(df[df.duplicated(keep=False)]) // 2
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    grouped['std'] = grouped['std'].fillna(0)
    # Calculate the number of samples for each method
    sample_counts = df.groupby('Method').size().to_dict()
    # Filter out methods with less than 2 samples
    valid_methods = {m: v for m, v in sample_counts.items() if v >= 2}
    insufficient_n_methods = [m for m, v in sample_counts.items() if v < 2]
    # Sort methods by mean Macro-F1 in descending order
    sorted_methods = grouped.sort_values(by='mean', ascending=False).index.tolist()
    # Find the best method
    best_method = sorted_methods[0]
    # Calculate the gap between the best method and the second-best method
    if len(sorted_methods) > 1:
        mean_gap = round(grouped.loc[sorted_methods[0], 'mean'] - grouped.loc[sorted_methods[1], 'mean'], 6)
    else:
        mean_gap = None
    # Check for ties
    tied_methods = []
    if len(sorted_methods) > 1 and grouped.loc[sorted_methods[0], 'mean'] == grouped.loc[sorted_methods[1], 'mean']:
        tied_methods.append(sorted_methods[0])
        tied_methods.append(sorted_methods[1])
    # Prepare the answer dictionary
    answer = {
        'best_method': best_method,
        'mean_gap': mean_gap,
        'has_tie': bool(tied_methods),
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
        'method_scores': grouped['mean'].to_dict(),
        'method_stds': grouped['std'].to_dict(),
        'insufficient_n_methods': insufficient_n_methods,
        'tied_methods': tied_methods
    }
    print(answer)
