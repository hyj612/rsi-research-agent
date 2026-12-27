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
    print('Data is invalid due to missing Macro-F1 column.')
else:
    # Remove duplicates based on Method and Seed
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Calculate the number of samples for each method
    sample_counts = df.groupby('Method').size().to_dict()
    # Identify methods with fewer than 2 samples
    insufficient_n_methods = [method for method, count in sample_counts.items() if count < 2]
    # Filter out methods with fewer than 2 samples from the grouped data
    valid_grouped = grouped[grouped.index.isin(sample_counts.keys()) & (grouped.index.map(sample_counts) >= 2)]
    # Sort methods by mean Macro-F1 in descending order
    sorted_methods = valid_grouped.sort_values(by='mean', ascending=False).index.tolist()
    # Determine the best method
    best_method = sorted_methods[0] if sorted_methods else None
    # Calculate the gap between the best method and the second-best method
    if len(sorted_methods) > 1:
        mean_gap = round(valid_grouped.loc[sorted_methods[0], 'mean'] - valid_grouped.loc[sorted_methods[1], 'mean'], 6)
    else:
        mean_gap = None
    # Check for ties
    tied_methods = []
    if len(sorted_methods) > 1 and valid_grouped.loc[sorted_methods[0], 'mean'] == valid_grouped.loc[sorted_methods[1], 'mean']:
        tied_methods.append(sorted_methods[0])
        tied_methods.append(sorted_methods[1])
    # Prepare the answer dictionary
    answer = {
        'best_method': best_method,
        'mean_gap': mean_gap,
        'has_tie': bool(tied_methods),
        'evidence': {'dup_removed': df.shape[0] - df.drop_duplicates(subset=['Method', 'Seed']).shape[0], 'missing_skipped': df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]},
        'method_scores': valid_grouped['mean'].to_dict(),
        'method_stds': valid_grouped['std'].to_dict(),
        'insufficient_n_methods': insufficient_n_methods,
        'tied_methods': tied_methods,
        'ranking': sorted_methods
    }
    # Print the answer for verification
    print(answer)
