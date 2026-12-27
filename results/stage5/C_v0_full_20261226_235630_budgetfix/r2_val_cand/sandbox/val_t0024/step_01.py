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
    print('Status: invalid_data, issue: missing_column:Macro-F1')
else:
    # Remove duplicates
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
    # Find the best method based on mean Macro-F1
    best_method = valid_grouped['mean'].idxmax()
    # Handle ties
    tied_methods = [method for method in valid_grouped['mean'].index if valid_grouped.loc[method, 'mean'] == valid_grouped['mean'].max()]
    best_method = min(tied_methods)
    # Calculate the mean gap between the best method and the second-best method
    second_best_mean = valid_grouped.loc[tied_methods[1] if len(tied_methods) > 1 else valid_grouped['mean'].idxmin(), 'mean']
    mean_gap = round(valid_grouped.loc[best_method, 'mean'] - second_best_mean, 6)
    # Prepare the answer dictionary
    answer = {
        'best_method': best_method,
        'mean_gap': mean_gap,
        'has_tie': len(tied_methods) > 1,
        'evidence': {'dup_removed': df.shape[0] - df.drop_duplicates().shape[0], 'missing_skipped': df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]},
        'method_scores': valid_grouped['mean'].to_dict(),
        'method_stds': valid_grouped['std'].to_dict(),
        'best_mean': round(valid_grouped.loc[best_method, 'mean'], 6),
        'tied_methods': tied_methods,
        'insufficient_n_methods': insufficient_n_methods
    }
    print(answer)
