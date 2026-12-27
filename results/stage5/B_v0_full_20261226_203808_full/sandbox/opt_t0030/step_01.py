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
    # Calculate the number of seeds per method
    seed_counts = df.groupby('Method')['Seed'].nunique()
    # Identify methods with insufficient samples
    insufficient_n_methods = seed_counts[seed_counts < 2].index.tolist()
    # Filter out methods with insufficient samples from the grouped data
    valid_grouped = grouped.drop(index=insufficient_n_methods)
    # Find the best method based on mean Macro-F1
    best_method = valid_grouped['mean'].idxmax()
    # In case of a tie, choose the lexicographically smallest method name
    tied_methods = [method for method, mean in valid_grouped['mean'].items() if mean == valid_grouped['mean'].max()]
    best_method = min(tied_methods)
    # Calculate the mean gap between the best method and the second-best method
    second_best_mean = valid_grouped.loc[tied_methods[-1] if len(tied_methods) > 1 else valid_grouped.drop(best_method).sort_values(by='mean', ascending=False).index[0], 'mean']
    mean_gap = round(valid_grouped.loc[best_method, 'mean'] - second_best_mean, 6)
    # Determine if there is a tie
    has_tie = len(tied_methods) > 1
    # Prepare the answer dictionary
    answer = {
        'best_method': best_method,
        'mean_gap': mean_gap,
        'has_tie': has_tie,
        'evidence': {'dup_removed': df.duplicated().sum(), 'missing_skipped': df['Macro-F1'].isna().sum()},
        'method_scores': valid_grouped['mean'].to_dict(),
        'method_stds': valid_grouped['std'].to_dict(),
        'best_mean': round(valid_grouped.loc[best_method, 'mean'], 6),
        'tied_methods': tied_methods,
        'insufficient_n_methods': insufficient_n_methods
    }
    print(answer)
