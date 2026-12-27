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
    # Calculate the range of Macro-F1 for each method
    per_method = df.groupby('Method')['Macro-F1'].apply(lambda x: {'best_seed': int(x.idxmax().split(',')[1]), 'worst_seed': int(x.idxmin().split(',')[1]), 'seed_range': x.max() - x.min()})
    # Find methods with less than 2 samples
    insufficient_n_methods = list(grouped[grouped['mean'].isna()].index)
    # Filter out methods with less than 2 samples from the main analysis
    valid_grouped = grouped.drop(index=insufficient_n_methods)
    # Determine the best method
    best_method = valid_grouped['mean'].idxmax()
    # In case of tie, choose the lexicographically smallest method name
    tied_methods = [best_method] + list(valid_grouped[valid_grouped['mean'] == valid_grouped['mean'].max()].index)
    tied_methods.sort()
    best_method = tied_methods[0]
    # Calculate the gap between the best method and the second-best method
    second_best_mean = valid_grouped['mean'].iloc[[i for i, m in enumerate(valid_grouped.index) if m != best_method][0]]
    mean_gap = round(valid_grouped.loc[best_method, 'mean'] - second_best_mean, 6)
    # Prepare the answer dictionary
    answer = {
        'best_method': best_method,
        'mean_gap': mean_gap,
        'has_tie': len(tied_methods) > 1,
        'evidence': {'dup_removed': df.shape[0] - df.drop_duplicates(subset=['Method', 'Seed']).shape[0], 'missing_skipped': df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]},
        'method_scores': dict(zip(valid_grouped.index, valid_grouped['mean'].round(6))),
        'method_stds': dict(zip(valid_grouped.index, valid_grouped['std'].round(6))),
        'per_method': per_method.to_dict(),
        'insufficient_n_methods': insufficient_n_methods
    }
    print(answer)
