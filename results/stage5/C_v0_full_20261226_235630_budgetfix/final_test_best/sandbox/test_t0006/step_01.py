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
    # Identify methods with fewer than 2 seeds
    insufficient_n_methods = seed_counts[seed_counts < 2].index.tolist()
    # Filter out methods with fewer than 2 seeds from the grouped data
    valid_grouped = grouped.drop(index=insufficient_n_methods)
    # Find the best method based on mean Macro-F1
    best_method = valid_grouped['mean'].idxmax()
    # Handle ties
    tied_methods = [method for method in valid_grouped.index if valid_grouped.loc[method, 'mean'] == valid_grouped.loc[best_method, 'mean']]
    best_method = min(tied_methods)
    # Calculate the gap between the best method and the second-best method
    second_best_mean = valid_grouped.drop(index=[best_method]).sort_values(by='mean', ascending=False)['mean'].iloc[0] if len(valid_grouped) > 1 else None
    mean_gap = round(second_best_mean - valid_grouped.loc[best_method, 'mean'], 6) if second_best_mean is not None else None
    # Prepare the answer
    method_scores = valid_grouped['mean'].to_dict()
    method_stds = valid_grouped['std'].to_dict()
    has_tie = len(tied_methods) > 1 or (len(tied_methods) == 1 and tied_methods[0] != best_method)
    # Print results for verification
    print(f'Best Method: {best_method}, Mean Gap: {mean_gap}, Has Tie: {has_tie}')
    print(f'Method Scores: {method_scores}')
    print(f'Method Stds: {method_stds}')
    print(f'Insufficient N Methods: {insufficient_n_methods}')
