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
    dup_removed = len(df[df.duplicated()])
    df.drop_duplicates(inplace=True)
    
    # Skip rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = len(df[df['Macro-F1'].isna()])
    
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    
    # Find the best method
    best_method = min(method_scores.keys(), key=lambda x: (method_scores[x], x))
    best_mean = method_scores[best_method]
    
    # Determine if there is a tie
    tied_methods = [m for m in method_scores.keys() if method_scores[m] == best_mean]
    has_tie = len(tied_methods) > 1
    
    # Calculate the gap between the best method and the second-best method
    second_best_mean = sorted(method_scores.values(), reverse=True)[1]
    mean_gap = round(best_mean - second_best_mean, 6)
    
    # Identify methods with insufficient samples
    insufficient_n_methods = [m for m, n in df['Method'].value_counts().items() if n < 2]
    
    # Print results for verification
    print(f'dup_removed: {dup_removed}, missing_skipped: {missing_skipped}')
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_method: {best_method}, best_mean: {best_mean}, mean_gap: {mean_gap}, has_tie: {has_tie}')
    print(f'tied_methods: {tied_methods}, insufficient_n_methods: {insufficient_n_methods}')
