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
    print('status: invalid_data')
    print('issue: missing_column:Macro-F1')
else:
    # Remove duplicates and handle missing values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    dup_removed = df.shape[0] - len(df)
    missing_skipped = df[df['Macro-F1'].isnull()].shape[0]
    
    # Group by Method and calculate means and standard deviations
    grouped = df.groupby('Method')['Macro-F1']
    method_scores = grouped.mean().to_dict()
    method_stds = grouped.std(ddof=1).to_dict()
    
    # Find the method with the highest mean
    best_method = min(method_scores.keys(), key=lambda x: (x, -method_scores[x]))
    best_mean = method_scores[best_method]
    
    # Identify tied methods
    tied_methods = [m for m, score in method_scores.items() if score == best_mean]
    
    # Methods with insufficient samples
    insufficient_n_methods = [m for m, group in grouped.groups.items() if len(group) < 2]
    
    # Correcting best_method and tied_methods based on highest mean
    if len(tied_methods) > 1:
        best_method = min(tied_methods)
        tied_methods.sort()
    else:
        best_method = tied_methods[0]
    
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_method: {best_method}')
    print(f'best_mean: {best_mean}')
    print(f'tied_methods: {tied_methods}')
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: {missing_skipped}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
