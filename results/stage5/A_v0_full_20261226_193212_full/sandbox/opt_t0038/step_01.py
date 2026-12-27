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
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = len(df[df.duplicated()])
    df.drop_duplicates(inplace=True)
    
    # Skip rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = len(df[df['Macro-F1'].isna()])
    
    # Group by Method and calculate means and standard deviations
    grouped = df.groupby('Method')['Macro-F1']
    method_scores = grouped.mean().to_dict()
    method_stds = grouped.std(ddof=1).to_dict()
    
    # Find the method(s) with the highest mean
    best_mean = max(method_scores.values())
    tied_methods = [method for method, score in method_scores.items() if np.isclose(score, best_mean)]
    best_method = min(tied_methods)
    
    # Methods with insufficient samples
    insufficient_n_methods = [method for method, group in grouped.groups.items() if len(group) < 2]
    
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_method: {best_method}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: {missing_skipped}')
