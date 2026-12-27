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
    
    # Calculate means and standard deviations
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    
    # Find the method with the highest mean
    best_method = min([k for k, v in method_scores.items() if v == max(method_scores.values())])
    
    # Determine tied methods
    tied_methods = [k for k, v in method_scores.items() if v == max(method_scores.values())]
    
    # Insufficient sample size methods
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'most_stable_method: {best_method}')
    print(f'evidence: {{"dup_removed": {dup_removed}, "missing_skipped": {missing_skipped}}}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
