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
# Check if the necessary column 'Macro_F1' exists
if 'Macro_F1' not in df.columns:
    print('missing_column:Macro_F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro_F1 values
    df.dropna(subset=['Macro_F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    df.reset_index(drop=True, inplace=True)
    
    # Group by Method and calculate mean and standard deviation of Macro_F1
    grouped = df.groupby('Method')['Macro_F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    
    # Find methods with less than 2 valid samples
    insufficient_n_methods = [method for method, count in df['Method'].value_counts().items() if count < 2]
    
    # Calculate the best method based on mean Macro-F1 score
    best_method = min(method_scores.keys(), key=lambda x: (-method_scores[x], x))
    
    # Determine tied methods
    tied_methods = [method for method, score in method_scores.items() if score == method_scores[best_method]]
    
    # Create ranking based on mean Macro-F1 scores
    ranking = sorted(tied_methods, key=lambda x: (method_scores[x], x)) + sorted([method for method in method_scores.keys() if method not in tied_methods], key=lambda x: (-method_scores[x], x))
    
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'best_method: {best_method}')
    print(f'tied_methods: {tied_methods}')
    print(f'ranking: {ranking}')
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: {missing_skipped}')
