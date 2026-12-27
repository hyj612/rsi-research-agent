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
    print('invalid_data missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = len(df[df.duplicated()])
    df.drop_duplicates(inplace=True)
    
    # Skip rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = len(df[df['Macro-F1'].isna()])
    
    # Group by Method and calculate mean and std
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    
    # Find the best method based on mean value
    best_method = min(grouped[grouped['mean'] == grouped['mean'].max()].index)
    
    # Calculate ranking
    ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
    
    # Identify tied methods
    max_score = method_scores[best_method]
    tied_methods = [m for m, score in method_scores.items() if np.isclose(score, max_score)]
    
    # Insufficient sample size methods
    insufficient_n_methods = [m for m, n in df.groupby('Method').size().to_dict().items() if n < 2]
    
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'ranking: {ranking}')
    print(f'best_method: {best_method}')
    print(f'tied_methods: {tied_methods}')
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: {missing_skipped}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
