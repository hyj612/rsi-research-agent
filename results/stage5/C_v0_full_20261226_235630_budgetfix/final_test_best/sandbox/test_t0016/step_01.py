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
    print('invalid_data')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = len(df[df.duplicated()])
    df.drop_duplicates(inplace=True)
    
    # Skip rows with missing Macro-F1 values
    df = df.dropna(subset=['Macro-F1'])
    missing_skipped = len(df[df['Macro-F1'].isna()])
    
    # Group by Method and calculate mean and std
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std', 'count']).reset_index()
    grouped.columns = ['Method', 'mean', 'std', 'count']
    
    # Filter out methods with less than 2 valid samples
    sufficient_methods = grouped[grouped['count'] >= 2]
    insufficient_methods = grouped[grouped['count'] < 2]['Method'].tolist()
    
    # Find the best method based on mean
    best_method = sufficient_methods.sort_values(by='mean', ascending=False).iloc[0]['Method']
    
    # Handle ties
    tied_methods = sufficient_methods[sufficient_methods['mean'] == sufficient_methods['mean'].max()]['Method'].tolist()
    best_method = min(tied_methods)
    
    # Prepare method scores
    method_scores = sufficient_methods.set_index('Method')['mean'].to_dict()
    method_stds = sufficient_methods.set_index('Method')['std'].to_dict()
    
    # Additional information
    ranking = sufficient_methods.sort_values(by='mean', ascending=False)['Method'].tolist()
    best_mean = method_scores[best_method]
    
    # Print results for verification
    print(f'dup_removed: {dup_removed}, missing_skipped: {missing_skipped}')
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_method: {best_method}, tied_methods: {tied_methods}, ranking: {ranking}')
    print(f'insufficient_n_methods: {insufficient_methods}')
    
    # Prepare final answer
    answer = {
        'best_method': best_method,
        'tied_methods': tied_methods,
        'method_scores': method_scores,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
        'method_stds': method_stds,
        'ranking': ranking,
        'best_mean': best_mean,
        'insufficient_n_methods': insufficient_methods
    }
    print(answer)
