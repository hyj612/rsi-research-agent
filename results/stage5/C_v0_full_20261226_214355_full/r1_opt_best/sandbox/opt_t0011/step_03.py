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
    # Remove duplicates and rows with missing Macro-F1 values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    dup_removed = df.shape[0] - len(df)
    missing_skipped = df[df['Macro-F1'].isnull()].shape[0]
    
    # Group by Method and Seed to calculate best and worst seeds
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].mean().reset_index()
    per_method = {}
    method_scores = {}
    method_stds = {}
    insufficient_n_methods = []
    
    for method in df['Method'].unique():
        method_df = grouped[grouped['Method'] == method]
        if method_df.shape[0] < 2:
            insufficient_n_methods.append(method)
            continue
        
        max_f1 = method_df['Macro-F1'].max()
        min_f1 = method_df['Macro-F1'].min()
        best_seed = method_df[method_df['Macro-F1'] == max_f1]['Seed'].values[0]
        worst_seed = method_df[method_df['Macro-F1'] == min_f1]['Seed'].values[0]
        seed_range = round(max_f1 - min_f1, 6)
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': seed_range}
        method_scores[method] = round(method_df['Macro-F1'].mean(), 6)
        method_stds[method] = round(method_df['Macro-F1'].std(ddof=1), 6)
    
    # Find the most stable method
    most_stable_method = min(per_method, key=lambda x: per_method[x]['seed_range'])
    
    # Rank methods by their mean scores
    ranked_methods = sorted(per_method.keys(), key=lambda x: (method_scores[x], x), reverse=True)
    
    # Handle ties
    tied_methods = [ranked_methods[0]]
    for i in range(1, len(ranked_methods)):
        if method_scores[ranked_methods[i]] == method_scores[tied_methods[0]]:
            tied_methods.append(ranked_methods[i])
        else:
            break
    
    # Ensure best_method is consistent with ranking
    best_method = min(tied_methods)
    
    # Adjust best_method to be the one with the highest score among tied methods
    best_method = min(tied_methods, key=lambda x: (-method_scores[x], x))
    
    # Print results for verification
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: {missing_skipped}')
    print(f'per_method: {per_method}')
    print(f'most_stable_method: {most_stable_method}')
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_method: {best_method}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
