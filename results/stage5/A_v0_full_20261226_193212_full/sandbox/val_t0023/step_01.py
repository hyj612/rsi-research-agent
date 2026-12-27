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
    print('status: invalid_data, issue: missing_column:Macro-F1')
else:
    # Remove duplicates and rows with missing Macro-F1 values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    dup_removed = df.shape[0] - len(df)
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    
    # Group by Method and calculate mean and standard deviation
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    grouped['std'] = grouped['std'].fillna(0)
    
    # Find methods with insufficient samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    
    # Calculate best and worst seeds for each method
    per_method = {}
    for method in df['Method'].unique():
        method_df = df[df['Method'] == method]
        method_df['Macro-F1'] = pd.to_numeric(method_df['Macro-F1'], errors='coerce')
        method_df.dropna(subset=['Macro-F1'], inplace=True)
        if len(method_df) > 0:
            best_seed = method_df.loc[method_df['Macro-F1'].idxmax(), 'Seed']
            worst_seed = method_df.loc[method_df['Macro-F1'].idxmin(), 'Seed']
            seed_range = method_df['Macro-F1'].max() - method_df['Macro-F1'].min()
            per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
        else:
            per_method[method] = {'best_seed': None, 'worst_seed': None, 'seed_range': None}
    
    # Determine the most stable method
    most_stable_method = grouped[grouped['std'] == grouped['std'].min()].index.min()
    
    # Prepare the final answer
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    ranking = sorted(grouped.index.tolist(), key=lambda x: (-grouped.loc[x]['mean'], x))
    tied_methods = [ranking[0]] if len(ranking) > 0 else []
    
    # Print results for verification
    print(f'dup_removed: {dup_removed}, missing_skipped: {missing_skipped}')
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'per_method: {per_method}')
    print(f'most_stable_method: {most_stable_method}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
