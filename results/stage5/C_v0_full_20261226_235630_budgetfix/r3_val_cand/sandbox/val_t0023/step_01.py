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
# Check if the necessary column 'Macro-F1' exists
if 'Macro-F1' not in df.columns:
    print('status: invalid_data, issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    # Count duplicates removed
    dup_removed = len(df[df.duplicated()])
    # Skip rows with missing Macro-F1 values
    df = df.dropna(subset=['Macro-F1'])
    # Count missing skipped
    missing_skipped = len(df[df['Macro-F1'].isna()])
    
    # Group by Method and Seed to find best and worst seeds
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].mean().reset_index()
    per_method = {}
    method_scores = {}
    method_stds = {}
    insufficient_n_methods = []
    
    for method in df['Method'].unique():
        method_df = grouped[grouped['Method'] == method]
        if len(method_df) < 2:
            insufficient_n_methods.append(method)
            continue
        method_scores[method] = round(method_df['Macro-F1'].mean(), 6)
        method_stds[method] = round(method_df['Macro-F1'].std(ddof=1), 6)
        best_seed = method_df.loc[method_df['Macro-F1'].idxmax()]['Seed']
        worst_seed = method_df.loc[method_df['Macro-F1'].idxmin()]['Seed']
        seed_range = round(method_df['Macro-F1'].max() - method_df['Macro-F1'].min(), 6)
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': seed_range}
    
    # Find the most stable method
    most_stable_method = min(per_method.keys(), key=lambda x: (per_method[x]['seed_range'], x))
    
    # Print results for verification
    print(f'dup_removed: {dup_removed}, missing_skipped: {missing_skipped}')
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'per_method: {per_method}')
    print(f'most_stable_method: {most_stable_method}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
