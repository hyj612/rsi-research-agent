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
    df.reset_index(drop=True, inplace=True)
    missing_skipped = sum(df['Macro-F1'].isnull())
    
    # Group by Method to calculate means and standard deviations
    grouped = df.groupby('Method')['Macro-F1']
    method_means = grouped.mean().round(6).to_dict()
    method_stds = grouped.std(ddof=1).round(6).to_dict()
    insufficient_n_methods = [m for m, g in grouped.groups.items() if len(g) < 2]
    
    # Find the best and worst seeds for each method
    per_method = {}
    for method in method_means.keys():
        method_df = df[df['Method'] == method]
        max_f1 = method_df['Macro-F1'].max()
        min_f1 = method_df['Macro-F1'].min()
        best_seed = method_df[method_df['Macro-F1'] == max_f1]['Seed'].values[0]
        worst_seed = method_df[method_df['Macro-F1'] == min_f1]['Seed'].values[0]
        seed_range = round(max_f1 - min_f1, 6)
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': seed_range}
    
    # Determine the most stable method
    most_stable_method = min(per_method, key=lambda x: per_method[x]['seed_range'])
    
    # Create a list of methods with the highest mean score
    best_mean = max(method_means.values())
    tied_methods = [m for m, v in method_means.items() if np.isclose(v, best_mean)]
    
    # Output results
    print(f'per_method: {per_method}')
    print(f'most_stable_method: {most_stable_method}')
    print(f'method_scores: {method_means}')
    print(f'evidence: {{"dup_removed": {dup_removed}, "missing_skipped": {missing_skipped}}}')
    print(f'method_stds: {method_stds}')
    print(f'best_mean: {best_mean}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
