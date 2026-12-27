# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

import numpy as np
import pandas as pd
from collections import defaultdict
evidence = {'dup_removed': 0, 'missing_skipped': 0}
if 'Macro-F1' not in df.columns:
    print('invalid_data')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    evidence['dup_removed'] = df.shape[0] - len(df)
    
    # Skip rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    evidence['missing_skipped'] = df.shape[0] - len(df)
    
    # Group by Method and Seed to calculate means and stds
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].mean().reset_index()
    
    # Calculate per-method means and stds
    method_scores = {}
    method_stds = {}
    per_method = {}
    insufficient_n_methods = []
    for method in df['Method'].unique():
        method_df = grouped[grouped['Method'] == method]
        if len(method_df) < 2:
            insufficient_n_methods.append(method)
            continue
        method_scores[method] = method_df['Macro-F1'].mean()
        method_stds[method] = method_df['Macro-F1'].std(ddof=1)
        best_seed = method_df.loc[method_df['Macro-F1'].idxmax(), 'Seed']
        worst_seed = method_df.loc[method_df['Macro-F1'].idxmin(), 'Seed']
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': method_df['Macro-F1'].max() - method_df['Macro-F1'].min()}
    
    # Find the method with the highest mean score
    best_method = min([k for k, v in method_scores.items() if v == max(method_scores.values())])
    
    # Find methods with tied highest mean scores
    tied_methods = [k for k, v in method_scores.items() if v == max(method_scores.values())]
    
    # Sort methods by mean score (descending) and name (ascending)
    ranking = sorted(tied_methods, key=lambda x: (-method_scores[x], x))
    
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_method: {best_method}')
    print(f'tied_methods: {tied_methods}')
    print(f'ranking: {ranking}')
    print(f'evidence: {evidence}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
