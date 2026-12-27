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
    
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    evidence['missing_skipped'] = df.shape[0] - len(df)
    
    # Group by Method and Seed to calculate means and stds
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].mean().reset_index()
    
    # Calculate per-method means and stds
    method_scores = {}
    method_stds = {}
    per_method = {}
    insufficient_n_methods = []
    for method, group in grouped.groupby('Method'):
        if len(group) < 2:
            insufficient_n_methods.append(method)
            continue
        method_scores[method] = group['Macro-F1'].mean()
        method_stds[method] = group['Macro-F1'].std(ddof=1)
        best_seed = group.loc[group['Macro-F1'].idxmax(), 'Seed']
        worst_seed = group.loc[group['Macro-F1'].idxmin(), 'Seed']
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': group['Macro-F1'].max() - group['Macro-F1'].min()}
    
    # Find the method with the highest mean score
    best_method = min([k for k, v in method_scores.items() if v == max(method_scores.values())])
    
    # Find tied methods
    tied_methods = [k for k, v in method_scores.items() if v == method_scores[best_method]]
    
    # Sort methods by mean score (descending) and name (ascending)
    ranking = sorted(tied_methods, key=lambda x: (-method_scores[x], x))
    
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_method: {best_method}')
    print(f'tied_methods: {tied_methods}')
    print(f'ranking: {ranking}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'evidence: {evidence}')
