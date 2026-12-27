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
from scipy.stats import ttest_ind

def check_columns(df):
    if 'Macro-F1' not in df.columns:
        return {'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'}
    return None

result = check_columns(df)
if result is not None:
    print(result)
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = df.shape[0] - len(df)
    
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    
    # Group by Method and calculate statistics
    grouped = df.groupby('Method')
    method_stats = {}
    insufficient_n_methods = []
    for name, group in grouped:
        if len(group) < 2:
            insufficient_n_methods.append(name)
            continue
        macro_f1s = group['Macro-F1'].values
        mean = np.mean(macro_f1s)
        std = np.std(macro_f1s, ddof=1)
        best_seed = group.loc[group['Macro-F1'].idxmax(), 'Seed']
        worst_seed = group.loc[group['Macro-F1'].idxmin(), 'Seed']
        seed_range = max(macro_f1s) - min(macro_f1s)
        method_stats[name] = {'mean': mean, 'std': std, 'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    
    # Sort methods by mean (descending) and then alphabetically
    sorted_methods = sorted(method_stats.keys(), key=lambda x: (-method_stats[x]['mean'], x))
    best_method = sorted_methods[0]
    tied_methods = [sorted_methods[0]]
    for i in range(1, len(sorted_methods)):
        if method_stats[sorted_methods[i]]['mean'] == method_stats[tied_methods[-1]]['mean']:
            tied_methods.append(sorted_methods[i])
        else:
            break
    best_method = min(tied_methods)
    
    # Find the most stable method based on standard deviation
    most_stable_method = min(method_stats, key=lambda x: method_stats[x]['std'])
    
    # Prepare the final answer
    per_method = {name: {'best_seed': method_stats[name]['best_seed'], 'worst_seed': method_stats[name]['worst_seed'], 'seed_range': method_stats[name]['seed_range']} for name in method_stats}
    method_scores = {name: method_stats[name]['mean'] for name in method_stats}
    method_stds = {name: method_stats[name]['std'] for name in method_stats}
    
    print({'per_method': per_method, 'most_stable_method': most_stable_method, 'method_scores': method_scores, 'method_stds': method_stds, 'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}, 'best_mean': method_stats[best_method]['mean'], 'tied_methods': tied_methods, 'insufficient_n_methods': insufficient_n_methods})
