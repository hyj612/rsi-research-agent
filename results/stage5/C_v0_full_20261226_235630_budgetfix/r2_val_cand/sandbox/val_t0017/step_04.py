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
from collections import defaultdict

def check_columns(df):
    return 'Macro-F1' in df.columns

def process_data(df):
    if not check_columns(df):
        return {'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'}
    
    # Remove duplicates
    df = df.drop_duplicates()
    dup_removed = df.shape[0] - len(df)
    
    # Handle missing values
    df = df.dropna(subset=['Macro-F1'])
    missing_skipped = df.shape[0] - len(df)
    
    # Group by Method and Seed
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].apply(list).reset_index(name='scores')
    
    # Calculate best/worst seeds for each method
    per_method = {}
    method_scores = {}
    method_stds = {}
    insufficient_n_methods = []
    
    for method, group in grouped.groupby('Method'):
        scores = group['scores'].tolist()
        if len(scores) < 2:
            insufficient_n_methods.append(method)
            continue
        
        flat_scores = [item for sublist in scores for item in sublist]
        mean_score = np.mean(flat_scores)
        std_score = np.std(flat_scores, ddof=1)
        
        best_seed = group.loc[group['scores'].apply(max).idxmax()]['Seed']
        worst_seed = group.loc[group['scores'].apply(min).idxmin()]['Seed']
        seed_range = max(flat_scores) - min(flat_scores)
        
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
        method_scores[method] = round(mean_score, 6)
        method_stds[method] = round(std_score, 6)
    
    # Find the most stable method
    most_stable_method = min(per_method.keys(), key=lambda x: (method_stds[x], x))
    
    # Ranking methods by mean score
    ranked_methods = sorted(per_method.keys(), key=lambda x: (-method_scores[x], x))
    
    # Check consistency
    assert ranked_methods[0] == most_stable_method, 'Inconsistent results'
    
    return {
        'per_method': per_method,
        'most_stable_method': most_stable_method,
        'method_scores': method_scores,
        'method_stds': method_stds,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
        'insufficient_n_methods': insufficient_n_methods,
        'ranking': ranked_methods,
        'tied_methods': [ranked_methods[0]] if len(ranked_methods) > 0 else []
    }

result = process_data(df)
print(result)

# Final Answer
if 'status' in result:
    print(result)
else:
    print({
        'per_method': result['per_method'],
        'most_stable_method': result['most_stable_method'],
        'method_scores': result['method_scores'],
        'method_stds': result['method_stds'],
        'evidence': result['evidence'],
        'insufficient_n_methods': result['insufficient_n_methods'],
        'ranking': result['ranking'],
        'tied_methods': result['tied_methods']
    })
