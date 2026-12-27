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
    print('{"status": "invalid_data", "issue": "missing_column:Macro-F1"}')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = len(df[df.duplicated()])
    df.drop_duplicates(inplace=True)
    
    # Skip rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = len(df[df['Macro-F1'].isna()])
    
    # Calculate mean and standard deviation for each method
    method_scores = df.groupby('Method')['Macro-F1'].mean().round(6).to_dict()
    method_stds = df.groupby('Method')['Macro-F1'].std(ddof=1).round(6).to_dict()
    
    # Find the best method based on mean score
    best_method = min(method_scores.keys(), key=lambda x: (method_scores[x], x))
    best_mean = method_scores[best_method]
    
    # Determine tied methods
    tied_methods = [method for method, score in method_scores.items() if score == best_mean]
    
    # Insufficient sample size methods
    insufficient_n_methods = [method for method, group in df.groupby('Method') if len(group) < 2]
    
    # Ranking by mean score
    ranking = sorted(tied_methods, key=lambda x: (method_scores[x], x))
    
    # Per-method details
    per_method = {}
    for method in method_scores.keys():
        seeds = df[df['Method'] == method]['Seed'].unique()
        best_seed = df[(df['Method'] == method) & (df['Macro-F1'] == df[df['Method'] == method]['Macro-F1'].max())]['Seed'].values[0]
        worst_seed = df[(df['Method'] == method) & (df['Macro-F1'] == df[df['Method'] == method]['Macro-F1'].min())]['Seed'].values[0]
        seed_range = max(seeds) - min(seeds)
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': float(seed_range)}
    
    # Print results for verification
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('best_method:', best_method)
    print('best_mean:', best_mean)
    print('tied_methods:', tied_methods)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('ranking:', ranking)
    print('per_method:', per_method)
    print('dup_removed:', dup_removed)
    print('missing_skipped:', missing_skipped)
