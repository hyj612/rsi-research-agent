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
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = len(df[df.duplicated()])
    df.drop_duplicates(inplace=True)
    
    # Skip rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = len(df[df['Macro-F1'].isna()])
    
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    
    # Find the best method based on mean Macro-F1
    best_method = min(grouped['mean'].idxmax(), grouped['mean'].idxmin()) if grouped['mean'].max() == grouped['mean'].min() else grouped['mean'].idxmax()
    
    # Determine tied methods
    tied_methods = [method for method, score in method_scores.items() if score == method_scores[best_method]]
    
    # Insufficient sample size methods
    insufficient_n_methods = [method for method, group_df in df.groupby('Method') if len(group_df) < 2]
    
    # Ranking
    ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
    
    # Best mean
    best_mean = round(method_scores[best_method], 6)
    
    # Per method details
    per_method = {}
    for method in method_scores.keys():
        seeds = df[df['Method'] == method]['Seed'].unique()
        best_seed = seeds[np.argmax(df[df['Method'] == method]['Macro-F1'])]
        worst_seed = seeds[np.argmin(df[df['Method'] == method]['Macro-F1'])]
        seed_range = max(df[df['Method'] == method]['Macro-F1']) - min(df[df['Method'] == method]['Macro-F1'])
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    
    # Print results for verification
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('ranking:', ranking)
    print('best_method:', best_method)
    print('tied_methods:', tied_methods)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('best_mean:', best_mean)
    print('per_method:', per_method)
    print('dup_removed:', dup_removed)
    print('missing_skipped:', missing_skipped)
