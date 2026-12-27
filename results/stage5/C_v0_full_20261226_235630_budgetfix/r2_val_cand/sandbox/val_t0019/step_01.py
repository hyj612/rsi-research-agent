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
    print('status: invalid_data')
    print('issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    df.reset_index(drop=True, inplace=True)
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    # Find the best method based on mean Macro-F1
    best_method = min(grouped.index[grouped['mean'] == grouped['mean'].max()], key=str)
    # Get methods with insufficient samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Calculate per-method seed ranges
    per_method = {}
    for method, group in df.groupby('Method'):
        if method not in insufficient_n_methods:
            seeds = group['Seed'].values
            per_method[method] = {'best_seed': int(seeds[np.argmax(group['Macro-F1'])]),
                                  'worst_seed': int(seeds[np.argmin(group['Macro-F1'])]),
                                  'seed_range': max(seeds) - min(seeds)}
    # Determine tied methods
    tied_methods = list(grouped[grouped['mean'] == grouped['mean'].max()].index)
    # Create ranking
    ranking = sorted(tied_methods, key=lambda x: (method_scores[x], x), reverse=True)
    # Print results for verification
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('ranking:', ranking)
    print('best_method:', best_method)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('per_method:', per_method)
    print('tied_methods:', tied_methods)
    print('dup_removed:', dup_removed)
    print('missing_skipped:', missing_skipped)
