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
    dup_removed = len(df[df.duplicated()])
    df.drop_duplicates(inplace=True)
    # Skip rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = len(df[df['Macro-F1'].isna()])
    # Group by Method and Seed to find best and worst seeds for each method
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].mean().reset_index()
    per_method = {}
    method_scores = {}
    method_stds = {}
    insufficient_n_methods = []
    for method in df['Method'].unique():
        method_df = grouped[grouped['Method'] == method]
        if len(method_df) >= 2:
            best_seed = method_df.loc[method_df['Macro-F1'].idxmax(), 'Seed']
            worst_seed = method_df.loc[method_df['Macro-F1'].idxmin(), 'Seed']
            seed_range = method_df['Macro-F1'].max() - method_df['Macro-F1'].min()
            per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
            method_scores[method] = round(method_df['Macro-F1'].mean(), 6)
            method_stds[method] = round(method_df['Macro-F1'].std(ddof=1), 6)
        else:
            insufficient_n_methods.append(method)
    # Find the most stable method based on standard deviation
    if method_stds:
        most_stable_method = min(method_stds, key=method_stds.get)
    else:
        most_stable_method = None
    # Print results for verification
    print('per_method:', per_method)
    print('most_stable_method:', most_stable_method)
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('dup_removed:', dup_removed)
    print('missing_skipped:', missing_skipped)
