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
    print('invalid_data missing_column:Macro-F1')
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
    grouped['std'] = grouped['std'].fillna(0)
    # Find the best method based on mean Macro-F1
    best_method = grouped['mean'].idxmax()
    if grouped['mean'][best_method] == grouped['mean'].min():
        best_method = min(grouped[grouped['mean'] == grouped['mean'].min()].index)
    # Methods with less than 2 valid samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Prepare the answer
    method_scores = dict(zip(grouped.index, grouped['mean'].round(6)))
    method_stds = dict(zip(grouped.index, grouped['std'].round(6)))
    per_method = {}
    for method, group in df.groupby('Method'):
        if method not in insufficient_n_methods:
            best_seed = group.loc[group['Macro-F1'].idxmax(), 'Seed']
            worst_seed = group.loc[group['Macro-F1'].idxmin(), 'Seed']
            seed_range = group['Macro-F1'].max() - group['Macro-F1'].min()
            per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    # Ranking methods by mean Macro-F1
    ranking = sorted(grouped.index, key=lambda x: (-grouped['mean'][x], x))
    # Tied methods if there are any
    tied_methods = []
    if len(ranking) > 1 and grouped['mean'][ranking[0]] == grouped['mean'][ranking[1]]:
        tied_methods = [ranking[0], ranking[1]]
    else:
        tied_methods = [ranking[0]]
    # Adjust tied_methods to be empty if no ties
    if len(tied_methods) == 1:
        tied_methods = []
    # Final answer
    answer = {
        'best_method': best_method,
        'tied_methods': tied_methods,
        'method_scores': method_scores,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
    }
    if insufficient_n_methods:
        answer['insufficient_n_methods'] = insufficient_n_methods
    print(answer)
