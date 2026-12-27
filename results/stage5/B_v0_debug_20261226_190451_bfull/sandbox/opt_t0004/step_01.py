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
    print('invalid_data: missing_column:Macro-F1')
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
    # Methods with insufficient samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Methods with the same mean score as the best method
    tied_methods = [m for m in grouped.index if grouped['mean'][m] == grouped['mean'][best_method]]
    # Scores and standard deviations of all methods
    method_scores = dict(zip(grouped.index, grouped['mean'].round(6)))
    method_stds = dict(zip(grouped.index, grouped['std'].round(6)))
    # Per-method details
    per_method = {}
    for method in grouped.index:
        seeds = df[df['Method'] == method]['Seed'].values
        best_seed = seeds[np.argmax(df[df['Method'] == method]['Macro-F1'])]
        worst_seed = seeds[np.argmin(df[df['Method'] == method]['Macro-F1'])]
        seed_range = max(df[df['Method'] == method]['Macro-F1']) - min(df[df['Method'] == method]['Macro-F1'])
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    # Ranking of methods by mean Macro-F1
    ranking = list(grouped.sort_values(by='mean', ascending=False).index)
    # Print results for verification
    print(f'best_method: {best_method}')
    print(f'tied_methods: {tied_methods}')
    print(f'method_scores: {method_scores}')
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: {missing_skipped}')
    print(f'method_stds: {method_stds}')
    print(f'ranking: {ranking}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'per_method: {per_method}')
