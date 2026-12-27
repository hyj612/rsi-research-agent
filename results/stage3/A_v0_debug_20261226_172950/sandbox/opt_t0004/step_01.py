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
    print('invalid_data')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Find the best method based on mean Macro-F1
    best_method = grouped['mean'].idxmax()
    # Handle ties
    tied_methods = [method for method, mean in zip(grouped.index, grouped['mean']) if mean == grouped['mean'][best_method]]
    best_method = min(tied_methods)
    # Get scores and standard deviations
    method_scores = dict(zip(grouped.index, grouped['mean']))
    method_stds = dict(zip(grouped.index, grouped['std']))
    # Insufficient samples check
    insufficient_n_methods = [method for method, count in df['Method'].value_counts().items() if count < 2]
    # Ranking methods
    ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
    # Per-method details
    per_method = {}
    for method in ranking:
        seeds = df[df['Method'] == method]['Seed'].values
        best_seed = seeds[np.argmax(df[df['Method'] == method]['Macro-F1'])]
        worst_seed = seeds[np.argmin(df[df['Method'] == method]['Macro-F1'])]
        seed_range = max(df[df['Method'] == method]['Macro-F1']) - min(df[df['Method'] == method]['Macro-F1'])
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    # Print results for verification
    print(f'best_method: {best_method}, tied_methods: {tied_methods}, method_scores: {method_scores}')
