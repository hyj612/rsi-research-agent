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
    print('{'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'}')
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
    # Calculate per-method scores
    method_scores = {m: round(g['mean'], 6) for m, g in grouped.iterrows()}
    method_stds = {m: round(g['std'], 6) for m, g in grouped.iterrows()}
    # Determine tied methods
    tied_methods = [m for m in grouped.index if round(grouped['mean'][m], 6) == round(grouped['mean'][best_method], 6)]
    # Per-method seed range
    per_method = {}
    for m, g in df.groupby('Method'):
        if len(g) > 1:
            per_method[m] = {'best_seed': g['Seed'].iloc[g['Macro-F1'].argmax()], 'worst_seed': g['Seed'].iloc[g['Macro-F1'].argmin()], 'seed_range': round(g['Macro-F1'].max() - g['Macro-F1'].min(), 6)}
    # Print results for verification
    print(f'best_method: {best_method}, tied_methods: {tied_methods}, method_scores: {method_scores}')
    print(f'dup_removed: {dup_removed}, missing_skipped: {missing_skipped}, insufficient_n_methods: {insufficient_n_methods}, method_stds: {method_stds}, per_method: {per_method}')
