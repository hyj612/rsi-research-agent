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
    per_method = {m: {'best_seed': df[df['Method'] == m]['Macro-F1'].idxmax(), 'worst_seed': df[df['Method'] == m]['Macro-F1'].idxmin(), 'seed_range': df[df['Method'] == m]['Macro-F1'].max() - df[df['Method'] == m]['Macro-F1'].min()} for m in method_scores.keys()}
    ranking = sorted(method_scores.items(), key=lambda x: (-x[1], x[0]))
    tied_methods = [m for m, score in ranking if score == method_scores[ranking[0][0]]]
    print(f'dup_removed: {dup_removed}, missing_skipped: {missing_skipped}')
    print(f'best_method: {best_method}, tied_methods: {tied_methods}, method_scores: {method_scores}')
    print(f'method_stds: {method_stds}, per_method: {per_method}, ranking: {ranking}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
