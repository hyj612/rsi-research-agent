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
# Check if the necessary column 'Macro_F1' exists
if 'Macro_F1' not in df.columns:
    print('missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro_F1 values
    df.dropna(subset=['Macro_F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    df.reset_index(drop=True, inplace=True)
    # Group by Method and calculate mean and standard deviation
    grouped = df.groupby('Method')['Macro_F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    # Find the best method based on mean value
    best_method = min(grouped.index[grouped['mean'] == grouped['mean'].max()], key=str)
    # Methods with less than 2 samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Ranking methods by mean value
    ranking = sorted(grouped.index, key=lambda x: (-grouped.loc[x, 'mean'], x))
    # Methods tied for the best mean
    tied_methods = [m for m in ranking if grouped.loc[m, 'mean'] == grouped.loc[best_method, 'mean']]
    # Best mean value
    best_mean = round(grouped.loc[best_method, 'mean'], 6)
    # Print results for verification
    print(f'dup_removed: {dup_removed}, missing_skipped: {missing_skipped}')
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_method: {best_method}')
    print(f'tied_methods: {tied_methods}')
    print(f'ranking: {ranking}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'best_mean: {best_mean}')
