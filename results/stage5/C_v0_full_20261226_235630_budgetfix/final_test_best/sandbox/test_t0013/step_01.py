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
    print('status: invalid_data, issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = len(df[df.duplicated(keep=False)]) // 2
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = len(df[df['Macro-F1'].isna()])
    # Group by Method and calculate mean and std
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    # Find the best method based on mean
    best_method = min(grouped.index[grouped['mean'] == grouped['mean'].max()], key=str)
    # Ranking methods by mean
    ranking = sorted(grouped.index, key=lambda x: (-grouped.loc[x, 'mean'], x))
    # Methods with less than 2 valid samples
    insufficient_n_methods = [m for m, n in df['Method'].value_counts().items() if n < 2]
    # Methods with tied means
    tied_methods = list(grouped[grouped['mean'] == grouped['mean'].max()].index)
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'ranking: {ranking}')
    print(f'best_method: {best_method}')
    print(f'evidence: {{"dup_removed": {dup_removed}, "missing_skipped": {missing_skipped}}}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
