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
    dup_removed = len(df[df.duplicated()])
    df.drop_duplicates(inplace=True)
    # Skip rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = len(df[df['Macro-F1'].isna()])
    # Group by Method and calculate mean and std
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    # Find the best method
    best_method = min(method_scores.keys(), key=lambda x: (method_scores[x], x))
    # Calculate ranking
    ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
    # Identify tied methods
    tied_methods = [x for x in ranking if method_scores[x] == method_scores[ranking[0]]]
    # Insufficient sample size methods
    insufficient_n_methods = []
    for method in df['Method'].unique():
        if df[df['Method'] == method].shape[0] < 2:
            insufficient_n_methods.append(method)
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'ranking: {ranking}')
    print(f'best_method: {best_method}')
    print(f'tied_methods: {tied_methods}')
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: {missing_skipped}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
