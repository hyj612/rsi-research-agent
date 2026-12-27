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
    tied_methods = [method for method, mean in grouped['mean'].items() if mean == grouped['mean'][best_method]]
    best_method = min(tied_methods)
    # Prepare the answer
    method_scores = dict(grouped['mean'])
    method_stds = dict(grouped['std'])
    insufficient_n_methods = []
    per_method = {}
    for method in df['Method'].unique():
        method_df = df[df['Method'] == method]
        if len(method_df) < 2:
            insufficient_n_methods.append(method)
        else:
            best_seed = method_df.loc[method_df['Macro-F1'].idxmax(), 'Seed']
            worst_seed = method_df.loc[method_df['Macro-F1'].idxmin(), 'Seed']
            seed_range = max(method_df['Seed']) - min(method_df['Seed'])
            per_method[method] = {'best_seed': best_seed, 'worst_seed': worst_seed, 'seed_range': seed_range}
    # Print results for verification
    print(f'dup_removed: {dup_removed}, missing_skipped: {missing_skipped}')
    print(f'best_method: {best_method}, tied_methods: {tied_methods}, method_scores: {method_scores}')
    print(f'method_stds: {method_stds}, insufficient_n_methods: {insufficient_n_methods}, per_method: {per_method}')
