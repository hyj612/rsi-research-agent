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
    # Reset index after dropping
    df.reset_index(drop=True, inplace=True)
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Sort by mean in descending order, then by Method name in ascending order
    sorted_grouped = grouped.sort_values(by=['mean', 'Method'], ascending=[False, True])
    # Find the best method
    best_method = sorted_grouped.index[0]
    # Find methods with the same mean as the best method
    tied_methods = [m for m in sorted_grouped.index if sorted_grouped.loc[m, 'mean'] == sorted_grouped.loc[best_method, 'mean']]
    # Calculate scores and standard deviations for each method
    method_scores = {m: round(sorted_grouped.loc[m, 'mean'], 6) for m in sorted_grouped.index}
    method_stds = {m: round(sorted_grouped.loc[m, 'std'], 6) for m in sorted_grouped.index}
    # Get seeds for best and worst performance
    per_method = {}
    for method in sorted_grouped.index:
        method_df = df[df['Method'] == method]
        best_seed = method_df.loc[method_df['Macro-F1'].idxmax(), 'Seed']
        worst_seed = method_df.loc[method_df['Macro-F1'].idxmin(), 'Seed']
        seed_range = method_df['Macro-F1'].max() - method_df['Macro-F1'].min()
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    # Insufficient samples check
    insufficient_n_methods = [m for m, n in df['Method'].value_counts().items() if n < 2]
    # Print results for verification
    print(f'dup_removed: {dup_removed}, missing_skipped: {missing_skipped}')
    print(f'best_method: {best_method}, tied_methods: {tied_methods}, method_scores: {method_scores}')
    print(f'method_stds: {method_stds}, per_method: {per_method}, insufficient_n_methods: {insufficient_n_methods}')
