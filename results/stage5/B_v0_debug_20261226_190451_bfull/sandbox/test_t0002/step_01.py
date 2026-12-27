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
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    # Group by Method and Seed to calculate means and stds
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].mean().reset_index()
    # Calculate per-method means
    method_means = grouped.groupby('Method')['Macro-F1'].mean().to_dict()
    # Calculate per-method standard deviations
    method_stds = grouped.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
    # Find the method with the highest mean
    best_method = min([k for k, v in method_means.items() if v == max(method_means.values())])
    # Identify tied methods
    tied_methods = [k for k, v in method_means.items() if v == max(method_means.values())]
    # Methods with insufficient samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Print results for verification
    print(f'method_stds: {method_stds}')
    print(f'most_stable_method: {best_method}')
    print(f'evidence: {{"dup_removed": {dup_removed}, "missing_skipped": {missing_skipped}}}')
    print(f'method_scores: {method_means}')
    print(f'best_mean: {max(method_means.values()):.6f}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
