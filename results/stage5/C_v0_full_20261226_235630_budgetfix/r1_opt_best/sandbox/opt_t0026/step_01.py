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
    print('status: invalid_data')
    print('issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = len(df[df.duplicated(keep=False)]) // 2
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
    # Group by Method and Seed to calculate means and standard deviations
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].mean().reset_index()
    # Calculate per-method statistics
    method_scores = grouped.groupby('Method')['Macro-F1'].mean().to_dict()
    method_stds = grouped.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
    # Find the method with the highest mean score
    best_method = min(method_scores.keys(), key=lambda x: (x, -method_scores[x]))
    best_mean = method_scores[best_method]
    # Identify tied methods
    tied_methods = [m for m in method_scores.keys() if method_scores[m] == best_mean]
    # Methods with insufficient samples
    insufficient_n_methods = [m for m in method_scores.keys() if grouped[grouped['Method'] == m].shape[0] < 2]
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'most_stable_method: {min(tied_methods)}')
    print(f'evidence: {{"dup_removed": {dup_removed}, "missing_skipped": {missing_skipped}}}')
    print(f'best_mean: {best_mean}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
