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
elif df['Macro-F1'].isnull().any():
    df = df.dropna(subset=['Macro-F1'])
    missing_skipped = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
else:
    missing_skipped = 0
# Remove duplicate rows
original_shape = df.shape[0]
df = df.drop_duplicates()
dup_removed = original_shape - df.shape[0]
# Group by Method and calculate mean and std for each method
method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
method_stds = df.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
# Find the best method based on mean score
best_method = min(method_scores.keys(), key=lambda x: (method_scores[x], x))
# Get the ranking of methods
ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
# Identify tied methods
methods_with_same_best_score = [m for m in method_scores.keys() if method_scores[m] == method_scores[best_method]]
tied_methods = sorted(methods_with_same_best_score)
# Insufficient sample size methods
insufficient_n_methods = [m for m in method_scores.keys() if df[df['Method'] == m].shape[0] < 2]
# Correcting best_method to be the one with highest mean score
best_method = ranking[0]
# Print results for verification
print(f'method_scores: {method_scores}')
print(f'method_stds: {method_stds}')
print(f'ranking: {ranking}')
print(f'best_method: {best_method}')
print(f'tied_methods: {tied_methods}')
print(f'insufficient_n_methods: {insufficient_n_methods}')
print(f'dup_removed: {dup_removed}')
print(f'missing_skipped: {missing_skipped}')
