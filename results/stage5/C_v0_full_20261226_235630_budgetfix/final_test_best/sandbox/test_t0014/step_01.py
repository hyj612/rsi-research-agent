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
elif df['Macro-F1'].isna().any():
    df = df.dropna(subset=['Macro-F1'])
    missing_skipped = df['Macro-F1'].isna().sum()
else:
    missing_skipped = 0
# Remove duplicate rows
original_len = len(df)
df = df.drop_duplicates()
dup_removed = original_len - len(df)
# Group by Method and calculate means and standard deviations
method_groups = df.groupby('Method')
method_scores = method_groups['Macro-F1'].mean().to_dict()
method_stds = method_groups['Macro-F1'].std(ddof=1).to_dict()
# Find the method with the highest mean
best_method = min(method_scores.keys(), key=lambda x: (x, -method_scores[x]))
best_mean = method_scores[best_method]
tied_methods = [m for m in method_scores.keys() if method_scores[m] == best_mean]
insufficient_n_methods = [m for m in method_scores.keys() if len(method_groups.get_group(m)) < 2]
ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
evidence = {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
print(f'method_scores: {method_scores}')
print(f'method_stds: {method_stds}')
print(f'best_method: {best_method}')
print(f'best_mean: {best_mean}')
print(f'tied_methods: {tied_methods}')
print(f'insufficient_n_methods: {insufficient_n_methods}')
print(f'ranking: {ranking}')
print(f'evidence: {evidence}')
