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
# Group by Method and calculate mean and std
method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
method_stds = df.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
# Find the best method based on mean score
best_method = min(method_scores.keys(), key=lambda x: (-method_scores[x], x))
tied_methods = [k for k, v in method_scores.items() if v == method_scores[best_method]]
insufficient_n_methods = [m for m, n in df.groupby('Method').size().to_dict().items() if n < 2]
# Prepare per_method dictionary
per_method = {}
for method in method_scores.keys():
    if method not in insufficient_n_methods:
        seeds = df[df['Method'] == method]['Seed'].tolist()
        best_seed = seeds[np.argmax(df[df['Method'] == method]['Macro-F1'])]
        worst_seed = seeds[np.argmin(df[df['Method'] == method]['Macro-F1'])]
        seed_range = max(df[df['Method'] == method]['Macro-F1']) - min(df[df['Method'] == method]['Macro-F1'])
        per_method[method] = {'best_seed': best_seed, 'worst_seed': worst_seed, 'seed_range': round(seed_range, 6)}
print('method_scores:', method_scores)
print('method_stds:', method_stds)
print('per_method:', per_method)
print('best_method:', best_method)
print('tied_methods:', tied_methods)
print('insufficient_n_methods:', insufficient_n_methods)
print('dup_removed:', dup_removed)
print('missing_skipped:', missing_skipped)
