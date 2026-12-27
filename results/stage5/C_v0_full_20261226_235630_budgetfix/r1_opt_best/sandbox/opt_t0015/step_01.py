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
# Remove duplicates
original_len = len(df)
df = df.drop_duplicates()
dup_removed = original_len - len(df)
# Filter out missing Macro-F1 values
missing_skipped = df['Macro-F1'].isna().sum()
df = df.dropna(subset=['Macro-F1'])
# Group by Method and calculate mean Macro-F1
method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
sorted_methods = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
best_method = sorted_methods[0]
best_mean = method_scores[best_method]
tied_methods = [m for m in sorted_methods if method_scores[m] == best_mean]
insufficient_n_methods = []
for method in set(df['Method']):
    if df[df['Method'] == method].shape[0] < 2:
        insufficient_n_methods.append(method)
method_scores = {k: round(v, 6) for k, v in method_scores.items()}
insufficient_n_methods = list(set(insufficient_n_methods))
print(f'method_scores: {method_scores}')
print(f'best_method: {best_method}')
print(f'tied_methods: {tied_methods}')
print(f'insufficient_n_methods: {insufficient_n_methods}')
print(f'dup_removed: {dup_removed}')
print(f'missing_skipped: {missing_skipped}')
