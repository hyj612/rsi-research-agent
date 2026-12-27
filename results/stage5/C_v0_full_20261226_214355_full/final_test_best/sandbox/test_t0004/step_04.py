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
original_length = len(df)
df = df.drop_duplicates()
dup_removed = original_length - len(df)
# Skip rows with missing Macro-F1 values
missing_skipped = df['Macro-F1'].isna().sum()
df = df.dropna(subset=['Macro-F1'])
# Calculate means and standard deviations
method_scores = {}
method_stds = {}
per_method = {}
insufficient_n_methods = set()
for method in df['Method'].unique():
    subset = df[df['Method'] == method]
    if len(subset) < 2:
        insufficient_n_methods.add(method)
        continue
    mean = subset['Macro-F1'].mean()
    std = subset['Macro-F1'].std(ddof=1)
    method_scores[method] = round(mean, 6)
    method_stds[method] = round(std, 6)
    per_method[method] = {'best_seed': subset['Macro-F1'].idxmax(), 'worst_seed': subset['Macro-F1'].idxmin(), 'seed_range': round(subset['Macro-F1'].max() - subset['Macro-F1'].min(), 6)}
# Find the best method
best_method = min(method_scores.keys(), key=lambda x: (method_scores[x], x))
tied_methods = [method for method in method_scores.keys() if method_scores[method] == method_scores[best_method]]
ranking = sorted(tied_methods, key=lambda x: (method_scores[x], x))
best_method = ranking[0]
method_scores = {k: float(v) for k, v in method_scores.items()}
evidence = {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
answer = {
    'best_method': best_method,
    'tied_methods': tied_methods,
    'method_scores': method_scores,
    'evidence': evidence,
    'method_stds': {k: float(v) for k, v in method_stds.items()},
    'per_method': per_method,
    'insufficient_n_methods': list(insufficient_n_methods)
}
print(answer)
