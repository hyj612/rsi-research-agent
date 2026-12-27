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
# Drop rows with missing Macro-F1 values
missing_skipped = df['Macro-F1'].isna().sum()
df = df.dropna(subset=['Macro-F1'])
# Group by Method and calculate mean and std of Macro-F1
method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
method_stds = df.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
# Find methods with insufficient samples
insufficient_n_methods = [m for m, n in df.groupby('Method').size().items() if n < 2]
# Determine the best method and its mean score
best_method = min(method_scores.keys(), key=lambda x: (method_scores[x], x))
best_mean = method_scores[best_method]
# Check for ties
methods_sorted = sorted(method_scores.items(), key=lambda item: (-item[1], item[0]))
tied_methods = [methods_sorted[0][0]] + [m for m, s in methods_sorted[1:] if round(s, 6) == round(methods_sorted[0][1], 6)]
# Calculate the gap between the best method and the next best
if len(tied_methods) > 1:
    tied_methods.remove(best_method)
    next_best_mean = min([method_scores[m] for m in tied_methods])
else:
    next_best_mean = methods_sorted[1][1]
mean_gap = round(best_mean - next_best_mean, 6)
has_tie = len(tied_methods) > 1
print(f'best_method: {best_method}, mean_gap: {mean_gap}, has_tie: {has_tie}')
