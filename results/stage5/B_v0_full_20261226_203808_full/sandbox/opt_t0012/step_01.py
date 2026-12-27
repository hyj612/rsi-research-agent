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
df = df.dropna(subset=['Macro-F1'])
missing_skipped = original_length - dup_removed - len(df)
# Group by Method and calculate mean and std of Macro-F1
method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
method_stds = df.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
# Find methods with insufficient samples
insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
# Calculate the best method and its mean score
best_method = min(method_scores.keys(), key=lambda x: (-method_scores[x], x))
best_mean = method_scores[best_method]
# Check for ties
methods_with_best_mean = [m for m, s in method_scores.items() if round(s, 6) == round(best_mean, 6)]
tied_methods = methods_with_best_mean
# Calculate gaps between the best method and others
other_methods = [m for m in method_scores.keys() if m != best_method]
gaps = [(method, round(best_mean - method_scores[method], 6)) for method in other_methods]
mean_gap = np.mean([gap[1] for gap in gaps]) if gaps else None
# Determine if there is a tie
has_tie = len(tied_methods) > 1 or (len(tied_methods) == 1 and tied_methods[0] != best_method)
ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
evidence = {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
print(f'best_method: {best_method}, best_mean: {best_mean}, mean_gap: {mean_gap}, has_tie: {has_tie}, ranking: {ranking}, evidence: {evidence}, insufficient_n_methods: {insufficient_n_methods}')
