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
# Group by Method and calculate mean Macro-F1
method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
# Calculate pairwise differences
methods = list(method_scores.keys())
pairwise_diffs = {}
for i in range(len(methods)):
    for j in range(i + 1, len(methods)):
        diff = abs(method_scores[methods[i]] - method_scores[methods[j]])
        key = '|'.join(sorted([methods[i], methods[j]]))
        pairwise_diffs[key] = round(diff, 6)
# Find the pair with the maximum difference
max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
max_diff = pairwise_diffs[max_diff_pair]
# Determine the best method
best_method = min(method_scores, key=lambda k: (-method_scores[k], k))
# Check consistency
if best_method != min(method_scores, key=lambda k: (-method_scores[k], k)) or method_scores[best_method] != max(method_scores.values()):
    raise ValueError('Inconsistent results')
# Prepare answer
evidence = {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
answer = {
    'method_scores': method_scores,
    'pairwise_diffs': pairwise_diffs,
    'max_diff_pair': max_diff_pair,
    'max_diff': max_diff,
    'evidence': evidence,
    'best_method': best_method,
    'tied_methods': [best_method] if all(method_scores[method] == method_scores[best_method] for method in methods) else [],
    'insufficient_n_methods': []
}
print(answer)
