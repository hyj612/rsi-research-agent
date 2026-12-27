# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

from collections import defaultdict
cleaned_df = result['df']
dup_removed = result['removed_dups']
missing_skipped = 0
method_data = defaultdict(list)
for _, row in cleaned_df.iterrows():
    if pd.isna(row['Macro-F1']):
        missing_skipped += 1
        continue
    method_data[row['Method']].append(row['Macro-F1'])

# Calculate means and standard deviations
method_scores = {}
method_stds = {}
for method, f1s in method_data.items():
    if len(f1s) >= 2:
        method_scores[method] = np.mean(f1s)
        method_stds[method] = np.std(f1s, ddof=1)
    else:
        missing_skipped += len(f1s)

print(method_scores)
print(method_stds)
evidence = {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
print(evidence)
