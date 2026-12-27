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
# Remove duplicates
original_shape = df.shape[0]
df = df.drop_duplicates()
dup_removed = original_shape - df.shape[0]
# Group by Method and calculate mean and std
method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
method_stds = df.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
# Find methods with less than 2 samples
insufficient_n_methods = [m for m, n in df.groupby('Method')['Macro-F1'].count().to_dict().items() if n < 2]
# Calculate best method
best_method = min(method_scores.keys(), key=lambda x: (method_scores[x], x))
tied_methods = [k for k, v in method_scores.items() if v == method_scores[best_method]]
# Ranking
ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
# Print results for verification
print('method_scores:', method_scores)
print('method_stds:', method_stds)
print('ranking:', ranking)
print('best_method:', best_method)
print('insufficient_n_methods:', insufficient_n_methods)
print('evidence:', {'dup_removed': dup_removed, 'missing_skipped': missing_skipped})
