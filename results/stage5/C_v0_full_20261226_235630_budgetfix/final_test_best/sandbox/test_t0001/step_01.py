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
    # Remove rows with missing Macro-F1 values
    df = df.dropna(subset=['Macro-F1'])
    missing_skipped = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
else:
    missing_skipped = 0
# Remove duplicate rows
original_rows = df.shape[0]
df = df.drop_duplicates()
dup_removed = original_rows - df.shape[0]
# Group by Method and calculate mean and standard deviation
method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
method_stds = df.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
# Find methods with less than 2 samples
insufficient_n_methods = [m for m, n in df.groupby('Method')['Macro-F1'].count().to_dict().items() if n < 2]
# Calculate the best method based on mean Macro-F1
best_method = min(method_scores.keys(), key=lambda x: (-method_scores[x], x))
tied_methods = [m for m in method_scores.keys() if method_scores[m] == method_scores[best_method]]
# Ranking methods by mean Macro-F1
ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
# Print results for verification
print('method_scores:', method_scores)
print('method_stds:', method_stds)
print('ranking:', ranking)
print('best_method:', best_method)
print('insufficient_n_methods:', insufficient_n_methods)
print('dup_removed:', dup_removed)
print('missing_skipped:', missing_skipped)
