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
# Check for missing or duplicate rows
missing_rows = df['Macro-F1'].isna().sum()
duplicate_rows = df.duplicated().sum()
if missing_rows > 0:
    print(f'Missing values in Macro-F1 column: {missing_rows}')
if duplicate_rows > 0:
    print(f'Duplicate rows: {duplicate_rows}')
# Remove duplicates and rows with missing Macro-F1 values
df_cleaned = df.drop_duplicates().dropna(subset=['Macro-F1'])
# Calculate mean and standard deviation for each method
method_scores = df_cleaned.groupby('Method')['Macro-F1'].mean().round(6).to_dict()
method_stds = df_cleaned.groupby('Method')['Macro-F1'].std(ddof=1).round(6).to_dict()
# Find the best method based on highest mean Macro-F1
best_method = max(method_scores.keys(), key=lambda x: (method_scores[x], -ord(x[0])))
tied_methods = [method for method, score in method_scores.items() if score == method_scores[best_method]]
# Determine ranking
ranking = sorted(tied_methods, key=lambda x: (-method_scores[x], x))
# Insufficient sample size methods
insufficient_n_methods = [method for method, count in df_cleaned['Method'].value_counts().items() if count < 2]
# Print results for verification
print(f'Method scores: {method_scores}')
print(f'Method standard deviations: {method_stds}')
print(f'Best method: {best_method}')
print(f'Tied methods: {tied_methods}')
print(f'Ranking: {ranking}')
print(f'Insufficient sample size methods: {insufficient_n_methods}')
evidence = {'dup_removed': duplicate_rows, 'missing_skipped': missing_rows}
answer = {'method_scores': method_scores, 'method_stds': method_stds, 'ranking': ranking, 'best_method': best_method, 'evidence': evidence, 'tied_methods': tied_methods, 'insufficient_n_methods': insufficient_n_methods}
print(f'Answer: {answer}')
