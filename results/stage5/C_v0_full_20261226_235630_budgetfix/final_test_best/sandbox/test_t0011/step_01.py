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
# Check if the necessary columns are present
if 'Macro-F1' not in df.columns:
    print('status: invalid_data')
    print('issue: missing_column:Macro-F1')
elif df['Macro-F1'].isna().any():
    # Remove rows with missing Macro-F1 values
    df = df.dropna(subset=['Macro-F1'])
    missing_skipped = df.shape[0] - len(df)
else:
    missing_skipped = 0
# Remove duplicate rows
original_shape = df.shape[0]
df = df.drop_duplicates()
dup_removed = original_shape - df.shape[0]
# Group by Method and Seed to find unique combinations
unique_combinations = df.groupby(['Method', 'Seed']).size().reset_index(name='count')
# Filter out methods with less than 2 unique seeds
methods_with_enough_seeds = unique_combinations[unique_combinations['count'] >= 2]['Method'].unique()
insufficient_n_methods = [method for method in df['Method'].unique() if method not in methods_with_enough_seeds]
# Calculate mean and standard deviation for each method
method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
method_stds = df.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
# Sort methods by mean score (descending), then alphabetically
sorted_methods = sorted(method_scores.items(), key=lambda x: (-x[1], x[0]))
best_method = sorted_methods[0][0]
tied_methods = [method[0] for method in sorted_methods if method[1] == sorted_methods[0][1]]
# Find best and worst seeds for each method
per_method = {}
for method in methods_with_enough_seeds:
    method_df = df[df['Method'] == method]
    max_f1 = method_df['Macro-F1'].max()
    min_f1 = method_df['Macro-F1'].min()
    best_seed = method_df[method_df['Macro-F1'] == max_f1]['Seed'].iloc[0]
    worst_seed = method_df[method_df['Macro-F1'] == min_f1]['Seed'].iloc[0]
    per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(max_f1 - min_f1, 6)}
print(per_method)
print(most_stable_method := min(tied_methods))
print(method_scores)
print(insufficient_n_methods)
evidence = {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
answer = {'per_method': per_method, 'most_stable_method': most_stable_method, 'method_scores': method_scores, 'evidence': evidence, 'method_stds': method_stds, 'best_mean': sorted_methods[0][1], 'tied_methods': tied_methods, 'insufficient_n_methods': insufficient_n_methods}
print(answer)
