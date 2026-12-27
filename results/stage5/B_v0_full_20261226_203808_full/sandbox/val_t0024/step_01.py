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
df.drop_duplicates(inplace=True)
dup_removed = original_len - len(df)
# Filter out rows with missing Macro-F1 values
missing_filtered_df = df.dropna(subset=['Macro-F1'])
missing_skipped = len(df) - len(missing_filtered_df)
# Group by Method and calculate mean and std of Macro-F1
method_scores = missing_filtered_df.groupby('Method')['Macro-F1'].agg(['mean', 'std']).reset_index()
method_scores.columns = ['Method', 'mean', 'std']
# Sort methods by mean in descending order
sorted_methods = method_scores.sort_values(by='mean', ascending=False).reset_index(drop=True)
# Determine the best method
best_method = sorted_methods.iloc[0]['Method']
# Calculate the gap between the best method and the second-best method
if len(sorted_methods) > 1:
    mean_gap = round(sorted_methods.iloc[0]['mean'] - sorted_methods.iloc[1]['mean'], 6)
else:
    mean_gap = None
# Check for ties
if len(sorted_methods) > 1 and sorted_methods.iloc[0]['mean'] == sorted_methods.iloc[1]['mean']:
    tied_methods = [sorted_methods.iloc[0]['Method'], sorted_methods.iloc[1]['Method']]
    best_method = min(tied_methods)
else:
    tied_methods = []
# Extract method scores and standard deviations
method_scores_dict = dict(zip(method_scores['Method'], method_scores['mean']))
method_stds_dict = dict(zip(method_scores['Method'], method_scores['std']))
# Identify methods with insufficient samples
insufficient_n_methods = list(set(df['Method']) - set(missing_filtered_df['Method']))
# Prepare per-method details
per_method_details = {}
for method in missing_filtered_df['Method'].unique():
    method_df = missing_filtered_df[missing_filtered_df['Method'] == method]
    best_seed = method_df.loc[method_df['Macro-F1'].idxmax(), 'Seed']
    worst_seed = method_df.loc[method_df['Macro-F1'].idxmin(), 'Seed']
    seed_range = method_df['Macro-F1'].max() - method_df['Macro-F1'].min()
    per_method_details[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
# Final answer
answer = {
    'best_method': best_method,
    'mean_gap': mean_gap,
    'has_tie': bool(tied_methods),
    'evidence': {
        'dup_removed': dup_removed,
        'missing_skipped': missing_skipped
    },
    'method_scores': method_scores_dict,
    'method_stds': method_stds_dict,
    'best_mean': method_scores_dict[best_method],
    'tied_methods': tied_methods,
    'insufficient_n_methods': insufficient_n_methods,
    'per_method_details': per_method_details
}
print(answer)
