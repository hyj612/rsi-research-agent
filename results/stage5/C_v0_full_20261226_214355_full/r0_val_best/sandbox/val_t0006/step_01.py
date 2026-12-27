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
method_grouped = missing_filtered_df.groupby('Method')['Macro-F1'].agg(['mean', 'std']).reset_index()
method_grouped.columns = ['Method', 'mean', 'std']
# Sort methods by mean in descending order
sorted_methods = method_grouped.sort_values(by='mean', ascending=False)
# Find the best method
best_method = sorted_methods.iloc[0]['Method']
# Calculate the gap between the best method and the second-best method
if len(sorted_methods) > 1:
    mean_gap = round(sorted_methods.iloc[0]['mean'] - sorted_methods.iloc[1]['mean'], 6)
elif len(sorted_methods) == 1:
    mean_gap = None
else:
    mean_gap = 0
# Check for ties
if len(sorted_methods) > 1 and sorted_methods.iloc[0]['mean'] == sorted_methods.iloc[1]['mean']:
    has_tie = True
    tied_methods = [sorted_methods.iloc[0]['Method'], sorted_methods.iloc[1]['Method']]
else:
    has_tie = False
    tied_methods = []
# Prepare the answer dictionary
answer = {
    'best_method': best_method,
    'mean_gap': mean_gap,
    'has_tie': has_tie,
    'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
    'method_scores': dict(zip(method_grouped['Method'], method_grouped['mean'])),
    'method_stds': dict(zip(method_grouped['Method'], method_grouped['std'])),
    'best_mean': round(sorted_methods.iloc[0]['mean'], 6),
    'tied_methods': tied_methods,
    'insufficient_n_methods': list(set(df['Method']) - set(missing_filtered_df['Method']))
}
print(answer)
