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
# Filter out methods with less than 2 seeds
methods_with_enough_seeds = unique_combinations[unique_combinations['count'] >= 2]['Method'].unique()
insufficient_n_methods = [method for method in df['Method'].unique() if method not in methods_with_enough_seeds]
# Calculate mean and standard deviation for each method
method_scores = df[df['Method'].isin(methods_with_enough_seeds)].groupby('Method')['Macro-F1'].agg(['mean', 'std'])
method_scores = method_scores.rename(columns={'mean': 'score', 'std': 'std_dev'})
method_scores = method_scores.round(6)
method_scores = method_scores.sort_values(by='score', ascending=False)
if not method_scores.empty:
    best_mean = method_scores.iloc[0]['score']
    tied_methods = []
    for index, row in method_scores.iterrows():
        if row['score'] == best_mean:
            tied_methods.append(index)
    best_method = min(tied_methods)
else:
    best_mean = None
    best_method = None
    tied_methods = []
# Calculate per-method stability metrics
per_method = {}
for method in methods_with_enough_seeds:
    method_df = df[df['Method'] == method]
    max_f1 = method_df['Macro-F1'].max()
    min_f1 = method_df['Macro-F1'].min()
    best_seed = method_df[method_df['Macro-F1'] == max_f1]['Seed'].iloc[0]
    worst_seed = method_df[method_df['Macro-F1'] == min_f1]['Seed'].iloc[0]
    seed_range = round(max_f1 - min_f1, 6)
    per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': seed_range}
print(per_method)
print('most_stable_method:', best_method)
print('method_scores:', method_scores.to_dict()['score'])
print('evidence:', {'dup_removed': dup_removed, 'missing_skipped': missing_skipped})
print('insufficient_n_methods:', insufficient_n_methods)
print('tied_methods:', tied_methods)
