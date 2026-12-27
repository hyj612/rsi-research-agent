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
else:
    # Remove duplicates and handle missing values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    dup_removed = df.shape[0] - len(df)
    missing_skipped = df[df['Macro-F1'].isnull()].shape[0]
    # Group by Method and calculate means and standard deviations
    grouped = df.groupby('Method')['Macro-F1']
    method_scores = grouped.mean().to_dict()
    method_stds = grouped.std(ddof=1).to_dict()
    # Find the method with the highest mean
    best_method = min(method_scores.keys(), key=lambda x: (x, -method_scores[x]))
    best_mean = round(method_scores[best_method], 6)
    tied_methods = [m for m in method_scores.keys() if round(method_scores[m], 6) == best_mean]
    insufficient_n_methods = [m for m in method_scores.keys() if grouped.get_group(m).shape[0] < 2]
    # Sort methods by mean score, then alphabetically
    sorted_methods = sorted(method_scores.items(), key=lambda x: (-x[1], x[0]))
    ranking = [m[0] for m in sorted_methods]
    # Determine the most stable method based on standard deviation
    most_stable_method = min(method_stds.keys(), key=lambda x: (method_stds[x], x))
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'most_stable_method: {most_stable_method}')
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: {missing_skipped}')
    print(f'best_method: {best_method}')
    print(f'best_mean: {best_mean}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'ranking: {ranking}')
