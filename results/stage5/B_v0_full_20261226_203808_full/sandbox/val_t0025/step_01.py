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
if 'Macro_F1' not in df.columns:
    print('{{\"status\": \"invalid_data\", \"issue\": \"missing_column:Macro_F1\"}}')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro_F1 values
    df.dropna(subset=['Macro_F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    # Group by Method and calculate mean and standard deviation of Macro_F1
    grouped = df.groupby('Method')['Macro_F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    # Find the best method based on mean Macro-F1
    best_method = min(method_scores.keys(), key=lambda x: (-method_scores[x], x))
    best_mean = round(method_scores[best_method], 6)
    # Identify tied methods
    tied_methods = [m for m in method_scores.keys() if round(method_scores[m], 6) == best_mean]
    # Insufficient sample size methods
    insufficient_n_methods = [m for m in df['Method'].unique() if df[df['Method'] == m].shape[0] < 2]
    # Ranking methods by mean Macro-F1
    ranking = sorted(tied_methods, key=lambda x: (x, -method_scores[x]))
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'ranking: {ranking}')
    print(f'best_method: {best_method}')
    print(f'evidence: {{\"dup_removed\": {dup_removed}, \"missing_skipped\": {missing_skipped}}}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
