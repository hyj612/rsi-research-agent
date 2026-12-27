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
    print('Status: invalid_data\nIssue: missing_column:Macro-F1')
else:
    # Remove duplicates and handle missing values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    dup_removed = df.shape[0] - len(df)
    missing_skipped = df[df['Macro-F1'].isnull()].shape[0]
    # Group by Method and calculate mean and std
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    best_mean = max(method_scores.values())
    tied_methods = [k for k, v in method_scores.items() if v == best_mean]
    best_method = min(tied_methods)
    insufficient_n_methods = []
    for method in df['Method'].unique():
        if df[df['Method'] == method].shape[0] < 2:
            insufficient_n_methods.append(method)
    # Handle Fusion's std
    if np.isnan(method_stds['Fusion']):
        method_stds['Fusion'] = None
    print(f'Method Scores: {method_scores}\nBest Mean: {best_mean}\nTied Methods: {tied_methods}\nInsufficient N Methods: {insufficient_n_methods}\nDup Removed: {dup_removed}\nMissing Skipped: {missing_skipped}\nMethod Stds: {method_stds}\nMost Stable Method: {best_method}')
