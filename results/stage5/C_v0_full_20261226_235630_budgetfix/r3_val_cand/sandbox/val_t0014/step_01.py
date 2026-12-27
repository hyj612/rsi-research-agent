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
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate means and standard deviations
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Calculate the number of removed duplicates and skipped missing values
    dup_removed = df.shape[0] - df.drop_duplicates().shape[0]
    missing_skipped = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
    # Filter out methods with less than 2 valid samples
    insufficient_n_methods = [method for method, group in df.groupby('Method') if len(group) < 2]
    # Calculate per-method statistics
    method_scores = dict(zip(grouped.index, grouped['mean']))
    method_stds = dict(zip(grouped.index, grouped['std']))
    # Find the method with the highest mean score
    best_method = min([k for k, v in method_scores.items() if v == max(method_scores.values())])
    # Determine tied methods
    tied_methods = [k for k, v in method_scores.items() if v == max(method_scores.values())]
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'most_stable_method: {best_method}')
    print(f'evidence: {{"dup_removed": {dup_removed}, "missing_skipped": {missing_skipped}}}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
