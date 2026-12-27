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
# Check if the necessary column 'Macro-F1' exists
if 'Macro-F1' not in df.columns:
    print('Status: invalid_data, issue: missing_column:Macro-F1')
else:
    # Remove duplicate rows
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Count removed duplicates and skipped missing values
    dup_removed = len(df[df.duplicated()])
    missing_skipped = len(df[df['Macro-F1'].isna()])
    # Filter out methods with less than 2 valid samples
    insufficient_n_methods = df.groupby('Method').filter(lambda x: len(x) < 2).Method.unique().tolist()
    # Calculate means and standard deviations
    grouped = df.groupby('Method')['Macro-F1']
    method_scores = grouped.mean().to_dict()
    method_stds = grouped.std(ddof=1).to_dict()
    # Find the method with the highest mean
    best_method = min(method_scores.keys(), key=lambda x: (x, -method_scores[x]))
    # Methods tied for the highest mean
    tied_methods = [m for m in method_scores.keys() if method_scores[m] == method_scores[best_method]]
    # Print results for verification
    print(f'Method Scores: {method_scores}')
    print(f'Method Stds: {method_stds}')
    print(f'Most Stable Method: {best_method}')
    print(f'Tied Methods: {tied_methods}')
    print(f'Duplicate Removed: {dup_removed}, Missing Skipped: {missing_skipped}')
    print(f'Insufficient N Methods: {insufficient_n_methods}')
