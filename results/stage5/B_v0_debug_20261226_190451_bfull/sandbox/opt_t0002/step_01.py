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
    print('status: invalid_data, issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    original_len = len(df)
    df.drop_duplicates(inplace=True)
    dup_removed = original_len - len(df)
    # Skip rows with missing Macro-F1 values
    original_len_after_dup = len(df)
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = original_len_after_dup - len(df)
    # Calculate means and standard deviations
    grouped = df.groupby('Method')['Macro-F1']
    method_scores = grouped.mean().to_dict()
    method_stds = grouped.std(ddof=1).to_dict()
    # Find the method with the lowest standard deviation
    most_stable_method = min(method_stds.keys(), key=lambda x: (method_stds[x], x))
    best_mean = method_scores[most_stable_method]
    # Identify tied methods
    tied_methods = [m for m, std in method_stds.items() if std == method_stds[most_stable_method]]
    # Methods with insufficient samples
    insufficient_n_methods = [m for m, group in grouped.groups.items() if len(group) < 2]
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'most_stable_method: {most_stable_method}')
    print(f'evidence: {{"dup_removed": {dup_removed}, "missing_skipped": {missing_skipped}}}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
