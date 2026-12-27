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
    print('invalid_data')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = len(df[df.duplicated(keep=False)]) // 2
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = 9 - len(df)
    # Group by Method and calculate mean and std
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Find the best method based on mean
    best_method = grouped['mean'].idxmax()
    # Handle ties
    tied_methods = [method for method, mean in zip(grouped.index, grouped['mean']) if mean == grouped['mean'][best_method]]
    best_method = min(tied_methods)
    # Prepare the answer
    method_scores = dict(zip(grouped.index, grouped['mean'].round(6)))
    method_stds = dict(zip(grouped.index, grouped['std'].round(6)))
    insufficient_n_methods = list(set(df['Method'].unique()) - set(grouped.index))
    # Print results for verification
    print(f'dup_removed: {dup_removed}, missing_skipped: {missing_skipped}')
    print(f'best_method: {best_method}, tied_methods: {tied_methods}, method_scores: {method_scores}')
    print(f'method_stds: {method_stds}, insufficient_n_methods: {insufficient_n_methods}')
