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
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate mean and count of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'count'])
    # Filter out methods with less than 2 valid samples
    sufficient_methods = grouped[grouped['count'] >= 2]
    # Calculate method scores and standard deviations
    method_scores = sufficient_methods['mean'].to_dict()
    method_stds = {method: np.std(df[df['Method'] == method]['Macro-F1'], ddof=1) for method in sufficient_methods.index}
    # Find the best method based on mean score
    best_method = min(sufficient_methods['mean'].idxmax(), key=lambda x: (sufficient_methods['mean'][x], x))
    # Identify tied methods
    tied_methods = [method for method in sufficient_methods.index if sufficient_methods['mean'][method] == sufficient_methods['mean'][best_method]]
    # Methods with insufficient samples
    insufficient_n_methods = list(set(df['Method'].unique()) - set(sufficient_methods.index))
    # Pairwise differences
    pairwise_diffs = {}
    for i, method1 in enumerate(sufficient_methods.index):
        for j, method2 in enumerate(sufficient_methods.index):
            if i < j:
                diff = abs(method_scores[method1] - method_scores[method2])
                pairwise_diffs[f'{method1}|{method2}'] = diff
    # Max difference pair
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    # Print results for verification
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_method: {best_method}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'pairwise_diffs: {pairwise_diffs}')
    print(f'max_diff_pair: {max_diff_pair}')
    print(f'max_diff: {max_diff}')
