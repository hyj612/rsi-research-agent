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
    dup_removed = len(df[df.duplicated()])
    df.drop_duplicates(inplace=True)
    # Skip rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = len(df[df['Macro-F1'].isna()])
    # Calculate means and standard deviations
    grouped = df.groupby('Method')['Macro-F1']
    method_scores = grouped.mean().to_dict()
    method_stds = grouped.std(ddof=1).to_dict()
    best_mean = max(method_scores.values())
    tied_methods = [k for k, v in method_scores.items() if v == best_mean]
    best_method = min(tied_methods)
    insufficient_n_methods = [k for k, v in grouped.count().to_dict().items() if v < 2]
    ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
    per_method = {}
    for method in method_scores.keys():
        seeds = df[df['Method'] == method]['Seed'].tolist()
        best_seed = seeds[np.argmax(grouped.get_group(method).values)]
        worst_seed = seeds[np.argmin(grouped.get_group(method).values)]
        seed_range = max(grouped.get_group(method).values) - min(grouped.get_group(method).values)
        per_method[method] = {'best_seed': best_seed, 'worst_seed': worst_seed, 'seed_range': round(seed_range, 6)}
    print(f'method_scores: {method_scores}')
    print(f'method_stds: {method_stds}')
    print(f'best_mean: {round(best_mean, 6)}')
    print(f'tied_methods: {tied_methods}')
    print(f'best_method: {best_method}')
    print(f'ranking: {ranking}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
    print(f'evidence: {{"dup_removed": {dup_removed}, "missing_skipped": {missing_skipped}}}')
    print(f'per_method: {per_method}')
