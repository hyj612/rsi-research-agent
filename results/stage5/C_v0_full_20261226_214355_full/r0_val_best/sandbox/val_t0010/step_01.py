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
# Remove duplicates
df.drop_duplicates(inplace=True)
# Check if 'Macro-F1' column exists
if 'Macro-F1' not in df.columns:
    print('invalid_data')
else:
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate mean and standard deviation
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Find the best method based on mean
    best_method = grouped['mean'].idxmax()
    # Get all methods with the same highest mean
    tied_methods = list(grouped[grouped['mean'] == grouped['mean'].max()].index)
    # Sort tied methods alphabetically
    tied_methods.sort()
    # Determine the best method among tied ones
    best_method = tied_methods[0]
    # Prepare the answer dictionary
evidence = {'dup_removed': len(df) - len(df.drop_duplicates()), 'missing_skipped': len(df) - len(df.dropna(subset=['Macro-F1']))}
method_scores = dict(zip(grouped.index, grouped['mean'].round(6)))
method_stds = dict(zip(grouped.index, grouped['std'].round(6)))
ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
insufficient_n_methods = []
for method in df['Method'].unique():
    if df[df['Method'] == method].shape[0] < 2:
        insufficient_n_methods.append(method)
per_method = {}
for method in ranking:
    seeds = df[df['Method'] == method]['Seed']
    per_method[method] = {'best_seed': int(seeds[df[df['Method'] == method]['Macro-F1'].idxmax()]), 'worst_seed': int(seeds[df[df['Method'] == method]['Macro-F1'].idxmin()]), 'seed_range': round(max(seeds) - min(seeds), 6)}
print(evidence, method_scores, method_stds, ranking, insufficient_n_methods, per_method)
