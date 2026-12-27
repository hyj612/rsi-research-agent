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
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    # Group by Method and Seed to calculate means and stds
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].mean().reset_index()
    # Calculate per-method means and stds
    method_means = grouped.groupby('Method')['Macro-F1'].mean().to_dict()
    method_stds = grouped.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
    # Find the method(s) with the highest mean
    best_mean = max(method_means.values())
    tied_methods = [m for m, v in method_means.items() if np.isclose(v, best_mean)]
    best_method = min(tied_methods)
    # Identify methods with insufficient samples
    insufficient_n_methods = [m for m, g in grouped.groupby('Method') if len(g) < 2]
    # Calculate per-method seed ranges
    per_method = {}
    for method in method_means.keys():
        seeds = grouped[grouped['Method'] == method]['Seed'].unique()
        best_seed = seeds[np.argmax(grouped[grouped['Method'] == method]['Macro-F1'])]
        worst_seed = seeds[np.argmin(grouped[grouped['Method'] == method]['Macro-F1'])]
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': max(seeds) - min(seeds)}
    # Prepare the answer dictionary
    answer = {
        'method_stds': method_stds,
        'most_stable_method': best_method,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
        'method_scores': method_means,
        'best_mean': round(best_mean, 6),
        'tied_methods': tied_methods,
        'insufficient_n_methods': insufficient_n_methods,
        'per_method': per_method
    }
    print(answer)
