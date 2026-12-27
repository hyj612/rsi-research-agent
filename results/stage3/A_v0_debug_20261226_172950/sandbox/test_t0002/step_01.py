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
    print('{'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'}')
else:
    # Remove duplicates and handle missing values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and Seed to calculate means and stds
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].mean().reset_index()
    method_means = grouped.groupby('Method')['Macro-F1'].mean().to_dict()
    method_stds = grouped.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
    # Find the method with the highest mean
    best_method = min([k for k, v in sorted(method_means.items(), key=lambda item: (-item[1], item[0]))])
    best_mean = round(method_means[best_method], 6)
    tied_methods = [m for m, v in method_means.items() if round(v, 6) == best_mean]
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Calculate per-method seed ranges
    per_method = {}
    for method in method_means.keys():
        seeds = grouped[grouped['Method'] == method]['Seed'].tolist()
        best_seed = seeds[np.argmax(grouped[grouped['Method'] == method]['Macro-F1'].values)]
        worst_seed = seeds[np.argmin(grouped[grouped['Method'] == method]['Macro-F1'].values)]
        seed_range = max(seeds) - min(seeds)
        per_method[method] = {'best_seed': best_seed, 'worst_seed': worst_seed, 'seed_range': seed_range}
    # Prepare the answer
    answer = {
        'method_stds': method_stds,
        'most_stable_method': best_method,
        'evidence': {'dup_removed': df.shape[0] - grouped['Method'].nunique(), 'missing_skipped': df.shape[0] - grouped.shape[0]},
        'method_scores': method_means,
        'best_mean': best_mean,
        'tied_methods': tied_methods,
        'insufficient_n_methods': insufficient_n_methods,
        'per_method': per_method
    }
    print(answer)
