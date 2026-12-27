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
    print({'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'})
else:
    # Remove duplicates and handle missing values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    dup_removed = df.shape[0] - len(df)
    df.reset_index(drop=True, inplace=True)
    missing_skipped = 0
    methods = df['Method'].unique()
    method_scores = {}
    method_stds = {}
    per_method = {}
    insufficient_n_methods = []
    for method in methods:
        method_df = df[df['Method'] == method]
        if method_df.shape[0] < 2:
            insufficient_n_methods.append(method)
            continue
        macro_f1_values = method_df['Macro-F1'].values
        mean_score = np.mean(macro_f1_values)
        std_dev = np.std(macro_f1_values, ddof=1)
        best_seed_idx = np.argmax(macro_f1_values)
        worst_seed_idx = np.argmin(macro_f1_values)
        best_seed = method_df.iloc[best_seed_idx]['Seed']
        worst_seed = method_df.iloc[worst_seed_idx]['Seed']
        seed_range = np.max(macro_f1_values) - np.min(macro_f1_values)
        method_scores[method] = round(mean_score, 6)
        method_stds[method] = round(std_dev, 6)
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    # Determine the most stable method
    best_method = min(method_stds.keys(), key=lambda x: (method_stds[x], x))
    tied_methods = [method for method in method_stds.keys() if method_stds[method] == method_stds[best_method]]
    # Ranking by mean score
    ranking = sorted(method_scores.items(), key=lambda x: (-x[1], x[0]))
    best_mean = ranking[0][1]
    print({'method_scores': method_scores, 'method_stds': method_stds, 'most_stable_method': best_method, 'ranking': ranking, 'best_mean': best_mean, 'tied_methods': tied_methods, 'insufficient_n_methods': insufficient_n_methods, 'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}})
