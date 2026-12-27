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
    # Remove duplicates and rows with missing Macro-F1 values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method to calculate statistics
    grouped = df.groupby('Method')
    method_stats = {}
    for name, group in grouped:
        seeds = group['Seed'].values
        macro_f1s = group['Macro-F1'].values
        if len(macro_f1s) < 2:
            continue
        mean = np.mean(macro_f1s)
        std = np.std(macro_f1s, ddof=1)
        best_seed = seeds[np.argmax(macro_f1s)]
        worst_seed = seeds[np.argmin(macro_f1s)]
        seed_range = max(macro_f1s) - min(macro_f1s)
        method_stats[name] = {'mean': round(mean, 6), 'std': round(std, 6), 'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    # Prepare the answer
    per_method = {name: {'best_seed': stats['best_seed'], 'worst_seed': stats['worst_seed'], 'seed_range': stats['seed_range']} for name, stats in method_stats.items()}
    method_scores = {name: stats['mean'] for name, stats in method_stats.items()}
    method_stds = {name: stats['std'] for name, stats in method_stats.items()}
    best_mean = max(method_scores.values())
    tied_methods = [name for name, score in method_scores.items() if np.isclose(score, best_mean)]
    best_method = min(tied_methods)
    ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
    insufficient_n_methods = [name for name, group in grouped if len(group) < 2]
    evidence = {'dup_removed': len(df) - len(df.drop_duplicates()), 'missing_skipped': sum(grouped['Macro-F1'].apply(lambda x: x.isnull().sum()))}
    print(per_method, method_scores, method_stds, best_mean, tied_methods, ranking, insufficient_n_methods, evidence)
