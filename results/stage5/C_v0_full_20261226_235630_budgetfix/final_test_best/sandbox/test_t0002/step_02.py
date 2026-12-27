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
from scipy.stats import tstd

# Recalculate after handling initial checks
if 'Macro-F1' in df.columns:
    # Calculate means and standard deviations for each method
    method_means = df.groupby('Method')['Macro-F1'].mean()
    method_stds = df.groupby('Method')['Macro-F1'].apply(tstd, ddof=1)
    
    # Find the method with the highest mean
    best_method = method_means.idxmax()
    best_mean = method_means.max()
    
    # Handle tied methods
    tied_methods = [method for method, mean in method_means.items() if mean == best_mean]
    best_method = min(tied_methods)
    
    # Prepare per-method details
    per_method_details = {}
    for method in method_means.index:
        seeds = df[df['Method'] == method]['Seed'].unique()
        macro_f1_values = df[df['Method'] == method]['Macro-F1'].values
        best_seed = seeds[np.argmax(macro_f1_values)]
        worst_seed = seeds[np.argmin(macro_f1_values)]
        seed_range = max(macro_f1_values) - min(macro_f1_values)
        per_method_details[method] = {'best_seed': best_seed, 'worst_seed': worst_seed, 'seed_range': round(seed_range, 6)}
    
    # Output results
    print(f'method_stds: {dict(method_stds.round(6))}')
    print(f'most_stable_method: {best_method}')
    print(f'method_scores: {dict(method_means.round(6))}')
    print(f'best_mean: {round(best_mean, 6)}')
    print(f'tied_methods: {tied_methods}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
