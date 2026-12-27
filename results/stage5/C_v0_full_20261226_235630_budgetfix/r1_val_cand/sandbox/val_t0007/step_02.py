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
from scipy.stats import ttest_ind_from_stats

# Continue from previous step
# Sort methods by mean Macro-F1 in descending order
sorted_methods = grouped.sort_values(by='mean', ascending=False).index.tolist()

# Determine the best method based on mean Macro-F1
best_method = sorted_methods[0]

# Create a dictionary to store the scores and standard deviations
method_scores = dict(grouped['mean'])
method_stds = dict(grouped['std'])

# Initialize variables for additional statistics
best_mean = method_scores[best_method]
tied_methods = []
insufficient_n_methods = []
per_method = {}

# Check for tied methods
for method in sorted_methods:
    if method != best_method and np.isclose(method_scores[method], best_mean):
        tied_methods.append(method)

# Add best_method to tied_methods if it is tied
if not tied_methods or (tied_methods and method < min(tied_methods)):
    tied_methods.insert(0, best_method)
else:
    tied_methods.append(best_method)

# Determine the ranking
ranking = tied_methods.copy()

# Additional checks for insufficient samples
for method in df['Method'].unique():
    if df[df['Method'] == method].shape[0] < 2:
        insufficient_n_methods.append(method)

# Prepare per_method details
for method in method_scores.keys():
    seeds = df[df['Method'] == method]['Seed'].tolist()
    best_seed = seeds[np.argmax(df[df['Method'] == method]['Macro-F1'])]
    worst_seed = seeds[np.argmin(df[df['Method'] == method]['Macro-F1'])]
    seed_range = max(seeds) - min(seeds)
    per_method[method] = {'best_seed': best_seed, 'worst_seed': worst_seed, 'seed_range': seed_range}

# Format the output
output = {
    'method_scores': method_scores,
    'ranking': ranking,
    'best_method': best_method,
    'evidence': {'dup_removed': 0, 'missing_skipped': 0},
    'method_stds': method_stds,
    'best_mean': best_mean,
    'tied_methods': tied_methods,
    'insufficient_n_methods': insufficient_n_methods,
    'per_method': per_method
}

print(output)
