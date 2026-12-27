# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

import json
# Ensure all necessary variables are defined and accessible
method_scores = method_grouped.set_index('Method')['mean'].to_dict()
method_stds = method_grouped.set_index('Method')['std'].to_dict()
insufficient_n_methods = [m for m in counts if counts[m] < 2]
per_method_details = {}
for method in method_scores:
    seeds = missing_filtered_df[missing_filtered_df['Method'] == method]['Seed'].tolist()
    per_method_details[method] = {
        'best_seed': max(seeds),
        'worst_seed': min(seeds),
        'seed_range': max(seeds) - min(seeds)
    }
# Convert per_method_details to a format that can be printed
per_method_details_str = json.dumps(per_method_details, indent=2)
# Print the full answer structure for verification
answer = {
    'best_method': best_method,
    'mean_gap': mean_gap,
    'has_tie': len(tied_methods) > 1,
    'evidence': evidence,
    'method_scores': method_scores,
    'method_stds': method_stds,
    'best_mean': best_mean,
    'tied_methods': tied_methods,
    'insufficient_n_methods': insufficient_n_methods,
    'per_method': per_method_details
}
print(json.dumps(answer, indent=2))
