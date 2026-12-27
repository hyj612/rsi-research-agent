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
# Calculate per-method details
per_method_details = {}
for method in df['Method'].unique():
    method_df = df[df['Method'] == method]
    best_seed = method_df.loc[method_df['Macro-F1'].idxmax(), 'Seed']
    worst_seed = method_df.loc[method_df['Macro-F1'].idxmin(), 'Seed']
    seed_range = method_df['Seed'].max() - method_df['Seed'].min()
    per_method_details[method] = {'best_seed': best_seed, 'worst_seed': worst_seed, 'seed_range': seed_range}
# Prepare the final answer
answer = {
    'method_scores': method_scores,
    'method_stds': method_stds,
    'ranking': ranking,
    'best_method': best_method,
    'tied_methods': tied_methods,
    'insufficient_n_methods': insufficient_n_methods,
    'evidence': {'dup_removed': df.shape[0] - df.drop_duplicates().shape[0], 'missing_skipped': df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]},
    'per_method': per_method_details,
    'best_mean': round(max(grouped['mean']), 6),
    'seed_ranges': {method: round(detail['seed_range'], 6) for method, detail in per_method_details.items()}
}
print(answer)
