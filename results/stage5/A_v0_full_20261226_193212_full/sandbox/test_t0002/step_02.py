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
# Handle the case where Fusion has no valid samples
if np.isnan(method_stds['Fusion']):
    method_stds['Fusion'] = None
    insufficient_n_methods.append('Fusion')
else:
    # Calculate the range of seeds for each method
    per_method = {}
    for method in method_scores.keys():
        seeds = df[df['Method'] == method]['Seed'].unique()
        best_seed = seeds[np.argmax(grouped.get_group(method))]
        worst_seed = seeds[np.argmin(grouped.get_group(method))]
        seed_range = max(seeds) - min(seeds)
        per_method[method] = {'best_seed': best_seed, 'worst_seed': worst_seed, 'seed_range': seed_range}
print(f'per_method: {per_method}')
