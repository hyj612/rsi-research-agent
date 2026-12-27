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
# Correctly handle the case where Fusion has no valid samples
fusion_std = method_stds.get('Fusion')
if fusion_std is None or np.isnan(fusion_std):
    method_stds['Fusion'] = None
    insufficient_n_methods.append('Fusion')
else:
    # Calculate the range of seeds for each method
    per_method = {}
    for method in method_scores.keys():
        seeds = df[df['Method'] == method]['Seed'].unique()
        macro_f1_values = grouped.get_group(method).values
        best_seed = seeds[np.argmax(macro_f1_values)]
        worst_seed = seeds[np.argmin(macro_f1_values)]
        seed_range = max(seeds) - min(seeds)
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': float(seed_range)}
print(f'per_method: {per_method}')
