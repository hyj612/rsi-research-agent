# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

import numpy as np
import pandas as pd
from collections import defaultdict
evidence = {'dup_removed': 0, 'missing_skipped': 0}
if 'Macro_F1' not in df.columns:
    print('invalid_data:missing_column:Macro-F1')
else:
    grouped = df.groupby(['Method', 'Seed'])['Macro_F1'].apply(list).reset_index(name='Macro_F1')
    unique_combinations = grouped.drop_duplicates(subset=['Method', 'Seed'], keep=False)
    evidence['dup_removed'] = len(grouped) - len(unique_combinations)
    unique_combinations.dropna(inplace=False)
    evidence['missing_skipped'] = len(grouped) - len(unique_combinations)
    methods = unique_combinations['Method'].unique()
    method_scores = {}
    method_stds = {}
    per_method = {}
    insufficient_n_methods = []
    for method in methods:
        method_df = unique_combinations[unique_combinations['Method'] == method]
        if len(method_df) >= 2:
            scores = method_df['Macro_F1'].tolist()[0]
            method_scores[method] = round(np.mean(scores), 6)
            method_stds[method] = round(np.std(scores, ddof=1), 6)
            best_seed = method_df.iloc[scores.index(max(scores))]['Seed']
            worst_seed = method_df.iloc[scores.index(min(scores))]['Seed']
            seed_range = max(scores) - min(scores)
            per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
        else:
            insufficient_n_methods.append(method)
    best_mean = max(method_scores.values()) if method_scores else None
    tied_methods = [method for method, score in method_scores.items() if round(score, 6) == best_mean]
    best_method = min(tied_methods)
    print(f'status:valid_data\nevidence:{evidence}\nmethod_scores:{method_scores}\nmethod_stds:{method_stds}\nbest_mean:{best_mean}\ntied_methods:{tied_methods}\nbest_method:{best_method}\ninsufficient_n_methods:{insufficient_n_methods}\nper_method:{per_method}')
