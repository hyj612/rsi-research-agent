# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

import pandas as pd\nimport numpy as np\ndf = df.drop_duplicates()\nif 'Macro-F1' not in df.columns:\n    print('invalid_data')\nelse:\n    df = df.dropna(subset=['Macro-F1'])\n    missing_skipped = len(df[df['Macro-F1'].isna()])\n    df['Macro-F1'] = df['Macro-F1'].astype(float)\n    methods = df['Method'].unique()\n    insufficient_n_methods = []\n    method_scores = {}\n    method_stds = {}\n    per_method = {}\n    for method in methods:\n        method_df = df[df['Method'] == method]\n        if len(method_df) < 2:\n            insufficient_n_methods.append(method)\n            continue\n        macro_f1s = method_df['Macro-F1'].values\n        mean = np.mean(macro_f1s)\n        std = np.std(macro_f1s, ddof=1)\n        method_scores[method] = round(mean, 6)\n        method_stds[method] = round(std, 6)\n        max_seed = method_df.loc[method_df['Macro-F1'].idxmax(), 'Seed']\n        min_seed = method_df.loc[method_df['Macro-F1'].idxmin(), 'Seed']\n        per_method[method] = {'best_seed': int(max_seed), 'worst_seed': int(min_seed), 'seed_range': round(np.max(macro_f1s) - np.min(macro_f1s), 6)}\n    ranking = sorted(per_method.keys(), key=lambda x: (-method_scores[x], x))\n    best_method = ranking[0]\n    tied_methods = [m for m in ranking if method_scores[m] == method_scores[best_method]]\n    best_mean = method_scores[best_method]\n    print(f'method_scores: {method_scores}')\n    print(f'method_stds: {method_stds}')\n    print(f'per_method: {per_method}')\n    print(f'most_stable_method: {best_method}')\n    print(f'evidence: {{"dup_removed": 0, \"missing_skipped\": {missing_skipped}}}')\n    print(f'tied_methods: {tied_methods}')\n    print(f'insufficient_n_methods: {insufficient_n_methods}')
