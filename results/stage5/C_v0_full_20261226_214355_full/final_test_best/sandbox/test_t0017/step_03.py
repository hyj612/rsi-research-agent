# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

import pandas as pd\nimport numpy as np\n\ndf['Macro-F1'] = pd.to_numeric(df['Macro-F1'], errors='coerce')\nvalid_df = df.dropna(subset=['Macro-F1'])\ndup_removed = df.shape[0] - valid_df.drop_duplicates(['Method', 'Seed', 'Macro-F1']).shape[0]\nmissing_skipped = df.shape[0] - valid_df.shape[0]\nmethods = valid_df['Method'].unique()\nmethod_scores = {}\nmethod_stds = {}\nper_method = {}\ninsufficient_n_methods = []\nfor method in methods:\n    method_df = valid_df[valid_df['Method'] == method]\n    if len(method_df) < 2:\n        insufficient_n_methods.append(method)\n        continue\n    macro_f1s = method_df['Macro-F1'].values\n    mean = np.mean(macro_f1s)\n    std = np.std(macro_f1s, ddof=1)\n    method_scores[method] = round(mean, 6)\n    method_stds[method] = round(std, 6)\n    best_seed = method_df.loc[method_df['Macro-F1'].idxmax(), 'Seed']\n    worst_seed = method_df.loc[method_df['Macro-F1'].idxmin(), 'Seed']\n    per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(np.max(macro_f1s) - np.min(macro_f1s), 6)}\nranking = sorted(method_scores.items(), key=lambda x: (-x[1], x[0]))\nbest_method = ranking[0][0]\ntied_methods = [m for m, score in ranking if score == ranking[0][1]]\nevidence = {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}\nprint(f'per_method: {per_method}')\nprint(f'most_stable_method: {best_method}')\nprint(f'method_scores: {method_scores}')\nprint(f'evidence: {evidence}')\nprint(f'tied_methods: {tied_methods}')\nprint(f'insufficient_n_methods: {insufficient_n_methods}')
