# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

import pandas as pd\nimport numpy as np\ndf = df[df['Macro-F1'].notna()].drop_duplicates()\ndup_removed = len(df) - len(df.drop_duplicates())\nmissing_skipped = sum(df['Macro-F1'].isnull())\nmethods = df['Method'].unique()\nmethod_scores = {}\nmethod_stds = {}\nper_method = {}\ninsufficient_n_methods = []\nfor method in methods:\n    method_df = df[df['Method'] == method]\n    if len(method_df) < 2:\n        insufficient_n_methods.append(method)\n        continue\n    macro_f1s = method_df['Macro-F1'].values\n    mean = np.mean(macro_f1s)\n    std = np.std(macro_f1s, ddof=1)\n    method_scores[method] = round(mean, 6)\n    method_stds[method] = round(std, 6)\n    best_seed = method_df.loc[macro_f1s.argmax(), 'Seed']\n    worst_seed = method_df.loc[macro_f1s.argmin(), 'Seed']\n    per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(max(macro_f1s) - min(macro_f1s), 6)}\nsorted_methods = sorted(method_scores.items(), key=lambda x: (-x[1], x[0]))\nbest_method = sorted_methods[0][0]\ntied_methods = [m for m, s in sorted_methods if s == method_scores[best_method]]\nmost_stable_method = min(tied_methods, key=lambda x: method_stds[x])\nprint(per_method)\nprint(most_stable_method)
