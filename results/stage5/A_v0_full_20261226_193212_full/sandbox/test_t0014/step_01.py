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
methods = df['Method'].unique()
method_scores = {}
method_stds = {}
tied_methods = []
insufficient_n_methods = []
for method in methods:
    method_df = df[df['Method'] == method]
    if method_df.shape[0] < 2:
        insufficient_n_methods.append(method)
        continue
    macro_f1s = method_df['Macro-F1'].dropna()
    if macro_f1s.shape[0] < 2:
        insufficient_n_methods.append(method)
        continue
    method_scores[method] = macro_f1s.mean()
    method_stds[method] = macro_f1s.std(ddof=1)
    evidence['missing_skipped'] += method_df.shape[0] - macro_f1s.shape[0]
sorted_methods = sorted(method_scores.items(), key=lambda x: (-x[1], x[0]))
best_mean = sorted_methods[0][1]
for method, score in sorted_methods:
    if round(score, 6) == round(best_mean, 6):
        tied_methods.append(method)
best_method = min(tied_methods)
ranking = [method for method, _ in sorted_methods]
print('method_scores:', method_scores)
print('method_stds:', method_stds)
print('best_method:', best_method)
print('ranking:', ranking)
print('evidence:', evidence)
print('insufficient_n_methods:', insufficient_n_methods)
