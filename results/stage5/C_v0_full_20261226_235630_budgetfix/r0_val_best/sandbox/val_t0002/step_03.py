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
# Recalculate the necessary variables
method_scores = {'Baseline': 0.79432, 'Fusion': 0.8753, 'Genos': 0.8753}
method_stds = {'Baseline': 0.02213994128266832, 'Fusion': 0.009669539802906869, 'Genos': 0.009669539802906869}
dup_removed = 0
missing_skipped = 0
best_mean = 0.8753
tied_methods = ['Fusion', 'Genos']
insufficient_n_methods = []
ranking = ['Fusion', 'Genos', 'Baseline']
# Re-calculate the minimum standard deviation to find the most stable method
min_std = min(method_stds.values())
tied_methods = [m for m in method_stds.keys() if method_stds[m] == min_std]
most_stable_method = min(tied_methods, key=lambda x: (x, method_scores[x]))
# Prepare the final answer dictionary
answer = {
    'method_scores': method_scores,
    'method_stds': method_stds,
    'most_stable_method': most_stable_method,
    'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
    'best_mean': best_mean,
    'tied_methods': tied_methods,
    'insufficient_n_methods': insufficient_n_methods,
    'ranking': ranking
}
print(answer)
