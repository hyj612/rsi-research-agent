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
from itertools import combinations
# Recalculate method_scores to ensure it's in scope
methods = df['Method'].unique()
method_scores = {}
for method in methods:
    method_df = df[df['Method'] == method]
    if len(method_df) >= 2:
        macro_f1_values = method_df['Macro-F1'].values
        method_scores[method] = round(np.mean(macro_f1_values), 6)
# Calculate pairwise differences
pairwise_diffs = {}
for m1, m2 in combinations(method_scores.keys(), 2):
    diff = abs(method_scores[m1] - method_scores[m2])
    pairwise_diffs[f'{m1}|{m2}'] = round(diff, 6)
# Find the maximum difference pair
max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
max_diff = pairwise_diffs[max_diff_pair]
print({"pairwise_diffs": pairwise_diffs, "max_diff_pair": max_diff_pair, "max_diff": max_diff})
