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
# Reinitialize variables to avoid NameError
method_scores = {'Baseline': 0.80295, 'Genos': 0.885983, 'Fusion': 0.825933}
dup_removed = 0
missing_skipped = 0
# Calculate pairwise differences
methods = list(method_scores.keys())
pairwise_diffs = {}
for m1, m2 in combinations(methods, 2):
    diff = abs(method_scores[m1] - method_scores[m2])
    pairwise_diffs[f'{m1}|{m2}'] = round(diff, 6)
max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
max_diff = pairwise_diffs[max_diff_pair]
print({"method_scores": method_scores, "pairwise_diffs": pairwise_diffs, "max_diff_pair": max_diff_pair, "max_diff": max_diff})
