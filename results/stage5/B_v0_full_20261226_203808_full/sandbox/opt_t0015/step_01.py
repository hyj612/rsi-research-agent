# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

from itertools import combinations
import numpy as np
# Re-declare method_scores to avoid NameError
method_scores = {'Baseline': 0.80162, 'Fusion': 0.83934, 'Genos': 0.86082}
# Calculate pairwise differences
methods = list(method_scores.keys())
pairwise_diffs = {}
for m1, m2 in combinations(methods, 2):
    diff = abs(method_scores[m1] - method_scores[m2])
    pairwise_diffs[f'{m1}|{m2}'] = round(diff, 6)
max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
max_diff = pairwise_diffs[max_diff_pair]
print(f'pairwise_diffs: {pairwise_diffs}')
print(f'max_diff_pair: {max_diff_pair}')
print(f'max_diff: {max_diff}')
