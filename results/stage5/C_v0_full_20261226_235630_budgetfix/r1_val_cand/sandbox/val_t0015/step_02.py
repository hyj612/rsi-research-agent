# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

from itertools import combinations
pairwise_diffs = {}
methods = list(method_scores.keys())
for m1, m2 in combinations(methods, 2):
    diff = abs(method_scores[m1] - method_scores[m2])
    key = '|'.join(sorted([m1, m2]))
    pairwise_diffs[key] = round(diff, 6)
max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
max_diff = pairwise_diffs[max_diff_pair]
ranking = sorted(methods, key=lambda x: (-method_scores[x], x))
best_method = ranking[0]
tied_methods = [best_method] if len(ranking) == 1 else [ranking[0]] + [ranking[i] for i in range(1, len(ranking)) if method_scores[ranking[i]] == method_scores[ranking[0]] and ranking[i] < ranking[0]]
insufficient_n_methods = []
for method, group in grouped:
    if len(group) < 2:
        insufficient_n_methods.append(method)
answer = {
    'method_scores': method_scores,
    'method_stds': method_stds,
    'per_method': per_method,
    'best_mean': method_scores[best_method],
    'best_method': best_method,
    'tied_methods': tied_methods,
    'insufficient_n_methods': insufficient_n_methods,
    'pairwise_diffs': pairwise_diffs,
    'max_diff_pair': max_diff_pair,
    'max_diff': max_diff,
    'evidence': {'dup_removed': dup_count, 'missing_skipped': skipped_count}
}
print(answer)
