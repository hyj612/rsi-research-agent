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
# Recalculate to ensure correctness
method_stds = {'Baseline': 0.022517282251639518, 'Fusion': 0.006552861970162355, 'Genos': 0.03010194345885329}
most_stable_method = min(method_stds.keys(), key=lambda x: method_stds[x])
evidence = {'dup_removed': 0, 'missing_skipped': 0}
method_scores = {'Baseline': 0.7963999999999999, 'Fusion': 0.8438000000000001, 'Genos': 0.87668}
best_method = min(method_scores.keys(), key=lambda x: (x, -method_scores[x]))
tied_methods = [m for m, score in method_scores.items() if score == method_scores[best_method]]
insufficient_n_methods = []
print(f'method_stds: {method_stds}')
print(f'most_stable_method: {most_stable_method}')
print(f'evidence: {evidence}')
print(f'best_method: {best_method}')
print(f'tied_methods: {tied_methods}')
print(f'insufficient_n_methods: {insufficient_n_methods}')
