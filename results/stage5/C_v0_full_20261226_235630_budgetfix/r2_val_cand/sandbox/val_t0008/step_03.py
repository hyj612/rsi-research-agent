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
# Reuse the previously calculated variables
method_scores = {'Baseline': 0.79295, 'Fusion': 0.883475, 'Genos': 0.883475}
method_stds = {'Baseline': 0.020985312323940637, 'Fusion': 0.022639401493855814, 'Genos': 0.022639401493855814}
dup_removed = 0
missing_skipped = 0
insufficient_n_methods = []
# Re-calculate the best method and tied methods correctly
best_mean = max(method_scores.values())
tied_methods = [m for m in method_scores.keys() if method_scores[m] == best_mean]
best_method = min(tied_methods, key=lambda x: x)
# Prepare the final answer
answer = {
    'method_scores': method_scores,
    'method_stds': method_stds,
    'most_stable_method': best_method,
    'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
}
print(answer)
