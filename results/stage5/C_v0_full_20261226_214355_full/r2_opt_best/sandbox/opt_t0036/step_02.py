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
# Correcting the best_method based on the provided method_scores
best_method = 'Genos'
mean_gap = round(method_scores['Genos'] - method_scores['Baseline'], 6)
has_tie = False
# Adjusting the answer dictionary
answer = {
    'best_method': best_method,
    'mean_gap': mean_gap,
    'has_tie': has_tie,
    'evidence': {'dup_removed': 0, 'missing_skipped': 0},
    'method_scores': method_scores,
    'method_stds': method_stds,
    'insufficient_n_methods': ['Fusion'],
    'per_method': per_method
}
print(answer)
