# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

import json
# Convert np.float64 to float for JSON compatibility
method_scores = {k: float(v) for k, v in method_scores.items()}
method_stds = {k: float(v) for k, v in method_stds.items()}
# Determine the most stable method based on the smallest sample standard deviation
most_stable_method = min(tied_methods, key=lambda x: (method_stds.get(x, float('inf')), x))
# Prepare the final answer dictionary
answer = {
    'method_scores': method_scores,
    'method_stds': method_stds,
    'best_method': best_method,
    'tied_methods': tied_methods,
    'most_stable_method': most_stable_method,
    'dup_removed': dup_removed,
    'missing_skipped': missing_skipped,
    'insufficient_n_methods': insufficient_n_methods,
    'per_method': per_method
}
print(json.dumps(answer, indent=2))
