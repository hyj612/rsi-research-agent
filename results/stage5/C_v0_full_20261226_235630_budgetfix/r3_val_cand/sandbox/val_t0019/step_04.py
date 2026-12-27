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
# Correcting the best_method based on the highest mean score
method_scores = df.groupby('Method')['Macro-F1'].mean().to_dict()
best_method = min(method_scores.keys(), key=lambda x: (method_scores[x], x))
# Ensure best_method is correctly identified as the one with the highest mean score
if method_scores[best_method] != max(method_scores.values()):
    best_method = max(method_scores.keys(), key=lambda x: method_scores[x])
# Re-calculate tied_methods
if len(tied_methods) == 0 or best_method not in tied_methods:
    tied_methods = [k for k, v in method_scores.items() if v == method_scores[best_method]]
# Prepare the final answer
answer = {
    'method_scores': method_scores,
    'method_stds': df.groupby('Method')['Macro-F1'].std(ddof=1).to_dict(),
    'ranking': sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x)),
    'best_method': best_method,
    'tied_methods': tied_methods,
    'insufficient_n_methods': [],
    'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
}
# Print the final answer for verification
print(answer)
