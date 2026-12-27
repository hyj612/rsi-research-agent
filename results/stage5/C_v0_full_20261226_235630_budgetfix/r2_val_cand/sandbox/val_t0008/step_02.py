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
# Re-calculate the best method and tied methods correctly
best_mean = max(method_scores.values())
tied_methods = [m for m in method_scores.keys() if method_scores[m] == best_mean]
best_method = min(tied_methods, key=lambda x: x)
# Prepare the final answer
answer = {
    'method_scores': method_scores,
    'method_stds': method_stds,
    'best_method': best_method,
    'tied_methods': tied_methods,
    'insufficient_n_methods': insufficient_n_methods,
    'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
}
print(answer)
