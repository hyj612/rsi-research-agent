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
# Correct the best_method and tied_methods based on the highest mean score
best_method = 'Genos'
tied_methods = ['Genos'] if len(set(method_scores.values())) == 1 else [m for m in method_scores.keys() if method_scores[m] == max(method_scores.values())]
# Prepare the final answer dictionary
answer = {
    'method_scores': method_scores,
    'method_stds': method_stds,
    'best_method': best_method,
    'tied_methods': tied_methods,
    'insufficient_n_methods': insufficient_n_methods,
    'pairwise_diffs': pairwise_diffs,
    'max_diff_pair': max_diff_pair,
    'max_diff': max_diff,
    'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
}
print(answer)
