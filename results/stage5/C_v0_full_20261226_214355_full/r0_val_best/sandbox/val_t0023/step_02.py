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

# Correct the most_stable_method based on the lowest standard deviation
most_stable_method = min(grouped[grouped['std'] == grouped['std'].min()].index)

# Ensure best_method is consistent with ranking
best_method = ranking[0] if ranking else None

# Ensure method_scores has the correct max value
max_score_method = max(method_scores, key=method_scores.get)

# Ensure tied_methods includes best_method
if best_method != max_score_method:
    tied_methods.append(best_method)

# Final answer
answer = {
    'per_method': per_method,
    'most_stable_method': most_stable_method,
    'method_scores': method_scores,
    'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
}

print(answer)
