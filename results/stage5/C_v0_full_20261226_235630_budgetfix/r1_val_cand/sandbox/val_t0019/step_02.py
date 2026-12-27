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
from scipy.stats import ttest_ind_from_stats

# Continue from previous step
# Calculate the ranking based on mean values
ranked = grouped.sort_values(by='mean', ascending=False)
ranking = ranked.index.tolist()
best_method = ranking[0]

# Prepare the answer dictionary
answer = {
    'method_scores': dict(zip(ranked.index, ranked['mean'].round(6))),
    'ranking': ranking,
    'best_method': best_method,
    'evidence': {'dup_removed': 0, 'missing_skipped': 0}
}

# Additional information
answer['method_stds'] = dict(zip(ranked.index, ranked['std'].round(6)))
answer['best_mean'] = answer['method_scores'][best_method]
answer['tied_methods'] = [best_method] if len(ranking) == 1 or ranking[0] != ranking[1] else [ranking[0], ranking[1]]
answer['insufficient_n_methods'] = []

# Print the answer for verification
print(answer)
