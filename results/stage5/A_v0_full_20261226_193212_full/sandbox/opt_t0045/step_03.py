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
from itertools import combinations
# 计算两两方法间的绝对差值
pairwise_diffs = {}
methods = list(df['Method'].unique())
for method1, method2 in combinations(methods, 2):
    diff = abs(method_scores[method1] - method_scores[method2])
    key = '|'.join(sorted([method1, method2]))
    pairwise_diffs[key] = round(diff, 6)
# 找出最大差值及其对应的配对
max_diff = max(pairwise_diffs.values())
max_diff_pair = [pair for pair, diff in pairwise_diffs.items() if diff == max_diff][0]
print({"pairwise_diffs": pairwise_diffs, "max_diff_pair": max_diff_pair, "max_diff": max_diff})
