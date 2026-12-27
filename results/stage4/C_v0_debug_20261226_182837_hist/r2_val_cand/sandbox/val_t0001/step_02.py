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
# Continue from previous step to finalize the answer
# Calculate evidence
missing_skipped = df[df['Macro-F1'].isna()].shape[0]
dup_removed = df.shape[0] - df.drop_duplicates().shape[0]
evidence = {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
# Prepare the final answer
answer = {
    'method_scores': method_scores,
    'method_stds': method_stds,
    'ranking': ranking,
    'best_method': best_method,
    'tied_methods': tied_methods,
    'insufficient_n_methods': insufficient_n_methods,
    'best_mean': best_mean,
    'evidence': evidence
}
print(answer)
