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
# Check if the necessary column exists
if 'Macro-F1' not in df.columns:
    print('status: invalid_data')
    print('issue: missing_column:Macro-F1')
df['Macro-F1'] = pd.to_numeric(df['Macro-F1'], errors='coerce')
df.dropna(subset=['Macro-F1'], inplace=True)
dup_count = df.duplicated().sum()
df.drop_duplicates(inplace=True)
skipped_count = len(df[df['Macro-F1'].isna()])
df.reset_index(drop=True, inplace=True)
grouped = df.groupby('Method')['Macro-F1']
method_scores = {}
method_stds = {}
per_method = {}
for method, group in grouped:
    scores = group.values
    if len(scores) >= 2:
        method_scores[method] = round(np.mean(scores), 6)
        method_stds[method] = round(np.std(scores, ddof=1), 6)
        per_method[method] = {'best_seed': group.idxmax(), 'worst_seed': group.idxmin(), 'seed_range': group.max() - group.min()}
    else:
        skipped_count += len(scores)
print('method_scores:', method_scores)
print('method_stds:', method_stds)
print('per_method:', per_method)
print('evidence:', {'dup_removed': dup_count, 'missing_skipped': skipped_count})
