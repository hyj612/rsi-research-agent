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

# Re-calculate the grouped means and standard deviations
if 'Macro-F1' in df.columns:
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    dup_removed = df.shape[0] - df.drop_duplicates().shape[0]
    missing_skipped = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
    ranked = grouped.sort_values(by='mean', ascending=False)
    ranking = ranked.index.tolist()
    best_method = ranking[0]
    answer = {
        'method_scores': dict(zip(ranked.index, ranked['mean'].round(6))),
        'ranking': ranking,
        'best_method': best_method,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
    }
    answer['method_stds'] = dict(zip(ranked.index, ranked['std'].round(6)))
    answer['best_mean'] = answer['method_scores'][best_method]
    answer['tied_methods'] = [best_method] if len(ranking) == 1 or ranking[0] != ranking[1] else [ranking[0], ranking[1]]
    answer['insufficient_n_methods'] = []
    print(answer)
else:
    print('status: invalid_data')
    print('issue: missing_column:Macro-F1')
