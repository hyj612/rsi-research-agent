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
# Re-calculate the required variables to ensure they are defined
if 'Macro-F1' not in df.columns:
    print('{"status": "invalid_data", "issue": "missing_column:Macro-F1"}')
else:
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    insufficient_n_methods = [method for method, group in df.groupby('Method') if len(group) < 2]
    best_method = grouped['mean'].idxmax()
    tied_methods = [method for method, mean in grouped['mean'].items() if np.isclose(mean, grouped['mean'][best_method], atol=1e-6)]
    ranking = sorted(tied_methods, key=lambda x: (-grouped['mean'][x], x))
    method_scores = {method: round(grouped['mean'][method], 6) for method in grouped.index}
    method_stds = {method: round(grouped['std'][method], 6) for method in grouped.index}
    best_mean = round(grouped['mean'][best_method], 6)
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
