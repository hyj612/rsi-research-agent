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
# Recalculate the necessary variables from scratch
if 'Macro-F1' not in df.columns:
    print('status: invalid_data')
    print('issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = len(df[df.duplicated()])
    df.drop_duplicates(inplace=True)
    # Skip rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = len(df[df['Macro-F1'].isna()])
    # Calculate means and standard deviations
    grouped = df.groupby('Method')['Macro-F1']
    method_scores = grouped.mean().to_dict()
    method_stds = grouped.std(ddof=1).to_dict()
    # Find the best method
    best_method = min(method_scores.keys(), key=lambda x: (method_scores[x], x))
    best_mean = method_scores[best_method]
    tied_methods = [m for m in method_scores.keys() if method_scores[m] == best_mean]
    insufficient_n_methods = [m for m in method_scores.keys() if len(grouped.get_group(m)) < 2]
    # Find the minimum standard deviation
    min_std = min(method_stds.values())
    tied_methods_stds = [m for m in method_stds.keys() if method_stds[m] == min_std]
    most_stable_method = min(tied_methods_stds, key=lambda x: (x, method_scores[x]))
    # Prepare the final answer dictionary
    answer = {
        'method_scores': method_scores,
        'method_stds': method_stds,
        'most_stable_method': most_stable_method,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
        'best_mean': best_mean,
        'tied_methods': tied_methods,
        'insufficient_n_methods': insufficient_n_methods,
        'ranking': sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
    }
    print(answer)
