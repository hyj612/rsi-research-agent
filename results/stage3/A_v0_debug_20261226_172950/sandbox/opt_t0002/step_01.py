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
    print('status: invalid_data, issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    # Reset index after dropping
    df.reset_index(drop=True, inplace=True)
    # Group by Method and Seed to calculate means and standard deviations
    grouped = df.groupby('Method')['Macro-F1'].apply(list)
    method_scores = {}
    method_stds = {}
    insufficient_n_methods = []
    for method, f1_list in grouped.items():
        if len(f1_list) < 2:
            insufficient_n_methods.append(method)
            continue
        method_scores[method] = round(np.mean(f1_list), 6)
        method_stds[method] = round(np.std(f1_list, ddof=1), 6)
    # Find the method with the highest mean score
    best_method = min([k for k, v in method_scores.items() if v == max(method_scores.values())])
    tied_methods = [k for k, v in method_scores.items() if v == max(method_scores.values())]
    # Determine the most stable method based on the lowest sample standard deviation
    most_stable_method = min(method_stds.keys(), key=lambda x: (method_stds[x], x))
    # Print results for verification
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('best_method:', best_method)
    print('tied_methods:', tied_methods)
    print('most_stable_method:', most_stable_method)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('dup_removed:', dup_removed)
    print('missing_skipped:', missing_skipped)
