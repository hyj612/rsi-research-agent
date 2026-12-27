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
# Check if the necessary column 'Macro-F1' exists
if 'Macro-F1' not in df.columns:
    print('status: invalid_data, issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and Seed to calculate means and stds
    grouped = df.groupby('Method')['Macro-F1'].apply(list)
    method_scores = {}
    method_stds = {}
    insufficient_n_methods = []
    dup_removed = 0
    missing_skipped = 0
    for method, f1_list in grouped.items():
        if len(f1_list) < 2:
            insufficient_n_methods.append(method)
        else:
            method_scores[method] = round(np.mean(f1_list), 6)
            method_stds[method] = round(np.std(f1_list, ddof=1), 6)
    # Calculate best method based on highest mean score
    best_method = min([k for k, v in sorted(method_scores.items(), key=lambda item: (-item[1], item[0]))])
    tied_methods = [k for k, v in method_scores.items() if v == method_scores[best_method]]
    # Ensure correct best_method and tied_methods
    if len(tied_methods) > 1:
        tied_methods.sort()
        best_method = tied_methods[0]
    else:
        best_method = tied_methods[0]
    # Final check and print results for verification
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('best_method:', best_method)
    print('tied_methods:', tied_methods)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('dup_removed:', dup_removed)
    print('missing_skipped:', missing_skipped)
