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
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].mean().reset_index()
    # Calculate per-method means and stds
    method_means = grouped.groupby('Method')['Macro-F1'].mean()
    method_stds = grouped.groupby('Method')['Macro-F1'].std(ddof=1)
    # Find methods with insufficient samples
    insufficient_n_methods = [m for m, g in grouped.groupby('Method') if len(g) < 2]
    # Determine the best method based on highest mean
    best_method = method_means.idxmax()
    # Handle ties
    tied_methods = [m for m, v in method_means.items() if v == method_means[best_method]]
    best_method = min(tied_methods)
    # Prepare the answer dictionary
    answer = {
        'method_stds': dict(method_stds.round(6)),
        'most_stable_method': best_method,
        'evidence': {'dup_removed': df.shape[0] - grouped.shape[0], 'missing_skipped': df.shape[0] - grouped.dropna(subset=['Macro-F1']).shape[0]},
        'method_scores': dict(method_means.round(6)),
        'best_mean': round(method_means[best_method], 6),
        'tied_methods': tied_methods,
        'insufficient_n_methods': insufficient_n_methods
    }
    print(answer)
