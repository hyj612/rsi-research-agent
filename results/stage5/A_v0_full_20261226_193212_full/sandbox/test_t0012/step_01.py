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
    print('{'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'}')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Calculate the best method based on mean Macro-F1
    best_method = grouped['mean'].idxmax()
    # Find methods with the same mean score as the best method
    tied_methods = [method for method, score in grouped['mean'].items() if np.isclose(score, grouped.loc[best_method, 'mean'], atol=1e-6)]
    # Sort methods by mean score (descending) and name (ascending)
    sorted_methods = sorted(tied_methods, key=lambda x: (-grouped.loc[x, 'mean'], x))
    # Determine the best method considering ties
    best_method = sorted_methods[0]
    # Calculate the gap between the best method and the second-best method
    if len(sorted_methods) > 1:
        second_best_method = sorted_methods[1]
        mean_gap = grouped.loc[best_method, 'mean'] - grouped.loc[second_best_method, 'mean']
    else:
        mean_gap = None
    # Check if there are any insufficient samples
    insufficient_n_methods = [method for method, count in df['Method'].value_counts().items() if count < 2]
    # Prepare the answer dictionary
    answer = {
        'best_method': best_method,
        'mean_gap': round(mean_gap, 6) if mean_gap is not None else None,
        'has_tie': len(tied_methods) > 1,
        'evidence': {'dup_removed': df.duplicated().sum(), 'missing_skipped': df['Macro-F1'].isna().sum()},
        'method_scores': dict(grouped['mean']),
        'method_stds': dict(grouped['std']),
        'best_mean': round(grouped.loc[best_method, 'mean'], 6),
        'tied_methods': tied_methods,
        'insufficient_n_methods': insufficient_n_methods
    }
    print(answer)
