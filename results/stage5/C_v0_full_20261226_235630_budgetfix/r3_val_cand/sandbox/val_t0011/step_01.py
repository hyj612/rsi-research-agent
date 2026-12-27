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
    print('status: invalid_data')
    print('issue: missing_column:Macro-F1')
else:
    # Remove duplicate rows
    df.drop_duplicates(inplace=True)
    # Count duplicates removed
    dup_removed = len(df[df.duplicated()])
    df.drop_duplicates(inplace=True)
    # Skip rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = len(df[df['Macro-F1'].isna()])
    # Group by Method and Seed to find best and worst seeds for each method
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].max().reset_index()
    per_method = {}
    method_scores = {}
    method_stds = {}
    insufficient_n_methods = []
    for method in df['Method'].unique():
        method_df = grouped[grouped['Method'] == method]
        if len(method_df) < 2:
            insufficient_n_methods.append(method)
            continue
        max_f1 = method_df['Macro-F1'].max()
        min_f1 = method_df['Macro-F1'].min()
        best_seed = method_df[method_df['Macro-F1'] == max_f1]['Seed'].values[0]
        worst_seed = method_df[method_df['Macro-F1'] == min_f1]['Seed'].values[0]
        seed_range = round(max_f1 - min_f1, 6)
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': seed_range}
        method_scores[method] = round(method_df['Macro-F1'].mean(), 6)
        method_stds[method] = round(method_df['Macro-F1'].std(ddof=1), 6)
    # Find the most stable method based on standard deviation
    most_stable_method = min(method_stds, key=method_stds.get)
    # Sort methods by mean score
    sorted_methods = sorted(method_scores.items(), key=lambda x: (x[1], x[0]), reverse=True)
    ranking = [method for method, _ in sorted_methods]
    # Handle ties
    tied_methods = [ranking[0]]
    for i in range(1, len(ranking)):
        if sorted_methods[i][1] == sorted_methods[i-1][1]:
            tied_methods.append(ranking[i])
        else:
            break
    # Ensure consistency
    assert ranking[0] == most_stable_method
    assert method_scores[most_stable_method] == max(method_scores.values())
    assert most_stable_method in tied_methods
    # Print results for verification
    print(per_method)
    print(most_stable_method)
    print(insufficient_n_methods)
    print(dup_removed)
    print(missing_skipped)
