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
    print('Invalid data: missing column Macro-F1')
else:
    # Remove duplicates based on Method and Seed
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method to calculate mean and standard deviation
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Calculate the number of removed duplicates and skipped missing values
    dup_removed = df.shape[0] - df.drop_duplicates().shape[0]
    missing_skipped = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
    # Filter out methods with less than 2 valid samples
    sufficient_methods = grouped[grouped.index.map(lambda x: df[df['Method'] == x]['Macro-F1'].dropna().shape[0] >= 2)]
    # Sort methods by mean score in descending order
    sorted_methods = sufficient_methods.sort_values(by='mean', ascending=False)
    # Find the best method and its mean score
    best_method = sorted_methods.index[0]
    best_mean = sorted_methods.loc[best_method, 'mean']
    # Calculate the gap between the best method and the second-best method
    if len(sorted_methods) > 1:
        second_best_mean = sorted_methods.iloc[1]['mean']
        mean_gap = round(best_mean - second_best_mean, 6)
    else:
        mean_gap = None
    # Check for ties
    tied_methods = [best_method]
    for i in range(1, len(sorted_methods)):
        if np.isclose(sorted_methods.iloc[i]['mean'], best_mean):
            tied_methods.append(sorted_methods.index[i])
    # Sort tied methods alphabetically
    tied_methods.sort()
    # Determine if there is a tie
    has_tie = len(tied_methods) > 1
    # Prepare the answer dictionary
    answer = {
        'best_method': best_method,
        'mean_gap': mean_gap,
        'has_tie': has_tie,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
        'method_scores': dict(zip(sufficient_methods.index, sufficient_methods['mean'].round(6))),
        'method_stds': dict(zip(sufficient_methods.index, sufficient_methods['std'].round(6))),
        'best_mean': round(best_mean, 6),
        'tied_methods': tied_methods,
        'insufficient_n_methods': list(df[df['Method'].map(lambda x: df[df['Method'] == x]['Macro-F1'].dropna().shape[0] < 2)]['Method'].unique())
    }
    print(answer)
