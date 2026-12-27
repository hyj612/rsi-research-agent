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
    print('Status: invalid_data\nIssue: missing_column:Macro-F1')
else:
    # Remove duplicates and handle missing values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate mean and std
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    # Find the best method based on mean value
    best_method = min(grouped.index[grouped['mean'] == max(grouped['mean'])])
    # Determine ranking
    ranking = sorted(grouped.index, key=lambda x: (-grouped.loc[x]['mean'], x))
    # Identify tied methods
    tied_methods = list(grouped.index[grouped['mean'] == max(grouped['mean'])])
    # Insufficient samples check
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Print results for verification
    print(f'Method Scores: {method_scores}\nBest Method: {best_method}\nRanking: {ranking}\nTied Methods: {tied_methods}\nInsufficient Samples Methods: {insufficient_n_methods}')
