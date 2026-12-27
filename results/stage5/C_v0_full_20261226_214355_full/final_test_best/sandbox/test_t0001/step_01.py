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
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    # Group by Method and calculate mean and standard deviation of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    # Find the best method based on mean Macro-F1
    best_method = min(grouped['mean'].idxmax(), key=str.lower)
    # Get the ranking of methods
    ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
    # Identify tied methods
    tied_methods = [method for method in ranking if method_scores[method] == method_scores[ranking[0]]]
    # Insufficient sample size methods
    insufficient_n_methods = [method for method, count in df['Method'].value_counts().items() if count < 2]
    # Print results for verification
    print(f'Method Scores: {method_scores}\nMethod Stds: {method_stds}\nRanking: {ranking}\nBest Method: {best_method}\nTied Methods: {tied_methods}\nInsufficient N Methods: {insufficient_n_methods}\nEvidence: {{"dup_removed": {dup_removed}, "missing_skipped": {missing_skipped}}}')
