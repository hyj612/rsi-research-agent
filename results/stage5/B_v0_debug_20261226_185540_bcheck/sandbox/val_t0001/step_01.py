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
    best_method = min(grouped.index[grouped['mean'] == grouped['mean'].max()], key=str)
    # Get methods with insufficient samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    # Calculate per-method details
    per_method = {}
    for method in grouped.index:
        seeds = df[df['Method'] == method]['Seed'].unique()
        best_seed = seeds[np.argmax(df[df['Method'] == method]['Macro-F1'])]
        worst_seed = seeds[np.argmin(df[df['Method'] == method]['Macro-F1'])]
        seed_range = max(seeds) - min(seeds)
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': float(seed_range)}
    # Determine tied methods
    tied_methods = list(grouped.index[grouped['mean'] == grouped['mean'].max()])
    # Create ranking based on mean Macro-F1
    ranking = sorted(grouped.index, key=lambda x: (-grouped.loc[x, 'mean'], x))
    # Print results for verification
    print(f'Method Scores: {method_scores}\nMethod Stds: {method_stds}\nBest Method: {best_method}\nInsufficient N Methods: {insufficient_n_methods}\nPer Method Details: {per_method}\nTied Methods: {tied_methods}\nRanking: {ranking}')
