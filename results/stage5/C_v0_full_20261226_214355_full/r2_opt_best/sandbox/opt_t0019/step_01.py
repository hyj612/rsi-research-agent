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
    print('status: invalid_data')
    print('issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    df.reset_index(drop=True, inplace=True)
    
    # Group by Method and calculate mean and standard deviation of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    
    # Find the best method based on mean Macro-F1
    best_method = min(grouped.index[grouped['mean'] == grouped['mean'].max()], key=str)
    tied_methods = list(grouped.index[grouped['mean'] == grouped['mean'].max()])
    
    # Calculate ranking
    ranking = sorted(grouped.index, key=lambda x: (-grouped.loc[x, 'mean'], x))
    
    # Insufficient sample size methods
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    
    # Print results for verification
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('ranking:', ranking)
    print('best_method:', best_method)
    print('tied_methods:', tied_methods)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('dup_removed:', dup_removed)
    print('missing_skipped:', missing_skipped)
