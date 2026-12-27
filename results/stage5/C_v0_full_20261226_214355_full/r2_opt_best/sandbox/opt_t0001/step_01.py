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
    dup_removed = len(df[df.duplicated()])
    df.drop_duplicates(inplace=True)
    
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = len(df[df['Macro-F1'].isna()])
    
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    
    # Find the best method based on mean Macro-F1
    best_method = min(grouped[grouped['mean'] == grouped['mean'].max()].index)
    
    # Get methods with the same mean Macro-F1 as the best method
    tied_methods = list(grouped[grouped['mean'] == grouped['mean'].max()].index)
    
    # Insufficient sample size methods
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    
    # Ranking
    ranking = sorted(grouped.index.tolist(), key=lambda x: (-grouped.loc[x, 'mean'], x))
    
    # Print results for verification
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('best_method:', best_method)
    print('tied_methods:', tied_methods)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('ranking:', ranking)
    print('dup_removed:', dup_removed)
    print('missing_skipped:', missing_skipped)
