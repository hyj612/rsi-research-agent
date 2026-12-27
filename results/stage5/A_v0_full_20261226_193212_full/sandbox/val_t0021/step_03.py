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
    
    # Skip rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = len(df[df['Macro-F1'].isna()])
    
    # Group by Method and calculate mean and std for each method
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    method_scores = grouped['mean'].to_dict()
    method_stds = grouped['std'].to_dict()
    
    # Find the best method based on mean score
    best_method = min(grouped['mean'].idxmax(), key=str)
    best_mean = round(grouped['mean'][best_method], 6)
    
    # Identify tied methods
    tied_methods = [method for method, mean in grouped['mean'].items() if round(mean, 6) == best_mean]
    
    # Insufficient sample size methods
    insufficient_n_methods = [method for method, count in df['Method'].value_counts().items() if count < 2]
    
    # Calculate pairwise differences
    pairwise_diffs = {}
    for i, method1 in enumerate(grouped.index):
        for j, method2 in enumerate(grouped.index):
            if i < j:
                diff = abs(method_scores[method1] - method_scores[method2])
                pairwise_diffs[f'{method1}|{method2}'] = round(diff, 6)
    
    # Find the maximum difference pair
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    
    # Print results for verification
    print('method_scores:', method_scores)
    print('method_stds:', method_stds)
    print('best_method:', best_method)
    print('best_mean:', best_mean)
    print('tied_methods:', tied_methods)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('pairwise_diffs:', pairwise_diffs)
    print('max_diff_pair:', max_diff_pair)
    print('max_diff:', max_diff)
    print('dup_removed:', dup_removed)
    print('missing_skipped:', missing_skipped)
