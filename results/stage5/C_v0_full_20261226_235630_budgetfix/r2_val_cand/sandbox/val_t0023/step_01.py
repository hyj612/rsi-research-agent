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
from collections import defaultdict

def clean_and_validate(df):
    # Check if the necessary column is present
    if 'Macro-F1' not in df.columns:
        return {'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'}
    
    # Remove duplicates and rows with missing Macro-F1 values
    df_cleaned = df.drop_duplicates().dropna(subset=['Macro-F1'])
    dup_removed = len(df) - len(df_cleaned)
    missing_skipped = df['Macro-F1'].isna().sum()
    
    # Group by Method and calculate mean and std for each method
    grouped = df_cleaned.groupby('Method')['Macro-F1'].agg(['mean', 'std']).reset_index()
    grouped.columns = ['Method', 'mean', 'std']
    
    # Identify methods with insufficient samples
    insufficient_n_methods = list(grouped[grouped['mean'].isna()].Method)
    grouped = grouped.dropna(subset=['mean'])
    
    # Sort methods by mean (descending), then by name (ascending)
    grouped = grouped.sort_values(by=['mean', 'Method'], ascending=[False, True])
    
    # Find the most stable method based on std
    most_stable_method = grouped.loc[grouped['std'].idxmin()]['Method']
    
    # Calculate per-method best/worst seeds and ranges
    per_method = defaultdict(dict)
    for method in grouped.Method:
        method_df = df_cleaned[df_cleaned['Method'] == method]
        method_df_sorted = method_df.sort_values(by='Macro-F1')
        best_seed = method_df_sorted.iloc[-1]['Seed']
        worst_seed = method_df_sorted.iloc[0]['Seed']
        seed_range = method_df_sorted['Macro-F1'].max() - method_df_sorted['Macro-F1'].min()
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(seed_range, 6)}
    
    # Prepare the final answer
    answer = {
        'per_method': dict(per_method),
        'most_stable_method': most_stable_method,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
        'method_scores': dict(zip(grouped['Method'], grouped['mean'])),
        'method_stds': dict(zip(grouped['Method'], grouped['std'])),
        'best_mean': round(grouped.iloc[0]['mean'], 6),
        'tied_methods': [most_stable_method],
        'insufficient_n_methods': insufficient_n_methods
    }
    
    return answer

result = clean_and_validate(df)
print(result)
