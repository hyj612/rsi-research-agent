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
    print({'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'})
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    grouped['std'] = grouped['std'].fillna(0)
    # Calculate the range of Macro-F1 for each method
    per_method = df.groupby('Method')['Seed'].agg(['min', 'max']).to_dict()
    per_method = {k: {'best_seed': v.get('max'), 'worst_seed': v.get('min'), 'seed_range': v.get('max') - v.get('min') if v.get('max') is not None and v.get('min') is not None else None} for k, v in per_method.items()}
    # Find the best method based on mean Macro-F1
    best_method = grouped['mean'].idxmax()
    best_mean = round(grouped.loc[best_method]['mean'], 6)
    tied_methods = [m for m in grouped[grouped['mean'] == best_mean].index]
    tied_methods.sort()
    best_method = tied_methods[0]
    # Calculate gaps between the best method and others
    gaps = grouped[grouped.index != best_method]['mean'] - best_mean
    mean_gap = round(gaps.mean(), 6) if not gaps.empty else None
    has_tie = len(tied_methods) > 1
    # List methods with insufficient samples
    insufficient_n_methods = list(grouped[grouped['mean'].isna()].index)
    # Prepare the answer dictionary
    answer = {
        'best_method': best_method,
        'mean_gap': mean_gap,
        'has_tie': has_tie,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
        'method_scores': grouped['mean'].to_dict(),
        'method_stds': grouped['std'].to_dict(),
        'per_method': per_method,
        'insufficient_n_methods': insufficient_n_methods
    }
    print(answer)
