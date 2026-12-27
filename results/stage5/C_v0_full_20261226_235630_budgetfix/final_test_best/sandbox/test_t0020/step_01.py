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
# Check if the necessary columns exist
if 'Macro_F1' not in df.columns:
    print('{"status": "invalid_data", "issue": "missing_column:Macro-F1"}')
else:
    # Remove duplicates
    original_length = len(df)
    df.drop_duplicates(inplace=True)
    dup_removed = original_length - len(df)
    # Drop rows with missing Macro_F1 values
    df.dropna(subset=['Macro_F1'], inplace=True)
    missing_skipped = original_length - len(df) - dup_removed
    # Group by Method and calculate means and standard deviations
    grouped = df.groupby('Method')['Macro_F1'].agg(['mean', 'std'])
    grouped['std'] = grouped['std'].fillna(0)
    # Find the method with the highest mean
    best_method = grouped['mean'].idxmax()
    # Methods with the same mean as the best method
    tied_methods = [method for method in grouped.index if grouped.loc[method, 'mean'] == grouped.loc[best_method, 'mean']]
    # Sort methods by mean (descending) and name (ascending)
    sorted_methods = sorted(grouped.index, key=lambda x: (-grouped.loc[x, 'mean'], x))
    # Insufficient sample size methods
    insufficient_n_methods = [method for method in df['Method'].unique() if len(df[df['Method'] == method]) < 2]
    # Prepare the answer dictionary
    answer = {
        'status': 'valid_data',
        'issue': '',
        'evidence': {
            'dup_removed': dup_removed,
            'missing_skipped': missing_skipped
        },
        'method_scores': grouped['mean'].to_dict(),
        'method_stds': grouped['std'].to_dict(),
        'best_method': best_method,
        'tied_methods': tied_methods,
        'ranking': sorted_methods,
        'insufficient_n_methods': insufficient_n_methods
    }
    # Print results for verification
    print(answer)
