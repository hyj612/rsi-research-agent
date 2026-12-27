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
    print('invalid_data: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    # Reset index after dropping
    df.reset_index(drop=True, inplace=True)
    # Group by Method and calculate mean and std
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Sort by mean in descending order, then alphabetically
    sorted_grouped = grouped.sort_values(by=['mean', 'Method'], ascending=[False, True])
    # Find the best method
    best_method = sorted_grouped.index[0]
    # Find methods with the same mean as the best method
    tied_methods = [m for m in sorted_grouped.index if sorted_grouped.loc[m, 'mean'] == sorted_grouped.loc[best_method, 'mean']]
    # Prepare the answer dictionary
    answer = {
        'best_method': best_method,
        'tied_methods': tied_methods,
        'method_scores': dict(sorted_grouped['mean'].round(6)),
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
    }
    # Additional information
    insufficient_n_methods = []
    for method in df['Method'].unique():
        if df[df['Method'] == method].shape[0] < 2:
            insufficient_n_methods.append(method)
    answer['insufficient_n_methods'] = insufficient_n_methods
    # Print the answer for verification
    print(answer)
