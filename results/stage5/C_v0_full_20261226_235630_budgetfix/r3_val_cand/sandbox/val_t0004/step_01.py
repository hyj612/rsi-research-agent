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
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Find the best method based on mean Macro-F1
    best_method = grouped['mean'].idxmax()
    # Handle ties
    tied_methods = [method for method, mean in zip(grouped.index, grouped['mean']) if mean == grouped['mean'][best_method]]
    best_method = min(tied_methods)
    # Prepare the answer dictionary
    answer = {
        'best_method': best_method,
        'tied_methods': tied_methods,
        'method_scores': grouped['mean'].to_dict(),
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
    }
    # Additional information
    answer['method_stds'] = grouped['std'].to_dict()
    answer['best_mean'] = grouped['mean'][best_method]
    answer['insufficient_n_methods'] = list(set(df['Method']).difference(set(grouped.index)))
    # Print the answer for verification
    print(answer)
