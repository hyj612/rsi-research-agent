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
    print('{'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'}')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = df.shape[0] - len(df)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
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
        'method_scores': dict(zip(grouped.index, grouped['mean']))
    }
    # Add additional information
    answer['evidence'] = {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
    answer['method_stds'] = dict(zip(grouped.index, grouped['std']))
    # Print the answer for verification
    print(answer)
