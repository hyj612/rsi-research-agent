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
# Check if the necessary column 'Macro-F1' exists
if 'Macro-F1' not in df.columns:
    print('status: invalid_data, issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate mean and count of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'count'])
    # Filter out methods with less than 2 valid samples
    sufficient_methods = grouped[grouped['count'] >= 2]
    # Calculate standard deviation for each method
    stds = df.groupby('Method')['Macro-F1'].std(ddof=1)
    # Get the best method based on highest mean Macro-F1
    best_method = sufficient_methods['mean'].idxmax()
    # Handle ties
    tied_methods = [method for method, mean in sufficient_methods['mean'].items() if mean == sufficient_methods['mean'][best_method]]
    best_method = min(tied_methods)
    # Prepare the answer dictionary
    answer = {
        'method_scores': dict(sufficient_methods['mean']),
        'method_stds': dict(stds[sufficient_methods.index]),
        'ranking': list(sufficient_methods.sort_values(by='mean', ascending=False).index),
        'best_method': best_method,
        'best_mean': round(sufficient_methods.loc[best_method]['mean'], 6),
        'tied_methods': tied_methods,
        'insufficient_n_methods': list(grouped[grouped['count'] < 2].index)
    }
    # Print the answer for verification
    print(answer)
