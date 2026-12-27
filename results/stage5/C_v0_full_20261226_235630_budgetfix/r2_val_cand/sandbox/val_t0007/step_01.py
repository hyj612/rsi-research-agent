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
    print('status: invalid_data')
    print('issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = len(df[df.duplicated(keep=False)]) // 2
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
    # Group by Method and calculate mean and std for each method
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Calculate the number of methods with less than 2 valid samples
    insufficient_n_methods = [method for method, group in df.groupby('Method') if len(group) < 2]
    # Find the best method based on the highest mean Macro-F1 score
    best_method = grouped['mean'].idxmax()
    # Handle ties
    tied_methods = [method for method, mean in grouped['mean'].items() if np.isclose(mean, grouped['mean'][best_method])]
    best_method = min(tied_methods)
    # Prepare the answer dictionary
    answer = {
        'method_scores': dict(zip(grouped.index, grouped['mean'].round(6))),
        'ranking': list(grouped['mean'].sort_values(ascending=False).index),
        'best_method': best_method,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped},
        'best_mean': grouped['mean'][best_method].round(6),
        'method_stds': dict(zip(grouped.index, grouped['std'].round(6))),
        'tied_methods': tied_methods,
        'insufficient_n_methods': insufficient_n_methods
    }
    # Print the answer for verification
    print(answer)
