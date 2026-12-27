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
# Check if the necessary columns are present
if 'Macro-F1' not in df.columns:
    print('{"status": "invalid_data", "issue": "missing_column:Macro-F1"}')
else:
    # Remove duplicates and handle missing values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate mean and standard deviation
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Calculate the number of methods with insufficient samples
    insufficient_n_methods = [method for method, group in df.groupby('Method') if len(group) < 2]
    # Find the best method based on mean Macro-F1
    best_method = grouped['mean'].idxmax()
    # Handle ties
    tied_methods = [method for method, mean in grouped['mean'].items() if np.isclose(mean, grouped['mean'][best_method], atol=1e-6)]
    # Sort methods by mean Macro-F1 (descending) and then alphabetically
    ranking = sorted(tied_methods, key=lambda x: (-grouped['mean'][x], x))
    # Prepare the output
    method_scores = {method: round(grouped['mean'][method], 6) for method in grouped.index}
    method_stds = {method: round(grouped['std'][method], 6) for method in grouped.index}
    best_mean = round(grouped['mean'][best_method], 6)
    # Print results for verification
    print(f'method_scores: {method_scores}\ntied_methods: {tied_methods}\nbest_method: {best_method}\nranking: {ranking}\ninsufficient_n_methods: {insufficient_n_methods}')
