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
    print('missing_column:Macro-F1')
else:
    # Remove duplicates and handle missing values
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Macro-F1'], inplace=True)
    dup_removed = df.shape[0] - len(df)
    df.reset_index(drop=True, inplace=True)
    missing_skipped = 0
    methods = df['Method'].unique()
    method_scores = {}
    insufficient_n_methods = []
    for method in methods:
        method_df = df[df['Method'] == method]
        if len(method_df) < 2:
            insufficient_n_methods.append(method)
            continue
        macro_f1_values = method_df['Macro-F1'].values
        method_scores[method] = round(np.mean(macro_f1_values), 6)
    print({"method_scores": method_scores, "dup_removed": dup_removed, "missing_skipped": missing_skipped})
