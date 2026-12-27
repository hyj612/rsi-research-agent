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

def check_columns(df):
    if 'Macro-F1' not in df.columns:
        return {'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'}
    return None

result = check_columns(df)
if result is not None:
    print(result)
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dup_removed = df.shape[0] - len(df)
    
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    missing_skipped = df.shape[0] - len(df)
    df.reset_index(drop=True, inplace=True)
    
    methods = df['Method'].unique()
    method_scores = {}
    method_stds = {}
    per_method = {}
    insufficient_n_methods = []
    
    for method in methods:
        method_df = df[df['Method'] == method]
        if len(method_df) < 2:
            insufficient_n_methods.append(method)
            continue
        macro_f1s = method_df['Macro-F1'].values
        method_scores[method] = round(np.mean(macro_f1s), 6)
        method_stds[method] = round(np.std(macro_f1s, ddof=1), 6)
        best_seed_idx = np.argmax(macro_f1s)
        worst_seed_idx = np.argmin(macro_f1s)
        best_seed = method_df.iloc[best_seed_idx]['Seed']
        worst_seed = method_df.iloc[worst_seed_idx]['Seed']
        seed_range = round(max(macro_f1s) - min(macro_f1s), 6)
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': seed_range}
    
    # Find the most stable method
    best_std = min(method_stds.values())
    tied_methods = [m for m, std in method_stds.items() if std == best_std]
    most_stable_method = sorted(tied_methods)[0]
    
    # Print results for verification
    print('per_method:', per_method)
    print('most_stable_method:', most_stable_method)
    print('method_scores:', method_scores)
    print('insufficient_n_methods:', insufficient_n_methods)
    print('evidence:', {'dup_removed': dup_removed, 'missing_skipped': missing_skipped})
