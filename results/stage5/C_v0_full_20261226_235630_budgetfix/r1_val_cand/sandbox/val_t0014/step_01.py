# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

import numpy as np
import pandas as pd
from collections import defaultdict
evidence = {'dup_removed': 0, 'missing_skipped': 0}
if 'Macro-F1' not in df.columns:
    print('invalid_data')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    evidence['dup_removed'] = df.shape[0] - len(df)
    
    # Skip rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    evidence['missing_skipped'] = df.shape[0] - len(df)
    
    # Group by Method and Seed to calculate means and stds
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].mean().reset_index()
    method_means = grouped.groupby('Method')['Macro-F1'].mean().to_dict()
    method_stds = grouped.groupby('Method')['Macro-F1'].std(ddof=1).to_dict()
    
    # Find the method with the highest mean
    best_method = min(method_means.keys(), key=lambda x: (x, -method_means[x]))
    
    # Methods with insufficient samples
    insufficient_n_methods = [m for m, g in df.groupby('Method') if len(g) < 2]
    
    # Methods with tied highest mean
    tied_methods = [m for m in method_means.keys() if method_means[m] == method_means[best_method]]
    
    # Per-method seed range
    per_method = {}
    for method in method_means.keys():
        seeds = df[df['Method'] == method]['Seed'].unique()
        best_seed = seeds[np.argmax(grouped[grouped['Method'] == method]['Macro-F1'])]
        worst_seed = seeds[np.argmin(grouped[grouped['Method'] == method]['Macro-F1'])]
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': max(seeds) - min(seeds)}
    
    print(evidence, method_stds, best_method, per_method)
