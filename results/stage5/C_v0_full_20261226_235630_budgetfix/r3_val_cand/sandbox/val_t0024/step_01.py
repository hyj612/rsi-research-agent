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

df['Macro-F1'] = pd.to_numeric(df['Macro-F1'], errors='coerce')
valid_df = df.dropna(subset=['Macro-F1'])
dup_removed = df.shape[0] - valid_df.drop_duplicates(['Method', 'Seed']).shape[0]
missing_skipped = df.shape[0] - valid_df.shape[0]

if 'Macro-F1' not in valid_df.columns:
    print('invalid_data')
else:
    grouped = valid_df.groupby('Method').agg({'Macro-F1': [np.mean, np.std, np.max, np.min], 'Seed': lambda x: len(x.unique())})
    grouped.columns = ['mean', 'std', 'max', 'min', 'unique_seeds']
    grouped = grouped[grouped['unique_seeds'] >= 2]
    insufficient_n_methods = list(set(valid_df['Method'].unique()) - set(grouped.index))
    grouped = grouped.sort_values(by=['mean', 'Method'], ascending=[False, True])
    best_method = grouped.index[0]
    tied_methods = [grouped.index[i] for i in range(len(grouped)) if grouped.iloc[i]['mean'] == grouped.iloc[0]['mean']]
    mean_gap = np.nan
    if len(tied_methods) > 1:
        has_tie = True
        tied_methods.sort()
        best_method = tied_methods[0]
    else:
        has_tie = False
        if len(grouped) > 1:
            mean_gap = round(grouped.iloc[0]['mean'] - grouped.iloc[1]['mean'], 6)
    method_scores = dict(zip(grouped.index, grouped['mean']))
    method_stds = dict(zip(grouped.index, grouped['std']))
    per_method = {method: {'best_seed': valid_df[(valid_df['Method'] == method) & (valid_df['Macro-F1'] == grouped.loc[method]['max'])]['Seed'].values[0], 'worst_seed': valid_df[(valid_df['Method'] == method) & (valid_df['Macro-F1'] == grouped.loc[method]['min'])]['Seed'].values[0], 'seed_range': round(grouped.loc[method]['max'] - grouped.loc[method]['min'], 6)} for method in grouped.index}
    print(f'best_method: {best_method}, mean_gap: {mean_gap}, has_tie: {has_tie}, dup_removed: {dup_removed}, missing_skipped: {missing_skipped}, method_scores: {method_scores}, method_stds: {method_stds}, per_method: {per_method}, insufficient_n_methods: {insufficient_n_methods}')
