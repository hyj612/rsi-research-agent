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
    print('status: invalid_data, issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    # Count removed duplicates and skipped missing values
    dup_removed = df.shape[0] - len(df['Macro-F1'].dropna())
    missing_skipped = df[df['Macro-F1'].isnull()].shape[0]
    # Filter out rows with missing Macro-F1 values
    df = df.dropna(subset=['Macro-F1'])
    # Group by Method and calculate mean and standard deviation
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std']).reset_index()
    grouped.rename(columns={'mean': 'score', 'std': 'std_dev'}, inplace=False)
    # Calculate pairwise differences
    methods = list(grouped['Method'])
    pairwise_diffs = {}
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            diff = abs(grouped[grouped['Method'] == methods[i]]['score'].values[0] - grouped[grouped['Method'] == methods[j]]['score'].values[0])
            key = '|'.join(sorted([methods[i], methods[j]]))
            pairwise_diffs[key] = round(diff, 6)
    # Find the maximum difference pair
    max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
    max_diff = pairwise_diffs[max_diff_pair]
    # Prepare the answer dictionary
    answer = {
        'method_scores': dict(zip(grouped['Method'], grouped['score'])),
        'pairwise_diffs': pairwise_diffs,
        'max_diff_pair': max_diff_pair,
        'max_diff': max_diff,
        'evidence': {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}
    }
    # Additional information
    answer['best_mean'] = round(grouped['score'].max(), 6)
    answer['tied_methods'] = list(grouped[grouped['score'] == answer['best_mean']]['Method'])
    answer['insufficient_n_methods'] = []
    # Check consistency
    if answer['tied_methods']:
        best_method = min(answer['tied_methods'])
    else:
        best_method = None
    if best_method is not None and answer['method_scores'][best_method] != answer['best_mean'] or best_method != answer['ranking'][0]:
        raise ValueError('Inconsistent results')
    print(answer)
