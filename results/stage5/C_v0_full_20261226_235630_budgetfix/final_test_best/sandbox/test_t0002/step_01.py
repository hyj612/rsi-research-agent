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
    # Drop rows with missing Macro-F1 values
    df_missing_skipped = df.dropna(subset=['Macro-F1'], inplace=False)
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and Seed to get unique combinations
    grouped = df.groupby(['Method', 'Seed'])['Macro-F1'].count().reset_index(name='count')
    # Filter out groups with count less than 2
    valid_groups = grouped[grouped['count'] >= 2]
    # Get methods with insufficient samples
    insufficient_n_methods = list(set(df['Method']) - set(valid_groups['Method']))
    # Print initial findings
    print(f'dup_removed: {len(df_missing_skipped) - len(df)}, missing_skipped: {len(df_missing_skipped) - len(df)}')
    print(f'insufficient_n_methods: {insufficient_n_methods}')
