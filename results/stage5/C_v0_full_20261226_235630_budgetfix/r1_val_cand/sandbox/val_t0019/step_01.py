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
    print('status: invalid_data')
    print('issue: missing_column:Macro-F1')
else:
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    # Drop rows with missing Macro-F1 values
    df.dropna(subset=['Macro-F1'], inplace=True)
    # Group by Method and calculate mean and std of Macro-F1
    grouped = df.groupby('Method')['Macro-F1'].agg(['mean', 'std'])
    # Calculate the number of removed duplicates and skipped missing values
    dup_removed = df.shape[0] - df.drop_duplicates().shape[0]
    missing_skipped = df.shape[0] - df.dropna(subset=['Macro-F1']).shape[0]
    # Print results for verification
    print(grouped)
    print(f'dup_removed: {dup_removed}')
    print(f'missing_skipped: {missing_skipped}')
