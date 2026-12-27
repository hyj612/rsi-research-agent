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
def check_and_clean(df):
    # Check for missing values
    if df['Macro-F1'].isnull().any():
        return {'status': 'invalid_data', 'issue': 'missing_value_in_Macro-F1'}
    # Remove duplicates
    original_len = len(df)
    df = df.drop_duplicates()
    removed_dups = original_len - len(df)
    # Check if cleaned dataframe is empty
    if len(df) == 0:
        return {'status': 'invalid_data', 'issue': 'empty_after_cleaning'}
    return {'df': df, 'removed_dups': removed_dups}
result = check_and_clean(df)
if 'status' in result:
    print(result)
else:
    print('Data integrity check passed.')
