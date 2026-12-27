# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")

import pandas as pd\nimport numpy as np\ndef check_and_clean(df):\n    if 'Macro-F1' not in df.columns:\n        return None, {'status': 'invalid_data', 'issue': 'missing_column:Macro-F1'}\n    # Remove duplicates\n    df = df.drop_duplicates()\n    dup_removed = len(df[df.duplicated()])\n    df = df.drop_duplicates(keep=False)\n    # Skip rows with missing Macro-F1 values\n    df = df.dropna(subset=['Macro-F1'])\n    missing_skipped = len(df[df['Macro-F1'].isna()])\n    return df, {'dup_removed': dup_removed, 'missing_skipped': missing_skipped}\ndf, evidence = check_and_clean(df)\nif evidence.get('status') == 'invalid_data':\n    print(evidence)\nelse:\n    print('Data cleaned:', evidence)
