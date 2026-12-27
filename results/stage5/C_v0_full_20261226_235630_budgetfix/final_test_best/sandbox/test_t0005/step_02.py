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
# Since the first run did not produce any results, let's re-run the analysis with proper handling of empty results
if not per_method:
    # Recalculate per_method details
    per_method = {}
    for method in methods_with_enough_seeds:
        method_df = df[df['Method'] == method]
        max_f1 = method_df['Macro-F1'].max()
        min_f1 = method_df['Macro-F1'].min()
        best_seed = method_df[method_df['Macro-F1'] == max_f1]['Seed'].iloc[0]
        worst_seed = method_df[method_df['Macro-F1'] == min_f1]['Seed'].iloc[0]
        per_method[method] = {'best_seed': int(best_seed), 'worst_seed': int(worst_seed), 'seed_range': round(max_f1 - min_f1, 6)}
    # Re-calculate best_method based on sorted methods
    best_method = sorted_methods[0][0]
    tied_methods = [method[0] for method in sorted_methods if method[1] == sorted_methods[0][1]]
    most_stable_method = min(tied_methods)
    print(per_method)
    print(most_stable_method)
    print(method_scores)
    print(insufficient_n_methods)
    print(dup_removed)
    print(missing_skipped
}

