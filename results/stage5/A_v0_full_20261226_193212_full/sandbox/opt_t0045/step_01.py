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
# 删除完全重复的行
df = df.drop_duplicates()
# 记录删除的重复行数
dup_removed = len(df[df.duplicated(keep=False)]) - len(df)
# 删除 Macro_F1 缺失的行
df = df.dropna(subset=['Macro_F1'])
# 记录缺失值行数
missing_skipped = len(df[df['Macro_F1'].isna()])
# 统计每种方法的有效样本数
sample_counts = df.groupby('Method')['Method'].count().to_dict()
# 找出有效样本数小于2的方法
insufficient_n_methods = [method for method, count in sample_counts.items() if count < 2]
# 删除有效样本数小于2的方法的数据
for method in insufficient_n_methods:
    df = df[df['Method'] != method]
sample_counts = df.groupby('Method')['Macro_F1'].agg(['mean', 'std']).round(6).to_dict()
method_scores = {method: score['mean'] for method, score in sample_counts.items()}
method_stds = {method: score['std'] for method, score in sample_counts.items()}
ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
best_method = ranking[0]
tied_methods = [method for method in ranking if method_scores[method] == method_scores[best_method]]
print({"method_scores": method_scores, "method_stds": method_stds, "ranking": ranking, "best_method": best_method, "tied_methods": tied_methods, "insufficient_n_methods": insufficient_n_methods, "dup_removed": dup_removed, "missing_skipped": missing_skipped})
