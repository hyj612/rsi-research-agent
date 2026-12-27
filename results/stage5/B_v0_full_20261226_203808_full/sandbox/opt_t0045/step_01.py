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
# 计算每种方法的平均 Macro-F1 和标准差
method_scores = df.groupby('Method')['Macro_F1'].mean().round(6).to_dict()
method_stds = df.groupby('Method')['Macro_F1'].std(ddof=1).round(6).to_dict()
# 排序
ranking = sorted(method_scores.keys(), key=lambda x: (-method_scores[x], x))
best_method = ranking[0]
tied_methods = [method for method in ranking if method_scores[method] == method_scores[best_method]]
# 计算两两方法间的绝对差值
pairwise_diffs = {}
for i in range(len(ranking)):
    for j in range(i + 1, len(ranking)):
        diff = abs(method_scores[ranking[i]] - method_scores[ranking[j]])
        pairwise_diffs[f'{ranking[i]}|{ranking[j]}'] = diff
# 找出最大差值
max_diff_pair = max(pairwise_diffs, key=pairwise_diffs.get)
max_diff = pairwise_diffs[max_diff_pair]
print({"method_scores": method_scores, "method_stds": method_stds, "ranking": ranking, "best_method": best_method, "tied_methods": tied_methods, "insufficient_n_methods": insufficient_n_methods, "dup_removed": dup_removed, "missing_skipped": missing_skipped, "pairwise_diffs": pairwise_diffs, "max_diff_pair": max_diff_pair, "max_diff": max_diff})
