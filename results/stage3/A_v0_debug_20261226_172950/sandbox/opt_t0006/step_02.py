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
dup_removed = len(df.drop_duplicates(keep=False))
# 删除 Macro-F1 缺失的行
df = df.dropna(subset=['Macro_F1'])
# 记录缺失值行数
missing_skipped = len(df.index) - len(df.dropna(subset=['Macro_F1']).index)
# 分组计算均值和标准差
grouped = df.groupby('Method')['Macro_F1'].agg(['mean', 'std'])
# 获取每个方法的有效样本数
effective_samples = df.groupby('Method').size().to_dict()
# 找出有效样本数小于2的方法
insufficient_n_methods = [method for method, n in effective_samples.items() if n < 2]
# 过滤掉有效样本数小于2的方法
grouped = grouped[grouped['mean'].notna()]
grouped = grouped[grouped['std'].notna()]
grouped = grouped[grouped.index.map(lambda x: x not in insufficient_n_methods)]
# 计算方法排名
grouped = grouped.sort_values(by='mean', ascending=False)
ranking = grouped.index.tolist()
# 找出最佳方法
best_method = min(ranking[0], key=lambda x: (grouped.loc[x]['mean'], x))
# 计算次优方法的平均 Macro-F1
second_best_mean = grouped.loc[ranking[1]]['mean'] if len(ranking) > 1 else None
# 计算领先幅度
mean_gap = round(grouped.loc[best_method]['mean'] - second_best_mean, 6) if second_best_mean is not None else None
# 检查是否有并列最优
methods_with_max_mean = [method for method in ranking if grouped.loc[method]['mean'] == grouped.loc[best_method]['mean']]
has_tie = len(methods_with_max_mean) > 1
if has_tie:
    best_method = min(methods_with_max_mean, key=lambda x: (x, grouped.loc[x]['mean']))
# 输出结果
print(f'dup_removed: {dup_removed}, missing_skipped: {missing_skipped}, best_method: {best_method}, mean_gap: {mean_gap}, has_tie: {has_tie}, ranking: {ranking}, method_scores: {grouped['mean'].to_dict()}, method_stds: {grouped['std'].to_dict()}, insufficient_n_methods: {insufficient_n_methods}')
