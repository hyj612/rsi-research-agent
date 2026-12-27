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
grouped = df.groupby('Method')['Macro_F1'].agg(['mean', 'std', 'count'])
# 过滤掉样本数小于2的方法
grouped = grouped[grouped['count'] >= 2]
# 获取方法评分和标准差
method_scores = grouped['mean'].to_dict()
method_stds = grouped['std'].to_dict()
# 找到最佳方法
best_method = max(method_scores.keys(), key=lambda x: (method_scores[x], -ord(x[0])))
# 计算次优方法的均值
top_two_methods = sorted(method_scores.items(), key=lambda x: (-x[1], x[0]))[:2]
second_best_mean = top_two_methods[1][1] if len(top_two_methods) > 1 else None
# 计算领先幅度
mean_gap = round(method_scores[best_method] - second_best_mean, 6) if second_best_mean is not None else None
# 检查是否有并列最优
tied_methods = [m for m in method_scores.keys() if method_scores[m] == method_scores[best_method]]
# 记录有效样本数不足2的方法
insufficient_n_methods = list(set(df['Method'].unique()) - set(grouped.index))
# 输出结果
print(f'dup_removed: {dup_removed}, missing_skipped: {missing_skipped}')
print(f'method_scores: {method_scores}')
print(f'method_stds: {method_stds}')
print(f'best_method: {best_method}')
print(f'mean_gap: {mean_gap}')
print(f'tied_methods: {tied_methods}')
print(f'insufficient_n_methods: {insufficient_n_methods}')
