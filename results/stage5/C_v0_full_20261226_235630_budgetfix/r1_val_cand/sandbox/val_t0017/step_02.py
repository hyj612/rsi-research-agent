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
# 跳过 Macro-F1 缺失的行
valid_df = df.dropna(subset=['Macro-F1'])
# 记录跳过的缺失行数
missing_skipped = len(df) - len(valid_df)
# 分组计算每种方法的种子下的 Macro-F1 平均值和标准差
grouped = valid_df.groupby('Method')
method_stats = grouped['Macro-F1'].agg(['mean', 'std']).round(6)
method_stats.columns = ['mean', 'std']
# 找到每个方法表现最好的和最差的种子
best_worst_seeds = {}
for method in valid_df['Method'].unique():
    method_data = valid_df[valid_df['Method'] == method]
    max_seed = method_data.loc[method_data['Macro-F1'].idxmax()]['Seed']
    min_seed = method_data.loc[method_data['Macro-F1'].idxmin()]['Seed']
    best_worst_seeds[method] = {'best_seed': int(max_seed), 'worst_seed': int(min_seed), 'seed_range': round(method_data['Macro-F1'].max() - method_data['Macro-F1'].min(), 6)}
# 找到整体最稳定的方法
most_stable_method = method_stats['std'].idxmin()
# 找到排名最高的方法
best_method = method_stats['mean'].idxmax()
# 处理并列情况
tied_methods = [best_method]
if method_stats['mean'][best_method] == method_stats['mean'].max():
    tied_methods.extend([m for m in method_stats.index if m != best_method and method_stats['mean'][m] == method_stats['mean'][best_method]])
    tied_methods.sort()
    best_method = tied_methods[0]
# 获取方法得分
method_scores = method_stats['mean'].to_dict()
# 获取方法标准差
method_stds = method_stats['std'].to_dict()
# 获取有效样本数小于2的方法
insufficient_n_methods = [method for method, group in grouped if len(group) < 2]
print(f'dup_removed: {dup_removed}, missing_skipped: {missing_skipped}')
print(f'best_worst_seeds: {best_worst_seeds}')
print(f'most_stable_method: {most_stable_method}')
print(f'method_scores: {method_scores}')
print(f'method_stds: {method_stds}')
print(f'tied_methods: {tied_methods}')
print(f'insufficient_n_methods: {insufficient_n_methods}')
