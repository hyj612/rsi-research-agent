# EXPERIMENT_PROTOCOL — 实验协议（正式实验前冻结）

> 本文件在跑 full 实验前必须冻结；冻结后任何修改都会使已有结果失效，需重跑。

## 1. 数据生成规则（确定性）

- 参数：`n_cases`、`seed`（单一入口 `config.seed`）、方法名集合 `{Baseline, Genos, Fusion}`、每方法 seed 数 3–8
- Macro-F1 由固定分布生成（`numpy.random.default_rng(seed)`），保证与真实 Bugsformer 规模一致（0.6–0.95）
- 场景矩阵（每个场景在 opt/val/test 按比例出现）：
  1. `normal`：字段齐全、无缺失无重复
  2. `missing_values`：随机 1–3 个 Macro-F1 置空（NaN），并规定"按可用样本计算 + 标注跳过数"
  3. `duplicates`：完全重复行 1–3 行，规定"先去重再统计，并报告去重条数"
  4. `unbalanced_seeds`：方法间 seed 数差异 ≥2
  5. `ties`：人为制造两方法均值完全相同（浮点完全相等）
  6. `single_valid_sample`：某方法去重后仅 1 个有效样本（此时标准差记为 0.0 并标注 `insufficient_n`）
  7. `corrupted_csv`（可选）：字段缺失或编码异常，评测仅计 JSON 合规与数据异常报告
- 每个 CSV 只属于一个 split；任务由 CSV 派生，故任务随 CSV 同 split

## 2. 划分与隔离

| split | 用途 | 规模（full） | 谁能看 GT |
|---|---|---|---|
| opt | 失败分析 + Harness 优化 | 45 | Optimizer（仅聚合错误类型） |
| val | 候选 Harness 接受/拒绝 | 25 | 仅 Evaluator（回传聚合分数） |
| test | 冻结后最终评价 | 20 | 仅 Evaluator，全部流程结束后才解封 |

- 隔离实现：`data/gt/` 目录 `chmod 600` + 代码层路径白名单 + Agent 工具层禁止读该目录
- 测试阶段：Group B/C 不得接收任何来自 test 集的正确性反馈（只记录分数，不回灌）

## 3. 评分细则（Evaluator，确定性）

### 3.1 权重

| 维度 | 权重 | 适用任务 |
|---|---|---|
| 数值计算正确性 | 40 | T1–T5 |
| 最优方法识别 | 20 | T1/T3/T4/T5 |
| 结论事实正确性 | 20 | T6 及所有含 conclusion 的任务 |
| 数据处理规范 | 10 | 全部（缺失/重复/单样本处理是否符合规则） |
| JSON 格式合规 | 10 | 全部 |

- 只对适用维度计分，`score = 100 × Σ(适用维度得分×权重) / Σ(适用维度权重)`

### 3.2 判定口径（提前固定，避免事后调参）

- 浮点容差：绝对误差 ≤ 5e-3（百分制数值），报告保留 4 位小数
- 标准差：样本标准差 `ddof=1`；`n<2` 记 0.0 并标注
- 缺失值：`dropna` 后计算，并在 `data_handling` 中校验是否声明跳过数量
- 重复行：完全重复行去重后再统计，需声明去重条数
- 并列最优：按方法名升序取第一个，且必须输出 `tied_methods` 列表（缺列表扣该维度一半分）
- 数值准确率：`numeric_accuracy = 正确数值字段数 / 应输出数值字段数`
- JSON 合规：先 `json.loads` 成功，再 JSON Schema 校验必填字段与类型

### 3.3 状态码与分母

`status ∈ {ok, timeout, empty_output, exec_failed, json_invalid}`。全部计入任务总量；
Accuracy = `score ≥ 80 且 status == ok` 的任务数 / 全部任务数。

### 3.4 单元测试（阶段 2 交付）

必须覆盖：已知正确答案（满分）、已知错误答案（部分分）、缺失值、重复行、并列、单样本、
超时、空输出、非法 JSON、多余字段、字段类型错误，共 ≥12 个用例。

## 4. RSI 迭代协议

- 轮数：3 轮（`rsi.rounds=3`）
- 每轮流程：opt 集跑 Agent → Evaluator 打分 → 失败模式归纳 → Optimizer 生成候选 Harness
  → schema+白名单校验 → 保存 `vN` → val 集评估 → 接受/拒绝 → 更新 best
- **接受准则（预注册）**：
  - `val_avg_score(candidate) ≥ val_avg_score(best) + 1.0`（百分制，1 分容差）
  - 且 `candidate_token_cost ≤ 1.5 × baseline_token_cost`
  - 且候选未触碰禁止修改字段（校验器硬失败）
  - 三条同时满足才接受；否则拒绝并保留 best，记录拒绝原因
- 预算熔断：单轮超过预算上限即中止该轮并记录 `budget_exhausted`，不得静默跳过

## 5. 三组对照

| 项 | A Baseline | B Self-Refine | C RSI |
|---|---|---|---|
| Harness | v0 固定 | v0 固定 | 版本进化 |
| 任务内反思重试 | 无 | 有（≤1 次，任务内） | 有（同 B，受 Harness 控制） |
| 跨任务持久修改 | 无 | 无 | 有 |
| 优化轮数 | 0 | 0（每任务内部） | 3 |
| 单任务预算 | 相同 | 相同 | 相同 |

- 公平性：同一初始 Harness、同一工具集、同一任务集、同一模型与推理参数、同一 `max_model_calls`
- 成本统计：分别报告 A/B/C 的 token 与时间；C 额外单列"优化成本"（失败归纳 + 候选生成 + val 重跑）

## 6. 指标与统计

- 主指标：test 集 Accuracy、Average Task Score（RSI 以 val 选择，报告 test 为最终泛化）
- 辅助：Numeric Accuracy、JSON Compliance Rate、Token、执行时间、Harness 版本轨迹
- 显著性：对 test 集按任务做 bootstrap（1000 次）给出 95% CI；样本量小，不宣称显著优于，只报告区间重叠情况
- 防过拟合监控：opt 分数上涨而 val/test 不涨，视为过拟合证据，必须写入报告

## 7. 结果记录（每次实验）

exp_id、config 全量快照、git commit、模型指纹、seed、数据集 hash、每条任务原始输出与工具调用、
Evaluator 分数与错误类型、Harness 版本/父版本/diff、输入输出 token、调用次数、耗时、接受/拒绝原因。
取不到的指标写 `null` 或 `estimated`，禁止编造。

## 8. 真实性与失败处理

- 允许负结果：RSI 未超基线属于有效结论
- 任何 mock 推理不得进入正式实验数据
- 中断恢复须从 `runs.jsonl` 续跑，不得覆盖已完成记录
