# PROJECT_SPEC — 项目需求规格

> 状态：阶段 0 定稿（2026-12-26）。任何改动需在 PROGRESS.md 记录变更原因。

## 1. 项目信息

- 项目名：基于执行反馈的科研数据分析 Agent Harness 递归自我改进研究
- 英文名：Research Data Analysis Agent with Execution-Feedback-Driven Harness RSI
- 定位：Agent/Harness 层面的 RSI，**不涉及模型参数微调**，不以提升底座模型能力为目标
- 底层模型：Qwen2.5-14B-Instruct，BF16，参数与推理配置全程冻结
- 交付物：可复现 GitHub 仓库 + 课程技术报告（另含 RSI 综述报告）

## 2. 研究问题

在固定的底座模型、固定的评测标准、固定的单任务预算下：

> Agent 能否仅依据"任务执行结果 + 自动评估反馈"，持续优化自身的 Harness（System Prompt、分析流程、检查规则、工具调用策略），从而提升科研数据分析任务的正确率，同时不显著放大推理成本？

## 3. 必须成立的 RSI 机制（缺一不可）

1. Agent 执行科研数据分析任务（读 CSV → 调用 Python → 输出结构化 JSON + 文字报告）
2. Evaluator 用确定性 Python 程序对任务打分，输出结构化错误类型
3. 系统对失败案例做失败模式归纳（由模型生成，非人工预设）
4. Optimizer 由程序调用模型产出**候选 Harness**，且候选必须通过 schema 合法性校验
5. 候选 Harness 保存为独立版本（含父版本、修改原因、diff）
6. 候选在**独立的验证集**上重跑评估，与当前最佳版本比较
7. 依据预设接受准则接受或拒绝；拒绝则回滚到历史最佳
8. 至少 3 轮迭代，形成持续闭环

> 仅"任务内反思、不持久化 Harness"的做法属于 Self-Refine，只能作为对照（Group B），不能冒充 RSI。

## 4. 系统边界

### 4.1 允许 Optimizer 修改
- System Prompt / 角色与输出要求
- 分析工作流（步骤编排、检查点）
- 数据检查规则（缺失、重复、异常、样本数不足）
- Python 工具调用策略（是否必须调用工具、调用次数、参数约定）
- 预算内重试策略（JSON 修复、结果自检）
- 通用科研分析规则（并列处理、标准差口径、结论措辞约束）

### 4.2 禁止修改（硬约束，代码层强制）
- 模型权重、模型路径、BF16 精度、temperature、seed、max_new_tokens 上限
- Ground Truth、Evaluator 代码与评分权重
- 数据集划分文件、任务定义、任务 JSON Schema 的必填字段
- 全局资源预算与安全限制（超时、最大调用次数、沙箱禁止项）

## 5. 任务与数据

- 数据：模拟微生物组模型消融实验 CSV（Method × Seed × Macro-F1，可扩展 Precision/Recall）
- 6 类基础任务：
  - T1 各方法平均 Macro-F1 排名
  - T2 各方法标准差 / 稳定性
  - T3 方法间性能差异比较（差值/显著性口径固定）
  - T4 最优方法识别（含并列情形）
  - T5 不同 Seed 下的稳定性分析
  - T6 基于统计结果生成结论（可程序验证的事实集合）
- 数据场景覆盖：正常、缺失值、重复记录、Seed 数量不均衡、并列最优、单有效样本
- 划分：优化集（opt）/ 验证集（val）/ 保留测试集（test），同一 CSV 衍生的任务必须同属一个集合
- 规模：debug 12 例（可配）；正式实验 90 例（可配，默认 opt:val:test = 45:25:20）

## 6. 评估

- 权重（满分 100）：数值计算正确性 40 / 最优方法识别 20 / 结论事实正确性 20 / 数据处理规范 10 / JSON 格式合规 10
- 只对任务适用的维度计分，权重按适用维度归一化到 100
- 指标：Task Accuracy、Average Task Score、Numeric Accuracy、JSON Compliance Rate、Token 消耗、执行时间、Held-out Accuracy
- 超时、空输出、执行失败的任务**计入分母**，不得剔除

## 7. 对照实验

| 组 | 名称 | 说明 |
|---|---|---|
| A | Baseline | 固定初始 Harness，不改进 |
| B | Self-Refine | 任务内反思重试，Harness 不持久化 |
| C | RSI | 跨任务持久修改 Harness + 验证集筛选 + 版本回滚 |

三组共享：同一模型、同一初始 Harness、同一工具集、同一任务集、同一单任务预算上限。
B/C 在测试阶段均不得接触测试集 GT 或 Evaluator 的正误反馈。

## 8. 运行模式

- `smoke`：极小样例，验证链路连通（真实模型，非 mock）
- `debug`：12 例闭环调试
- `full`：90 例正式实验
- 必须支持中断恢复、超时处理、增量日志、预算熔断

## 9. 真实性要求

- 不得伪造模型输出、日志、指标；取不到的指标标 `null` 或 `estimated`
- Mock 模型仅限单元测试
- 实验结果允许为负向（如 RSI 未超过 Baseline），需如实分析

## 10. 阶段 0 验收标准

1. 服务器环境实测数据完整（GPU/驱动/CUDA/Python/依赖/磁盘/网络）
2. 真实模型 BF16 推理冒烟测试成功，日志落盘
3. 可行性、风险、研究设计合规性评审完成
4. 7 份长期文档（AGENTS/PROJECT_SPEC/ARCHITECTURE/EXPERIMENT_PROTOCOL/PLAN/PROGRESS/README）就位
5. 阶段 1 计划与验收标准明确，且**不提前实现阶段 1 代码**
