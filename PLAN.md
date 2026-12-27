# PLAN — 开发阶段与任务规划

> 每阶段完成需验收后才能进入下一阶段。阶段 0–5 已完成并验收通过，当前停在阶段 6 之前。

## 阶段 0：环境检测、模型冒烟测试与架构设计（已完成，待验收）

- [x] 远程环境实测（GPU/驱动/CUDA/Python/依赖/磁盘/网络）
- [x] 依赖环境 `rsi_agent` 建立
- [x] Qwen2.5-14B-Instruct BF16 权重本地化（ModelScope）
- [x] 真实模型推理冒烟测试 + 日志
- [x] 可行性/风险/设计合规性评审
- [x] 7 份长期文档
- 产出：`scripts/env_setup.sh`、`scripts/smoke_test_model.py`、`results/stage0/`、文档

## 阶段 1：模拟数据集、任务与 Ground Truth（已完成，待验收）

交付物：
- `configs/config.yaml`（唯一参数源，含 dataset 规模/划分、model、budget、scoring）
- `data/generate_data.py`：6 类任务 × 7 类数据场景 × 90 例（debug 12 例），确定性生成
- `data/validate_dataset.py`：12 项一致性/隔离/覆盖/权限/可复算校验
- `tests/test_dataset.py`：10 个单元测试（含确定性、泄漏、篡改捕获、跨集合捕获）
- `scripts/run_stage1.sh`：一键 生成→校验→测试

实测验收结果：
- debug：12 例（opt6/val3/test3），12/12 校验通过，10/10 测试通过
- full：90 例（opt45/val25/test20），12/12 校验通过，10/10 测试通过
- 两次 full 生成的整棵树 sha256 完全一致
- 每个 split 均覆盖 6 类任务与 7 类场景；CSV 无跨集合；GT 权限 600，且可由 CSV 复算一致


## 阶段 2：Evaluator 与单元测试（已完成，待验收）

- `evaluator/evaluator.py`：五维加权（数值 40/最优方法 20/结论 20/数据处理 10/JSON 10），
  只对适用维度计分并归一化到 100；容差 5e-3；并列按集合比较、ranking 顺序敏感；
  超时/空输出/非法 JSON/执行失败计 0 但保留在分母
- `evaluator/tests/test_evaluator.py`：**18 个用例**（满分、部分分、容差边界、类型错误、
  并列无序、ranking 顺序、重复/缺失未报告、损坏数据、确定性、真实数据集成）
- 结构化错误类型 14 种，均带 `field` 定位

验收实测：18/18 通过；90 个真实任务的 GT 标准答案全部 100 分，数值整体偏移 0.05 后全部降分；
同一输出两次评分结果逐字节一致。


## 阶段 3：Research Agent 与 Baseline（Group A）（已完成，待验收）

- `agent/llm.py`：transformers BF16 封装，token 统计、超时、seed 固定
- `agent/tools.py`：受限 Python 执行（读 csv、pandas 计算，禁网禁 GT）
- `agent/agent.py`：按 Harness 渲染 prompt → 工具调用 → JSON 输出 → 报告
- `experiments/runner.py`：预算、超时、重试、增量日志、断点恢复
- `experiments/baseline.py`：A 组全流程
- `agent/harness/v0.json`：人工基线 Harness（prompt + 工具说明 + 作答规范，阶段 4 的优化对象）
- `tests/test_agent_stage3.py`：18 个用例（协议解析、沙箱拦截、Agent 循环、日志与恢复）

验收标准：debug 12 例全流程跑通，`runs.jsonl`/`scores.csv` 完整；同一任务重复两次结果一致。

实测验收结果：
- 单测 18/18 通过；单条真实冒烟 100 分
- debug 12 例全流程跑通：平均 **91.67**，达标（≥80）**10/12**，27 次模型调用，
  生成 482 s
  （注：首版 v0 的“格式示例”里误用了真实 GT 数值 0.866233，已改为 0.900000 并重跑；
   旧记录 `A_v0_debug_20261226_172950`（87.5）保留作审计）
- 复现性：`opt_t0001` 两次独立运行的最终答案 JSON 逐字节一致（均 100 分）
- 真实失败样本（阶段 4 的优化素材）：
  1) `opt_t0006`（corrupted_csv）0 分：未识别缺列，4 次调用全部超长截断，未提交答案
  2) `test_t0002`（ties）68.75 分：标准差并列时选错方法（未按字典序）、重复计数虚报 12
  3) `opt_t0002`/`val_t0003` 93.75 分：数值全对，但 `evidence` 未上报缺失/重复数量

## 阶段 4：Optimizer 与 RSI 闭环（Group C）（已完成，待验收）

- `optimizer/failure_analysis.py`：错误类型聚合 → 失败模式描述
- `optimizer/optimizer.py`：模型生成候选 harness JSON → schema+白名单校验 → diff 留档
- `experiments/rsi.py`：3 轮闭环、val 评估、接受准则、回滚
- `tests/test_harness_effect.py`：证明 harness 字段变更确实改变 Agent 行为

- `tests/test_harness_effect.py`：24 个用例（Harness 文本确实改变 Agent 输出、优化器拦截
  GT 路径/GT 数值/任务 id/未知占位符/无改动、接受准则四类边界）
- `scripts/run_stage4.sh`：一键单测 + 3 轮闭环
- `configs/config.yaml` 新增 `rsi` 段（rounds=3、accept_val_delta=1.0、max_token_ratio=1.5、
  单轮调用上限 60）

验收标准：3 轮闭环完整跑通；至少出现一次"拒绝并回滚"或"接受并保留"的真实判定；每轮记录 diff 与理由。

实测验收结果（`results/stage4/C_v0_debug_20261226_182837_hist`，真实模型，debug 数据）：
- 单测 **24/24** 通过；test 集全程未触碰（无 `r*_test` 目录，`test_split_touched=false`）
- 3 轮全部产生**可比的候选**并通过校验，但 val 均未达标，**3 次拒绝并回滚**：

| 轮 | opt 均分 | 候选 val | 裁决 | 理由 |
|---|---|---|---|---|
| 1 | 85.42 | 87.5 | 拒绝 | val < 95.83 + 1.0 |
| 2 | 85.42 | 78.45 | 拒绝 | val 不足 + token 19424 > 1.5×11119 |
| 3 | 85.42 | 78.45 | 拒绝 | val 不足 + token 19386 > 1.5×11119 |

- 因果链可查：第 1 轮新增"先检查数据完整性"，模型把"有缺失值"直接判成 `invalid_data`，
  导致 val_t0002 从 93.75 掉到 68.75；第 2/3 轮加规则后调用数从 2 涨到 4、val 进一步下降
- 结论：**负结果，按协议属有效结论**——debug 规模下（val 仅 3 题、分数粒度为 6.25）
  RSI 未找到能过 1 分阈值的改法；优化成本 3 次调用、总计 74 次调用 / 1014 s

## 阶段 5：三组对照实验与真实性验证

- `experiments/self_refine.py`（Group B）
- 三组在相同模型/任务/预算下跑，分别记录成本
- 真实性核查：抽样人工核对 5–10 条 Agent 原始输出与评分；检查无 mock、无 GT 泄漏、无硬编码答案


- `analysis/compare.py`：三组 test 指标汇总 + 1000 次 bootstrap 95% CI + C 轮次轨迹 + 沙箱/泄漏审计
- `scripts/run_full_three.sh`：一键 A → B → C（含 test 解封）→ 对照；`scripts/run_c_full2.sh`：只重跑 C
- `configs/config.yaml`：`rsi` 段预算改为只统计优化器调用（`max_optimizer_calls_per_round=40`、
  `max_optimizer_calls_total=120`）

验收标准：三组在同一批 test 上各跑一次并同预算记录成本；test 集只在全部迭代结束后解封一次；
给出 95% bootstrap 区间；真实性核查（抽样人工核对原始输出、无 mock、无 GT 泄漏、无硬编码答案）。

实测验收结果（full 90 题；`results/stage5/`，真实模型）：

| 组 | test 均分 | 95% CI | 达标率 | 调用/题 |
|---|---|---|---|---|
| A 基线（`A_v0_full_20261226_193212_full`） | 57.42 | [36.5, 76.5] | 0.45 | 3.05 |
| B 自我反思（`B_v0_full_20261226_203808_full`） | 79.06 | [66.29, 89.67] | 0.60 | 3.10 |
| C RSI（`C_v0_full_20261226_235630_budgetfix`） | 66.51 | [48.82, 81.23] | 0.50 | 2.70 |

- C 三轮：opt 86.54 / 86.54 / 85.43；候选 val 64.49 / 71.10 / 78.88；拒绝、拒绝、**接受**，最终 v3
  （val 75.82 → 78.88，test 57.42 → 66.51）
- 真实性：沙箱越权被拦 A=1、B=0、C(test)=0；最终 Harness 泄漏扫描无问题；人工抽样核对 6 题
  （t0001/t0006/t0008/t0015/t0018/t0020）的模型输出与 GT，评分器判分与人工读数一致
- 期间发现并修复：单轮预算口径把评测调用也算进去，导致 C 三轮全部熔断（旧目录
  `C_v0_full_20261226_214355_full` 保留作审计）；修正后重跑 C 才得到上表结果
- 结论：任务内反思（B）收益最大；跨任务改 Harness（C）方向成立但幅度小、且有局部退化，
  与 B 的差距（12.55 分）在 20 题样本下区间重叠，不能宣称显著

## 阶段 6：分析、可视化、报告与交付

- `analysis/plot_results.py`：迭代曲线、三组对比、成本图
- 失败案例分析与局限性讨论
- 技术报告（优化对象/反馈机制/迭代策略/结果/局限）+ GitHub 仓库 README 复现步骤
- RSI 综述报告提交


- `analysis/plot_results.py`：5 张图（三组 test 对比 + CI、C 组 RSI 轨迹、成本双面板、
  错误类型堆叠、逐题对照），数字全部读 `results/stage5/`，不写死
- `analysis/build_report.py`：REPORT.md → 单文件 HTML（图片内嵌 base64），供直接浏览/截图
- `REPORT.md`：技术报告（摘要/研究问题/方法/设置/结果/失败案例/局限/复现/结论/附录）
- `docs/report_stage6.html`：渲染后的网页版报告

验收标准：图表能由脚本一键重生成且数字与 `comparison.json` 一致；报告覆盖优化对象、反馈机制、
迭代策略、结果、失败案例与局限；复现步骤可照抄执行。

实测验收结果：
- 5 张图全部由 `python analysis/plot_results.py` 从真实产物生成（fig1 三组对比、
  fig2 RSI 轨迹、fig3 成本、fig4 错误类型、fig5 逐题对照）
- HTML 报告用浏览器实际打开核对：1 个 h1、11 个 h2、5 张图（naturalWidth 均 > 0）、5 张表格、
  2 个代码块均正常
- 报告正文数字与 `comparison.json` 一致（57.42 / 79.06 / 66.51，C 三轮 64.49 / 71.10 / 78.88）
- `REVIEW.md` + `docs/review_rsi.html`：RSI 文献综述（四条技术路线、共同骨架、六类风险、
  与本作业结果的对照；16 篇参考文献的 arXiv 编号用 arXiv API 逐条核对）
- 说明：综述在第一轮实验报告之后**补充完成**（2026-12-27），不再是遗留项

## 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| 14B 推理慢，90×3 组成本高 | 拖长周期 | 单任务 max_new_tokens 上限 + 断点恢复 + 先 debug 后 full |
| 样本量小，指标方差大 | 结论不稳 | bootstrap CI，禁止过度宣称 |
| Harness 改动导致 JSON 全面崩 | 分数假下降 | schema 校验 + 阶段 4 行为测试 |
| GT 泄漏 | 结论无效 | 目录权限 + 路径白名单 + 泄漏审计脚本 |
| val 集过拟合 | 泛化差 | test 集冻结解封、报告 val-test gap |
| transformers 推理与 vLLM 差异 | 无法对比文献 | 明确记录框架与参数，不做跨框架强对比 |
