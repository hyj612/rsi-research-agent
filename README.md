# README — 基于执行反馈的科研数据分析 Agent Harness RSI

《深度学习》期末大作业 · 最小闭环实验代码仓库。
研究问题：Agent 能否仅凭执行反馈自动优化自身 Harness（Prompt / 流程 / 检查规则 / 工具策略），
在固定模型与固定预算下提升科研数据分析任务正确率。

> 当前状态：**阶段 5 完成**（full 90 题，A/B/C 三组同模型、同数据、同一评分器，test 只解封一次）。
> test 均分：A 基线 **57.42**、B 任务内自我反思 **79.06**、C 用 RSI 改 Harness **66.51**；
> C 在第 3 轮把 val 从 75.82 抬到 78.88 并被接受（v0 → v3），test 比基线高 9.09 分。
> 阶段 6 的**实验报告部分已完成**（`REPORT.md` + 5 张图 + 单文件 HTML）；
> RSI 文献综述报告按用户决定后置，尚未开始。

## 1. 项目结构

见 [ARCHITECTURE.md](ARCHITECTURE.md)。核心目录：

```
configs/     配置与 harness schema
data/        模拟数据、任务、Ground Truth（gt 受限）
agent/       Research Agent + 工具 + harness 版本
evaluator/   确定性评分器
optimizer/   失败归纳 + Harness 候选生成
experiments/ baseline / self_refine / rsi 三组实验
results/     实验日志与分数
analysis/    绘图与分析
```

## 2. 环境

实测环境（阶段 0）：

| 项 | 值 |
|---|---|
| 系统 | Ubuntu 22.04.5，Linux 6.8 |
| GPU | 2× NVIDIA RTX PRO 5000 72GB（Blackwell），驱动 595.58.03，CUDA 13.2 |
| CPU/RAM | 64 核 / 251 GB |
| Conda | `/home/test1/mgm2_crc/yes/bin/conda` |
| 环境 | `/home/test1/.conda/envs/rsi_agent`（Python 3.11） |
| 模型 | `/home/test1/models/Qwen2.5-14B-Instruct`（BF16，8 shards，约 28 GB） |

创建环境：

```bash
bash scripts/env_setup.sh          # conda create + pip 安装依赖
```

## 3. 模型获取（内网实际做法）

huggingface.co 在本机不可达，权重从 ModelScope 获取（支持断点续传）：

```bash
bash /home/test1/models/download_qwen.sh
```

## 4. 运行

一键跑完整流程（本机实测约 5 小时，单卡 Qwen2.5-14B BF16，greedy）：

```bash
bash scripts/run_all.sh      # 环境检查 -> 数据 -> 单测 -> A/B/C -> 三组对照 -> 出图 -> 出报告
```

只要正式三组、不出图出报告：`bash scripts/run_full_three.sh`（约 5 小时）。
实测墙钟：A 3914 s、B 3906 s、C 10851 s（C 含 3 轮 opt+val）、对照约 1 s。

阶段 0 冒烟测试（真实 BF16 推理，非 mock）：

```bash
/home/test1/.conda/envs/rsi_agent/bin/python scripts/smoke_test_model.py
```

输出：`results/stage0/smoke_test_single.json`（含每段 prompt 的 token 数、耗时、tok/s、显存峰值）。
实测：BF16 单卡 27.6 GB 显存、稳定约 27.5 tok/s。

> 重要：transformers 5.x 会在加载时尝试从 HF Hub 拉取 rotary kernel，本机不可达会导致静默卡死。
> 脚本已内置 `HF_HUB_OFFLINE=1` 与 `use_kernels=False`，自定义代码请保持一致。

### 阶段 1：数据集生成、校验与测试

```bash
# 一键：生成 -> 校验 -> 单元测试（debug=12 例 / full=90 例）
bash scripts/run_stage1.sh debug
bash scripts/run_stage1.sh full

# 也可分开执行
PY=/home/test1/.conda/envs/rsi_agent/bin/python
$PY data/generate_data.py   --config configs/config.yaml --mode full --clean
$PY data/validate_dataset.py --config configs/config.yaml --mode full
$PY -m unittest tests.test_dataset -v
```

产物：`data/csv/{opt,val,test}/*.csv`、`data/tasks/{opt,val,test}/*.json`、
`data/gt/{opt,val,test}/*.json`（权限 600）、`data/index.json`（含每个 CSV 的 sha256）。
生成完全确定性：同一 seed 两次生成的整棵树 sha256 一致；`--mode` 切换会重建数据集。

### 阶段 2：Evaluator（自动评分）

```bash
bash scripts/run_stage2.sh          # 18 个单元测试 + 真实任务抽查

# 单条评分
PY=/home/test1/.conda/envs/rsi_agent/bin/python
$PY evaluator/evaluator.py --task data/tasks/opt/opt_t0001.json \
    --gt data/gt/opt/opt_t0001.json --output answer.json
```

评分维度（只对适用维度计分并归一化到 100）：数值 40 / 最优方法 20 / 结论事实 20 /
数据处理 10 / JSON 合规 10。容差 5e-3（`comparison.numeric_tolerance`）。
输出记录含 `score`、五维明细、`numeric_accuracy`、`json_compliance`、结构化 `errors`。




### 阶段 3：Research Agent 与 Group A Baseline

```bash
# 一键：单测 -> 数据 -> 单条真实冒烟 -> 12 例全量
bash scripts/run_stage3.sh debug

# 也可分开执行
PY=/home/test1/.conda/envs/rsi_agent/bin/python
$PY -m unittest tests.test_agent_stage3 -v          # 18 个用例，不加载模型
$PY -m experiments.baseline --mode debug --limit 1 --tag smoke
$PY -m experiments.baseline --mode debug
$PY -m experiments.baseline --mode debug --task-id opt_t0001 --tag repeat   # 复现性

# 断点恢复（崩溃后继续未完成的任务）
$PY -m experiments.baseline --mode debug --run-dir results/stage3/<已有目录>
```

单条任务的产出目录结构：

```
results/stage3/A_v0_debug_<时间戳>/
  run_meta.json      参数快照（模型、预算、harness sha256、任务清单）
  runs.jsonl         每完成一条就追加一行（flush+fsync，崩溃不丢）
  scores.csv         同一批数据的扁平分数表（含 token 与错误类型）
  outputs/<id>.json   原始输出 + 每步工具调用 trace（可审计）
  sandbox/<id>/       该任务的隔离工作目录（input.csv + 历史代码）
  summary.json       总分、分任务类型/场景/划分、成本汇总
```

Agent 协议：模型每轮只输出一个 JSON——`{"action":"python","code":"..."}` 或
`{"action":"final","answer":{...}}`；Python 在受限沙箱执行（只读注入的 df，
禁文件/网络/GT 访问），观察结果回喂，最多 4 次模型调用。Harness 是可替换的
JSON（`agent/harness/v0.json`），阶段 4 的 RSI 改的就是它。

### 阶段 4：Optimizer 与 RSI 闭环（Group C）

```bash
# 一键：单元测试 -> 3 轮闭环（opt 找错 / val 裁决）
bash scripts/run_stage4.sh debug

# 分开执行
PY=/home/test1/.conda/envs/rsi_agent/bin/python
$PY -m unittest tests.test_harness_effect -v      # 24 个用例
$PY -m experiments.rsi --mode debug --rounds 3
$PY -m experiments.rsi --mode debug --run-dir results/stage4/<已有目录>   # 断点恢复
```

一轮做四件事：① 当前 best 在 **opt** 上跑并打分；② 失败归纳（只给错误类型/字段/模型输出，
不含 GT 期望值）；③ 优化器输出**补丁**（只给要改的字段）→ schema/白名单/GT 数值泄漏校验；
④ 候选在 **val** 上评估，按预注册准则裁决（val ≥ best + 1.0 且 token ≤ 1.5× 且校验通过）。
被拒绝就回滚，best 不变；**test 集全程不碰**。

产物目录：

```
results/stage4/C_v0_debug_<时间戳>/
  state.json                 每轮增量写入，可断点恢复
  r0_val_best/ r1_opt_best/ r1_val_cand/ ...   各阶段独立 runs.jsonl / scores.csv / outputs
  rounds/r1/{failure_report.json/.txt, candidate_raw.txt, candidate_harness.json,
             validation.json, decision.json, diff.txt, history.json}
  harness/v1.json ...       每版候选都留档（被拒的也留）
  final_harness.json       最终保留的 Harness；同时写 agent/harness/v_best.json
  summary.json             轮次表、接受/拒绝、成本
```

### 阶段 5：三组正式对照（full，90 题）

```bash
# 一键：full 数据 -> A -> B -> C（含 test 解封）-> 三组对照
bash scripts/run_full_three.sh

# 只重跑 C（预算口径修正后）
bash scripts/run_c_full2.sh
```

- 划分（冻结）：opt 45 / val 25 / test 20；三组同模型（Qwen2.5-14B-Instruct BF16, greedy）、同数据、同评分器
- **A**：单次作答，最多 4 次模型调用（`experiments/baseline.py`）
- **B**：未达标且有预算就反思一次，2 次作答 + 2 次反思（`experiments/self_refine.py`）
- **C**：3 轮 RSI——opt 上找错 → 优化器只改 Harness 文本 → val 裁决（+1.0 分且 token ≤1.5× 才接受）→ 拒绝回滚（`experiments/rsi.py`）
- test 集只在全部迭代结束后解封一次，不回流；C 的 test 只评最终 Harness

```bash
PY=/home/test1/.conda/envs/rsi_agent/bin/python
$PY -m experiments.baseline   --mode full --stage stage5 --tag full
$PY -m experiments.self_refine --mode full --stage stage5 --tag full
$PY -m experiments.rsi        --mode full --stage stage5 --tag full --eval-test
$PY -m analysis.compare --a results/stage5/<A目录> --b results/stage5/<B目录> \
    --c results/stage5/<C目录> --out results/stage5
```

`analysis.compare` 产出 `comparison.json` / `comparison.md`：三组 test 指标、1000 次 bootstrap 的 95% 区间、
C 的逐轮轨迹、沙箱越权审计、最终 Harness 泄漏扫描。

实测（2026-12-26/27，单卡，真实推理）：

| 组 | test 均分 | 95% CI | 达标率 | 调用/题 | test token（输入+输出） |
|---|---|---|---|---|---|
| A 基线 | 57.42 | [36.5, 76.5] | 0.45 | 3.05 | 112099+27009 |
| B 自我反思 | 79.06 | [66.29, 89.67] | 0.60 | 3.10 | 114744+25334 |
| C RSI（最终 v3） | 66.51 | [48.82, 81.23] | 0.50 | 2.70 | 96042+21544 |

C 三轮：opt 均分 86.54 / 86.54 / 85.43，候选 val 64.49 / 71.10 / **78.88**；前两轮拒绝、第 3 轮接受
（best 由 v0 的 75.82 变为 v3 的 78.88），改动字段全部是 `guidance`，`diff.txt` 可逐行回看。

## 5. 复现要点

### 换台机器必须先改的三处绝对路径

| 位置 | 字段 | 说明 |
|---|---|---|
| `configs/config.yaml` | `model.path` | 指向本地 Qwen2.5-14B-Instruct 目录 |
| `scripts/*.sh` | 顶部 `PY=` | 指向你的 conda 环境 python |
| `scripts/env_setup.sh` | `CONDA=` / `ENVDIR=` | 指向你的 conda 与目标环境目录 |

### 克隆后必做（否则 GT 隔离不成立）

```bash
chmod 600 data/gt/*/*.json      # git 不保存 600 权限，克隆后默认是 644
```

### 结果目录里哪些是正式结果

- **正式结果（报告依据）**：`results/stage5/A_v0_full_*_full`、`results/stage5/B_v0_full_*_full`、
  `results/stage5/C_v0_full_*_budgetfix`，以及 `comparison.json/md`、`figures/`
- **审计保留**：`results/stage5/C_v0_full_*_214355_full`（预算口径 bug 的原始证据）、
  `results/stage5/B_v0_debug_*`、`results/stage4/*`（debug 阶段的 3 次闭环）
- **数据**：`data/` 是确定性合成数据（seed=20261226），不含任何真实实验数据或隐私信息
- 所有随机性来自 `configs/config.yaml` 的 `seed`；模型纯 greedy 解码（`do_sample=False`）
- 数据生成、评分口径、数据集划分在正式实验前冻结（见 EXPERIMENT_PROTOCOL.md）
- 本次提交是仓库初始化（2026-12-27）：**此前的运行没有 git commit 记录**，以各目录的
  `run_meta.json` 配置快照为准；后续实验请先提交、打 tag 再跑，保证"结果 ↔ 代码版本"可对应

## 6. 文档

- [AGENTS.md](AGENTS.md) 开发规则与角色分工
- [PROJECT_SPEC.md](PROJECT_SPEC.md) 需求规格
- [ARCHITECTURE.md](ARCHITECTURE.md) 架构与接口
- [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) 实验协议（评分/划分/接受准则）
- [PLAN.md](PLAN.md) 阶段规划与验收标准
- [PROGRESS.md](PROGRESS.md) 实际进度与遗留问题
- [REPORT.md](REPORT.md) 阶段 5 实验报告（Markdown 源）
- [docs/report_stage6.html](docs/report_stage6.html) 网页版实验报告（图表内嵌，可直接打印为 PDF）
- [results/stage5/figures](results/stage5/figures) 报告里的 5 张结果图（PNG）
- [REVIEW.md](REVIEW.md) 大模型递归自我改进（RSI）精简综述（Markdown 源）
- [docs/review_rsi.html](docs/review_rsi.html) 综述网页版（单文件，16 篇真实文献）
- [docs/报告_合并.docx](docs/报告_合并.docx) 合并版 Word 报告：封面 + 目录 + 综述 + 实验报告
  （18 页，`python analysis/build_docx.py` 可重新生成）
