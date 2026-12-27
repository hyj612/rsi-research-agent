# PROGRESS — 实际进度与遗留问题

> 只记录**真实执行过**的事情与真实数字。凡未验证的部分明确标注"未验证"。

## 阶段 0（2026-12-26）— 已完成，等待验收

### 1. 环境实测（真实命令输出）

| 项 | 实测值 |
|---|---|
| 主机 | eninepro5000，Ubuntu 22.04.5 LTS，kernel 6.8.0-111-generic |
| GPU | 2× NVIDIA RTX PRO 5000 72GB（Blackwell），每卡 73415 MiB |
| 驱动 / CUDA | 595.58.03 / CUDA 13.2（`/usr/local/cuda-13.2`） |
| CPU / 内存 / 交换 | 64 核 / 251 GiB（可用 244 GiB）/ 15 GiB |
| 磁盘 | `/` 878 GB 可用，`/home` 163 GB 可用，`/Date` 5.9 TB 可用 |
| Conda | `/home/test1/mgm2_crc/yes/bin/conda`（26.7.1），原有环境仅 `bugsformer` |
| 新建环境 | `/home/test1/.conda/envs/rsi_agent`，Python 3.11.16 |
| 关键依赖 | torch 2.16.0+cu132（CUDA 可用，2 卡可见）、transformers 5.27.1、accelerate 1.16.0、pandas 3.1.2、numpy 2.4.6、scipy 1.17.1、pydantic 2.14.4、jsonschema 4.26.0、matplotlib 3.11.2 |
| 未安装 | vLLM、flash-attn、peft、trl（阶段 0 不需要） |
| 网络 | huggingface.co **不可达**（443 超时）；hf-mirror.com 可达；**ModelScope 可达**；PyPI 可达 |
| 模型权重 | 原机上**不存在**任何 Qwen 权重；`/Date/models` 为空 |

### 2. 模型获取（真实执行）

- 来源：ModelScope `Qwen/Qwen2.5-14B-Instruct`（BF16 原始权重）
- 落地路径：`/home/test1/models/Qwen2.5-14B-Instruct`
- 8 个 safetensors 分片 + tokenizer/config，合计 **28 GB**，耗时 **约 79 分钟**（15:02→16:21，
  8 线程并行 + 断点续传；实测服务器总出口带宽约 5–7 MB/s，并行无法突破）
- 分片字节数已与官方一致（如 3885154816 / 3995327992 / … / 1698703696）
- 加载即校验：8 个分片全部被 transformers 成功读取，579 个权重张量无缺失/损坏

### 3. 真实模型推理冒烟测试（非 mock）

脚本：`scripts/smoke_test_model.py`；产物：`results/stage0/smoke_test_single.json`、`smoke_test_auto.json`、`logs/smoke_test_single.log`

| 放置方式 | 加载耗时 | p1 (27 tok) | p2 (43 tok) | p3 (192 tok) | 稳定吞吐 | 显存峰值 |
|---|---|---|---|---|---|---|
| 单卡 `{"":0}` | 8.0 s | 17.9 tok/s | 27.5 tok/s | 27.5 tok/s | ≈27–28 tok/s | 27.6 GB（卡0） |
| 双卡 `auto` | 8.9 s | 14.0 tok/s | 19.8 tok/s | 19.7 tok/s | ≈20 tok/s | 13.8 GB×2 |

- 精度实测为 `torch.bfloat16`，未做量化（非 4bit/8bit）
- 生成配置：`do_sample=False`（贪心，等价 temperature=0）、`max_new_tokens` 按用例设定
- p2 的 JSON 输出正确：`{"best_method": "Genos", "best_score": 0.87, "mean_score": 0.8333...}`
- p3 在 192 token 处被截断，模型倾向输出 LaTeX 公式长文而非结构化字段
  → 结论：单任务 `max_new_tokens` 需 ≥512，且 Harness v0 必须强约束"只输出 JSON + 简短结论"

### 4. 关键技术决策与原因

1. **推理框架用 transformers（不用 vLLM）**：环境无 vLLM 且其与 torch 2.16/cu132 匹配需额外验证；
   14B BF16 单卡可放下，27 tok/s 对 90 任务的实验规模足够。后续如需加速需单独论证并记录。
2. **单卡放置优于双卡 auto**：实测双卡因跨卡通信慢约 27%（19.7 vs 27.5 tok/s）。默认 `{"":0}`；
   卡 1 留空，后续可并行跑第二个 worker（任务级独立，不影响可复现性）。
3. **必须 `use_kernels=False` + `HF_HUB_OFFLINE=1`**：transformers 5.x 会尝试从 HF Hub 拉取
   `kernels-community/rotary`，本机无 HF 访问 → 首次运行出现"权重加载完成后卡死、GPU 0%、无报错"
   的现象（实测卡住 >5 分钟）。已定位并修复，写入 AGENTS.md 约束。
4. **权重只从 ModelScope 取**：HF 不可达；不使用第三方便携包，保证是官方 BF16 原始权重。

### 5. 可行性 / 研究设计评审（结论）

- 方案可行，硬件余量充足（单卡 27.6/72 GB，另有一整卡空闲）。
- 设计合规性：当前方案属于**受限 Harness-level RSI**（优化对象是 harness JSON，模型冻结，
  Evaluator/GT/划分/预算由代码锁定），不是参数级 RSI，也不等同于 Self-Refine（因为要求跨任务持久化、
  版本化、验证集筛选与回滚）。风险点与对策见 PLAN.md "风险与缓解"。
- 主要风险（按严重度）：
  1. **统计功效不足**：test 仅 20 例，1 例之差即 5 个百分点 → 必须报告 bootstrap CI，不作强结论。
  2. **val 过拟合**：3 轮 × 25 例的选择噪声大 → 接受阈值设为 +1.0 分并要求 test 独立报告。
  3. **Harness 改动破坏 JSON 结构**导致分数骤降，可能被误读为"RSI 有害" → 需 schema 校验 + 行为测试。
  4. **GT 泄漏**：Agent 与 Optimizer 都必须无法触达 `data/gt/` → 目录权限 + 路径白名单 + 泄漏审计。
  5. **推理成本**：单任务约 0.5–1.5 万 token 级耗时按 28 tok/s 估算，90 任务单轮约 25–40 分钟；
     三组 + 3 轮 + val/test 重跑，整体约需 4–8 小时 GPU 时间，可接受但需断点恢复。
- MVP 范围（阶段 1–4）：6 类任务、7 类数据场景、90 例、3 轮 RSI、三组对照、单卡推理、无 vLLM、
  无外部框架（不引入 LangChain 等）。

### 6. 本阶段实际执行的主要命令

```bash
# 环境
bash scripts/env_setup.sh                                  # conda create + pip install
# 权重
bash /home/test1/models/download_qwen.sh                    # ModelScope 并行断点续传
# 冒烟
/home/test1/.conda/envs/rsi_agent/bin/python scripts/smoke_test_model.py --device-map single
/home/test1/.conda/envs/rsi_agent/bin/python scripts/smoke_test_model.py --device-map auto
```

### 7. 遗留问题（不阻塞阶段 1）

1. `results/stage0/smoke_test_auto.json` 的双卡数据仅作对照，正式实验不使用。
2. 未安装 vLLM/flash-attn：若阶段 5 前需要加速，需重新评估兼容性（torch 2.16 + cu132）。
3. 尚未初始化 git 仓库与 GitHub 远端（等阶段 1 代码成形后一并处理）。
4. GPU 1 目前空闲，并行 worker 方案未实现（阶段 3 再定）。
5. 服务器 `/home` 仅剩 163 GB，模型 28 GB + 实验产物需控制在数十 GB 内。

### 8. 阶段 0 结论

通过验收条件全部满足（环境实测、真实 BF16 推理、评审、文档）。阶段 0 期间未编写阶段 1 代码；
验收后已按批准方案执行阶段 1（见下节）。

---

## 阶段 1（2026-12-26）— 已完成，等待验收

### 1. 交付物

| 文件 | 作用 |
|---|---|
| `configs/config.yaml` | 唯一参数源（数据规模/划分、模型与推理参数、预算、评分容差） |
| `data/generate_data.py` | 确定性生成 CSV + 任务 + GT + index（6 类任务 × 7 类场景） |
| `data/validate_dataset.py` | 12 项校验：三方一致、sha256、隔离、泄漏、覆盖、权限、GT 可复算、枚举 |
| `tests/test_dataset.py` | 10 个单元测试（含确定性、篡改捕获、跨集合捕获、GT 数值手算复核） |
| `scripts/run_stage1.sh` | 一键 生成 → 校验 → 单测 |

### 2. 实测结果（真实命令输出）

- debug：`cases=12 splits={'opt': 6, 'val': 3, 'test': 3}`，校验 **12/12 通过**，单测 **10/10 通过**
- full：`cases=90 splits={'opt': 45, 'val': 25, 'test': 20}`，校验 **12/12 通过**，单测 **10/10 通过**
- 确定性：full 模式两次生成，整棵树 sha256 均为 `09dafc67b52948a6706910d59e6a16ef6f9301e44d4c470ff02797023199b19a`（完全一致）
- 覆盖度（full）：每个 split 均含 6 类任务与 7 类场景
  - opt：normal 8 / missing 8 / duplicates 7 / unbalanced 7 / ties 7 / single 7 / corrupted 1
  - val：4/4/4/4/4/4/1；test：3/3/3/3/4/3/1
- 隔离：CSV 全部单次使用，无跨 split；任务文件中不含 `expected`/`comparison`/`meta`，且 GT 数值不出现在任务文本
- GT：权限 `0o600`，可由 CSV 按冻结口径完全复算（去重 → 跳过缺失 → ddof=1 标准差 → 并列按名字典序）
- 数据体积：90 例共约 1.3 MB（CSV/任务/GT 各 90 个文件）

### 3. 关键决策

1. **split 用显式数量而非比例**：`round(90*0.25)` 在 Python 里是 22（银行家舍入），实际跑出 45/22/23，
   与协议冻结的 45/25/20 不符。改为 config 中显式写 `splits: {opt: 45, val: 25, test: 20}` 并断言总和。
2. **GT 由落盘 CSV 反算**，而不是用内存中的随机值：保证 GT 与文件严格一致，并让校验器可以独立复算比对。
3. **场景分配用全局 6 循环 + corrupted 注入**：full 模式每个 split 注入 1 例 `corrupted_csv`；
   debug 小数据集只注入到最大 split，避免挤掉场景覆盖（首版因此只覆盖 6/7 场景，已修）。
4. **损坏数据场景的正确答案是"如实报告"**：`{"status":"invalid_data","issue":"missing_column:Macro-F1"}`，
   `comparison` 只比对 status/issue，防止 Agent 在无数据时编造统计量。
5. **任务文本只给出输出字段，不给出数据处理口径**（去重/缺失/ddof 之外的细节），
   这些口径是 Harness 需要从反馈中学会的部分，也是 RSI 的实验变量。

### 4. 本阶段修复的真实问题

| 问题 | 现象 | 处理 |
|---|---|---|
| split 舍入 | full 生成 45/22/23，与协议 45/25/20 不符 | 改显式 split 数量 + 断言 |
| 场景覆盖 | debug 整体只覆盖 6/7 场景 | 改全局循环 + 小数据集只在一处注入 corrupted |
| GT 字段冗余 | T1 多出 `mean_abs_deviation`（非必填字段却被纳入数值比对） | 删除该字段与对应比对规则 |
| corrupted 比对规则 | 断言 expected 中不存在的数值字段 | 单独给出 status/issue 比对规则 |
| 校验器崩溃 | CSV 被移动后 `analyze_csv` 直接抛异常，stdout 为空 | 缺失 CSV 记为失败项继续，不再崩溃 |
| 测试用例写法 | test_09 只改路径不改文件，触发的是"文件缺失"而非"跨集合" | 改为物理移动 CSV 到别的 split 目录 |

### 5. 遗留问题（不阻塞阶段 2）

1. `data/` 当前落盘的是 **full**（90 例）；跑 debug 会覆盖它（`--clean`），切换前需重新生成，属于预期行为。
2. `notes` 文本对所有任务相同，尚未按场景定制提示语（有意为之：口径不应提前泄露）。
3. GT 目前不含"结论文本"评分依据，T6 只比对可验证事实字段（best_method/mean_gap/has_tie）。
4. 尚未 git init / 建远端仓库（阶段 1 结束仍以服务器目录为准）。
5. 评测权重（40/20/20/10/10）尚未落到代码，阶段 2 实现。

### 6. 阶段 1 结论

阶段 1 验收标准全部达成：90 例可复现数据集、任务与 GT 分离、无跨集合、覆盖度达标、
GT 权限与可复算性可验证、单测能捕获篡改与泄漏。

---

## 阶段 2（2026-12-26）— 已完成，等待验收

### 1. 交付物

| 文件 | 作用 |
|---|---|
| `evaluator/evaluator.py` | 确定性评分器（五维加权 + 归一化 + 结构化错误） |
| `evaluator/tests/test_evaluator.py` | 18 个单元测试 |
| `evaluator/__init__.py` | 包导出 |
| `scripts/run_stage2.sh` | 一键 单测 + 真实任务抽查 |

### 2. 评分口径（已落到代码）

- 维度与权重：数值 40 / 最优方法 20 / 结论事实 20 / 数据处理 10 / JSON 合规 10；
  **只对适用维度求和后归一化到 100**（如损坏数据任务只有数据异常 + JSON 两个维度）
- 数值比对：按 GT `comparison.numeric` 的 glob（`method_scores.*`、`per_method.*.seed_range` 等）
  取出期望值，绝对误差 ≤ 5e-3 判对；`numeric_accuracy = 正确数 / 应比对数`
- 最优方法：`expected.best_method` 为 null（损坏数据）时不构成该维度
- 结论事实：`tied_methods`/`insufficient_n_methods` 按集合比较，`ranking` 顺序敏感，
  `has_tie`/`most_stable_method`/`max_diff_pair` 精确比较
- 数据处理：GT `meta.dup_removed`/`missing_skipped` 大于 0 时要求 Agent 在 `evidence` 中
  上报准确数字；等于 0 时谎报数量扣分；损坏数据要求如实输出 status/issue
- 状态：`ok / json_invalid / empty_output / timeout / exec_failed`，除 ok 外均 0 分且保留在分母

### 3. 实测结果

- 单测：**18/18 通过**（不含 mock 推理，全部为真实评分逻辑）
- 真实数据：加载 `data/index.json` 的 90 个任务，用 GT 构造标准答案 → **90/90 得 100 分**，
  6 类任务平均分均为 100.0
- 反向验证：把数值整体偏移 0.05（超出 5e-3 容差）→ 抽查 20 例**全部降分**
- 定位能力：把 best_method 改错 → `score=80.0`，`errors=[best_method_wrong]`（字段级定位）
- 确定性：同一输出评分两次，JSON 逐字节一致（test_17）

### 4. 本阶段修复的问题

| 问题 | 现象 | 处理 |
|---|---|---|
| 浮点边界 | `0.8065+0.005` 的二进制误差导致"恰好等于容差"被判错 | 比较改为 `<= tol + 1e-9` |
| 损坏数据的误扣分 | GT 里 `best_method: null` 被当成"最优方法识别"维度，导致满分答案只拿 50 | null 视为该维度不适用 |

### 5. 遗留问题

1. 评分只覆盖"可验证字段"，不评自然语言报告质量（符合协议：避免用文笔判断正确性）。
2. 未实现按任务类型的维度权重差异化（当前统一 40/20/20/10/10）。
3. 尚未与 stage 3 的 runner 联调（错误类型枚举已按 runner 需要的粒度定义）。

### 6. 阶段 2 结论

验收标准达成：≥12 用例（实际 18）、同一输出评分可复现、错误可定位到字段、
真实 90 例标准答案满分且降级答案能识别。等待验收后进入阶段 3（Research Agent + Baseline）。

## 阶段 3（2026-12-26）— 已完成，等待验收

### 1. 交付物（全部为真实可运行代码）

| 文件 | 作用 |
|---|---|
| `agent/llm.py` | Qwen2.5-14B-Instruct BF16 推理封装：离线加载（`HF_HUB_OFFLINE=1` + `use_kernels=False`）、`do_sample=False`、逐次记录 token 与耗时、参数冻结 |
| `agent/tools.py` | 受限 Python 沙箱：任务 CSV 复制为 `input.csv` 并预载为 `df`；正则黑名单拒绝 `open/read_csv/import os.../eval/data/gt` 等；`python -I` 子进程 + 30 s 超时；stdout 截断 2000 字符 |
| `agent/agent.py` | 主循环：按 Harness 渲染 prompt → 解析 JSON 动作 → 执行工具 → 观察结果回喂 → 提交 final；含 JSON 容错提取（围栏/前后缀/截断提示） |
| `agent/harness/v0.json` | 人工基线 Harness（system_prompt / task_prompt_template / tool_docs / guidance），阶段 4 的优化对象 |
| `experiments/runner.py` | 预算（每条 ≤4 调用、全局上限）、任务级硬超时（SIGALRM 300 s）、增量日志（`runs.jsonl` + `scores.csv`，逐条 flush+fsync）、断点恢复、汇总 |
| `experiments/baseline.py` | Group A：v0 Harness，无反思、无迭代 |
| `tests/test_agent_stage3.py` | 18 个用例：协议解析、沙箱拦截（含 GT 路径与注释误伤）、Agent 循环（含截断/预算耗尽）、日志与汇总 |
| `scripts/run_stage3.sh` | 一键：单测 → 数据准备 → 单条冒烟 → 12 例全量 |

### 2. 实测结果（真实模型，debug 数据）

- 单元测试：**18/18 通过**（不加载模型，约 2 s）
- 单条真实冒烟：`opt_t0001` **100 分**，2 次模型调用，23.6 s
- 全量 12 例（`results/stage3/A_v0_debug_20261226_172950`）：

| 指标 | 实测值 |
|---|---|
| 平均分 | **87.5** |
| 达标（≥80） | **10/12** |
| 最低 / 最高 | 0 / 100 |
| 模型调用 | 31 次（均值 2.6 次/任务） |
| token | 53 374 prompt + 13 499 completion |
| 生成耗时 / 墙钟 | 503 s / 506 s |
| Agent 状态 | ok 11，budget_exhausted 1 |

分任务类型：T1 100.0 / T2 85.42 / T3 97.92 / T4 100.0 / T5 100.0 / T6 0.0
分场景：normal 100、unbalanced_seeds 100、single_valid_sample 100、duplicates 96.88、
missing_values 93.75、ties 84.38、corrupted_csv 0

### 3. 真实失败样本（未做任何修饰，作为阶段 4 的输入）

| 任务 | 分数 | 真实原因 |
|---|---|---|
| `opt_t0006`（T6 + corrupted_csv） | 0 | 未从表头发现缺 `Macro-F1` 列，连续 4 次生成超长代码被截断，始终没提交 `status/issue`，最终 `budget_exhausted` |
| `test_t0002`（T2 + ties） | 68.75 | 标准差并列（Fusion=Genos=0.017686）时把 `most_stable_method` 选成 Baseline；`dup_removed` 虚报 12（数据里没有重复行）；`seed_range` 算成了种子之差 3365 |
| `opt_t0002`（T2 + missing_values） | 93.75 | 数值全对，`evidence.missing_skipped` 报 0（真实 2） |
| `val_t0003`（T3 + duplicates） | 93.75 | 数值全对，`evidence.dup_removed` 报 0（真实 2） |

归纳：**数值计算基本可靠（numeric 维度全对），系统性弱点是"数据处理证据上报"与"并列/边界规则"**。

### 4. 复现性验证

`opt_t0001` 在两个独立进程、两个独立目录各跑一次（`..._172950` 与 `..._173922_repeat`），
最终答案 JSON 逐字节一致，均 100 分、均为 2 次调用。贪心解码下同 prompt 同输出，符合预期。

### 5. 本阶段修复的问题

| 问题 | 现象 | 处理 |
|---|---|---|
| 输出截断 | `max_new_tokens=512` 时模型代码被截断，JSON 不完整 | 配置改为 1024；system prompt 要求单次代码 ≤30 行；截断时回喂"请精简"提示 |
| 解析器误判 | 截断文本里的 `{}` 被当成合法答案，动作类型为 unknown，白跑 4 次调用 | `extract_json` 拒绝空对象，只接受非空 dict |
| 字段格式错 | 模型把 `method_scores` 写成 `{mean,std}` 对象，数值维度全 0 | Harness 明确字段格式与"提交前自查一致性"规则 |
| 成本列丢失 | `scores.csv` 的 model_calls/tokens 列为空（`usage` 嵌套未拍平） | 写入时显式展开；已回填两批历史结果 |

### 6. 遗留问题

1. 只在 debug（12 例）上验证；full（90 例）预计约 1.5–2 h，留到阶段 5 三组正式实验统一跑。
2. 沙箱是"静态黑名单 + 子进程隔离"，不是内核级隔离（协议威胁模型下够用，已在代码注释说明）。
3. `corrupted_csv` 目前 0 分，说明 v0 Harness 对"先验数据完整性"的规定不够强，属阶段 4 应改的内容。
4. 阶段 2 遗留的"与 runner 联调"已完成（Evaluator 直接接收 runner 的 external_status）。

### 7. 阶段 3 结论

验收标准达成：debug 12 例端到端跑通，`runs.jsonl`/`scores.csv`/`summary.json`/逐任务 trace 完整，
同任务重复运行结果一致。真实基线成绩 **87.5 分（10/12 达标）**，且失败样本可解释、可复现，
为阶段 4 的 Harness RSI 提供了明确的优化空间。

## 阶段 4（2026-12-26）— 已完成，等待验收

### 1. 交付物

| 文件 | 作用 |
|---|---|
| `optimizer/failure_analysis.py` | 错误聚合 → 失败模式（错误类型 × 任务类型）；**主动剔除 GT 期望值**，只保留类型、字段、模型自己的输出 |
| `optimizer/optimizer.py` | 让模型输出**补丁**（只含要改的字段）→ 合并 → 三层校验（schema/占位符/长度、泄漏词与任务 id、GT 数值碰撞）→ diff 留档 |
| `experiments/rsi.py` | 3 轮闭环：opt 找错 → 候选生成 → val 裁决 → 接受/回滚；`state.json` 增量写、可断点恢复；单轮预算熔断；test 集不参与 |
| `tests/test_harness_effect.py` | 24 个用例：Harness 三个字段各自改变 Agent 输出；校验器拦住 6 类作弊；接受准则四类边界；失败归纳不含 expected |
| `scripts/run_stage4.sh` | 一键：单测 → 配置检查 → 3 轮闭环 |
| `configs/config.yaml` | 新增 `rsi` 段（rounds=3、accept_val_delta=1.0、max_token_ratio=1.5、max_optimizer_calls_per_round=40、max_optimizer_calls_total=120；阶段 5 修正预算口径时由 max_calls_per_round=60 改名） |

### 2. 闭环设计与"防作弊"三道闸

1. **优化对象只有 Harness 文本**（system_prompt / task_prompt_template / tool_docs / guidance / max_rounds），
   模型权重与 Agent 代码不可改，保证"同一模型下只改 harness"的对照前提。
2. **优化器看不到答案**：失败报告里没有 `expected` 字段，只有"哪个字段错了、模型给了什么"。
3. **候选必须过检查**：未知占位符、丢失原占位符、超长、`data/gt`、任务 id（`opt_t/val_t/test_t`）、
   任何与数据集 GT 数值相同的数字字面量、以及"没有任何改动"，全部判硬失败；
   被拒候选不进 val 评估，直接回滚。

### 3. 真实运行结果（`results/stage4/C_v0_debug_20261226_182837_hist`）

- 基线：v0 在 val（3 题）**95.83** 分，token 11119
- 每轮 opt（6 题）平均 **85.42** 分，稳定复现 2 道未达标（`opt_t0002` 68.75、`opt_t0006` 50.0）

| 轮 | 优化器自述 | 改动字段 | 候选 val | 裁决 | 真实理由 |
|---|---|---|---|---|---|
| 1 | 增加检查数据完整性的步骤，并要求上报处理数量 | guidance | 87.5 | **拒绝** | 87.5 < 95.83 + 1.0 |
| 2 | 加强数据量上报与完整性检查 | guidance | 78.45 | **拒绝** | val 不足；token 19424 > 1.5×11119 |
| 3 | 增加数据检查与上报的具体要求 | guidance | 78.45 | **拒绝** | val 不足；token 19386 > 1.5×11119 |

三轮结束后 **best 仍是 v0**（`final_version=v0`），`test_split_touched=false`。
总调用 74 次（优化器 3 次），墙钟 1014 s，prompt 117428 + completion 25836 token。

### 4. 失败样本的因果分析（真实、可查）

- **第 1 轮**：新规则"在开始任何计算之前，确保检查数据完整性"被模型理解成"数据有缺失就无效"，
  val_t0002 直接返回 `{"status":"invalid_data"...}`，该题从 93.75 掉到 68.75。
  → 说明 harness 的一句话会显著改变行为，也说明**"拒绝并回滚"是必要的**，否则会把变差的版本固化。
- **第 2/3 轮**：规则堆叠后模型更啰嗦，val_t0001 的调用数从 2 涨到 4、得分从 100 掉到 80，
  val_t0003 从 93.75 掉到 86.61——成本与正确率同时变差，被 token 上限与 val 双重否决。

### 5. 本阶段修复/发现的问题

| 问题 | 现象 | 处理 |
|---|---|---|
| v0 提示词含真实 GT 数值 | 格式示例写了 `{"Genos": 0.866233}`，恰好等于 opt_t0001 的 GT 均值 | 改为 `0.900000`；重跑 A 组（91.67，`..._174920_v0fixed`）；旧 87.5 记录保留作审计 |
| 优化器输出被截断 | 让它"输出完整 harness"，复述 5 段长文本 → 1400 token 截断，JSON 不可解析，第 1 版运行三轮全废 | 改为**只输出补丁** + 解析失败追问一次；截断问题消失 |
| 贪心解码导致重复候选 | 同一 best + 同一失败报告 → 令牌级相同的候选，三轮被同一理由拒绝（`..._180905_patch`） | 在优化器 prompt 中加入"已被 val 否决的历史尝试"，第二轮起候选确实不同 |

### 6. 局限与遗留

1. debug 规模下 val 只有 3 题、单题分数粒度 6.25 分，`+1.0` 阈值使"小幅改进"几乎无法体现；
   full（opt 45 / val 25）才是有统计意义的选择场景，留到阶段 5 正式三组对照时跑。
2. 优化器只改文本，不改工具集；`max_rounds` 未被本轮候选触及（协议允许，但没触发）。
3. 负结果按协议是有效结论（EXPERIMENT_PROTOCOL §8），报告中必须如实写"RSI 在 debug 上未超基线"。

### 7. 阶段 4 结论

验收标准达成：3 轮闭环真实跑通，每轮都有 `diff.txt`、`validation.json`、`decision.json` 与
`state.json` 记录；出现 **3 次"拒绝并回滚"** 的真实判定，且拒绝理由可追溯到具体题目与具体行为变化；
test 集未被使用。RSI 在 debug 规模下未提升基线（负结果），阶段 5 将在 full 规模上做正式三组对照。


## 阶段 5（2026-12-27）— 已完成，等待验收

### 1. 交付物

| 文件 | 作用 |
|---|---|
| `experiments/self_refine.py` | Group B：首次作答不达标且有预算 → 拿评分器反馈（不含 GT 期望值）再作答一次，最多 2+2 次调用 |
| `experiments/runner.py` | 抽出可复用 `run_cases`（支持 `task_runner`、`--stage`），RSI 每轮复用同一套落盘/断点逻辑 |
| `agent/agent.py` | 支持 `initial_messages` / `max_calls`，让 B 的第二次作答复用同一会话 |
| `analysis/compare.py` | 三组 test 指标 + 1000 次 bootstrap 95% CI + C 轮次轨迹 + 沙箱越权审计 + Harness 泄漏扫描 |
| `experiments/rsi.py` | 新增 `--eval-test`（全部轮次结束后解封 test 一次）与 `--stage` |
| `scripts/run_full_three.sh` | 一键：full 数据 → A → B → C → 三组对照 |
| `scripts/run_c_full2.sh` | 预算口径修正后只重跑 C 并重做对照 |
| `tests/test_stage5.py` | B 组反思触发条件、预算、反馈不含 GT、compare 汇总口径等用例（全部 60 个单测通过） |

### 2. 三组设置与成本

| 组 | 机制 | test 调用 | test token（输入+输出） | 全集调用 |
|---|---|---|---|---|
| A | 单次作答，≤4 次调用 | 61 | 112099+27009 | 246 |
| B | 2 次作答 + 2 次反思；60% 的任务触发反思，其中 50 题反思后分数变好 | 62 | 114744+25334 | 253 |
| C | 3 轮 RSI（opt 45 找错 → 改 guidance → val 25 裁决 → 拒绝回滚） | 54 | 96042+21544 | 680（优化器仅 3 次） |

### 3. 真实结果（test 20 题，同一批题、同一评分器）

| 组 | 均分 | 95% CI（1000 次 bootstrap） | 达标率 | 数值准确率 | JSON 合规 |
|---|---|---|---|---|---|
| A | 57.42 | [36.5, 76.5] | 0.45 | 0.83 | 0.60 |
| B | 79.06 | [66.29, 89.67] | 0.60 | 0.79 | 0.90 |
| C（v3） | 66.51 | [48.82, 81.23] | 0.50 | 0.78 | 0.75 |

C 组逐轮（`results/stage5/C_v0_full_20261226_235630_budgetfix`）：

| 轮 | 优化器自述 | 改动字段 | opt 均分 | 候选 val | 裁决 | 理由 |
|---|---|---|---|---|---|---|
| 1 | 增加检查和报告数据处理数量的要求 | guidance | 86.54 | 64.49 | 拒绝 | 64.49 < 75.82 + 1.0 |
| 2 | 增强数据处理步骤的检查和报告 | guidance | 86.54 | 71.10 | 拒绝 | 71.10 < 75.82 + 1.0 |
| 3 | 增加对数据处理数量的明确检查和报告要求 + 有效样本数不足必须列出 | guidance | 85.43 | **78.88** | **接受** | val 75.82 → 78.88（≥ +1.0），成本与校验通过 |

最终 `final_version=v3`，`final_harness_sha256` 与 `harness/v3.json` 一致，test 只评这一次。

### 4. 真实性核查

1. **GT 隔离**：`data/gt` 权限 600；Agent 沙箱只读注入 df，路径白名单；越权尝试被拦次数 A=1、B=0、C(test)=0。
2. **泄漏扫描**：最终 Harness 无 `data/gt`、任务 id、GT 数值字面量（`analysis.compare` 自动扫，结果为空）。
3. **人工抽样核对 6 题**（t0001/t0006/t0008/t0015/t0018/t0020）：把模型提交的 `output` 与 `data/gt` 并排打印比对，
   评分器给出的分与人工读数一致——例如 t0015 的 C 组把 `method_stds` 写成 1.5595（百分制未归一）、
   `pairwise_diffs` 为空，人工确认 40.18 分应扣；t0008 三组都缺 `method_stds.Fusion`，58.33 分一致。
4. 全流程无 mock：所有分数来自真实 BF16 推理 + 确定性评分器；逐任务 `outputs/<id>.json` 含完整 trace。

### 5. 失败案例（真实、可查）

1. **A 组 7 题 0 分**（t0002/t0004/t0005/t0011/t0016/t0017/t0020）：`agent_status=budget_exhausted`、
   `error=empty_output`——4 次调用都花在探索上，最后没交答案。脏数据场景（single_valid_sample /
   duplicates / corrupted_csv）是主要坑。
2. **t0020（corrupted_csv）**：A、B 都是 0 分（表结构读不懂，调用耗尽）；C 的 v3 拿到 50 分——
   新规则让它在 schema 层兜底了，但仍没按要求报 `invalid_data`，所以只拿一半分。
3. **C 的 v3 有副作用**：t0006 把 `mean_gap` 符号写反（-0.003717 vs +0.003717）→ 53.33（A/B 都 100）；
   t0015 的 `method_stds` 用百分制、`pairwise_diffs` 空 → 40.18（A/B 都 100）；t0018 被新增的
   "有效样本数"检查吃掉预算 → 0（A 60 / B 80）。**val 涨了，但 test 上有个别题退化**。
4. **三组共同失分点**：`T2_std_stability` 的 `single_valid_sample`（t0008/t0014 都 58.33）——
   某方法有效样本只剩 1 个时，模型没有输出该方法的 `method_stds`。

### 6. 本阶段发现并修复的缺陷（重要）

| 问题 | 现象 | 处理 |
|---|---|---|
| 单轮预算口径错误 | `max_calls_per_round=60` 把 45 题 opt 评测的 115 次调用也算进去，三轮全部 `budget_exhausted`，C 一个候选都没提出来，test 与 A 完全相同（57.42、`accepted_rounds=[]`） | 改为只统计优化器调用（40/轮、120 总计）；重跑 C 得到真实 RSI 结果；旧目录 `C_v0_full_20261226_214355_full` 保留作审计 |
| 结果页脚本格式化冲突 | `make_report5.py` 的 `%` 格式化与 CSS 里的 `100%` 冲突，报 ValueError/TypeError | 改用占位符替换，报告正常生成 |

### 7. 局限

1. **test 只有 20 题，区间很宽**：C 的 95% CI 跨 ±16 分；B（79.06）与 C（66.51）差 12.55 分，但两个区间重叠，
   只能作为方向性证据，不能宣称显著。
2. **test 比 opt/val 难**：A 全 90 题 76.74，但 test 只有 57.42 → 绝对值不能跨划分比较，只能同 test 比组间。
3. **单 seed、单条 RSI 轨迹**：没有多轨迹重复，"接受第 3 轮"这一结果依赖本次优化器输出。
4. **成本口径不对等**：C 的 RSI 优化开销（680 次调用，含 3 次优化器调用）没有摊进它的 test 成本（54 次）。
5. **优化对象太窄**：三轮都只改 `guidance` 一段文本，没触及 `system_prompt` / `tool_docs` / `max_rounds`。
6. **吞吐限制**：单卡约 27.5 tok/s，本轮 full 三组 + 重跑 C 共约 7.4 小时墙钟，做不了多 seed 重复。

### 8. 阶段 5 结论

验收标准达成：三组在同一批 test（20 题）上各评一次、成本可比；test 只在全部迭代结束后解封一次；
给了 1000 次 bootstrap 的 95% 区间；做了 6 题人工抽样核对与泄漏/越权审计，全部通过。

结论用大白话讲：**让 Agent 在单道题里"检查一遍再答"（B）最划算，79.06 分，比基线高 21.6 分；
让 Agent 跨题目自己改提示词（C）也能涨（57.42 → 66.51），但涨幅小、还会把个别本来能做对的题改坏，
而且改提示词的收益在 20 题样本上还不能和 B 拉开统计差距。**


## 阶段 6（2026-12-27）— 实验报告部分完成，等待验收

### 1. 交付物

| 文件 | 作用 |
|---|---|
| `analysis/plot_results.py` | 5 张结果图；数据全部来自 `results/stage5/`（comparison.json / state.json / scores.csv），图里不写死数字 |
| `analysis/build_report.py` | `REPORT.md` → 单文件 HTML（图内嵌 base64），用 markdown-it-py 渲染 |
| `REPORT.md` | 阶段 5 实验报告正文（摘要、研究问题、方法、设置、结果、失败案例、局限、复现、结论、附录） |
| `docs/report_stage6.html` | 网页版报告（本地另存为 `阶段6实验报告.html` 供直接查看） |
| `results/stage5/figures/*.png` | fig1 三组 test 对比、fig2 C 组 RSI 轨迹、fig3 成本、fig4 错误类型、fig5 逐题对照 |

### 2. 五个图各自回答什么

| 图 | 内容 | 想说明的事 |
|---|---|---|
| fig1 | 三组 test 均分 + 95% CI 误差棒 + 80 分达标线 | B 最高；C 区间很宽，不能宣称显著 |
| fig2 | best val 阶梯线 + 每轮候选 val 点 + 接受/拒绝标注 | 三轮 opt 几乎不动，val 才决定接受与否 |
| fig3 | test token 堆叠 + 每题调用数双面板 | 三组 test 成本接近；C 的代价在离线优化（680 次调用 / 10851 s） |
| fig4 | 三组 test 错误类型堆叠条 | A 的 `empty_output` 被 B 清零；B 的 `numeric_missing` 反而变多 |
| fig5 | 20 题逐题散点（三组错位排列） | C 有 3 题被改坏，B 基本全面抬高 |

### 3. 报告结构（`REPORT.md`）

摘要 → 1 研究问题 → 2 方法（2.1 任务与数据 / 2.2 Agent 协议 / 2.3 Harness / 2.4 三组设计 /
2.5 RSI 闭环与三道防作弊闸）→ 3 实验设置 → 4 结果（4.1 三组对比 / 4.2 C 轨迹 / 4.3 逐题 /
4.4 成本 / 4.5 错误类型）→ 5 失败案例（4 条，含题目 id 与字段级证据）→ 6 局限（6 条，含预算口径 bug
的如实记录）→ 7 复现步骤 → 8 结论 → 附录 A 产物目录 / 附录 B 真实性核查清单。

### 4. 验收自查

- 图表可一键重生成：`python analysis/plot_results.py`（1.4 s 出 5 张图）
- 报告可一键重生成：`python analysis/build_report.py`（输出 `docs/report_stage6.html`）
- 用浏览器实际打开 HTML 核对：h1 1 个、h2 11 个、图 5 张（`naturalWidth` 均 > 0）、表 5 张、
  代码块 2 个，均正常；正文无 Markdown 残留
- 报告里的数字逐项与 `comparison.json` / `state.json` 对齐（57.42 / 79.06 / 66.51；
  C 三轮 64.49 / 71.10 / 78.88；接受轮次 [3]）

### 5. 遗留

1. **RSI 文献综述已在第二轮补充完成**：见 `REVIEW.md` 与 `docs/review_rsi.html`（16 篇真实文献，arXiv 编号逐条核对）。
2. 没有多次重复实验的误差曲线（单 seed、单轨迹），因此 fig2 只有一条轨迹。
3. 未导出 PDF/Word：HTML 可直接浏览器打印成 PDF，仓库里以 Markdown 为源。

### 6. 第二轮补充：RSI 文献综述

| 项 | 内容 |
|---|---|
| 交付 | `REVIEW.md`（Markdown 源）、`docs/review_rsi.html`（单文件网页版，15 KB） |
| 结构 | 摘要 → RSI 定义与三级分类（改输出/改参数/改脚手架）→ 四条技术路线 → 共同骨架"生成—评估—选择" → 六类风险 → 与本作业三组结果的对照 → 小结 → 参考文献 |
| 文献 | 16 篇：Gödel Machine、STaR、Self-Refine、Reflexion、OPRO、Voyager、Self-Rewarding、TextGrad、PromptBreeder、ADAS、STOP、Gödel Agent、DGM、SEAL、AlphaEvolve、AI Scientist |
| 核对方式 | 用 arXiv API 批量查询 id_list，逐条比对标题与作者后才写进参考文献；DGM 的 SWE-bench 20.0%→50.0%、Polyglot 14.2%→30.7% 取自其摘要原文 |
| 与本作业的关系 | 本作业属 L3（改脚手架）最小闭环；实测 B（L1）79.06 > C（L3）66.51 > A 57.42，与文献"输出层自我修正更便宜、脚手架改动收益依赖强验证与预算"判断一致 |
| 工具改动 | `analysis/build_report.py` 增加 `--src/--out/--title/--foot`，同一套样式渲染实验报告与综述 |

HTML 自查：2 张表、8 个二级标题、16 条参考文献，无 Markdown 残留；正文不含手写数字以外的推断。
