# ARCHITECTURE — 系统架构与模块接口

> 阶段 0 版本。实现可以演进，但**进程边界、数据流方向、隔离规则**不得随意更改。

## 1. 目录结构（目标）

```
rsi_research_agent/
├── configs/
│   ├── config.yaml            # 全局配置（模型/推理/预算/路径），唯一事实源
│   └── harness_schema.json    # Harness 合法性校验 schema
├── data/
│   ├── generate_data.py       # 模拟数据 + 任务 + GT 生成（确定性，seed 控制）
│   ├── tasks/                 # 任务文件（公开，Agent 可见）
│   │   ├── opt/*.json
│   │   ├── val/*.json
│   │   └── test/*.json
│   ├── csv/                   # 模拟 CSV（公开）
│   └── gt/                    # Ground Truth（受限，仅 Evaluator 可读）
├── agent/
│   ├── agent.py               # Research Agent（Coding Agent 侧）
│   ├── llm.py                 # 模型封装（transformers BF16，统一 token 统计）
│   ├── tools.py               # Python 工具沙箱（受限 exec / subprocess）
│   └── harness/
│       ├── v0.json            # 初始 Harness
│       ├── best.json          # 历史最佳
│       └── versions/          # 每次接受/拒绝留档
├── evaluator/
│   ├── evaluator.py           # 确定性评分（独立进程）
│   └── tests/test_evaluator.py
├── optimizer/
│   ├── optimizer.py           # 失败归纳 → 候选 Harness → 校验 → 保存
│   └── failure_analysis.py
├── experiments/
│   ├── runner.py              # 统一任务执行器（含预算、超时、重试、日志）
│   ├── baseline.py            # Group A
│   ├── self_refine.py         # Group B
│   └── rsi.py                 # Group C（含验证集筛选、接受/回滚）
├── results/
│   ├── {exp_id}/config.json
│   ├── {exp_id}/runs.jsonl
│   ├── {exp_id}/scores.csv
│   └── {exp_id}/iterations.json
├── analysis/plot_results.py
├── scripts/                   # 环境/冒烟测试脚本
├── main.py                    # CLI 入口
└── docs: AGENTS.md / PROJECT_SPEC.md / ARCHITECTURE.md / EXPERIMENT_PROTOCOL.md / PLAN.md / PROGRESS.md / README.md
```

## 2. 进程与信任边界

```
┌──────────────┐   任务(不带答案)   ┌──────────────┐   输出JSON报告   ┌──────────────┐
│  Runner      │ ────────────────▶ │ Research     │ ───────────────▶ │ Evaluator    │
│ (调度/预算)  │                   │ Agent        │                  │ (独立进程)   │
└──────┬───────┘                   └──────┬───────┘                  └──────┬───────┘
       │                                  │ 工具调用                        │ 读 data/gt
       │ 结构化分数+错误类型 ◀─────────────┴───────────────────────────────┘
       │
       ▼
┌──────────────┐  失败摘要(无GT数值)  ┌──────────────┐  候选Harness  ┌──────────────┐
│ Optimizer    │ ───────────────────▶ │ 候选校验      │ ─────────────▶ │ val 上重跑   │
│ (Group C only)│                     │ (schema+白名单)│               │ 接受/拒绝     │
└──────────────┘                     └──────────────┘                └──────────────┘
```

- Research Agent **不得**读取 `data/gt/`，其 Python 沙箱仅允许读 `data/csv/` 与任务文件
- Evaluator 以**独立子进程**运行，Agent 无法访问其内存
- Optimizer 只接触 opt 集的失败反馈；验证集只回传**聚合分数**；测试集反馈在冻结后才产生

## 3. 数据流与关键接口

### 3.1 Task（`data/tasks/<split>/<split>_tNNNN.json`）

阶段 1 实际落盘结构（下为真实生成样例，已脱敏去答案）：

```json
{
  "task_id": "opt_t0001",
  "split": "opt",
  "task_type": "T1_mean_rank",
  "scenario": "ties",
  "csv_path": "data/csv/opt/opt_c0001.csv",
  "question": "自然语言任务描述 + 必须输出的字段名",
  "required_fields": ["method_scores", "ranking", "best_method"],
  "output_format": "json_object",
  "notes": "数据可能有缺失/重复/样本不足，请在 evidence 中报告处理方式"
}
```

- 命名：CSV `data/csv/<split>/<split>_cNNNN.csv`，任务与 GT 同名 `<split>_tNNNN.json`
- `data/index.json`：任务清单 + 每个 CSV 的 `sha256`，用于一致性审计
- GT `data/gt/<split>/<split>_tNNNN.json`：`expected`（答案）、`comparison`（数值/精确/无序字段比对规则）、
  `meta`（`n_rows`/`dup_removed`/`missing_skipped`/`valid_counts`/`data_status`）
- `corrupted_csv` 场景：CSV 无 `Macro-F1` 列，正确答案是如实报告
  `{"status": "invalid_data", "issue": "missing_column:Macro-F1"}`，禁止编造数值


### 3.2 Agent 输出（被评分对象）

```json
{
  "task_id": "opt_t0001",
  "result": {"method_scores": {"Baseline": 0.812}, "best_method": "Genos", "conclusion": "..."},
  "evidence": {"tool_calls": 3, "checks": ["missing_values:0", "duplicates:2"]},
  "report": "自然语言分析报告"
}
```

### 3.3 Evaluator 输出（结构化反馈）

```json
{
  "task_id": "opt_t0001",
  "score": 85.0,
  "dimensions": {"numeric": 40, "best_method": 20, "conclusion": 20, "data_handling": 10, "json_schema": 10},
  "numeric_accuracy": 0.83,
  "errors": [{"type": "numeric_mismatch", "field": "method_scores[Baseline]", "expected": 0.812, "got": 0.81, "tol": 0.005}],
  "status": "ok"
}
```

错误类型码（固定枚举，供 Optimizer 归纳）：`json_invalid`、`schema_missing_field`、`numeric_mismatch`、
`best_method_wrong`、`tie_handling_wrong`、`conclusion_fact_wrong`、`no_tool_call`、`missing_value_unhandled`、
`duplicate_unhandled`、`single_sample_unhandled`、`corrupted_csv`、`timeout`、`empty_output`。

### 3.4 Harness（`agent/harness/vN.json`）

```json
{
  "harness_id": "v1",
  "parent_id": "v0",
  "system_prompt": "...",
  "workflow": ["read_task", "inspect_data", "compute_with_python", "verify_result", "emit_json", "write_report"],
  "data_checks": {"missing_values": true, "duplicates": true, "min_samples": 1},
  "tool_policy": {"must_call_python": true, "max_calls": 4},
  "retry_policy": {"max_retries": 1, "on": ["json_invalid"]},
  "rules": ["ties: 平均保留两位并按方法名升序", "std: 样本标准差(ddof=1)"],
  "change_log": {"reason": "...", "based_on_failures": ["numeric_mismatch×6"]}
}
```

**所有字段必须真实影响执行**：Agent 把 harness 字段渲染进 prompt 与工具调度；
`tests/test_harness_effect.py` 需验证"改字段 → 行为改变"（阶段 4 交付）。

## 4. 预算与超时（代码层强制）

- 单任务：`max_model_calls`（默认 4）、`max_new_tokens`（默认 512/次）、`wall_timeout`（默认 180s）
- 单实验：总调用次数与总 token 上限，触及即熔断并记录 `budget_exhausted`
- 工具沙箱：`subprocess` + 资源限制（CPU 时间、内存），禁止网络与文件写 `data/gt/`

## 5. 日志与可复现

- 每次运行落盘：exp_id、完整 config 快照、git commit、模型指纹（配置 hash）、seed
- `runs.jsonl` 每行一条任务级记录：输入输出 token、调用次数、耗时、错误类型、得分
- 中断恢复：runner 读取已完成 task_id 跳过
- 所有随机性来自 `config.seed` + 任务生成 seed，禁止隐式随机
