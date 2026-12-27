# AGENTS.md — 长期开发规则（对所有 Coding/Research/Optimizer 角色生效）

## 1. 角色分工（不得混淆）

- **Coding Agent**：写/改代码、跑测试、修 bug。只做当前阶段任务。
- **Research Agent**：执行数据分析任务，只有任务与 CSV 的访问权，**无权访问 GT 与 Evaluator 正确答案**。
- **Optimizer Agent**：只根据聚合失败反馈生成候选 Harness，**无权访问 test 集与 GT 数值**。
- Evaluator 是确定性 Python 程序，不是 Agent，不接受任何一方"劝服"。

## 2. 开发纪律

1. 先读现有代码与文档，再动手；禁止重复实现或覆盖已有成果。
2. 最小可运行优先，禁止过度设计、引入不必要框架。
3. 一次只做一个阶段，完成后汇报并停下等验收，不擅自进入下一阶段。
4. 写完必须**真实运行**验证，禁止只靠阅读代码判断正确。
5. 报错要分析真实堆栈并修复后重测，禁止吞异常。
6. 不得伪造模型输出、实验数据、日志、指标；取不到的值标 `null`/`estimated`。
7. Mock 模型只允许出现在单元测试中。
8. 结果不要求正向，负结果照实记录与分析。
9. 不擅自删文件、改系统环境、下载大模型或跑超预算实验（需先确认）。
10. 修改评测规则、数据集划分、预算等"冻结项"必须显式申请。

## 3. 硬性技术约束

- 模型：Qwen2.5-14B-Instruct，BF16，`temperature=0`（贪心），参数与推理配置**全程冻结**
- 所有可调参数只出现在 `configs/config.yaml`，禁止散落硬编码
- Harness 只能以 JSON 版本文件形式存在，禁止隐式改 prompt 字符串
- Harness 的每个字段必须真实影响执行行为，需有对应测试
- Agent 输出的 JSON 是评分唯一依据；自然语言报告不计入"正确性"判断
- 计算必须调用 Python 工具，禁止让 LLM 心算
- 评测必须独立进程，禁止 Agent 参与给自己打分

## 4. 数据与隔离

- `data/gt/` 仅 Evaluator 可读；Agent 沙箱禁止读该路径
- 同一 CSV 派生的任务必须在同一 split
- 正式实验前冻结数据生成规则、评分口径、划分

## 5. 日志与复现

- 每次实验保存完整 config、git commit、模型指纹、seed、逐任务日志、token 与耗时
- 支持中断恢复与超时处理；已完成记录不得覆盖
- 禁止把中间调试文件提交进仓库；产物统一放 `results/`

## 6. 提交与汇报

- Git 提交信息格式：`[stageN] 简述`，一次提交只做一件事
- 每阶段汇报模板：目标/完成情况、新增或修改文件、实际执行命令、真实测试结果、
  关键决策与理由、未解决问题、是否通过验收、下一阶段建议
- 报告正文中的每个数字必须能在 `results/` 找到来源

## 7. 环境事实（阶段 0 实测，勿假设）

- 服务器：eninepro5000（Ubuntu 22.04.5），2× RTX PRO 5000 72GB（Blackwell），驱动 595.58，CUDA 13.2
- Python 环境：`/home/test1/.conda/envs/rsi_agent`（专用），conda 入口 `/home/test1/mgm2_crc/yes/bin/conda`
- 模型权重：`/home/test1/models/Qwen2.5-14B-Instruct`（本地，BF16，8 shards）
- 网络：huggingface.co 不可达；ModelScope 与 hf-mirror 可用；pip 可用
- 不装 vLLM（阶段 0 环境下无），推理走 transformers；若后续引入需单独论证并记录
- **加载模型必须 `HF_HUB_OFFLINE=1` + `from_pretrained(..., use_kernels=False)`**：
  transformers 5.x 默认尝试从 HF Hub 拉取 rotary kernel，本机不可达会导致权重加载后
  静默卡死（GPU 0%、无异常）。此为已踩坑项，不得回退。
- 默认单卡放置 `device_map={"":0}`（实测 27.5 tok/s，双卡 auto 仅 19.7 tok/s）
- 推理参数：`do_sample=False`（贪心）、`max_new_tokens ≥ 512`（192 会截断长输出）

