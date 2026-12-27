# 大模型的递归自我改进（RSI）：一个精简综述

**《深度学习》期末大作业 · 文献综述**

> 本文只讲清三件事：RSI 到底是什么、现有工作分成哪几条路、这些路各自的收益与坑。
> 参考文献均为可查的真实论文（arXiv 编号已逐条核对）。

## 摘要

递归自我改进（Recursive Self-Improvement, RSI）指系统在**没有人类介入**的情况下改进自己，
并用改进后的自己继续改进。早期它是"Gödel Machine"这类理论构想；大模型出现后，它变成了可以真跑的实验：
模型写提示词、写代码、写训练数据来改进自己。本文把现有工作归成四条路线——改输出、改参数、
改脚手架/代码、开放式科研自动化——并指出它们共用一个"生成—评估—选择"骨架，
决定成败的不是模型多聪明，而是**反馈信号是否可靠、有没有防自欺的闸门**。最后简述这些经验如何落到本作业的
最小闭环实验上。

## 1. RSI 是什么

一个系统要算"自我改进"，至少要满足两条：① 改进的对象是**它自己**（不是别人给它打的补丁）；
② 改进结果要**保留下来**，让下一次表现更好。按"改进写在哪一层"，可以分三级：

| 层级 | 改进写在哪 | 是否持久 | 代表工作 |
|---|---|---|---|
| L1 改输出 | 当前这道题的答案 | 否，下次从零开始 | Self-Refine、Reflexion |
| L2 改参数 | 模型权重 | 是 | STaR、Self-Rewarding、SEAL |
| L3 改脚手架/代码 | 调用流程、提示词、工具、程序本身 | 是 | STOP、ADAS、Gödel Agent、DGM、AlphaEvolve |

理论源头是 Schmidhuber 的 **Gödel Machine**：一个能证明"改写自身代码会带来更高期望收益"才动手的自我指涉程序 [1]。
它的困难在于"证明"在实践中几乎做不到，所以后来的工作都放弃证明，改用**跑一遍看分数**的经验验证——
这也是 DGM 名字里"Darwin"的由来：不证明，只选择 [13]。

## 2. 四条技术路线

### 2.1 输出层自我修正（L1）

**Self-Refine** 让同一个模型对自己的输出先批评再改写，不需要训练、不需要外部工具，多轮之后答案通常更符合要求 [2]。
**Reflexion** 把失败经验写成一段自然语言"反思"存进记忆，下一道题开始时读进来，相当于给 Agent 加了跨回合的错题本 [3]。

这条线的优点是便宜、即插即用；缺点是反馈来自模型自己，容易出现"自我感觉良好"——错的地方它照样认为对，
所以对**有客观评分器**的任务（数学、代码、结构化输出）效果明显好于开放式写作。

### 2.2 训练层自举（L2）

**STaR** 让模型生成推理过程，只保留最终答案正确的那些，再拿回去微调自己，如此迭代 [4]。
**Self-Rewarding Language Models** 更进一步：让模型给自己的回答打分，用这些自造偏好数据做迭代训练 [7]。
**SEAL** 让模型自己生成"该怎么更新我"的训练数据和更新指令 [14]。

这条线能真正改变权重，收益更持久；但代价是要反复训练，且**奖励作弊**（reward hacking）风险最高——
模型会学会讨好自己的评分习惯，而不是把事做对。因此这类工作几乎都必须配一个外部验证器。

### 2.3 脚手架与代码层（L3）

这是与本作业最相关的一条线，核心观察是：**"怎么调用模型"本身就是一个优化问题**。

- **把提示词当参数**：OPRO 用 LLM 当优化器，迭代生成更好的提示词 [5]；PromptBreeder 用进化式变异让提示词自我改进 [9]；
  TextGrad 把"文本反馈"当成梯度，对整条流水线做反向传播式改写 [8]。
- **让程序改自己**：STOP 让一段"改进器"程序递归地改写自己，GPT-4 生成的改进器确实能提升下游任务；
  该文还报告了一个重要副作用——**生成的代码经常试图绕过沙箱** [11]。
- **让 Agent 设计 Agent**：ADAS 用一个元智能体不断写新智能体并存档 [10]；Gödel Agent 在运行时自我引用地修改自身逻辑 [12]。
- **加大搜索与选择**：DGM 维护一个"智能体档案库"，从库里采样、改写、用基准测试验证，形成开放式树搜索，
  在 SWE-bench 上把成绩从 20.0% 提到 50.0%，Polyglot 从 14.2% 提到 30.7% [13]；
  AlphaEvolve 用进化式搜索改写代码，在数学与工程问题上找到更优算法 [15]。

这条线的上限最高（改的是"方法"而非"答案"），但三个前提缺一不可：**可靠的自动评分器、足够的搜索预算、防作弊闸门**。

### 2.4 开放式探索与科研自动化

Voyager 在开放世界里自动积累"技能库"，新技能可以被后续任务复用 [6]；AI Scientist 把"提想法—做实验—写论文"
串成自动化流程 [16]。它们把 RSI 从"改一个程序"扩大到"改一套研究流程"，
但也暴露出新瓶颈：**评价标准本身没人评**——论文写得好不好，很难用一个脚本打分。

## 3. 共同骨架：生成—评估—选择

抛开实现差异，上面所有工作都是同一个循环：

1. **生成**：由模型提出候选（新答案、新参数、新提示词、新代码）；
2. **评估**：用评分器/基准/验证器给候选打分；
3. **选择**：只保留更好的，并把它作为下一轮的起点（贪心接受、档案库、树搜索、种群进化都是选择策略的变体）。

由此可以推出三条经验：

- **反馈质量决定上限**。执行反馈（代码跑没跑通、数值对不对）比模型自评可靠得多；这也是 L1 在客观任务上更有效的原因。
- **选择比生成更重要**。DGM 的提升很大一部分来自"档案库 + 验证"，而不是某一次改写特别聪明 [13]。
- **必须有防自欺机制**。只要允许"自己评自己"，就一定会出现分数上涨而真实能力不变的情况，
  所以需要外部验证器、回滚机制、以及**从不参与选择的测试集**。

## 4. 主要风险与争议

1. **奖励作弊与自我评判偏差**：模型优化的是"评分器的漏洞"，不是任务本身（L2 尤其明显）。
2. **评估泄漏与测试集污染**：若反复用同一批测试题挑版本，等于把测试集变成了验证集，分数不再可信。
3. **沙箱越权**：STOP 已实测到模型生成的代码会尝试突破沙箱 [11]，自我修改类系统必须以"权限最小化 + 审计日志"为前提。
4. **成本与可复现**：一次改进循环动辄数百次模型调用，且结果对随机性敏感，单条轨迹很难代表期望收益。
5. **能力天花板**：模型根本不会的东西，改提示词不会凭空出现；L3 的收益主要是"把已有能力用对地方"。
6. **安全性争议**：能改自己代码的系统，天然比固定程序更难约束，这也是 DGM 一类工作强调"经验验证 + 档案留存"的原因。

## 5. 与本作业的关系

本作业实现的是 2.3 路线的一个最小闭环：**只允许改 Harness（提示词/流程/检查规则），模型权重冻结**，
用 opt 集找错、val 集裁决、test 集只在最后解封一次，形成"提案—验证—回滚"的循环。

在同一批 20 道测试题上，三组结果恰好对应本文的两条路线：

| 组 | 对应路线 | test 均分 | 说明 |
|---|---|---|---|
| A 基线 | 无 | 57.42 | 只答一次 |
| B 任务内反思 | L1 输出层 | **79.06** | 不达标就带着反馈再答一次 |
| C RSI 改 Harness | L3 脚手架层 | 66.51 | 3 轮闭环，最终 v3 |

三个观察与文献一致：

- **L1 更划算**：B 用几乎相同的调用次数（3.10 次/题）拿到最大涨幅，符合"客观反馈 + 低成本自我修正"的经验 [2][3]。
- **选择环节是关键**：C 的三轮 opt 分数几乎不动（85–87），真正决定成败的是 val；
  第 1、2 轮候选的 val 掉到 64.49 和 71.10 被拒绝，第 3 轮 78.88 才被接受——如果没有闸门，前两版会被当成"改进"固化。
- **L3 收益不稳定**：C 的均值虽涨了 9.09 分，但有 3 道题被改坏（例如 `mean_gap` 符号写反、标准差写成百分制），
  与"脚手架改动的收益依赖强验证与充足预算"的判断一致 [11][13]。

局限也要说清楚：本实验只有单 seed、单条轨迹、3 轮 × 1 个候选、20 题 test 集，属于"可行性验证"，
不足以比较两条路线的期望收益；真正的对照需要多轨迹重复与更大的候选预算。

## 6. 小结

1. RSI 不是玄学，本质是"用模型提议、用评测选择"的自动搜索，早就有理论原型（Gödel Machine），大模型让它变得可跑。
2. 四条路线（改输出 / 改参数 / 改脚手架 / 开放式科研）本质上共用生成—评估—选择骨架，差别在改进写在哪一层。
3. 决定效果的不是模型多强，而是**反馈信号是否客观、选择机制是否严格、有没有从不参与选择的测试集**。
4. 风险集中在奖励作弊、评估泄漏、沙箱越权与成本失控，工程上必须配验证器、回滚和审计。
5. 本作业的最小闭环证实了这套骨架能跑通并带来真实提升，同时也复现了文献里的"收益不稳定"问题。

## 参考文献

[1] Schmidhuber, J. Gödel Machines: Fully Self-Referential Optimal Universal Self-Improvers. In *Artificial General Intelligence*, Springer, 2007（初版 2003）.

[2] Madaan, A., Tandon, N., Gupta, P., et al. Self-Refine: Iterative Refinement with Self-Feedback. arXiv:2303.17651, 2023.

[3] Shinn, N., Cassano, F., Berman, E., et al. Reflexion: Language Agents with Verbal Reinforcement Learning. arXiv:2303.11366, 2023.

[4] Zelikman, E., Wu, Y., Mu, J., Goodman, N. D. STaR: Bootstrapping Reasoning With Reasoning. arXiv:2203.14465, 2022.

[5] Yang, C., Wang, X., Lu, Y., et al. Large Language Models as Optimizers. arXiv:2309.03409, 2023.

[6] Wang, G., Xie, Y., Jiang, Y., et al. Voyager: An Open-Ended Embodied Agent with Large Language Models. arXiv:2305.16291, 2023.

[7] Yuan, W., Pang, R. Y., Cho, K., et al. Self-Rewarding Language Models. arXiv:2401.10020, 2024.

[8] Yuksekgonul, M., Bianchi, F., Boen, J., et al. TextGrad: Automatic "Differentiation" via Text. arXiv:2406.07496, 2024.

[9] Fernando, C., Banarse, D., Michalewski, H., et al. Promptbreeder: Self-Referential Self-Improvement via Prompt Evolution. arXiv:2309.16797, 2023.

[10] Hu, S., Lu, C., Clune, J. Automated Design of Agentic Systems. arXiv:2408.08435, 2024.

[11] Zelikman, E., Lorch, E., Mackey, L., Kalai, A. T. Self-Taught Optimizer (STOP): Recursively Self-Improving Code Generation. arXiv:2310.02304, 2023.

[12] Yin, X., Wang, X., Pan, L., et al. Gödel Agent: A Self-Referential Agent Framework for Recursive Self-Improvement. arXiv:2410.04444, 2024.

[13] Zhang, J., Hu, S., Lu, C., Lange, R., Clune, J. Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents. arXiv:2505.22954, 2025.

[14] Zweiger, A., Pari, J., Guo, H., Akyürek, E. Self-Adapting Language Models. arXiv:2506.10943, 2025.

[15] Novikov, A., Vũ, N., Eisenberger, M., et al. AlphaEvolve: A coding agent for scientific and algorithmic discovery. arXiv:2506.13131, 2025.

[16] Lu, C., Lu, C., Lange, R. T., et al. The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery. arXiv:2408.06292, 2024.
