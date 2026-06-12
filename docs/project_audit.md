# Mini ChartQA 项目审计与价值评估

> 更新时间：2026-05-12  
> 口径：本评估基于当前仓库源码、README、设计文档、实验报告、`reports/experiments_comparison/metrics.json`、本地日志、checkpoint 目录和 CPU/GPU 自检结果。它的目标是回答两个问题：这个项目到底做了什么，以及它是否有意义。

## 1. 总结判断

这个项目是有意义的，但它的价值主要在 **多模态 RL 工程闭环、reward 诊断和实验复盘能力**，而不是已经证明了一个强 ChartQA SOTA 方法。

更稳妥的定位是：

> 完成了端到端 ChartQA 多模态工具 RL 系统，并通过 v2 实验证明 reward shaping 能缓解部分 shortcut / 格式漂移问题；v3 的工程实现已经到位，但最终 test 评测闭环还没有完成。

作为简历或项目展示，应该强调“可训练的多模态 Agent RL 系统”和“从 v1 到 v3 的实验诊断迭代”，不要包装成“工具 RL 已显著超越 no-tool baseline”。

## 2. 实际完成了什么

### 2.1 数据工程

项目把 ChartQA / ReFocus 风格数据转成了面向工具 RL 的 Parquet 数据契约：

| split | 样本数 | 类型分布 |
|---|---:|---|
| `datasets/train_full.parquet` | 14,344 | `h_bar=4,722`, `v_bar=9,622` |
| `datasets/val_full.parquet` | 813 | `h_bar=323`, `v_bar=490` |
| `datasets/test_full.parquet` | 826 | `h_bar=444`, `v_bar=382` |

核心价值是把图像 bytes、问题、答案、多答案协议和 bbox metadata 统一到训练样本里，使训练器可以在 rollout 中动态执行视觉编辑工具，而不是只做静态 VQA 微调。

### 2.2 两轮工具增强 rollout

项目在 `verl/trainer/ray_trainer.py` 中实现了两阶段链路：

1. 第一轮 rollout：Qwen2.5-VL 根据原图、问题、bbox 文本和工具说明生成 `ACTION 0` 工具代码，或直接回答。
2. 工具解析与执行：解析模型输出，调用高亮、遮罩、框选等 PIL 图像工具。
3. 第二轮 rollout：把原图和编辑后图像作为双图输入，并把 `OBSERVATION` 拼回上下文。
4. Reward：只在最终 response 的最后有效 token 写入序列级 outcome reward。

这部分是项目最核心的工程价值。它把“图表问答”从静态回答改造成了“先选择视觉操作，再基于观察结果回答”的可训练 Agent 流程。

### 2.3 Reward 与 judge 系统

项目有三代 reward：

| 版本 | 作用 | 状态 |
|---|---|---|
| v1 `refocus.py` | rule-based 数字/文本/多答案匹配，当前已 clamp 到 `[0,1]` | 已落地 |
| v1 `refocus_llm.py` | LLM-as-a-judge 二值奖励，支持异步、重试、超时、日志落盘 | 已落地 |
| v2 `refocus_v2.py` | 加 `delta_format`、`delta_length`、`delta_tool`，缓解短答案 shortcut、工具调用漂移、格式漂移 | 已落地并有结果 |
| v3 `refocus_v3.py` | G-RA 门控 shaping，删除 length floor，提高 gated tool bonus | 已落地，有 smoke 和训练日志，最终 test 未闭环 |

v2 是当前实验证据最完整的一轮。v3 的 reward、Dr.GRPO、judge panel、SCS reranker 都有代码和单测，但不能把它描述成已经完成最终效果验证。

### 2.4 算法与训练基础设施

项目基于 `verl/EasyR1`，实际接入了：

- GRPO outcome advantage。
- DAPO 风格 Clip-Higher 与 online filtering。
- Dr.GRPO advantage，用于移除 GRPO 中除以组内标准差可能带来的长度偏置。
- Ray + FSDP + vLLM 的多卡训练链路。
- SwanLab / 日志 / checkpoint / run_info 的实验管理。

`scripts/validate.sh` 在正确的 `mini_chartqa` conda 环境下通过，当前结果为：

```text
127 passed in 4.47s
```

注意：直接用系统 `python3` 会因为没有安装 `torch` 导致 `tests/test_dr_grpo_advantage.py` 失败；验证时必须先进入 `mini_chartqa` 环境。

## 3. 结果证据

### 3.1 v1 / v2 关键指标

| 设置 | split / 口径 | 结果 | 解释 |
|---|---|---:|---|
| v1 rule best | val | `accuracy_reward=0.567` | 工具 RL 能跑通，工具成功率约 `0.842` |
| v2 rule best | val | `accuracy_reward=0.577` | 比 v1 小幅提升约 1.0 pp |
| v1 rule@65 | test | `accuracy_reward=0.424` | 独立 test 上明显低于 val |
| v2 rule@80 | test | `accuracy_reward=0.432` | 小幅高于 v1 rule@65 |
| v2 rule@80 用 judge 评测 | test | `accuracy_reward=0.433` | 与 rule scorer 差 0.001，说明没有明显 rule-only reward hacking |
| v1 LLM judge@215 | test | `accuracy_reward=0.452` | 仍是当前 test judge 口径更高点 |
| no-tool v1 best | val | `accuracy_reward=0.659` | 指标高但 response 坍塌到约 10 token，是 shortcut 风险信号 |

从这些数字看，项目已经证明了训练链路和 reward 诊断的价值；但工具链本身并没有在当前指标上压倒 no-tool baseline。

### 3.2 v2 的真实价值

v2 最大的意义不是大幅涨分，而是让项目从“能跑”进入“能诊断、能约束、能做对角验证”的阶段：

- v2 rule val best 从 v1 的 `0.567` 到 `0.577`，提升不大但方向正确。
- test 上 v2 rule@80 为 `0.432`，略高于 v1 rule@65 的 `0.424`。
- 同一个 v2 ckpt 在 rule scorer 与 LLM judge scorer 下分别为 `0.432` 和 `0.433`，这是最有说服力的结果，说明 v2 没有明显学成只讨好规则打分器的 reward hacking。
- v2 仍未彻底解决 tool-call ratio 下滑和 no-tool shortcut，只是把问题暴露得更清楚。

### 3.3 v3 的证据边界

v3 的代码完成度高，但效果证据还不完整：

- 已有：`refocus_v3.py`、Dr.GRPO、judge panel、SCS reranker、shortcut filter、单测和 smoke 文档。
- 已有：8×H100 v3 主训练 `mini_chartQA_rule_v3` 保存到 `global_step_140`。
- 未完成：`global_step_150` 不存在，step150 eval 直接因 checkpoint 路径不存在失败。
- 未完成：step140 eval 没有产出有效指标，其中一个 run 因 8 卡 batch divisibility 报错。
- 未完成：VisualPRM reranker 当前只有 mock / 接口，真实 VisualPRM-8B scoring 没接入。

因此 v3 目前应描述为“工程实现和 smoke 通过，主训练到 step140，但最终 test 评测和对角验证待补齐”。

## 4. 为什么仍然有意义

这个项目的意义不在于单一分数，而在于完成了一个真实多模态 RL 项目所需的完整链路：

- 有可复现的数据契约，而不是临时拼 prompt。
- 有真实工具执行和双图二轮 rollout，而不是只在 prompt 中假装用工具。
- 有 rule reward、LLM judge reward、shaping reward 的多轮迭代。
- 有 online filtering、Dr.GRPO、FSDP、vLLM、Ray 等训练系统改造。
- 有实验日志、checkpoint、指标抽取、报告和单测。
- 有对失败原因的复盘，比如 v2 step65 eval 的上下文长度问题、v3 e13/e14 的 batch divisibility 问题。

这些内容足以作为一个有工程深度的多模态 RL 项目。它适合展示系统能力和研究迭代能力，但不适合夸张成“方法显著提升 ChartQA 准确率”。

## 5. 当前主要问题

1. **硬编码密钥风险**  
   当前若干 ACP 启动命令文档中存在硬编码的 SwanLab / OpenRouter key。应立即轮换相关 key，并从文档和 git 历史中清理。后续只允许使用 `${SWANLAB_API_KEY:?}`、`${JUDGE_OPENROUTER_API_KEY:?}` 这类环境变量占位。

2. **工具执行安全性不足**  
   当前工具执行路径仍使用 Python `exec`。虽然上下文受限，但严格生产化应迁移到 AST 白名单或隔离沙箱，只允许项目内工具函数和字面量参数。

3. **v3 实验闭环不足**  
   v3 的最终 test rule / judge 对角评测还没有成功产出指标。项目文档中所有 v3 结论都应加上“待评测闭环”的限定。

4. **no-tool shortcut 仍然强**  
   no-tool baseline 的 val accuracy 很高，但 response 很短，说明数据中有大量可被语言先验或数字 shortcut 命中的样本。后续应补齐 shortcut filter 后的重训和人工抽样复核。

5. **日志体量过大**  
   v3 单个训练日志可到数 GB。后续应降低进度条噪声、单独记录结构化 JSON metrics，并对旧日志做归档/压缩。

6. **真实 reranker 尚未完成**  
   SCS reranker 已实现，但 VisualPRM 当前只是 mock backend，不能作为真实实验贡献宣传。

## 6. 建议的项目表述

### 简历/面试安全表述

> 构建基于 Qwen2.5-VL-3B 的 ChartQA 多模态工具强化学习系统，将 ReFocus 风格视觉编辑工具接入 verl/EasyR1 训练闭环，实现“第一轮工具调用 -> 图像编辑 -> 第二轮多图 rollout -> outcome reward”的 Agent RL 流程；完成 rule / LLM judge / reward shaping 多轮迭代，并在 v2 实验中通过 rule-vs-judge 对角验证证明模型没有明显 reward hacking。

### 不建议表述

- 不建议说“显著超过 no-tool baseline”。
- 不建议说“v3 已证明优于 v2”，除非补齐 step140/150 test eval。
- 不建议把 VisualPRM reranker 说成已完成真实模型评测。
- 不建议把硬编码 key 的启动文档继续作为可公开材料。

## 7. 推荐下一步

1. 立刻清理并轮换硬编码密钥。
2. 修复 v3 eval 命令，优先对 `global_step_140` 跑通 rule scorer 与 judge scorer，对齐 v2 的对角验证口径。
3. 把 `reports/experiments_comparison/metrics.json` 接入 v3 成功结果，避免 v3 结果只存在于巨型日志中。
4. 将工具执行从 `exec` 迁移到 AST 白名单。
5. 对 no-tool shortcut 做数据审计，产出过滤前后对照。
6. 若要宣传 reranker，只先宣传 SCS；VisualPRM 必须等真实模型 backend 接通并完成 smoke 后再写入结论。
