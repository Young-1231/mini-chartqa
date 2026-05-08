# Mini ChartQA v2 设计文档

> 这份文档解释 v2 在 v1（实验 1–5）基础上做的改动、为什么这么改、以及参考了哪些开源项目和论文。
> 配套 reward function 在 `examples/reward_function/refocus_v2.py`，单测在 `tests/test_refocus_v2_reward.py`，新增实验启动命令在 `acp-commands/2.md`，结果分析在 [`docs/v2_results.md`](v2_results.md)，交互可视化在 `reports/experiments_comparison/index.html`。

## 1. 为什么需要 v2

`reports/experiments_comparison/index.html` 综合分析了实验 1–5 的训练曲线，结论很明确：

| 现象 | 数值 | 含义 |
|---|---|---|
| **A. No-tool baseline 反超** | val acc 0.28 → 0.65（+37 pp） | rule reward 没有显式约束输出长度，模型把 response 从 33 token 压缩到 11 token，把 ChartQA 当成"猜数字"游戏。 |
| **B. tool_call_ratio 单调下滑** | rule 0.82 → 0.77，judge 0.82 → 0.67 | reward 对"是否调用工具"零信号，所以策略向"能不调就不调"漂移。judge 这边漂得更猛（judge 完全不在乎工具）。 |
| **C. test 上 acc 都掉了 8–10 pp** | rule@65 acc=0.42, judge@215 acc=0.45 | 跨 split 的分布偏移，提示 reward shaping 不能只盯着训练分布。 |

这三个现象都指向同一个 root cause：**v1 reward 是"只看最终答案、不看过程"的纯 outcome reward**，因此模型可以走 shortcut 拿分。v2 的目标就是在保持 outcome reward 主导地位的前提下，加几个**便宜的、可解释的、可关停的**过程信号。

## 2. v2 reward 的形状

```
overall = clamp(
    rule_score                                # base outcome reward, [0,1]
  + delta_format                              # ≤ 0,    当结构（FINAL ANSWER / TERMINATE）缺失
  + delta_length                              # ≤ 0,    当 (no-tool 用) AND (太短) 时
  + delta_tool                                # ±,      由 trainer 注入的 penalty 决定
  , 0.0, 1.0)
```

每一项的权重默认很小（0.05），所以 v2 不会"喧宾夺主"——它把训练信号微调，而不是重写。每一项都可以单独通过 kwargs 或 env var (`REFOCUS_V2_*`) 关停，所以做消融实验时只换一个开关。

### 2.1 `delta_format` —— 软格式遵循

```python
fmt = 1.0 if (FINAL_ANSWER_RE.search(predict) and TERMINATE_RE.search(predict)) else 0.0
delta_format = -format_weight * (1.0 - fmt)        # 默认 format_weight=0.05
```

不像 DeepSeekMath 早期 GRPO 实现那种"format 不对直接 reward=0"的硬截断（[`format_reward`][refocus-py-format]），v2 只扣最多 5%。原因是观察到工具 RL 训练中模型会偶尔忘记 `TERMINATE`，硬截断会让 advantage 直接归零、组内方差爆炸；软扣分既保留信号又稳定。

### 2.2 `delta_length` —— 长度地板（关闭"短答案 shortcut"）

```python
if used_tool: length_score = 1.0                           # 调工具就不查长度
else:
    n_tokens = len(re.findall(r'\S+', predict))
    length_score = min(1.0, n_tokens / floor_tokens)        # 线性插值
delta_length = -length_floor_weight * (1.0 - length_score)
```

只在**没用工具**时才检查长度。`floor_tokens=20` 大致等于 v1 实验 3 末期 `response_length/mean=11` 的两倍，给"我图就一眼能看出来"的题留余量，但堵掉"一个 token 就交卷"的极端 shortcut。和 [DAPO 论文][dapo-arxiv]（§3.4 Token-Level Loss / Overlong Penalty）一样：长度类信号必须做硬上限，不能让它主导优化。

### 2.3 `delta_tool` —— 工具行为塑形

```python
if penalty == 1 and rule_score >= min_overall_for_tool_bonus:
    delta_tool = +tool_shaping
elif penalty == -1:
    delta_tool = -tool_failure_discount
```

`penalty` 是 trainer 注入的工具调用状态，定义在 `verl/trainer/ray_trainer.py:566–843`：

| `penalty` | 含义 |
|---|---|
| `1`  | 模型生成了 ACTION 0 而且工具合法执行 |
| `-1` | 模型生成了 ACTION 0 但执行出错（解析失败 / 工具异常） |
| `-10`| 第二轮 rollout 期间没拿到编辑后图像（fallback） |
| `0`  | 第一轮 / 没用工具 |

v2 给 `penalty==1` 一个 **gated** 正向 bonus —— 必须 `rule_score ≥ 0.5` 才给。这条 gating 直接对应 VTool-R1（[arXiv 2505.19255][vtool-r1]）和 ToRL（Tool-Integrated RL）反复强调的"避免 tool theatre"：模型不应该靠"我打了个工具调用，给我加分"骗 reward。

`penalty==-1`（工具调用了但出错）扣同样多分，鼓励模型生成可以真正跑起来的工具代码。

### 2.4 不在 v2 里做的事

- **不**做硬性"必须用工具"。这会把"我图就能直接答"的简单题打到 0 分。
- **不**做 token-level reward shaping（DAPO/PRM 风格）—— 当前 batch 才 8、rollout_n=5，每个组里能拿到的 token-level signal 太稀疏。
- **不**做 self-consistency / multi-sample voting —— 留给 v3。

## 3. 与开源项目 / 论文的对照

| 这条改动 | 出处 / 参考 |
|---|---|
| GRPO 组内归一化 advantage | DeepSeekMath ([arXiv 2402.03300][grpo]) |
| Clip-higher（`clip_ratio_low=0.2 / clip_ratio_high=0.3`） | DAPO ([arXiv 2503.14476][dapo-arxiv])，已在 v1 启用 |
| Online filtering（`0.01 < mean_reward < 0.99`） | DAPO 的 dynamic sampling，v1 已启用 |
| Outcome-only reward → +tool shaping | VTool-R1 §3.2 ([arXiv 2505.19255][vtool-r1])；EasyR1 也走这种 reward 拼装 |
| Reward 在 [0, 1] 内做 clamp，不做 unbounded shaping | TRL `RewardTrainer` 默认行为 ([huggingface/trl][trl-repo])；EasyR1 也是这么做 |
| Visual editing CoT 数据 + bbox metadata | ReFocus ([项目页][refocus-page] / [HF dataset][refocus-data]) |
| 训练框架 | verl ([volcengine/verl][verl-repo]) + EasyR1 ([hiyouga/EasyR1][easyr1-repo]) |
| LLM-as-a-judge 的位置/冗长偏差讨论 | MT-Bench ([arXiv 2306.05685][mtbench]) |

## 4. 实验设计：实验 6–9

实验 1–5 已经回答"v1 在 ChartQA 上能跑、能学、有多少 shortcut"。实验 6–9 用 v2 来检验上面四条假设。完整 ACP 启动命令在 `acp-commands/2.md`。

| # | 名字 | reward | prompt | val/test | 假设 |
|---|---|---|---|---|---|
| 6 | `mini_chartQA_rule_v2` | refocus_v2 + tool_shaping | chartQA.jinja | val | 工具调用率不再单调下滑 |
| 7 | `mini_chartQA_rule_v2_test_eval` | rule v1 scorer (公平对照) | chartQA.jinja | test | v2 ckpt 在 test 上 acc 不低于 v1 实验 4 (0.42) |
| 8 | `mini_chartQA_no_tool_rule_v2` | refocus_v2，关掉 tool_shaping、保留 length_floor | chartQA_no_tool.jinja | val | response_length 不再坍塌（仍 ≥ 20 tokens） |
| 9 | `mini_chartQA_judge_x_rule_v2_test_eval` | LLM judge 评测，rule v2 ckpt | chartQA.jinja | test | 对角实验：rule-trained ckpt 在 judge 评分下表现 |

每组实验都跑 `step ≤ 80`（鉴于 v1 实验 1 在 65 步保存了最强 ckpt），val_freq=2 / save_freq=5。完整命令在 `acp-commands/2.md`，每个 block 都对齐 v1 的 4 卡 H100 + TP=2 配置，方便和 v1 直接对比。

## 5. 验证方式（在没有 GPU 的容器里）

GPU 训练当然得在 ACP 上跑。但在提交训练任务前，纯 CPU 容器里可以做的事都打包到了 `scripts/validate.sh`：

1. `py_compile` reward function、preprocess、verl trainer。
2. `bash -n` 所有 shell 入口脚本。
3. `unittest discover` 跑 `tests/`（v1 + v2 所有 reward 单测）。
4. v2 reward 在 4 个手工构造的 ChartQA 风格输出上做 invariant check：
   - "tool-correct" 必须 ≥ "no-tool short shortcut"
   - "tool-attempted-but-failed" 必须 < "tool-correct"
   - "wrong-answer tool theatre" 必须拿不到 tool bonus
   - 所有 overall ∈ [0, 1]
5. 可选 `pytest tests/`（如果环境装了）。

任何一步失败 `validate.sh` 直接 `exit 1`。在 GPU 训练任务前先跑这一道，能拦住 90% 的低级 bug（reward 函数 import 错、shell 语法错、单测回归）。

[grpo]: https://arxiv.org/abs/2402.03300
[dapo-arxiv]: https://arxiv.org/abs/2503.14476
[vtool-r1]: https://arxiv.org/abs/2505.19255
[mtbench]: https://arxiv.org/abs/2306.05685
[refocus-page]: https://zeyofu.github.io/ReFocus/
[refocus-data]: https://huggingface.co/datasets/ReFocus/ReFocus_Data
[verl-repo]: https://github.com/volcengine/verl
[easyr1-repo]: https://github.com/hiyouga/EasyR1
[trl-repo]: https://github.com/huggingface/trl
[refocus-py-format]: ../examples/reward_function/refocus.py
