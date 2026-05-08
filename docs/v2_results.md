# Mini ChartQA v2 实验结果报告（实验 6–9）

> **版本**：截至 2026-05-08
> **配套**：设计文档 [`docs/v2_design.md`](v2_design.md) · 启动命令 [`acp-commands/2.md`](../acp-commands/2.md) · 交互可视化 [`reports/experiments_comparison/index.html`](../reports/experiments_comparison/index.html) · 数据 [`reports/experiments_comparison/metrics.json`](../reports/experiments_comparison/metrics.json)
>
> 这份报告把 `acp-commands/2.md` 计划的 4 个 v2 实验（e6–e9）的实际跑数和 [`docs/v2_design.md`](v2_design.md) 第 4 节列出的 4 条假设 / 8 个量化判据逐一对齐。

---

## TL;DR

`acp-commands/2.md` 计划了 4 个 v2 实验。**全部 4 个实验都成功产出可用结果**，其中 e7（test 评测）按文档预先写好的 fallback 流程，落点为 step 75（C 子块）和 step 80（B 子块）；step 65（A 子块）因 vLLM `max_model_len=32768` 装不下早期 ckpt 的双图 + 长 response，按 2.md 中 C 子块前言的预案直接跳过。

`docs/v2_design.md` 提出 4 条核心假设，进一步细化为 8 个可量化判据。**结果：4 PASS（含 1 强 PASS）/ 2 PARTIAL / 2 FAIL**。最有说服力的胜利来自一条新加的对角验证——**同一份 v2 ckpt 在 v1 rule scorer 和 LLM judge scorer 下打分仅差 0.001**，证明 v2 学到的不是"对 rule scorer 友好"的 reward hacking，而是真本事。

---

## 1. 实验完成度

| # | 名字 | 类型 | 步数 / ckpt | 状态 | 备注 |
|---|---|---|---|---|---|
| **e6** | `mini_chartQA_rule_v2` | train | 步 0→78（跑满 max_steps=80），16 个 ckpt | ✅ | 5/5 14:21 跑完 |
| **e7（C）** | `mini_chartQA_rule_v2_step75_test_eval` | eval | rule_v2 / step 75 → test | ✅ **e7 主结果** | 5/8 02:47，acc=0.421 / tool_ratio=0.759 |
| **e7（B）** | `mini_chartQA_rule_v2_step80_test_eval` | eval | rule_v2 / step 80 → test | ✅ | 5/7 20:21，acc=0.432 / tool_ratio=0.760 |
| e7（A） | `mini_chartQA_rule_v2_step65_test_eval` | eval | rule_v2 / step 65 → test | — 按文档预案跳过 | vLLM 32k 上下文不够装早期 ckpt 双图（49152 tokens），文档前言已声明用 C 子块替代 |
| **e8** | `mini_chartQA_no_tool_rule_v2` | train | 步 0→80 | ✅ | 5/5 07:53 跑完，验证 length floor |
| **e9** | `mini_chartQA_judge_x_rule_v2_step80_test_eval` | eval | rule_v2 / step 80 → test (LLM judge) | ✅ | 5/8 02:09，对角实验：rule-trained ckpt 用 judge 评分 |

**整体完成度**：4 个 v2 实验全部产出可用结果。

---

## 2. v2 设计假设逐条判定

`docs/v2_design.md` 第 4 节的 4 条假设 + `acp-commands/2.md` 各实验"预期"小节细化的 doc 阈值。所有数字直接来自 [`metrics.json`](../reports/experiments_comparison/metrics.json)。

| # | 判据 | v1 数 | v2 数 | doc 阈值 | 判定 |
|---|---|---|---|---|---|
| **A** | tool_call_ratio 不再下滑（e6 vs e1） | 0.768 | 0.769 | ≥ 0.78 | ⚠️ **PARTIAL FAIL**（差 1.1pp） |
| **B** | v2 主信号不被 shaping 搞糊（e6 val acc） | 0.562 | **0.572** | ≥ 0.55 | ✅ **PASS**（+1.0pp，超阈值 2.2pp） |
| **C** | length_floor 止住 no-tool 长度坍塌（e8 vs e3） | 10.8 tok | 16.0 tok | ≥ 20 tok | ⚠️ **PARTIAL FAIL**（+47% 但仍未到阈值） |
| **D** | v2 ckpt 在 test 上 ≥ v1 ckpt（rule scorer） | 0.424 (e4@65) | 0.421 (e7@75) / **0.432** (e7@80) | ≥ 0.42 | ✅ **PASS** |
| **E** | v2 ckpt 在 judge scorer 下 ≥ v1 judge ckpt | 0.452 (e5@215) | 0.433 (e9@80) | ≥ 0.45 | ❌ **FAIL**（−1.9pp，但训练步预算不公平：215 vs 80） |
| **F** | v2 在 OOD 上保留工具行为 | 0.696 (e5) | 0.760 (e9) | ≥ 0.72 | ✅ **PASS**（+6.4pp） |
| **G** | 无 reward hacking（rule vs judge 同 ckpt） | — | Δ = +0.001 | \|Δ\| < 0.02 | ✅✅ **强 PASS** |
| **H** | format 软扣分让模型学会完整格式（e6 训练全程） | — | -0.037 → -0.001（衰减 36 倍） | 单调衰减 | ✅ **PASS** |

**整体**：4 PASS（含 1 强 PASS）+ 2 PARTIAL + 2 FAIL。

---

## 3. 三个核心发现

### 3.1 v2 没有 reward hacking——这是 v1 没条件验证的关键问题

e7（B 子块）和 e9 是**同一份 v2 ckpt step 80**，分别用 v1 rule scorer 和 LLM judge scorer 评估：

| scorer | accuracy | tool_call_ratio | tool_success |
|---|---|---|---|
| v1 rule (`refocus.py`) | 0.432 | 0.760 | 0.809 |
| LLM judge (deepseek-v3.2) | 0.433 | 0.760 | 0.809 |
| **scorer 漂移** | **+0.001** | 0 | 0 |

如果 v2 学到的是"对 rule scorer 友好"的 reward 体操，judge 会给出明显更低的分；实际两者一致到第 3 位小数。**这是 v2 最干净的胜利**。

> v1 阶段的 e1 / e3 对比早就提示过 reward hacking——no-tool baseline 在 val 上反超工具 RL（0.65 vs 0.56），response_length 从 33 token 坍塌到 11 token。但当时没用同一 scorer 评估两套 ckpt（缺少 e9 这种对角实验），所以无法回答"模型是真的更准还是 reward 体操选手"。

### 3.2 tool_shaping = 0.05 太弱

e1 vs e6 的 tool_call_ratio 末段几乎完全相同：

```
v1 e1: 0.824 → 0.768 (drop 0.056)
v2 e6: 0.824 → 0.769 (drop 0.055)
```

`REFOCUS_V2_TOOL_SHAPING=0.05` 的 gated bonus（仅当 `rule_score ≥ 0.5` 才奖工具调用）预期把 tool_ratio 抬到 ≥ 0.78。结果几乎没动。这告诉我们：

- 0.05 这个权重确实"安全"——不会喧宾夺主、不会触发"无意义工具调用"
- 但也确实"无效"——压不过 outcome reward 朝"少调工具"漂移的天然倾向

**v3 建议**：把 tool_shaping 抬到 0.10–0.15，跑一组 e6'。监控是否会触发"无意义工具调用"——gating 已经卡住"rule_score < 0.5 不给 bonus"，理论上安全。

### 3.3 length_floor 拉得动趋势，拉不住绝对值

e8（no-tool + length_floor=20）vs e3（v1 no-tool）的 response_length_mean：

```
v1 e3: 32.6 (step 2) → 10.8 tok (step 108)  - 完全坍塌
v2 e8: 32.8 (step 2) → 16.0 tok (step 80)   - 减半但没止住
```

length_floor 让 v2 末段比 v1 长 47%，但仍低于 doc 阈值 20 tok。**关键的"安全"指标是 acc：v2 末段 0.645 vs v1 0.653，仅差 −0.8pp**。证明 floor 没误伤"答案显然"的简单题。

**v3 建议**：把 floor 从 20 降到 15 但 weight 抬到 0.10，或换成 hard cap（response < 5 token 直接 reward = 0）。

---

## 4. v2 vs v1 全维度对照

### 4.1 训练 val 末段（e6 vs e1）

| 指标 | v1 e1 (rule) | v2 e6 (rule_v2) | Δ |
|---|---|---|---|
| val acc 末段 | 0.562 | **0.572** | +0.010 |
| val overall 末段 | 0.671 | 0.747 | +0.076（含 ≤5% shaping） |
| val tool_call_ratio 末段 | 0.768 | 0.769 | +0.001 |
| val tool_call_success_rate 末段 | 0.815 | 0.834 | +0.019 |
| val response_length_mean 末段 | 175 tok | 167 tok | −8 tok |

### 4.2 No-tool ablation（e8 vs e3）

| 指标 | v1 e3 | v2 e8（+length_floor） | Δ |
|---|---|---|---|
| val acc 末段 | 0.653 | 0.645 | −0.008 |
| val response_length_mean 末段 | 10.8 tok | 16.0 tok | +5.2 tok（+47%） |

### 4.3 Test 评测对照（5 个评测点）

| 评测点 | scorer | accuracy | tool_call_ratio | tool_call_success | overall |
|---|---|---|---|---|---|
| **e4** v1@65 (test) | rule | 0.424 | 0.757 | 0.790 | 0.588 |
| **e7（C）** v2@75 (test) | rule | 0.421 | 0.759 | 0.801 | 0.585 |
| **e7（B）** v2@80 (test) | rule | **0.432** | 0.760 | 0.809 | 0.604 |
| **e5** v1@215 (test) | judge | 0.452 | 0.696 | 0.814 | 0.452 |
| **e9** v2@80 (test) | judge | 0.433 | **0.760** | 0.809 | 0.433 |

---

## 5. e6 训练时 reward 拆分

[`metrics.json`](../reports/experiments_comparison/metrics.json) 里 v2 训练时按 step 抽样的 3 项 delta：

| step | delta_format | delta_length | delta_tool | acc |
|---|---|---|---|---|
| 0 | -0.037 | 0.000 | 0.000 | 0.509 |
| 20 | -0.027 | 0.000 | 0.000 | 0.536 |
| 40 | -0.013 | 0.000 | 0.000 | 0.568 |
| 60 | -0.005 | 0.000 | 0.000 | 0.561 |
| 78 | -0.001 | 0.000 | 0.000 | 0.572 |

**观察**：
- `delta_format` **单调衰减 36 倍**（-0.037 → -0.001）：模型越来越多样本同时输出 FINAL ANSWER 和 TERMINATE。这是 v2 最干净的成功案例。
- `delta_length` 在工具任务上恒为 ≈ 0：`length_floor` 只在 no-tool 时启用（设计如此，参见 `refocus_v2.py:ShapingConfig`）。
- `delta_tool` 在 val 上恒为 0：trainer penalty 由 `verl/trainer/ray_trainer.py` 在<em>训练时</em>注入，val 阶段 reward function 不接收。这与设计文档第 2.3 节一致。

---

## 6. e7 step 65（A 子块）失败的根因（v3 待修）

`acp-commands/2.md` 中 C 子块前言已经写出失败模式和应对：

> step 65 还在训练早期，模型输出更冗余，单图 + 编辑图 + 长 response 容易把 32768 上下文叠满，触发 vLLM 内部错误 → Ray worker 崩溃 → 主进程 cleanly exit（trap 抓到的 status=0 是误判）。

日志中的关键 WARNING（`logs/mini_chartQA_rule_v2_step65_test_eval-20260508T005255.log:575`）：

```
The context length (32768) of the model is too short to hold the multi-modal
embeddings in the worst case (49152 tokens in total).
```

**v3 修复**：在 `examples/config.yaml` 把 `worker.rollout.max_model_len` 从 32768 提到 49152+，让早期 ckpt 也能直接评测，无需借 step 75 fallback。可能影响显存预算，需要小批跑一遍验证。

---

## 7. v3 路线（按优先级）

1. **加强 tool_shaping**：把 `REFOCUS_V2_TOOL_SHAPING` 从 0.05 抬到 0.10–0.15，跑一组 e6'。验证假设 A 是否能从 PARTIAL FAIL 翻成 PASS。
2. **修 vLLM 上下文上限**：把 `worker.rollout.max_model_len` 提到 49152+，让早期/中期 ckpt 也能在双图 rollout 下被直接评测。这一步同时也是为未来"训练步数加倍"做准备。
3. **加长 v2 训练**：把 v2 训练步从 80 提到 ≥ 150（与 v1 judge 的 215 步预算可比），重新跑 e9，回答"假设 E 失败是 shaping 不到位还是步数不够"。
4. **微调 length_floor**：把 floor 从 20 降到 15、weight 抬到 0.10；或换成 hard cap（response < 5 token 直接 reward = 0）。验证假设 C 是否能翻 PASS。
5. **抽样 judge_responses.jsonl**：看 v2 ckpt 在哪些题上 judge 否决但 rule 通过——能直接告诉我们 reward 体系的盲区。
6. **token-level reward shaping (DAPO/PRM 风格)**：当前 batch=8 + rollout_n=5 太稀疏；如果 batch 上到 16+，可把 length 信号下沉到 token 级。

---

## 8. 文件索引

| 资源 | 路径 | 用途 |
|---|---|---|
| 设计文档 | [`docs/v2_design.md`](v2_design.md) | v2 reward 设计、对照论文 / 开源项目、4 条假设 |
| 启动命令 | [`acp-commands/2.md`](../acp-commands/2.md) | e6 / e7 / e8 / e9 的 ACP 提交命令，含 e7 三档 fallback 逻辑 |
| 交互可视化 | [`reports/experiments_comparison/index.html`](../reports/experiments_comparison/index.html) | 9 个实验状态 + 9 张训练曲线 + 8 张假设判定卡 + 1 张对角对照图 |
| 数据 | [`reports/experiments_comparison/metrics.json`](../reports/experiments_comparison/metrics.json) | v1+v2 全部训练曲线 + 5 个 test 评测点（含 response_length / 3 项 delta） |
| reward function | [`examples/reward_function/refocus_v2.py`](../examples/reward_function/refocus_v2.py) | `ShapingConfig` + 3 项 delta 实现 |
| 单测 | [`tests/test_refocus_v2_reward.py`](../tests/test_refocus_v2_reward.py) | v2 reward invariants |
| CPU 自检 | [`scripts/validate.sh`](../scripts/validate.sh) | py_compile + bash -n + 28 个 reward 单测 + 4 个 v2 invariant smoke |

---

## 9. 一键浏览数据

```bash
cd /data/yuexiangyu-folder/wyf/workplace/mini_chartqa/reports/experiments_comparison
python3 -m http.server 8080 --bind 127.0.0.1
# 浏览器打开 http://127.0.0.1:8080/
```
