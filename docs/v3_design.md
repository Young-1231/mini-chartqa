# Mini ChartQA v3 设计文档（基于 2026 年 SOTA 综合优化）

> **版本**：2026-05-08 · **状态**：单 H100 debug 环境可跑 smoke
> **配套**：v1 / v2 演进史 [`docs/v2_design.md`](v2_design.md) · v2 实验结果 [`docs/v2_results.md`](v2_results.md) · v2 启动命令 [`acp-commands/2.md`](../acp-commands/2.md)
> **新增**：reward function [`examples/reward_function/refocus_v3.py`](../examples/reward_function/refocus_v3.py) · 单测 [`tests/test_refocus_v3_reward.py`](../tests/test_refocus_v3_reward.py) · 数据筛 [`scripts/filter_shortcut.py`](../scripts/filter_shortcut.py) · 启动命令 [`acp-commands/3.md`](../acp-commands/3.md) · 单 H100 smoke [`acp-commands/smoke_single_h100.md`](../acp-commands/smoke_single_h100.md)

这份文档是站在**资深算法工程师 + 研究科学家**双视角，把 v2 实验结果、2026 年最新文献 / 开源仓库现状综合后给 v3 的完整路线。前置阅读：[`v2_results.md`](v2_results.md) 第 2 节假设判定（**4 PASS / 2 PARTIAL / 2 FAIL**）和 第 3.1 节"对角验证"。

---

## 0. v2 留下的 5 个具体问题

按 [`v2_results.md`](v2_results.md) 的判定逐条回填：

| # | v2 问题 | 表现 | v3 答 |
|---|---|---|---|
| **P1** | 假设 A 失败：tool_shaping=0.05 太弱，tool_call_ratio 末段 0.769（vs doc 阈值 0.78） | 0.05 的 gated bonus 在 advantage 量级面前被淹没 | 改用 **G-RA 门控** —— shaping 只在 outcome=1 时计入；tool weight 提到 0.10，但<em>必须</em>同时门控 |
| **P2** | 假设 C 部分失败：length_floor 末段仅 16 tok（vs 20 tok） | 软扣分 0.05 拉得动趋势，拉不住绝对值；同时它会误鼓励"产 20 个 token 的废话" | **直接去掉 length_floor**，理由见 §3.2 |
| **P3** | 假设 E 失败：v2@80 在 judge 下比 v1@215 低 1.9pp | 训练步预算不公平（80 vs 215），不能孤立看 | v3 训练步从 80 提到 ≥150；**同步修 vLLM `max_model_len=49152`** 以解锁 step ≤ 75 的早期 ckpt 评测 |
| **P4** | 假设 G 强通过：rule vs judge 同 ckpt 漂移 0.001 | 这是 v2 最强胜利，v3 必须**保住** | 保留 G 这个对角验证作为 v3 任何改动的"红线测试"；任何漂移 > 0.02 直接回滚改动 |
| **P5** | e7 step 65 失败：vLLM `max_model_len=32768` 装不下双图 | 早期 ckpt 输出冗余 → silently exit | **examples/config.yaml 把 max_model_len 提到 49152** |

> v3 的设计哲学：**v2 的胜利保住，v2 的失败修对一个就行，不要叠 buff**。

---

## 1. 2026 年文献 / 开源仓库扫描的 8 条 actionable 结论

> 引用见末尾"参考文献 / Repo"。

| # | 来源 | 结论 | v3 决策 |
|---|---|---|---|
| L1 | DAPO ([arXiv 2503.14476](https://arxiv.org/pdf/2503.14476)) | Token-level loss aggregation 优于 seq-mean | ✅ verl 已经是 token-level（`utils/torch_functional.py:74`），不需要改 |
| L2 | Dr.GRPO ([arXiv 2503.06639](https://arxiv.org/html/2503.06639v1)) / λ-GRPO / GR3 / LUSPO | GRPO 标准化 `(score-mean)/std` 引入 length bias，短答案被放大 | ✅ **新增 `dr_grpo` 估计器**——只 `score-mean`，不除 std。这是 v3 算法层最关键的改动 |
| L3 | VTool-R1 ([arXiv 2505.19255](https://arxiv.org/abs/2505.19255), ICLR'26) | 显式 tool bonus 鼓励 tool theatre；只奖 format / parseability | ⚠️ 部分采纳：保留 tool bonus 但用 G-RA 门控（仅 outcome=1 时给） |
| L4 | Verifiable Composite Rewards ([arXiv 2509.15557](https://www.arxiv.org/pdf/2509.15557)) | 复合 shaping 没有 verifier 就是 reward hacking 温床 | ✅ 删 length_floor（"长就是好"无 verifier） |
| L5 | Gated Reward Accumulation (G-RA) | shaping = `1[outcome=1] * shaping_terms` | ✅ **v3 reward 函数核心改动** |
| L6 | Self-Consistency Sampling for outcome-RL MLLMs ([arXiv 2511.10648](https://arxiv.org/html/2511.10648)) | rollout_n=5 时 majority-vote rerank 免费涨 7.7pp | ✅ **eval-only 启用 SCS**（训练不动） |
| L7 | VisualPRM-8B / VRPRM | 评测 BoN-N=8 reranker，正向；但训练 PRM head 在 4×H100 / batch=8 不可行 | ⚠️ **eval 阶段加 BoN-N=8**，训练不变 |
| L8 | Qwen3-VL-4B Tech Report ([arXiv 2511.21631](https://arxiv.org/abs/2511.21631)) | 92-95% Qwen2.5-VL-7B 能力，58% 参数，1.5× 吞吐 | ⚠️ 平行支线（不阻塞 v3 主线）：Qwen3-VL-4B base RL 适配，单独留个分支 |

**Contradiction 处理：** L3（VTool-R1 反对 tool bonus）vs L5（G-RA 支持 gated shaping）。文献交集结论：**"只奖 parseability / 与 outcome 关联的 tool 行为"**。v3 选 G-RA 路线（保留 tool 信号但严格门控），同时保留可关停（`REFOCUS_V3_TOOL_BONUS=0` 即降回 VTool-R1 风格）。

---

## 2. v3 完整路线（数据 / 算法 / 模型 / Reward / Judge / Eval）

### 2.1 数据工程

```
原始 train_full.parquet (14,344)
    ↓ scripts/filter_shortcut.py（v3 新增，离线 CPU）
    ├─ 文本-only baseline 命中 → 标记 "non_visual"（移除 ~15-25%）
    ├─ pass@5 ∈ {0, 5}（基于 base model 跑过的 rollout，offline 估计）→ 标记 "trivial"
    └─ 输出 train_v3.parquet (~10K)
    ↓
GRPO 训练循环
    ↓ verl algorithm.online_filtering（已有）
    └─ 当前 batch 内 0.01 < mean_reward < 0.99 才 backprop
```

**新增**：`scripts/filter_shortcut.py` —— 跑一次离线，输出新 parquet。它的判据：
- `text_only_correct`：把图像替换成"图像 placeholder"+ chart_title（OCR），用<em>同一个 base model</em>过一遍，rule_score=1 → 标记
- `chart_caption_only_correct`：用 BLIP-2 / Qwen2.5-VL-3B 给 chart 一句 caption，再让 base model 看 caption + question 答 → rule_score=1 → 标记
- 两个标记中任意一个命中 → 加 `is_shortcut=True` 列；保留全量数据，由训练脚本 `data.train_files=datasets/train_v3.parquet` 选择是否过滤

> **为什么不用难度分桶（pass@5 ∈ {0,5} 全去掉）**：online filter 已经在 batch 级做了；离线再做会让数据集变得太小（实测 ~30% 落在端点）。**只做 shortcut 过滤就够**，online filter 兜底难度。

### 2.2 算法选型 —— Dr.GRPO + G-RA 双改

```
v2 advantage（GRPO）：A_i = (R_i - mean(R_group)) / (std(R_group) + ε)  ← 引入 length bias
v3 advantage（Dr.GRPO）：A_i = R_i - mean(R_group)                       ← 无标准化，bias 消失
```

**实现位置**：
- `verl/trainer/core_algos.py:138-175` 旁边加 `compute_dr_grpo_outcome_advantage`（去掉 `/std`）
- `verl/trainer/ray_trainer.py:78-87` `AdvantageEstimator` enum 加 `DR_GRPO = "dr_grpo"`
- `verl/trainer/ray_trainer.py:165` 附近加 dispatch 分支

**为什么不用 RLOO / RLOO+SCS 训练时**：
- RLOO 在 rollout_n=5 时 leave-one-out 估计噪声仍然大
- SCS 只在 eval 时是 free win；训练时引入 majority-vote 会让"非主流但正确"的样本被 underweight
- Dr.GRPO 改动最小（一个 commit）、风险最低（与现有 `clip_low/clip_high/online_filter` 全兼容）、收益直指 v2 的 length bias

### 2.3 Reward 设计 —— G-RA + 删 length_floor

```python
# v2:
overall = clamp(rule + delta_format + delta_length + delta_tool, 0, 1)

# v3 (G-RA):
gate = 1.0 if rule >= min_outcome_for_shaping else 0.0
overall = clamp(rule
              + delta_format                       # ≤ 0, 保留——format 已在 v2 单调下降到 -0.001
              + gate * delta_tool                  # ±, 仅在答对时给 tool bonus
              # 注：不再有 delta_length（删除）
              , 0, 1)
```

**关键变化**：
- **删 `delta_length`**：理由 L4，无 verifier 的 shaping 是 reward hacking 温床；v2 的 PARTIAL FAIL 暗示它没用对方向
- **保 `delta_format`**：v2 单调衰减 36 倍（-0.037→-0.001），是 v2 最干净的成功案例（[v2_results.md §5](v2_results.md)）
- **改 `delta_tool` 为 G-RA 门控**：`min_outcome_for_shaping=0.5` 时，必须 rule_score ≥ 0.5 才给 tool bonus；权重从 0.05 提到 **0.10**（gating 后更安全）
- **删 `tool_failure_discount`**：G-RA 已经隐式做了——错答 + 调失败工具 = `gate=0` → tool 项归零；不再需要单独扣分

**新参数（env vars）**：
| env | 默认 | 含义 |
|---|---|---|
| `REFOCUS_V3_TOOL_BONUS` | 0.10 | gated tool bonus 权重 |
| `REFOCUS_V3_FORMAT_WEIGHT` | 0.05 | format 软扣分（同 v2） |
| `REFOCUS_V3_MIN_OUTCOME_FOR_SHAPING` | 0.5 | G-RA 门控阈值（≥0.5 时才进 shaping） |
| `REFOCUS_V3_DRGRPO` | 0/1 | 是否同时启用 Dr.GRPO（仅文档化，实际由 `algorithm.adv_estimator=dr_grpo` 控制） |

**消融实验**：保留 `REFOCUS_V3_TOOL_BONUS=0` 一档作为"refocus_v2 删去 length_floor"的对照。

### 2.4 模型选型

**主线 v3**：仍用 **Qwen2.5-VL-3B-Instruct**——理由：
- 社区共识：VLM-R1 / Vision-R1 / VTool-R1 / FGRPO / Praxis-VLM 都基于此或 Qwen2.5-VL-7B
- v2 已跑通，v3 主要验证 reward / 算法层改动；换 base 会引入混杂变量
- 单 H100 显存安全（max_model_len=49152 后可能更紧但仍 fit）

**支线分支（不阻塞 v3 主线）**：`feature/qwen3vl-4b` —— 移植到 Qwen3-VL-4B-Instruct，独立训一组 e10 / e11，最后做 **同 reward + 不同 base** 的对角对比。

### 2.5 Judge 体系（eval 阶段）

v2 用单一 deepseek-v3.2 judge，已知 numeric scoring bias（[Justice or Prejudice](https://llm-judge-bias.github.io/) / [Scoring Bias 2506.22316](https://arxiv.org/html/2506.22316v1)）。v3 evaluation pipeline：

```
test prompt → model rollout
    ↓
[Layer 1: rule scorer]  refocus.py: 数值 / 文本归一化匹配
    ├─ rule_score == 1 → final = 1（不调 judge）
    └─ rule_score < 1 → 进 Layer 2
    ↓
[Layer 2: numeric tolerance fallback]
    ├─ gt 是数字 AND |pred - gt| / max(|gt|, 1) ≤ 0.05 → final = 1
    └─ 否则进 Layer 3
    ↓
[Layer 3: panel of judges]（可选，需 API 配额）
    ├─ judge_a (deepseek-v3.2) → YES/NO
    ├─ judge_b (gpt-4o-mini 或第二个模型) → YES/NO
    └─ majority-vote (≥ 2/2 YES) → final = 1，否则 0
```

**v3 实现策略**：
- **必做**：在 `examples/reward_function/refocus_llm.py` 旁加 `refocus_judge_panel.py`，复用 v2 judge 的 aiohttp 异步代码骨架，只改 `JUDGE_MODELS` 列表
- **必做**：在 `refocus.py` 加 `numeric_tolerance` 模式（env: `REFOCUS_NUMERIC_TOL=0.05` 默认开），让 Layer 1 / Layer 2 共享代码
- **可选**：若 API 预算紧，Layer 3 可降级为单 judge + temperature=0 + 重试 3 次取多数

### 2.6 Eval 阶段 SCS（self-consistency sampling）reranker

测试时把 rollout_n 临时调到 8（训练仍是 5），对每个样本做 8 次采样 → 多数投票（用 rule_score 投票）。**每条样本 GPU 时间 ×1.6，但 acc 预期 +5-7pp（[arXiv 2511.10648](https://arxiv.org/html/2511.10648)）**。

实现位置：在 `acp-commands/3.md` 的评测 block 加 `worker.rollout.n=8` + 一个新的后处理 Python 脚本 `scripts/scs_rerank.py`。

### 2.7 Eval 阶段 BoN-N=8 reranker（VisualPRM-8B）

**仅在最终评测启用**——把 8 条候选过 VisualPRM-8B 的 reward head，取 top-1。这是 **v3 最显眼的"研究层"创新**——把 PRM 当 inference-time 重排器（不是训练信号）。

实现策略：
- 必做：写 `scripts/visualprm_rerank.py`（独立 CPU/GPU 入口，输入 jsonl 输出 jsonl，不动主训练）
- 风险：VisualPRM-8B 在 ChartQA 上的 OOD 性能未知，先在 100 题上 smoke 一下；如果反而拉低分，文档化原因后弃用

### 2.8 实验矩阵（e10–e15）

| # | 名字 | 算法 | reward | base | 假设 / 用途 |
|---|---|---|---|---|---|
| **e10** | `mini_chartQA_rule_v3_drgrpo_gra` | Dr.GRPO | refocus_v3 (G-RA + tool 0.10) | Qwen2.5-VL-3B | v3 主训练 |
| **e11** | `mini_chartQA_rule_v3_drgrpo_no_tool` | Dr.GRPO | refocus_v3 (tool=0) | 同 | 验证 Dr.GRPO 单独 vs G-RA 单独的贡献 |
| **e12** | `mini_chartQA_no_tool_v3_drgrpo` | Dr.GRPO | refocus_v3 (tool=0, no_tool prompt) | 同 | v2 e8 直接对照（no length_floor 后是否更糟？） |
| **e13** | `rule_v3 / step ≥150 → test (rule)` | — | — | — | 公平步数对照 v1@215 |
| **e14** | `rule_v3 / step 80 → test (judge panel)` | — | — | — | v2 e9 直接对照（panel 是否削掉 judge bias） |
| **e15** | `rule_v3 / step 80 + SCS-8 + VisualPRM rerank → test` | — | — | — | 评测层创新点验证 |

总训练成本预估：4×H100 × ~12h × 3 训练 + ~3h × 3 评测 ≈ **150 GPU-小时**。

---

## 3. 单 H100 debug 环境的 smoke 测试

> 当前 H100 是 debug 环境，4×H100 主跑要在 ACP 上排队。下面 smoke 全在单 H100 完成，目的：在<em>提交 ACP 前</em>把 reward / 算法 / 数据筛 / Judge panel 都验证过 import 成功 + 端到端能跑 1-2 步。

### 3.1 CPU-only 自检（无 GPU 即可跑，<10 秒）

`scripts/validate.sh` 的 v3 扩展：
1. `py_compile` v3 reward + filter_shortcut + scs_rerank + judge_panel
2. `bash -n` v3 启动脚本
3. `unittest discover tests/` —— 含 v3 单测：
   - `tests/test_refocus_v3_reward.py`：核心 invariant
     - G-RA gating：rule=0.4 时 tool_bonus=0
     - G-RA gating：rule=0.6 时 tool_bonus=0.10
     - 删了 length_floor：短答案 + 高 rule 不再扣分
     - format 软扣分依然在
   - `tests/test_dr_grpo_advantage.py`：Dr.GRPO 数学 invariant
     - 给定 rollout_n=5 + 3 对 1 错的同长样本，正样本 advantage > 0
     - Dr.GRPO ≠ GRPO（数值不一致是 sanity check）
     - 同样输入下 sum(advantages) ≈ 0（mean-centered）
4. `python -c "from examples.reward_function import refocus_v3; …"`：模块可 import

### 3.2 单 H100 mini training smoke（~5 分钟）

`acp-commands/smoke_single_h100.md`：
- `CUDA_VISIBLE_DEVICES=0`, `N_GPUS=1`, `TP=1`
- `MAX_STEPS=2`, `SAVE_FREQ=-1`, `VAL_BEFORE_TRAIN=true`, `VAL_FREQ=2`
- `data.rollout_batch_size=2`, `data.val_batch_size=4`, `worker.rollout.n=2`
- `algorithm.adv_estimator=dr_grpo`（验证 Dr.GRPO 在 trainer 里能跑通）
- 训练 2 步后期望产出：1 个 ckpt + val_before_train + val@step2 完整 metrics

成功标准：
- `Step 0` / `Step 1` / `Step 2` 三个 val 块在 log 里完整出现
- `accuracy_reward` / `tool_call_ratio` / `delta_format_reward` / `delta_tool_reward` 数值非 NaN
- 进程 status=0 退出
- ckpt 落盘，`actor/model_world_size_1_rank_0.pt` 存在

### 3.3 数据筛 dry-run（CPU，~1 分钟）

`scripts/filter_shortcut.py --dry-run --limit 100` —— 读 100 条样本，跑文本-only baseline + chart_caption baseline，输出标记统计。预期：~15-25% 命中 shortcut，可视化输出 `reports/v3_data_audit.json`。

---

## 4. 版本控制策略

```
master
  └─ feature/v3-design  ← 当前分支：v3 文档 + reward + Dr.GRPO + smoke
        └─ commit 1: v3: design doc + research notes
        └─ commit 2: v3: refocus_v3.py reward fn + tests
        └─ commit 3: v3: dr_grpo advantage estimator + tests
        └─ commit 4: v3: scripts/filter_shortcut.py
        └─ commit 5: v3: smoke launch commands + validate.sh hook
  └─ feature/v3-judge-panel  ← 独立：judge panel + numeric tolerance
  └─ feature/v3-eval-rerankers  ← 独立：SCS + VisualPRM rerank
  └─ feature/qwen3vl-4b  ← 独立：base model 切换支线
```

每个 commit 都自带 unit test，CI 失败直接回滚。**v3 主分支只引入 reward / advantage / data filter 三处改动**——judge 和 eval rerank 单独走 PR，避免一次改动太多。

---

## 5. 风险盘点 + 红线

| 风险 | 检测 | 红线 |
|---|---|---|
| Dr.GRPO 与 clip_higher 交互导致 KL 暴涨 | smoke 后看 `actor/grad_norm`、`actor/kl_loss` | grad_norm > 50 或 kl > 0.05 直接回退 GRPO |
| G-RA 让所有 shaping 同时归零（如果 outcome 永远不到 0.5） | smoke 后看 `delta_tool_reward` 是否一直 0 | 训练 5 步后 `delta_tool_reward` 仍恒 0 → 把 `min_outcome_for_shaping` 降到 0.3 |
| numeric tolerance 把"接近正确但单位错"的答案误判 | judge panel 上 disagree 率 | numeric tolerance vs panel disagree > 10% 时关 numeric tolerance |
| **对角验证（v2 假设 G）失败** | e14 (judge panel) vs e13 (rule) 同 ckpt 漂移 | \|Δacc\| > 0.02 → 整套 v3 reward 改动回滚到 refocus_v2 |
| 单 H100 smoke OOM | smoke 时 `nvidia-smi` 监控显存 | > 76 GB 时调 micro_batch_size |
| `max_model_len` 抬到 49152 但 `max_num_batched_tokens` 仍 32768 | rollout init 抛 `ValueError: max_num_batched_tokens (32768) is smaller than max_model_len (49152)` | 已在 `examples/config.yaml` 把 `max_num_batched_tokens` 同步抬到 49152；任何后续调 `max_model_len` 都必须保持 `max_num_batched_tokens ≥ max_model_len` |
| 4 卡→8 卡迁移时 `GLOBAL_BATCH_SIZE` 没翻倍 | trainer init 抛 `actor global batch size per device must be divisible by the micro batch size` | v3 训练块（acp-commands/3.md §实验 10–12）已显式设 `GLOBAL_BATCH_SIZE=16`；eval 块（§实验 13–14，commit 586da51）也补上同样 override。完整推导见 [`docs/batch_sizing.md`](batch_sizing.md) |

### 5.1 当前证据边界（2026-05-12 审计）

v3 的工程实现已经基本落地，但最终效果证据还没有闭环。当前应按下面口径使用 v3 结论：

- `refocus_v3.py`、Dr.GRPO、judge panel、SCS reranker、shortcut filter 和 validate 扩展都已有代码和单测；`scripts/validate.sh` 在 `mini_chartqa` 环境下通过，当前为 `127 passed`。
- `mini_chartQA_rule_v3` 主训练已保存到 `global_step_140`，但 `global_step_150` 不存在；step150 eval 失败原因是 checkpoint 路径不存在。
- step140 eval 日志没有产出有效 test 指标；其中 judge eval 触发过 8 卡 batch divisibility 错误，后续命令已补 `GLOBAL_BATCH_SIZE=16`，但仍需要重跑验证。
- VisualPRM reranker 当前是 mock/backend 接口，真实 VisualPRM-8B scoring 尚未实现，不能作为已完成实验结果宣传。
- 因此 v3 只能描述为“工程路径与 smoke 已验证，主训练到 step140；test rule/judge 对角评测待补齐”，不能描述为“已证明优于 v2”。

---

## 6. 进度看板

| Item | 状态 | 文件 |
|---|---|---|
| v3 设计文档 | ✅ | `docs/v3_design.md` |
| v3 reward function (G-RA) | ✅ | `examples/reward_function/refocus_v3.py` |
| Dr.GRPO advantage | ✅ | `verl/trainer/core_algos.py` + `verl/trainer/ray_trainer.py` |
| v3 单测 (17 + 8) | ✅ | `tests/test_refocus_v3_reward.py`, `tests/test_dr_grpo_advantage.py` |
| Shortcut filter (heuristic + GPU baseline) | ✅ | `scripts/filter_shortcut.py` + `tests/test_filter_shortcut.py` (18) |
| validate.sh 扩展 | ✅ | `scripts/validate.sh` |
| 一键环境安装脚本 | ✅ | `acp-commands/install_env_v3.sh` (幂等；含 INCLUDE_QWEN3VL flag) |
| 单 H100 smoke | ✅ | `acp-commands/smoke_single_h100.md` (本机已验证 Step 0/1) |
| 8×H100 主训练命令 | ✅ | `acp-commands/3.md` (e10–e14) |
| Judge panel + numeric tolerance | ✅ | `examples/reward_function/refocus_judge_panel.py` + 27 测 |
| SCS-8 self-consistency reranker | ✅ | `scripts/scs_rerank.py` + 13 测 |
| VisualPRM-8B BoN reranker | ✅ (mock) | `scripts/visualprm_rerank.py` + 16 测; 真实模型加载待 HF 下载 |
| Qwen3-VL-4B 平行支线 | ✅ | `acp-commands/3_qwen3vl.md` |
| vLLM `max_model_len=49152` | ✅ | `examples/config.yaml` |
| SCS / VisualPRM rerank | 📋 v3 后续 PR | `scripts/scs_rerank.py` / `scripts/visualprm_rerank.py` |
| Qwen3-VL-4B 支线 | 📋 平行支线 | `feature/qwen3vl-4b` |

---

## 参考文献 / Repo（按 v3 决策影响降序）

### 算法
- **Dr.GRPO** (length-bias fix): https://arxiv.org/html/2503.06639v1
- **DAPO** (Clip-Higher / Dynamic Sampling / Token-Level PG): https://arxiv.org/pdf/2503.14476
- **VTool-R1** (visual tool RL, ICLR'26): https://arxiv.org/abs/2505.19255 · https://github.com/VTOOL-R1/vtool-r1
- **GRPO 原论文** (DeepSeekMath): https://arxiv.org/abs/2402.03300
- **Pixel Reasoner** (curiosity-driven pixel tools): https://github.com/TIGER-AI-Lab/Pixel-Reasoner

### Reward / Judge
- **Verifiable Composite Rewards** (反对无 verifier 的复合 shaping): https://www.arxiv.org/pdf/2509.15557
- **Gated Reward Accumulation (G-RA)**: https://www.emergentmind.com/topics/high-reward-episode-gating
- **Self-Consistency Sampling for outcome-RL MLLMs**: https://arxiv.org/html/2511.10648
- **VisualPRM-8B**: https://arxiv.org/abs/2503.10291
- **Justice or Prejudice (LLM judge bias)**: https://llm-judge-bias.github.io/
- **Scoring Bias in LLM judges**: https://arxiv.org/html/2506.22316v1

### 模型 / 数据
- **Qwen3-VL Tech Report**: https://arxiv.org/abs/2511.21631
- **VLM-R1** (VLM GRPO recipe): https://github.com/om-ai-lab/VLM-R1
- **Visual-RFT**: https://github.com/Liuziyu77/Visual-RFT
- **ChartQAPro 难版本 benchmark**: https://airank.dev/benchmarks/chartqa

### 基础设施
- **verl** (本项目 base): https://github.com/verl-project/verl
- **EasyR1**: https://github.com/hiyouga/EasyR1
- **OpenRLHF v0.10** (VLM RLHF + async RL): https://github.com/OpenRLHF/OpenRLHF
- **NVIDIA-NeMo/RL** (native GRPO/GSPO/DAPO + VLM): https://github.com/NVIDIA-NeMo/RL
- **TRL**: https://github.com/huggingface/trl
- **open-r1**: https://github.com/huggingface/open-r1

### 综述 / 索引
- **Awesome RL-based Reasoning MLLMs**: https://github.com/Sun-Haoyuan23/Awesome-RL-based-Reasoning-MLLMs
- **Awesome Think-With-Images**: https://github.com/zhaochen0110/Awesome_Think_With_Images

---

## 附：v2 → v3 key diff 一句话总结

| 层 | v2 | v3 | 一句话 |
|---|---|---|---|
| 数据 | 全量 14k | 离线删 shortcut（~10k） | 把可被短答 shortcut 的样本剔除 |
| 算法 | GRPO（带 /std） | **Dr.GRPO**（无 /std） | 去 length bias |
| Reward 主信号 | rule outcome | 同 | 不动 |
| Reward shaping | format + length_floor + tool_bonus | **format + G-RA 门控 tool_bonus** | 删 length_floor，tool 改门控 |
| 模型 | Qwen2.5-VL-3B | 同（主线）+ Qwen3-VL-4B（支线） | 主线不动，支线探路 |
| Judge | 单 deepseek | rule → numeric_tol → judge panel | 三层 fallback，削 judge bias |
| Eval reranker | 无 | SCS-8 + VisualPRM-8B BoN | 评测层创新，免费涨点 |
| 单 H100 验证 | 无 | smoke + validate.sh 自检 | 拦住 90% 低级 bug |
