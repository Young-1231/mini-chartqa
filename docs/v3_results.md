# Mini ChartQA v3 实验结果报告（实验 10–14）

> **版本**：截至 2026-06-12
> **配套**：设计文档 [`docs/v3_design.md`](v3_design.md) · 启动命令 [`acp-commands/3.md`](../acp-commands/3.md) · 交互可视化 [`reports/experiments_comparison/index.html`](../reports/experiments_comparison/index.html) · 数据 [`reports/experiments_comparison/metrics.json`](../reports/experiments_comparison/metrics.json)
>
> 这份报告把 `acp-commands/3.md` 计划的 v3 实验（e10–e14）的实际跑数与 [`docs/v3_design.md`](v3_design.md) 第 0 节的 P1–P4 问题逐一对齐。与 v1/v2 报告不同，**v3 的 test 评测闭环没有完成**——本报告如实区分"已有证据"和"仍然缺失的证据"。

---

## TL;DR

三个 v3 训练实验（e10/e11/e12）全部产出可用训练曲线：**e10 主训练（Dr.GRPO + G-RA）val acc 0.513 → 0.584（峰值 0.598@136），高于 v2 的 0.572 和 v1 的 0.562**。但在与 v2 对齐的 step 48 上只领先 0.006——v3 的训练收益更多来自"训练更长"（146 步 vs 78 步），G-RA 本身的增量并不显著。

**v3 最大的缺口在 test 评测（e13/e14）**：step 150 的 ckpt 不存在（训练止于 step 146、最后保存在 step 140）；step 140 的 8 卡评测因 actor-batch 整除性 `ValueError` 失败（根因已写入 [`docs/batch_sizing.md`](batch_sizing.md) 并修复）；修复后只完成了一次**单卡 dryrun**（rule scorer，acc 0.349），但其 `rollout.n=2`（正式评测为 5）、TP=1，**与 v1/v2 的 test 数字不可比**。因此 v3 只能描述为"工程路径与训练已验证，test 对角评测待补齐"，**不能描述为已证明优于 v2**。

另一个跨三代稳定的事实：**no-tool baseline 在 val 上仍然最高（e12: 0.649）**。v1 → v2 → v3 的工具 RL 都没有在 val 上反超无工具基线。

---

## 1. 实验完成度

| # | 名字 | 类型 | 步数 / ckpt | 状态 | 备注 |
|---|---|---|---|---|---|
| **e10** | `mini_chartQA_rule_v3` | train | 步 0→146，ckpt 保存至 step 140 | ✅ | Dr.GRPO + refocus_v3（G-RA）。第一次启动失败（status 1，见 §6），重启后跑完；训练曲线自 SwanLab 本地备份恢复（74 个 val 点，见 §5） |
| **e11** | `mini_chartQA_rule_v3_drgrpo_no_tool` | train | 步 0→48（目标 150） | ⚠️ 截断 | Dr.GRPO ablation（`REFOCUS_V3_TOOL_BONUS=0`）。多次 resume 后仍受 ACP wall-clock / NCCL 抖动限制止于 48 |
| **e12** | `mini_chartQA_no_tool_v3` | train | 步 0→80 | ✅ | no-tool prompt 基线（对照 v2 e8，已删 length_floor） |
| e13 | `rule_v3_step150_test_eval` | eval | step 150 → test | ❌ | **step 150 ckpt 不存在**（训练止于 146，save_freq 下最后保存 140） |
| e13 | `rule_v3_step140_test_eval`（8 卡） | eval | step 140 → test | ❌ | actor-batch 整除性 `ValueError`，根因与修复见 [`docs/batch_sizing.md`](batch_sizing.md) |
| e13′ | `..._step140_test_eval_1gpu_dryrun` | eval | step 140 → test（单卡） | ⚠️ 完成但不可比 | 2026-05-13，acc=0.349 / tool_ratio=0.800；`rollout.n=2`（正式为 5）、TP=1，仅作为管线验证 |
| e14 | `judge_x_rule_v3_step140/150_test_eval` | eval | judge panel × rule ckpt | ❌ | 8 卡失败同 e13；单卡 dryrun 未产出指标 |
| e15 | SCS-8 + VisualPRM rerank | eval | — | 未跑 | VisualPRM reranker 仍是 mock backend（设计文档 §5.1 口径不变） |

---

## 2. v3 设计问题（P1–P4）逐条判定

[`docs/v3_design.md`](v3_design.md) 第 0 节从 v2 结果引出 4 个问题。所有数字来自 [`metrics.json`](../reports/experiments_comparison/metrics.json)。

| # | 问题 / 措施 | v2 数 | v3 数 | 判定 |
|---|---|---|---|---|
| **P1** | tool_shaping 太弱 → G-RA 门控 + tool weight 0.10 | tool_ratio 末段 0.769 | **0.761**（0.798→0.761） | ❌ **FAIL**——G-RA 也没把 tool_ratio 拉回 0.78；但 tool_call_success_rate 从 0.807 升至 **0.879**（见 §3.3） |
| **P2** | 删 length_floor 是否无害 | e8 val acc 0.645 | e12 val acc **0.649** | ✅ **PASS**——删除后 no-tool 基线不降反微升，length_floor 确认可以退役 |
| **P3** | 训练步数提到 ≥150 + 修 `max_model_len` | 训练 80 步 | 训练到 146 步（ckpt 140），`max_model_len=49152` 已落地 | ⚠️ **PARTIAL**——训练侧达成，但配套的 test 评测没有闭环，"公平步数对照 v1@215"仍未回答 |
| **P4** | 对角验证红线（rule vs judge 漂移 < 0.02） | v2 漂移 +0.001 | — | ❓ **UNTESTED**——e13/e14 未完成，红线测试无法执行 |

**Dr.GRPO ablation（e11 vs e10）**：在同步 step 48 上，e11（无 tool bonus）0.561 vs e10（完整 v3）0.567——差距 0.006，且 e11 截断在 48 步。**tool bonus 的独立贡献在当前证据下无法判定**。

---

## 3. 核心发现

### 3.1 v3 训练曲线高于 v2/v1，但同步数对比下增量很小

| 系列 | val acc 末段 | 峰值 | acc@48（同步对照） |
|---|---|---|---|
| v1 e1（rule） | 0.562@68 | 0.567@64 | 0.562 |
| v2 e6（rule_v2） | 0.572@78 | 0.577@76 | 0.561 |
| **v3 e10（rule_v3）** | **0.584@146** | **0.598@136** | 0.567 |

末段 +0.012（vs v2），但 @48 仅 +0.006。**结论：v3 的收益主要来自训练步数翻倍，Dr.GRPO + G-RA 在同预算下与 v2 reward 大致持平**。这不是失败——"更长训练不崩、不 reward hacking"本身是 Dr.GRPO 想要的性质——但不能把 0.584 直接宣传为算法改进。

### 3.2 no-tool 基线在 val 上仍然领先——三代未破

```
v1: e3 no-tool 0.653  >  e1 rule     0.562
v2: e8 no-tool 0.645  >  e6 rule_v2  0.572
v3: e12 no-tool 0.649 >  e10 rule_v3 0.584   (差距在缩小: 0.091 → 0.073 → 0.065)
```

差距逐代收窄但没有翻转。v2 的对角验证（假设 G）已证明工具 RL 学到的不是 reward hacking;
v3 在 val 上进一步缩小差距。**但"工具调用在 ChartQA val 上优于直接回答"这个命题至今没有证据**——对外表述必须保持这个口径（与 [`docs/project_audit.md`](project_audit.md) 一致）。

### 3.3 G-RA 改变的是"调用质量"而非"调用频率"

e10 训练全程：

```
tool_call_ratio:        0.798 → 0.761   (缓降，与 v1/v2 同样的漂移方向)
tool_call_success_rate: 0.807 → 0.879   (+7.2pp，三代最高)
```

G-RA 把 tool bonus 门控在 `outcome ≥ 0.5` 上，模型的响应是**让每次调用更可能成功**，而不是**调用更多**。这解释了 P1 为什么 FAIL：门控 bonus 影响的是"调了之后做对"的条件概率，对"调不调"这个边际决策几乎没有梯度贡献。v4 若还想抬 tool_ratio，需要在"不调用"侧加成本，而不是继续在"调用成功"侧加奖励。

### 3.4 v3 评测层的三个工程教训

1. **保存协议与评测协议要一起设计**：`save_freq` 让最后 ckpt 停在 140，而评测计划写死 step 150——e13 的"ckpt 不存在"完全可以在启动前静态检查。
2. **batch 整除性必须在 eval 配置里显式声明**：8 卡 eval 继承训练配置时 `GLOBAL_BATCH_SIZE` 没翻倍导致 `ValueError`；修复后的推导固化在 [`docs/batch_sizing.md`](batch_sizing.md)。
3. **dryrun 与正式评测的采样参数要一致才可比**：单卡 dryrun 用 `rollout.n=2` 省时间，代价是 0.349 这个数字只能验证管线、不能进对照表。

---

## 4. v3 vs v2 vs v1 全维度对照（训练 val）

| 指标 | v1 e1 | v2 e6 | v3 e10 | v3 Δ vs v2 |
|---|---|---|---|---|
| val acc 末段 | 0.562 | 0.572 | **0.584** | +0.012 |
| val acc 峰值 | 0.567 | 0.577 | **0.598** | +0.021 |
| 训练步数 | 68 | 78 | **146** | ×1.9 |
| tool_call_ratio 末段 | 0.768 | 0.769 | 0.761 | −0.008 |
| tool_call_success_rate 末段 | 0.815 | 0.834 | **0.879** | +0.045 |
| no-tool 基线（同代） | 0.653 | 0.645 | 0.649 | +0.004 |
| 对 no-tool 的差距 | −0.091 | −0.073 | **−0.065** | 收窄 |

Test 评测对照表维持 v2 报告第 4.3 节的 5 个点不变；v3 唯一的 test 数据点（单卡 dryrun acc 0.349）因采样参数不可比，**不进入对照表**，仅在 `metrics.json` 中以 `rule_v3_step140_test_eval_1gpu_dryrun` 留档（带 `caveat` 字段）。

---

## 5. 数据来源与恢复方法（透明度声明）

e10 的训练日志只记录了第一次失败的启动（`logs/mini_chartQA_rule_v3-20260509T004656.log`，status 1）；成功的那次运行（run dir `20260509T020704`）日志没有落盘，但 SwanLab 本地备份完整保留了控制台镜像。本报告的 e10 曲线通过以下方式恢复：

1. 解析 `experiments/mini_chartQA_rule_v3/20260509T020704/swanlab/run-*/backup.swanlab`（JSONL 流，每行带二进制长度前缀）中的 `Log` 记录,重建控制台输出;
2. 用 `scripts/extract_metrics.py` 的同一套解析逻辑提取 val 块(74 个 val 点,step 0→146);
3. e11 合并了 4 个 resume 日志 + 3 份 SwanLab 备份,按 step 去重(后跑覆盖先跑)。

交叉验证:恢复出的 step 0 val acc = 0.513,与 e11/e10 失败启动前的日志一致;swanlab Scalar 流中的 `reward/accuracy` 训练曲线与恢复的 val 曲线趋势吻合。

---

## 6. 遗留与 v4 建议(按优先级)

1. **补齐 e13/e14**:`GLOBAL_BATCH_SIZE=16` 修复已写入 acp-commands/3.md,8 卡 test 评测(rule + judge panel)是 v3 唯一缺的闭环;跑完才能执行 P4 红线测试。
2. **e11 续训到 150 步**:当前 48 步无法回答"Dr.GRPO 单独贡献",resume 命令已在 `acp-commands/3_resume.md`。
3. **tool_ratio 的 v4 思路**:见 §3.3——把信号从"调用成功加分"换到"不调用的机会成本",例如对 no-tool 轨迹按难度分级折扣。
4. **e15 实装**:VisualPRM-8B 真实打分(当前 mock),SCS-8 投票已有脚本。
5. **保存/评测协议静态检查**:启动 eval 前校验 `load_checkpoint_path` 存在性,杜绝 e13 类失败。

---

## 7. 文件索引

| 资源 | 路径 | 用途 |
|---|---|---|
| 设计文档 | [`docs/v3_design.md`](v3_design.md) | P1–P4 问题、Dr.GRPO + G-RA 设计、实验矩阵 e10–e15 |
| 启动命令 | [`acp-commands/3.md`](../acp-commands/3.md) | e10–e14 的 ACP 提交命令(含 batch sizing 修复) |
| resume 命令 | [`acp-commands/3_resume.md`](../acp-commands/3_resume.md) | e10/e11/e12 断点续训 |
| batch 根因 | [`docs/batch_sizing.md`](batch_sizing.md) | e13/e14 ValueError 的整除性推导 |
| 交互可视化 | [`reports/experiments_comparison/index.html`](../reports/experiments_comparison/index.html) | v1/v2/v3 训练曲线 + 判定卡 |
| 数据 | [`reports/experiments_comparison/metrics.json`](../reports/experiments_comparison/metrics.json) | 全部 14 个系列(v3 四个系列为本次新增) |
| reward function | [`examples/reward_function/refocus_v3.py`](../examples/reward_function/refocus_v3.py) | G-RA 门控实现 |
| 单测 | [`tests/test_refocus_v3_reward.py`](../tests/test_refocus_v3_reward.py) · [`tests/test_dr_grpo_advantage.py`](../tests/test_dr_grpo_advantage.py) | v3 reward + Dr.GRPO invariants |
| 审计口径 | [`docs/project_audit.md`](project_audit.md) | 对外表述边界(2026-05-12 审计 + 本报告 §1 更新) |
