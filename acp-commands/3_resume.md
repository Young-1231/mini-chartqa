# Mini ChartQA v3 · 续训 / 故障恢复 runbook

适用：`acp-commands/3.md` 中任何一个训练实验（e10/e11/e12）因 ACP wall-clock 触发或基础设施抖动中途退出，需要从 ckpt 恢复继续训练。

> 与 `acp-commands/3.md` 的关系：3.md 是**原始实验**启动文档，本文件是**故障恢复**。两者的命令几乎相同——只多一行 `LOAD_CHECKPOINT_PATH=...`，并把 `SAVE_FREQ` 调密。

## 何时需要 resume

origin run 在 ACP 报 `Run finished ... with status 0`，但日志末尾 step 数远低于 `MAX_STEPS`。这是 ACP wall-clock 触发 SIGTERM 后 bash trap 误判 success 的典型模式（详见 `docs/v3_design.md §5` 风险表）。

**确认方式**：
```bash
EXP_DIR=experiments/mini_chartQA_rule_v3_drgrpo_no_tool   # 改成实际实验
RUN_ID=...                                                # 改成实际 RUN_ID
grep -aE "Step [0-9]+$" logs/${EXP_DIR##*/}-${RUN_ID}.log \
    | sed 's/.*Step \([0-9]*\)$/\1/' | sort -un | tail -1
# 输出 < MAX_STEPS → 需要 resume
```

---

## 实验 11 (drgrpo_only) · resume 命令

> **ACP 任务名**：`mini_chartqa-v3-train-e11-drgrpo_only-resume`（每多一次序号 `-resume2 / -resume3`）

### 历次失败时间线

| RUN_ID | wall-clock | 进度 | 新 ckpt | 净进度 |
|---|---|---|---|---|
| `20260509T034846`（origin） | 5h 36m | Step 0 → 48 | step_10/20/30/40 | **40 步** |
| `20260509T182040`（resume v1） | 41 min | Step 41 → 44 | 0 个（SAVE_FREQ=10 没到 50） | **0 步** |

ACP wall-clock 不稳定，下面这版命令做了两处加固保证**任意时长都不亏**：

1. **`SAVE_FREQ=2`**（与 `VAL_FREQ` 同步）：每个 val 点都 save，最坏只丢 2 步
2. **`SAVE_LIMIT=40`**：配合密集保存，避免被滚动淘汰

`LOAD_CHECKPOINT_PATH` 默认指向 origin 的 step 40，**每次重新 resume 前先用 §自动找最新 ckpt 模板更新这一行**。

```bash
set -euo pipefail
cd /data/yuexiangyu-folder/wyf/workplace/mini_chartqa
source /data/yuexiangyu-folder/wyf/conda.sh && conda activate mini_chartqa

export SWANLAB_API_KEY="${SWANLAB_API_KEY:?set-me}"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/data/yuexiangyu-folder/wyf/data/HuggingFace/hub"
export HF_HUB_CACHE="/data/yuexiangyu-folder/wyf/data/HuggingFace/hub"
export HF_DATASETS_CACHE="/tmp/hf_datasets_cache/mini_chartqa"
export RAY_TMPDIR="/tmp/ray"
export PYTHONDONTWRITEBYTECODE=1

bash acp-commands/install_env_v3.sh

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
N_GPUS=8 TENSOR_PARALLEL_SIZE=2 VLLM_ENFORCE_EAGER=true \
ACTOR_TORCH_DTYPE=bf16 REF_TORCH_DTYPE=bf16 \
EXPERIMENT_NAME=mini_chartQA_rule_v3_drgrpo_no_tool \
LOAD_CHECKPOINT_PATH=/data/yuexiangyu-folder/wyf/workplace/mini_chartqa/experiments/mini_chartQA_rule_v3_drgrpo_no_tool/20260509T034846/checkpoints/global_step_40 \
REWARD_TYPE=llm_batch \
REWARD_FUNCTION=./examples/reward_function/refocus_v3.py:compute_score_llm_batch \
REWARD_DOUBLE=false REWARD_NUM_CPUS=1 \
ADV_ESTIMATOR=dr_grpo \
REFOCUS_V3_TOOL_BONUS=0 \
REFOCUS_V3_FORMAT_WEIGHT=0.05 \
REFOCUS_V3_MIN_OUTCOME_FOR_SHAPING=0.5 \
GLOBAL_BATCH_SIZE=16 MICRO_BATCH_SIZE_UPDATE=2 MICRO_BATCH_SIZE_EXPERIENCE=8 \
ROLLOUT_BATCH_SIZE=32 ROLLOUT_N=5 VAL_BATCH_SIZE=256 \
MAX_STEPS=150 SAVE_FREQ=2 SAVE_LIMIT=40 VAL_FREQ=2 \
bash train.sh
```

输出：
- 日志：`logs/mini_chartQA_rule_v3_drgrpo_no_tool-<新 RUN_ID>.log`
- 新 ckpt：`experiments/mini_chartQA_rule_v3_drgrpo_no_tool/<新 RUN_ID>/checkpoints/global_step_{42,44,46,...}/`
- 之前的 ckpt 保留在 origin RUN_ID 目录下，不被覆盖

---

## 实验 10 (rule_v3) · resume 命令模板

> **ACP 任务名**：`mini_chartqa-v3-train-e10-rule_v3-resume`

复制 §实验 11 resume 命令，做以下替换即可：

| 字段 | 改成 |
|---|---|
| `EXPERIMENT_NAME` | `mini_chartQA_rule_v3` |
| `LOAD_CHECKPOINT_PATH` | `experiments/mini_chartQA_rule_v3/<最新 RUN_ID>/checkpoints/global_step_<最新 N>` |
| `REFOCUS_V3_TOOL_BONUS` | `0.10`（保持原 e10 配置） |

其余参数完全相同。

---

## 实验 12 (no_tool_v3) · resume 命令模板

> **ACP 任务名**：`mini_chartqa-v3-train-e12-notool-resume`

理论上 e12（80 步、~2.5h）应能一次跑完。如果异常中断：

| 字段 | 改成 |
|---|---|
| `EXPERIMENT_NAME` | `mini_chartQA_no_tool_v3` |
| `FORMAT_PROMPT` | `./examples/format_prompt/chartQA_no_tool.jinja`（注意是 no-tool 变体！） |
| `REWARD_TYPE` | `batch`（不是 `llm_batch`，no-tool 不需要 trainer 注入 penalty） |
| `REWARD_FUNCTION` | `./examples/reward_function/refocus_v3.py:compute_score_batch` |
| `REFOCUS_V3_TOOL_BONUS` | `0` |
| `LOAD_CHECKPOINT_PATH` | `experiments/mini_chartQA_no_tool_v3/<最新 RUN_ID>/checkpoints/global_step_<最新 N>` |
| `MAX_STEPS` | `80` |

---

## 自动找最新 ckpt 模板

跨所有 RUN_ID 找最大 step ckpt，不需要手工查路径。**每次重新 resume 之前先跑这段**：

```bash
EXPERIMENT_NAME=mini_chartQA_rule_v3_drgrpo_no_tool   # 改成实际实验
EXP_DIR=experiments/${EXPERIMENT_NAME}

LATEST_STEP=$(find ${EXP_DIR} -name 'global_step_*' -type d 2>/dev/null \
              | grep -oE 'global_step_[0-9]+' \
              | sort -t_ -k3 -n \
              | tail -1)
LATEST_CKPT=$(find ${EXP_DIR} -name "${LATEST_STEP}" -type d | head -1)

echo "==== Resume from ===="
echo "  EXPERIMENT_NAME = ${EXPERIMENT_NAME}"
echo "  LATEST_STEP     = ${LATEST_STEP##*_}"
echo "  LATEST_CKPT     = ${LATEST_CKPT}"
```

把输出的 `LATEST_CKPT` 路径复制到 resume 命令的 `LOAD_CHECKPOINT_PATH=...` 这一行。

---

## 反复 resume 直到 MAX_STEPS

ACP wall-clock 不稳定时，循环：

```
1. 跑"自动找最新 ckpt 模板"
2. 用输出的 LATEST_CKPT 更新 resume 命令的 LOAD_CHECKPOINT_PATH 那一行
3. 提交 ACP（任务名 -resume → -resume2 → -resume3 …）
4. wall-clock 触发后回到 1
```

新版 SAVE_FREQ=2 保证每次至少前进 2 步，不会重复"白跑"。

---

## 预防：长跑前 wall-clock 配额检查

跑任何 v3 main 训练（e10/e11，150 步 ≈ 12–15h）前：

```bash
# 1. 在 ACP UI 检查任务的 wall-clock 上限
# 2. 如果上限 < 14h，主动拆段（避免被砍）：
#    第 1 段: MAX_STEPS=50, 从 step 0
#    第 2 段: MAX_STEPS=100, 从 step 50
#    第 3 段: MAX_STEPS=150, 从 step 100
# 3. e12（80 步）通常一次跑完，无需拆
```
