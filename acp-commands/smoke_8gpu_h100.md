# Mini ChartQA v3 · 8×H100 节点 smoke test

> 适用：你有 8 张 H100 的节点，提交真正的 4×H100 / 8×H100 ACP 训练前想验证 v3 wiring。
> **完整跑：** ~10–15 分钟（含 val_before_train 在完整 val_full=813 题上的迭代）。
> **快速 smoke（推荐）：** 设 `VAL_BATCH_SIZE=512` 让 val 只跑 2 个 batch，~5 分钟搞定。
> 单卡只想跑最小验证：见 [`smoke_single_h100.md`](smoke_single_h100.md)。

## 0. 前置自检（CPU，无 GPU 也能跑）

```bash
cd /data/yuexiangyu-folder/wyf/workplace/mini_chartqa
source /data/yuexiangyu-folder/wyf/conda.sh
conda activate mini_chartqa

bash scripts/validate.sh
```

期望：`=== Validation summary ===  [ ok ] all 5 stages passed`。

## 1. 8×H100 mini training smoke（GPU）

注意：这条命令的 batch 比正式训练（[`acp-commands/3.md`](3.md)）小，目的是端到端验证而不是看曲线。

```bash
set -euo pipefail

cd /data/yuexiangyu-folder/wyf/workplace/mini_chartqa
source /data/yuexiangyu-folder/wyf/conda.sh
conda activate mini_chartqa

export SWANLAB_API_KEY="${SWANLAB_API_KEY:?set-me}"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/data/yuexiangyu-folder/wyf/data/HuggingFace/hub"
export HF_HUB_CACHE="/data/yuexiangyu-folder/wyf/data/HuggingFace/hub"
export HF_DATASETS_CACHE="/tmp/hf_datasets_cache/mini_chartqa"
export RAY_TMPDIR="/tmp/ray"
export PYTHONDONTWRITEBYTECODE=1

bash acp-commands/repair_env_before_train.sh
bash scripts/validate.sh

# 8-card smoke: TP=2 (DP=4), bs scaled down ~2x from production for speed
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
N_GPUS=8 \
TENSOR_PARALLEL_SIZE=2 \
VLLM_ENFORCE_EAGER=true \
ACTOR_TORCH_DTYPE=bf16 \
REF_TORCH_DTYPE=bf16 \
EXPERIMENT_NAME=smoke_v3_8gpu_h100 \
REWARD_TYPE=llm_batch \
REWARD_FUNCTION=./examples/reward_function/refocus_v3.py:compute_score_llm_batch \
REWARD_DOUBLE=false \
REWARD_NUM_CPUS=1 \
ADV_ESTIMATOR=dr_grpo \
REFOCUS_V3_TOOL_BONUS=0.10 \
REFOCUS_V3_FORMAT_WEIGHT=0.05 \
REFOCUS_V3_MIN_OUTCOME_FOR_SHAPING=0.5 \
GLOBAL_BATCH_SIZE=8 \
MICRO_BATCH_SIZE_UPDATE=1 \
MICRO_BATCH_SIZE_EXPERIENCE=4 \
ROLLOUT_BATCH_SIZE=8 \
ROLLOUT_N=4 \
VAL_BATCH_SIZE=512 \
MAX_STEPS=2 \
SAVE_FREQ=-1 \
VAL_FREQ=2 \
VAL_BEFORE_TRAIN=true \
VAL_AFTER_TRAIN=true \
SAVE_AFTER_TRAIN=false \
ONLINE_FILTERING=false \
bash train.sh
```

## 2. 成功标准

跑完后检查 `logs/smoke_v3_8gpu_h100-<RUN_ID>.log`：

```bash
LOG=logs/smoke_v3_8gpu_h100-latest.log

# 1) 进程 status=0 退出
tail -5 "$LOG" | grep -E "with status 0"

# 2) 至少两个 val 块（val_before_train + val_after_train）
grep -cE "^.*Step [0-9]+$" "$LOG"        # 期望 ≥ 2

# 3) v3 reward 字段都被 trainer 接收
grep -aE "accuracy_reward|delta_format_reward|delta_tool_reward|shaping_gate" "$LOG" | head -5

# 4) Dr.GRPO 进入 dispatch
grep -aE "algorithm.adv_estimator=dr_grpo" "$LOG" | head -1

# 5) 8 卡 TP=2 拓扑被识别
grep -aE "world_size=8|tensor_parallel_size.*2" "$LOG" | head -3

# 6) 显存占用合理（H100 80GB，TP=2 单 model shard 应该 < 50GB / GPU）
grep -aE "max_memory_allocated_gb" "$LOG" | tail -2
```

## 3. 常见踩坑

| 现象 | 原因 | 修法 |
|---|---|---|
| `RuntimeError: NCCL ... rank X` | NCCL 初始化失败 | 确认 8 卡可见且不被其它进程占；`nvidia-smi` 看占用；重置：`pkill -9 -f ray` |
| `vLLM context length 32768 too short` | 双图 rollout 把上下文撑爆 | 临时方案：`MAX_RESPONSE_LENGTH=4096`；正式：`examples/config.yaml` 改 `worker.rollout.max_model_len=49152` |
| `CUDA OOM` on rank 0 | rank 0 同时跑 ref + actor 加载 | 先尝试降 `MICRO_BATCH_SIZE_EXPERIENCE=2`，再降 `MAX_RESPONSE_LENGTH` |
| `delta_tool_reward` 一直为 0 | `REWARD_TYPE=batch` 没拿到 penalty | 改为 `REWARD_TYPE=llm_batch` |
| `Dr.GRPO needs rollout.n > 1` 断言 | `ROLLOUT_N=1` 配置错误 | 至少 `ROLLOUT_N=2` |
| 部分 rank 卡死、其它正常退出 | NCCL P2P 在某些拓扑挂掉 | `train.sh` 已默认 `NCCL_P2P_DISABLE=1`；如果还卡，再加 `NCCL_IB_DISABLE=1` |

## 4. 8 卡 smoke 通过后的下一步

1. 把 `MAX_STEPS=2` 改成 `MAX_STEPS=10`，跑 baseline + 几步训练观察 `accuracy_reward` 趋势是否合理
2. 提交正式 8 卡训练：[`acp-commands/3.md`](3.md)（v3 实验 e10–e14）
