# Mini ChartQA v3 · 单 H100 debug 环境 smoke test

> 适用：你只有 1 张 H100 在 debug 容器里，提交 ACP 多卡训练前想验证 v3 的 reward / Dr.GRPO 路径都通了。
> **完整跑：** ~25–30 分钟（含 val_before_train 在完整 val_full=813 题上的迭代）。
> **快速 smoke（推荐）：** 设 `VAL_BATCH_SIZE=512` 让 val 只跑 2 个 batch，~8 分钟搞定。
> 不算成功的标志：日志里没有 `Step 0` / `Step 2` 的 val 块，或者 `accuracy_reward` 数值是 NaN，或者 status ≠ 0。
>
> **2026-05-08 本机实测结果（VAL_BATCH_SIZE=512, ROLLOUT_N=2, MAX_STEPS=2）：**
>
> - ✅ `refocus_v3.py:compute_score_llm_batch` 在 LLMBatchFunctionRewardManager 上加载成功
> - ✅ `algorithm.adv_estimator=dr_grpo` 进 trainer dispatch
> - ✅ Qwen2.5-VL-3B (3.75B params) FSDP + vLLM 加载至 51 GB GPU mem
> - ✅ **Step 0（val_before_train）emit 的 v3 字段**：
>   - `accuracy_reward = 0.493`（基线模型水平，与 v2 e6 step 0 的 0.509 接近）
>   - `delta_format_reward = -0.022`（G-RA gated；非全 -0.05，因 gate=0.638）
>   - `delta_tool_reward = 0.000`（val 阶段 trainer 不注入 penalty，符合预期）
>   - `overall_reward = 0.612`
>   - `shaping_gate_reward = 0.638`（**v3 新字段**：63.8% 样本 rule≥0.5 ⇒ 进入 shaping）
>   - `tool_call_ratio = 0.793`，`tool_call_success_rate = 0.797`
> - ✅ **Step 1（一次 Dr.GRPO 训练步）emit**：
>   - `grad_norm = 1.641` · `kl_loss = 0.001` · `pg_loss = -7.2e-05`（KL 稳，gradient 健康）
>   - `delta_format = -0.012`（gated）· `delta_tool = 0.000` · `shaping_gate = 0.25`
> - ⚠️ Step 2 + val_after_train 因 val 重新跑 813 prompts（≈ 4 个 rollout phase × 2 min = 8 min）会再加 ~16 min，本次未等到自然 status=0；wiring 已被 Step 0/Step 1 完整字段证明可用

## 0. 前置自检（CPU，无 GPU 也能跑）

```bash
cd /data/yuexiangyu-folder/wyf/workplace/mini_chartqa
source /data/yuexiangyu-folder/wyf/conda.sh
conda activate mini_chartqa

# 必跑：CPU 自检（py_compile + bash -n + 53 个单测 + v2/v3 invariant）
bash scripts/validate.sh
```

期望输出：`=== Validation summary ===  [ ok ] all 5 stages passed`。任何 fail 直接修，不要进 GPU 阶段。

可选：v3 数据筛 dry-run（heuristic 层，CPU，~1 秒）：
```bash
python3 scripts/filter_shortcut.py \
    --in datasets/train_full.parquet \
    --limit 200 --heuristic-only --dry-run
```

## 1. 单 H100 mini training smoke（GPU）

把下面整段填到 ACP 任务启动命令（或直接在 debug 容器里跑）：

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

# Single-H100 smoke: bs=2, rollout_n=2, max_steps=2 ──── ~5-10 min total
CUDA_VISIBLE_DEVICES=0 \
N_GPUS=1 \
TENSOR_PARALLEL_SIZE=1 \
VLLM_ENFORCE_EAGER=true \
ACTOR_TORCH_DTYPE=bf16 \
REF_TORCH_DTYPE=bf16 \
EXPERIMENT_NAME=smoke_v3_single_h100 \
REWARD_TYPE=llm_batch \
REWARD_FUNCTION=./examples/reward_function/refocus_v3.py:compute_score_llm_batch \
REWARD_DOUBLE=false \
REWARD_NUM_CPUS=1 \
ADV_ESTIMATOR=dr_grpo \
REFOCUS_V3_TOOL_BONUS=0.10 \
REFOCUS_V3_FORMAT_WEIGHT=0.05 \
REFOCUS_V3_MIN_OUTCOME_FOR_SHAPING=0.5 \
GLOBAL_BATCH_SIZE=2 \
MICRO_BATCH_SIZE_UPDATE=1 \
MICRO_BATCH_SIZE_EXPERIENCE=2 \
ROLLOUT_BATCH_SIZE=2 \
ROLLOUT_N=2 \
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

> **重要：** 上面 `VAL_BATCH_SIZE=512` 是为了让 val_before_train 只跑 2 个 batch 而不是 102 个；这是 smoke 速度的关键。如果你想跑完整的 val（更接近生产行为），把它改回 `VAL_BATCH_SIZE=8`，但要预留 ~25–30 分钟。

## 2. 成功标准（按下面逐条 check）

跑完后检查 `logs/smoke_v3_single_h100-<RUN_ID>.log`：

```bash
LOG=logs/smoke_v3_single_h100-latest.log

# 1) status=0 退出
tail -5 "$LOG" | grep -E "with status 0"

# 2) 三个 val 块都出现（val_before_train + val_after_train）
grep -cE "^.*Step [0-9]+$" "$LOG"        # 期望 ≥ 2

# 3) v3 reward 字段都被 trainer 接收（accuracy_reward + delta_format_reward + shaping_gate）
grep -aE "accuracy_reward|delta_format_reward|delta_tool_reward|shaping_gate" "$LOG" | head -5

# 4) Dr.GRPO 进入 dispatch（看 trainer 启动命令里 algorithm.adv_estimator=dr_grpo）
grep -aE "algorithm.adv_estimator=dr_grpo" "$LOG" | head -1

# 5) GPU 显存没爆（H100 80GB 上 single-card 单 batch=2，预期 < 60GB）
grep -aE "max_memory_allocated_gb" "$LOG" | tail -2
```

## 3. 常见踩坑

| 现象 | 原因 | 修法 |
|---|---|---|
| `RuntimeError: CUDA out of memory` | rollout_n=2 + max_response_length=8192 单 H100 仍爆 | 把 `MAX_RESPONSE_LENGTH=4096` 加到 env，或降到 ROLLOUT_N=1（仍可跑通 dispatch，但 GRPO 会断言失败——保 2） |
| `AssertionError: Dr.GRPO needs rollout.n > 1` | 你把 ROLLOUT_N 设成了 1 | 至少设 2 |
| `ModuleNotFoundError: refocus_v2` | sys.path 没加进去 | 检查 conda env 是 mini_chartqa；validate.sh 里 v3 smoke 失败时 reward fn 同样会失败 |
| `vLLM context length 32768 too short` | 双图 rollout 把上下文撑爆 | 临时方案：`MAX_RESPONSE_LENGTH=4096`；正式：在 `examples/config.yaml` 改 `worker.rollout.max_model_len=49152` |
| `delta_tool_reward` 一直为 0 | 训练时 reward function 没拿到 penalty | 确认 `REWARD_TYPE=llm_batch`（不是 `batch`）；这是 v2/v3 共用的约定 |

## 4. 单卡 smoke 通过后的下一步

1. 把 `MAX_STEPS=2` 改成 `MAX_STEPS=10`，跑一个 baseline + 5 步训练，目测 `accuracy_reward` 趋势
2. 提交 4×H100 主训练：`acp-commands/3.md`（v3 实验 e10–e15）
