# Mini ChartQA v3 平行支线 · Qwen3-VL-4B-Instruct

> 适用：8×H100 节点。完成 `acp-commands/3.md` 的 e10–e14 后跑这一组（e10' / e11' / e13' / e14'）作为 base-model ablation。
> 背景：[Qwen3-VL Tech Report (arXiv 2511.21631)](https://arxiv.org/abs/2511.21631) 报告 Qwen3-VL-4B 在 58% 参数下达到 Qwen2.5-VL-7B 的 92–95% 能力 + ~1.5× 吞吐 + 40–50% 更低 VRAM。
>
> 本支线和 `3.md` **唯一的差别是 base 模型**——reward / 算法 / 数据筛 / 评测全部复用 v3 主线，得到的对比直接回答"reward 设计 vs base 模型"哪个对最终质量影响更大。

## 0. 前置：下载 base 模型

```bash
cd /data/yuexiangyu-folder/wyf/data/HuggingFace
huggingface-cli download Qwen/Qwen3-VL-4B-Instruct \
    --local-dir Qwen/Qwen3-VL-4B-Instruct \
    --local-dir-use-symlinks False
```

确认目录存在：
```bash
ls /data/yuexiangyu-folder/wyf/data/HuggingFace/Qwen/Qwen3-VL-4B-Instruct/config.json
```

## 1. 实验 10' · v3 主训练（Qwen3-VL-4B）

与 e10 完全相同，只改 `MODEL_PATH`、`EXPERIMENT_NAME`，并把 batch 适度放大利用 Qwen3-VL-4B 的更低 VRAM 占用。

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

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
N_GPUS=8 \
TENSOR_PARALLEL_SIZE=2 \
VLLM_ENFORCE_EAGER=true \
ACTOR_TORCH_DTYPE=bf16 \
REF_TORCH_DTYPE=bf16 \
MODEL_PATH=/data/yuexiangyu-folder/wyf/data/HuggingFace/Qwen/Qwen3-VL-4B-Instruct \
EXPERIMENT_NAME=mini_chartQA_rule_v3_qwen3vl \
REWARD_TYPE=llm_batch \
REWARD_FUNCTION=./examples/reward_function/refocus_v3.py:compute_score_llm_batch \
REWARD_DOUBLE=false \
REWARD_NUM_CPUS=1 \
ADV_ESTIMATOR=dr_grpo \
REFOCUS_V3_TOOL_BONUS=0.10 \
REFOCUS_V3_FORMAT_WEIGHT=0.05 \
REFOCUS_V3_MIN_OUTCOME_FOR_SHAPING=0.5 \
GLOBAL_BATCH_SIZE=24 \
MICRO_BATCH_SIZE_UPDATE=2 \
MICRO_BATCH_SIZE_EXPERIENCE=8 \
ROLLOUT_BATCH_SIZE=48 \
ROLLOUT_N=5 \
VAL_BATCH_SIZE=256 \
MAX_STEPS=150 \
SAVE_FREQ=10 \
VAL_FREQ=2 \
bash train.sh
```

输出：
- 日志：`logs/mini_chartQA_rule_v3_qwen3vl-<RUN_ID>.log`
- ckpt：`experiments/mini_chartQA_rule_v3_qwen3vl/<RUN_ID>/checkpoints/`

**预期 vs e10（Qwen2.5-VL-3B）：**

| 指标 | e10 (Qwen2.5-VL-3B) | e10' (Qwen3-VL-4B) 假设 |
|---|---|---|
| `val/accuracy_reward` 末段 | ≥ 0.58 | ≥ 0.62（参数大、能力强） |
| 单步 wall-clock | baseline | ~70%（吞吐提升 1.5×，但 batch 也大了 50%） |
| Peak GPU mem | ~52 GB / GPU | ~32 GB / GPU |

如果 e10' 比 e10 高 ≥ 4pp，说明对最终能力贡献中**模型 base 占主导**；< 2pp 则说明 v3 的 reward 设计更关键。

## 2. 实验 13' / 14' · 评测

`STEP=150 N_GPUS=8 EVAL_CHECKPOINT_PATH=…/mini_chartQA_rule_v3_qwen3vl/latest/checkpoints/global_step_${STEP}` 替换 `acp-commands/3.md` 中 e13 / e14 的 `EVAL_CHECKPOINT_PATH` 即可，其它参数原样。

## 3. 已知风险

| 风险 | 检测 | 应对 |
|---|---|---|
| Qwen3-VL chat_template 与 Qwen2.5-VL 不一致导致 prompt 渲染错 | 第一次 val_before_train 出现大量 acc=0 | 检查 `examples/format_prompt/chartQA.jinja` 是否需要按 Qwen3-VL 调整 system message |
| FSDP 对 Qwen3-VL 的某些 layer 类型不识别 | 训练 step 0 报 transformer_layer_cls 错 | 在 verl/workers/actor/dp_actor.py 的 wrap policy 加 `Qwen3_VLDecoderLayer` 等新 class（参考 verl 上游对 Qwen3-VL 的支持 commit） |
| vLLM 版本不支持 Qwen3-VL | rollout init 阶段抛 `unknown architecture` | 升级 vLLM 至 ≥ 0.7.0 或在 `examples/config.yaml` 加显式 `model_type: qwen3_vl` 提示 |

## 4. 跨支线对照表（接 reports/experiments_comparison/index.html）

| 比较 | 验证什么 |
|---|---|
| e10 vs e10'（同 reward / 同步数 / 不同 base） | base 模型对最终能力的边际贡献 |
| e13 vs e13'（同 reward / 同 scorer / 不同 base） | base 模型对 OOD 泛化的影响 |
| e10 + e10' 同时 vs v2 e6 | 综合 v3 reward + 新 base 是否带来质变 |
