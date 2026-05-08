# Mini ChartQA v3 平行支线 · Qwen3-VL-4B-Instruct

> 适用：8×H100 节点。完成 `acp-commands/3.md` 的 e10–e14 后跑这一组（e10' / e11' / e13' / e14'）作为 base-model ablation。
> 背景：[Qwen3-VL Tech Report (arXiv 2511.21631)](https://arxiv.org/abs/2511.21631) 报告 Qwen3-VL-4B 在 58% 参数下达到 Qwen2.5-VL-7B 的 92–95% 能力 + ~1.5× 吞吐 + 40–50% 更低 VRAM。
>
> 本支线和 `3.md` **唯一的差别是 base 模型**——reward / 算法 / 数据筛 / 评测全部复用 v3 主线，得到的对比直接回答"reward 设计 vs base 模型"哪个对最终质量影响更大。

## 0. 前置：模型与依赖

### 0.1 模型（已就绪）

`/data/yuexiangyu-folder/wyf/data/HuggingFace/Qwen/Qwen3-VL-4B-Instruct/` 已下载完整（8.3 GB，13 个文件，`Qwen3VLForConditionalGeneration` 架构）。无需再下载。

确认（应该看到 `model-00001-of-00002.safetensors` 等）：
```bash
ls /data/yuexiangyu-folder/wyf/data/HuggingFace/Qwen/Qwen3-VL-4B-Instruct/
```

### 0.2 依赖升级（必须，否则跑不起来）

⚠️ **当前 conda env `mini_chartqa` 的 transformers / vLLM 都不认识 `qwen3_vl`**——直接提交本支线的训练任务会在模型加载阶段抛 `unknown architecture: Qwen3VLForConditionalGeneration`。验证：
```bash
source /data/yuexiangyu-folder/wyf/conda.sh && conda activate mini_chartqa
python3 -c "
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
print('transformers qwen3_vl:', 'qwen3_vl' in CONFIG_MAPPING_NAMES)
from vllm.model_executor.models.registry import ModelRegistry
qw3 = [m for m in ModelRegistry.get_supported_archs() if 'Qwen3' in m]
print('vLLM Qwen3 archs:', qw3 or 'NONE')
"
```
应该看到两行都是 False / NONE。

**升级方式（建议在一个独立分支或专用 env 里跑，避免污染 v3 主线）：**

```bash
# 方案 A：在同一个 env 里升级（影响 v2 / v3 主线，需要先重跑 v3 主线 smoke 验证不退化）
pip install --upgrade transformers>=4.56 vllm>=0.10

# 方案 B（推荐）：克隆一个新 env，专跑 Qwen3-VL 支线
conda create -n mini_chartqa_qwen3vl --clone mini_chartqa
conda activate mini_chartqa_qwen3vl
pip install --upgrade transformers>=4.56 vllm>=0.10
```

升级后再次运行上面的版本检查，两行都应是 True / 至少一个 Qwen3 entry。

### 0.3 verl FSDP wrap policy（一般无需改）

我已经检查过 `verl/utils/fsdp_utils.py:52-66` 的 `get_fsdp_wrap_policy`：它直接从 `model._no_split_modules` 取需要 wrap 的 layer class，而 transformers 4.56+ 的 Qwen3-VL 会把 `Qwen3VLDecoderLayer` / `Qwen3VLVisionBlock` 写进这个属性，所以**理论上 0.2 升级完成后无需改 verl**。

但仍有一个失败模式：如果 transformers 把 Qwen3-VL 的 `_no_split_modules` 写错（漏了某个 layer class），FSDP 会对那一类 layer 不分片。**第一次 step 0 跑完后 grep 一下日志**：
```bash
grep "FSDP wrap policy" logs/mini_chartQA_rule_v3_qwen3vl-*.log
```
应该看到 `transformer_layer_cls={<class 'transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLDecoderLayer'>, ...}`。如果只看到 `set()` 或缺少 layer class，就在该 model 加载之前手工 patch `_no_split_modules`（一行代码）。

## 1. 实验 10' · v3 主训练（Qwen3-VL-4B）

> **ACP 任务名**：`mini_chartqa-v3-train-e10-qwen3vl`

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

INCLUDE_QWEN3VL=1 bash acp-commands/install_env_v3.sh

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

> **ACP 任务名**：
> - 13'：`mini_chartqa-v3-eval-e13-step${STEP}-qwen3vl` （rule scorer）
> - 14'：`mini_chartqa-v3-eval-e14-step${STEP}-qwen3vl-judge` （judge panel，对角对照）

`STEP=150 N_GPUS=8 EVAL_CHECKPOINT_PATH=…/mini_chartQA_rule_v3_qwen3vl/latest/checkpoints/global_step_${STEP}` 替换 `acp-commands/3.md` 中 e13 / e14 的 `EVAL_CHECKPOINT_PATH` 即可，其它参数原样。同时把启动命令里 `EXPERIMENT_NAME` 改为 `mini_chartQA_rule_v3_qwen3vl_step${STEP}_test_eval` / `mini_chartQA_judge_x_rule_v3_qwen3vl_step${STEP}_test_eval`。

## 3. 已知风险

| 风险 | 检测 | 应对 |
|---|---|---|
| **transformers 4.51 不识别 qwen3_vl** | 训练 init 立即 `KeyError: qwen3_vl` | 见 §0.2，必升级 transformers ≥ 4.56 |
| **vLLM 0.7.3 ModelRegistry 无 Qwen3 entry** | rollout init 抛 `unknown architecture: Qwen3VLForConditionalGeneration` | 见 §0.2，必升级 vLLM ≥ 0.10 |
| Qwen3-VL chat_template 与 Qwen2.5-VL 不一致导致 prompt 渲染错 | 第一次 val_before_train 大量 acc=0 | 对比 `chat_template.json` 与 v2 用过的版本；如必要按 Qwen3-VL 调整 `examples/format_prompt/chartQA.jinja` system message |
| FSDP 对 Qwen3-VL layer 不分片（`_no_split_modules` 错填） | 第一次 step 训练时单卡显存爆 / 多卡显存几乎不下降 | grep 日志 `transformer_layer_cls=...` 确认 wrap class；如缺，在 model load 前 patch `model._no_split_modules` 加入 layer class 名 |
| 升级后 v2 / v3 主线 smoke 退化（Qwen2.5-VL 在新版 transformers/vLLM 行为变化） | 升级后跑一次 `bash scripts/validate.sh` + 单 H100 smoke | 用 §0.2 方案 B（独立 conda env），保持 `mini_chartqa` 主 env 不变 |

## 4. 跨支线对照表（接 reports/experiments_comparison/index.html）

| 比较 | 验证什么 |
|---|---|
| e10 vs e10'（同 reward / 同步数 / 不同 base） | base 模型对最终能力的边际贡献 |
| e13 vs e13'（同 reward / 同 scorer / 不同 base） | base 模型对 OOD 泛化的影响 |
| e10 + e10' 同时 vs v2 e6 | 综合 v3 reward + 新 base 是否带来质变 |
