#!/bin/bash

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
cd "${PROJECT_DIR}"

EXPERIMENT_NAME=${EXPERIMENT_NAME:-mini_chartQA}
RUN_ID=${RUN_ID:-$(date +"%Y%m%dT%H%M%S")}
EXPERIMENT_ROOT=${EXPERIMENT_ROOT:-"${PROJECT_DIR}/experiments"}
RUN_DIR=${RUN_DIR:-"${EXPERIMENT_ROOT}/${EXPERIMENT_NAME}/${RUN_ID}"}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-"${RUN_DIR}/checkpoints"}
LOG_DIR=${LOG_DIR:-"${PROJECT_DIR}/logs"}
LOG_FILE=${LOG_FILE:-"${LOG_DIR}/${EXPERIMENT_NAME}-${RUN_ID}.log"}
RUN_INFO_FILE=${RUN_INFO_FILE:-"${RUN_DIR}/run_info.env"}

mkdir -p "${LOG_DIR}" "$(dirname "${LOG_FILE}")" "${RUN_DIR}" "${CHECKPOINT_DIR}"
touch "${LOG_FILE}"
ln -sfnT "${LOG_FILE}" "${LOG_DIR}/${EXPERIMENT_NAME}-latest.log"
mkdir -p "${EXPERIMENT_ROOT}/${EXPERIMENT_NAME}"
ln -sfnT "${RUN_DIR}" "${EXPERIMENT_ROOT}/${EXPERIMENT_NAME}/latest"

exec > >(tee -a "${LOG_FILE}") 2>&1

finish() {
    status=$?
    set +x
    echo "Run finished at $(date -Iseconds) with status ${status}"
    echo "Run dir: ${RUN_DIR}"
    echo "Log file: ${LOG_FILE}"
    echo "Checkpoint dir: ${CHECKPOINT_DIR}"
    exit "${status}"
}
trap finish EXIT

set -x

export EXPERIMENT_NAME RUN_ID RUN_DIR CHECKPOINT_DIR LOG_FILE

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3,4,5,6}
export NCCL_P2P_DISABLE=1
export VLLM_ATTENTION_BACKEND=XFORMERS
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-/data/yuexiangyu-folder/wyf/data/HuggingFace/hub}
export HF_HUB_CACHE=${HF_HUB_CACHE:-/data/yuexiangyu-folder/wyf/data/HuggingFace/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/tmp/hf_datasets_cache/mini_chartqa}
export RAY_TMPDIR=${RAY_TMPDIR:-/tmp/ray}
export WANDB_MODE=${WANDB_MODE:-offline}
export SWANLAB_MODE=${SWANLAB_MODE:-cloud}
export SWANLAB_DIR=${SWANLAB_DIR:-"${RUN_DIR}/swanlab"}

mkdir -p "${SWANLAB_DIR}" "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${RAY_TMPDIR}"

MODEL_PATH=${MODEL_PATH:-/data/yuexiangyu-folder/wyf/data/HuggingFace/Qwen/Qwen2.5-VL-3B-Instruct}
N_GPUS=${N_GPUS:-4}
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-2}
VLLM_ENFORCE_EAGER=${VLLM_ENFORCE_EAGER:-true}
ACTOR_TORCH_DTYPE=${ACTOR_TORCH_DTYPE:-bf16}
REF_TORCH_DTYPE=${REF_TORCH_DTYPE:-bf16}
REWARD_TYPE=${REWARD_TYPE:-batch}
REWARD_FUNCTION=${REWARD_FUNCTION:-./examples/reward_function/refocus.py:compute_score}
REWARD_DOUBLE=${REWARD_DOUBLE:-false}
REWARD_NUM_CPUS=${REWARD_NUM_CPUS:-1}
TRAIN_FILES=${TRAIN_FILES:-datasets/train_full.parquet}
VAL_FILES=${VAL_FILES:-datasets/val_full.parquet}
FORMAT_PROMPT=${FORMAT_PROMPT:-./examples/format_prompt/chartQA.jinja}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-8}
MICRO_BATCH_SIZE_UPDATE=${MICRO_BATCH_SIZE_UPDATE:-2}
MICRO_BATCH_SIZE_EXPERIENCE=${MICRO_BATCH_SIZE_EXPERIENCE:-8}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-16}
ROLLOUT_N=${ROLLOUT_N:-5}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-256}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-2000}
MAX_STEPS=${MAX_STEPS:-2000}
VAL_FREQ=${VAL_FREQ:-2}
SAVE_FREQ=${SAVE_FREQ:-5}
SAVE_LIMIT=${SAVE_LIMIT:-20}
VAL_ONLY=${VAL_ONLY:-false}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-true}
VAL_AFTER_TRAIN=${VAL_AFTER_TRAIN:-true}
SAVE_AFTER_TRAIN=${SAVE_AFTER_TRAIN:-true}
ONLINE_FILTERING=${ONLINE_FILTERING:-true}
FILTER_KEY=${FILTER_KEY:-overall}
FILTER_LOW=${FILTER_LOW:-0.01}
FILTER_HIGH=${FILTER_HIGH:-0.99}
# v3 addition: advantage estimator (one of grpo / dr_grpo / rloo / gae / remax / reinforce_plus_plus)
ADV_ESTIMATOR=${ADV_ESTIMATOR:-grpo}
MAX_TRY_MAKE_BATCH=${MAX_TRY_MAKE_BATCH:-20}
LOAD_CHECKPOINT_PATH=${LOAD_CHECKPOINT_PATH:-null}
TRAINER_LOGGER=${TRAINER_LOGGER:-[console,swanlab]}
JUDGE_LOG_PATH=${JUDGE_LOG_PATH:-"${RUN_DIR}/judge_responses.jsonl"}

export JUDGE_LOG_PATH

cat > "${RUN_INFO_FILE}" <<EOF
PROJECT_DIR=${PROJECT_DIR}
EXPERIMENT_NAME=${EXPERIMENT_NAME}
RUN_ID=${RUN_ID}
RUN_DIR=${RUN_DIR}
CHECKPOINT_DIR=${CHECKPOINT_DIR}
LOG_FILE=${LOG_FILE}
SWANLAB_DIR=${SWANLAB_DIR}
MODEL_PATH=${MODEL_PATH}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}
N_GPUS=${N_GPUS}
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE}
VLLM_ENFORCE_EAGER=${VLLM_ENFORCE_EAGER}
ACTOR_TORCH_DTYPE=${ACTOR_TORCH_DTYPE}
REF_TORCH_DTYPE=${REF_TORCH_DTYPE}
REWARD_TYPE=${REWARD_TYPE}
REWARD_FUNCTION=${REWARD_FUNCTION}
REWARD_DOUBLE=${REWARD_DOUBLE}
REWARD_NUM_CPUS=${REWARD_NUM_CPUS}
TRAIN_FILES=${TRAIN_FILES}
VAL_FILES=${VAL_FILES}
FORMAT_PROMPT=${FORMAT_PROMPT}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE}
MICRO_BATCH_SIZE_UPDATE=${MICRO_BATCH_SIZE_UPDATE}
MICRO_BATCH_SIZE_EXPERIENCE=${MICRO_BATCH_SIZE_EXPERIENCE}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE}
ROLLOUT_N=${ROLLOUT_N}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE}
TOTAL_EPOCHS=${TOTAL_EPOCHS}
MAX_STEPS=${MAX_STEPS}
VAL_FREQ=${VAL_FREQ}
SAVE_FREQ=${SAVE_FREQ}
SAVE_LIMIT=${SAVE_LIMIT}
VAL_ONLY=${VAL_ONLY}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN}
VAL_AFTER_TRAIN=${VAL_AFTER_TRAIN}
SAVE_AFTER_TRAIN=${SAVE_AFTER_TRAIN}
ONLINE_FILTERING=${ONLINE_FILTERING}
FILTER_KEY=${FILTER_KEY}
FILTER_LOW=${FILTER_LOW}
FILTER_HIGH=${FILTER_HIGH}
ADV_ESTIMATOR=${ADV_ESTIMATOR}
MAX_TRY_MAKE_BATCH=${MAX_TRY_MAKE_BATCH}
LOAD_CHECKPOINT_PATH=${LOAD_CHECKPOINT_PATH}
TRAINER_LOGGER=${TRAINER_LOGGER}
JUDGE_LOG_PATH=${JUDGE_LOG_PATH}
START_TIME=$(date -Iseconds)
EOF

echo "Run dir: ${RUN_DIR}"
echo "Log file: ${LOG_FILE}"
echo "Checkpoint dir: ${CHECKPOINT_DIR}"
echo "Reward type: ${REWARD_TYPE}"
echo "Reward function: ${REWARD_FUNCTION}"
echo "Train files: ${TRAIN_FILES}"
echo "Val files: ${VAL_FILES}"
echo "Format prompt: ${FORMAT_PROMPT}"
echo "Val only: ${VAL_ONLY}"

if [[ "${LOAD_CHECKPOINT_PATH}" != "null" && -n "${LOAD_CHECKPOINT_PATH}" ]]; then
    if [[ ! -d "${LOAD_CHECKPOINT_PATH}" ]]; then
        echo "ERROR: LOAD_CHECKPOINT_PATH does not exist: ${LOAD_CHECKPOINT_PATH}" >&2
        exit 20
    fi
    if [[ "${LOAD_CHECKPOINT_PATH}" != */global_step_* ]]; then
        echo "ERROR: LOAD_CHECKPOINT_PATH must end with global_step_*: ${LOAD_CHECKPOINT_PATH}" >&2
        exit 21
    fi
    ACTOR_CHECKPOINT_DIR="${LOAD_CHECKPOINT_PATH}/actor"
    if [[ ! -d "${ACTOR_CHECKPOINT_DIR}" ]]; then
        echo "ERROR: actor checkpoint directory does not exist: ${ACTOR_CHECKPOINT_DIR}" >&2
        exit 22
    fi
    for rank in $(seq 0 $((N_GPUS - 1))); do
        for prefix in model optim extra_state; do
            shard="${ACTOR_CHECKPOINT_DIR}/${prefix}_world_size_${N_GPUS}_rank_${rank}.pt"
            if [[ ! -f "${shard}" ]]; then
                echo "ERROR: checkpoint shard missing for N_GPUS=${N_GPUS}: ${shard}" >&2
                echo "Hint: use the same N_GPUS as the checkpoint world size, or merge/export the checkpoint before changing world size." >&2
                exit 23
            fi
        done
    done
fi

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    "data.train_files=${TRAIN_FILES}" \
    "data.val_files=${VAL_FILES}" \
    "data.format_prompt=${FORMAT_PROMPT}" \
    "data.max_response_length=${MAX_RESPONSE_LENGTH}" \
    "algorithm.online_filtering=${ONLINE_FILTERING}" \
    "algorithm.filter_key=${FILTER_KEY}" \
    "algorithm.filter_low=${FILTER_LOW}" \
    "algorithm.filter_high=${FILTER_HIGH}" \
    "algorithm.adv_estimator=${ADV_ESTIMATOR}" \
    "worker.actor.model.model_path=${MODEL_PATH}" \
    "worker.rollout.n=${ROLLOUT_N}" \
    "worker.rollout.tensor_parallel_size=${TENSOR_PARALLEL_SIZE}" \
    "worker.rollout.enforce_eager=${VLLM_ENFORCE_EAGER}" \
    "worker.actor.fsdp.torch_dtype=${ACTOR_TORCH_DTYPE}" \
    "worker.ref.fsdp.torch_dtype=${REF_TORCH_DTYPE}" \
    "trainer.experiment_name=${EXPERIMENT_NAME}" \
    "trainer.n_gpus_per_node=${N_GPUS}" \
    "trainer.logger=${TRAINER_LOGGER}" \
    "trainer.total_epochs=${TOTAL_EPOCHS}" \
    "trainer.max_steps=${MAX_STEPS}" \
    "trainer.val_freq=${VAL_FREQ}" \
    "trainer.save_freq=${SAVE_FREQ}" \
    "trainer.save_limit=${SAVE_LIMIT}" \
    "trainer.val_only=${VAL_ONLY}" \
    "trainer.val_before_train=${VAL_BEFORE_TRAIN}" \
    "trainer.val_after_train=${VAL_AFTER_TRAIN}" \
    "trainer.save_after_train=${SAVE_AFTER_TRAIN}" \
    "trainer.load_checkpoint_path=${LOAD_CHECKPOINT_PATH}" \
    "trainer.max_try_make_batch=${MAX_TRY_MAKE_BATCH}" \
    "worker.actor.global_batch_size=${GLOBAL_BATCH_SIZE}" \
    "worker.actor.micro_batch_size_per_device_for_update=${MICRO_BATCH_SIZE_UPDATE}" \
    "worker.actor.micro_batch_size_per_device_for_experience=${MICRO_BATCH_SIZE_EXPERIENCE}" \
    "data.rollout_batch_size=${ROLLOUT_BATCH_SIZE}" \
    "data.val_batch_size=${VAL_BATCH_SIZE}" \
    "trainer.save_checkpoint_path=${CHECKPOINT_DIR}" \
    "worker.reward.reward_type=${REWARD_TYPE}" \
    "worker.reward.reward_function=${REWARD_FUNCTION}" \
    "worker.reward.double_reward=${REWARD_DOUBLE}" \
    "worker.reward.num_cpus=${REWARD_NUM_CPUS}"
