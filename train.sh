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

cat > "${RUN_INFO_FILE}" <<EOF_RUN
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
START_TIME=$(date -Iseconds)
EOF_RUN

echo "Run dir: ${RUN_DIR}"
echo "Log file: ${LOG_FILE}"
echo "Checkpoint dir: ${CHECKPOINT_DIR}"
echo "Reward type: ${REWARD_TYPE}"
echo "Reward function: ${REWARD_FUNCTION}"

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files=datasets/train_full.parquet \
    data.val_files=datasets/val_full.parquet \
    "worker.actor.model.model_path=${MODEL_PATH}" \
    "worker.rollout.tensor_parallel_size=${TENSOR_PARALLEL_SIZE}" \
    "worker.rollout.enforce_eager=${VLLM_ENFORCE_EAGER}" \
    "worker.actor.fsdp.torch_dtype=${ACTOR_TORCH_DTYPE}" \
    "worker.ref.fsdp.torch_dtype=${REF_TORCH_DTYPE}" \
    "trainer.experiment_name=${EXPERIMENT_NAME}" \
    "trainer.n_gpus_per_node=${N_GPUS}" \
    'trainer.logger=[console,swanlab]' \
    worker.actor.global_batch_size=8 \
    worker.actor.micro_batch_size_per_device_for_update=2 \
    data.rollout_batch_size=16 \
    data.val_batch_size=256 \
    "trainer.save_checkpoint_path=${CHECKPOINT_DIR}" \
    "worker.reward.reward_type=${REWARD_TYPE}" \
    "worker.reward.reward_function=${REWARD_FUNCTION}" \
    "worker.reward.double_reward=${REWARD_DOUBLE}" \
    "worker.reward.num_cpus=${REWARD_NUM_CPUS}"
