#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-/data/yuexiangyu-folder/wyf/workplace/mini_chartqa}
CONDA_SH=${CONDA_SH:-/data/yuexiangyu-folder/wyf/conda.sh}
CONDA_ENV=${CONDA_ENV:-mini_chartqa}
PIP_INDEX_URL=${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple}
PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST:-mirrors.aliyun.com}
PIP_INSTALL_ATTEMPTS=${PIP_INSTALL_ATTEMPTS:-3}
PIP_RETRIES=${PIP_RETRIES:-5}
PIP_TIMEOUT=${PIP_TIMEOUT:-30}

cd "${PROJECT_DIR}"
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

export PIP_NO_CACHE_DIR=1
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-/data/yuexiangyu-folder/wyf/data/HuggingFace/hub}
export HF_HUB_CACHE=${HF_HUB_CACHE:-/data/yuexiangyu-folder/wyf/data/HuggingFace/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/tmp/hf_datasets_cache/mini_chartqa}
export RAY_TMPDIR=${RAY_TMPDIR:-/tmp/ray}
export WANDB_MODE=${WANDB_MODE:-offline}
export SWANLAB_MODE=${SWANLAB_MODE:-cloud}
export SWANLAB_DIR=${SWANLAB_DIR:-"${PROJECT_DIR}/experiments/_env/swanlab"}
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=${PYTHONDONTWRITEBYTECODE:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}

mkdir -p "${HF_HOME}" "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${RAY_TMPDIR}" "${SWANLAB_DIR}"

python - <<'PY' >/tmp/mini_chartqa_need_pylatexenc.txt
import importlib.metadata as md

try:
    version = md.version("pylatexenc")
except md.PackageNotFoundError:
    version = ""

print("ok" if version == "2.10" else version or "missing")
PY

if [[ "$(cat /tmp/mini_chartqa_need_pylatexenc.txt)" != "ok" ]]; then
  install_ok=0
  for attempt in $(seq 1 "${PIP_INSTALL_ATTEMPTS}"); do
    if python -m pip install --no-cache-dir \
      --retries "${PIP_RETRIES}" --timeout "${PIP_TIMEOUT}" \
      -i "${PIP_INDEX_URL}" --trusted-host "${PIP_TRUSTED_HOST}" \
      pylatexenc==2.10; then
      install_ok=1
      break
    fi
    echo "pylatexenc install attempt ${attempt}/${PIP_INSTALL_ATTEMPTS} failed; retrying after DNS/index failure..." >&2
    sleep $((attempt * 10))
  done
  if [[ "${install_ok}" != "1" ]]; then
    cat >&2 <<EOF
ERROR: failed to install pylatexenc==2.10.
The training did not start yet; this is an environment repair failure before train.sh.
Check DNS/connectivity to ${PIP_INDEX_URL}, or preinstall pylatexenc==2.10 in the mini_chartqa conda env.
EOF
    exit 12
  fi
fi
rm -f /tmp/mini_chartqa_need_pylatexenc.txt

python - <<'PY'
import importlib.util
import pylatexenc
from mathruler.grader import extract_boxed_content, grade_answer

spec = importlib.util.spec_from_file_location("refocus_reward", "examples/reward_function/refocus.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
scores = module.compute_score(["FINAL ANSWER: 2."], ["2"])
assert scores and scores[0]["overall"] == 1.0, scores
print("env repair ok: pylatexenc", pylatexenc.__version__)
print("reward import ok:", callable(module.compute_score), callable(extract_boxed_content), callable(grade_answer))
PY

python - <<'PY'
import numpy as np
import torch
from PIL import Image

from verl.protocol import DataProto, make_object_array
from verl.utils.dataset import collate_fn

images = [Image.new("RGB", (2, 2), "white"), Image.new("RGB", (2, 2), "black")]
expanded = np.array(images, dtype=object)
safe_images = make_object_array(images)
assert safe_images.shape == (2,), safe_images.shape

left = DataProto(batch=None, non_tensor_batch={"image_1_pil": make_object_array([None, None])})
right = DataProto(batch=None, non_tensor_batch={"image_1_pil": expanded})
merged = DataProto.concat([left, right])
assert merged.non_tensor_batch["image_1_pil"].shape == (4,), merged.non_tensor_batch["image_1_pil"].shape

batch = collate_fn(
    [
        {"input_ids": torch.tensor([1, 2]), "multi_modal_data": {"image": [images[0]]}},
        {"input_ids": torch.tensor([3, 4]), "multi_modal_data": {"image": [images[1]]}},
    ]
)
assert batch["multi_modal_data"].shape == (2,), batch["multi_modal_data"].shape
print("object-array metadata concat ok:", expanded.shape, "->", safe_images.shape)
PY

python -m pip cache purge >/dev/null 2>&1 || true
conda clean -a -y >/dev/null 2>&1 || true
rm -rf /root/.cache/huggingface/datasets /tmp/hf_datasets_cache/mini_chartqa
find "${PROJECT_DIR}" -type d -name __pycache__ -prune -exec rm -rf {} +
mkdir -p "${HF_DATASETS_CACHE}" "${RAY_TMPDIR}"
