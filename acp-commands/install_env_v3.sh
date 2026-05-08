#!/usr/bin/env bash
# Mini ChartQA v3 · environment installer (idempotent)
#
# This is the canonical "before training" gate for v3 launches. Wraps the
# v2 repair script and extends it with v3-specific checks:
#
#   1. Activate conda env, export training-time env vars
#   2. Install / verify pylatexenc + v3-required pip deps (idempotent)
#   3. Confirm v3 Python modules import cleanly
#      (refocus_v3, refocus_judge_panel, scs_rerank, visualprm_rerank,
#       filter_shortcut, Dr.GRPO enum)
#   4. [optional, INCLUDE_QWEN3VL=1] upgrade transformers + vLLM for the
#      Qwen3-VL-4B parallel branch
#   5. Run the full CPU validate.sh (53 unit tests + v2/v3 smoke +
#      py_compile + bash -n)
#
# Idempotent: re-running on a clean env exits cleanly with "all checks
# passed" — no unnecessary pip installs or downloads.
#
# Usage:
#   bash acp-commands/install_env_v3.sh                       # main env (Qwen2.5-VL-3B)
#   INCLUDE_QWEN3VL=1 bash acp-commands/install_env_v3.sh    # also prep Qwen3-VL deps
#   STRICT_VALIDATE=0 bash acp-commands/install_env_v3.sh    # skip validate.sh (fast smoke)
#
# Exit codes:
#   0   success
#   12  pylatexenc install failed (from repair_env_before_train.sh)
#   30  v3 module import failed
#   40  Qwen3-VL upgrade failed
#   50  validate.sh failed
#
set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-/data/yuexiangyu-folder/wyf/workplace/mini_chartqa}
INCLUDE_QWEN3VL=${INCLUDE_QWEN3VL:-0}
STRICT_VALIDATE=${STRICT_VALIDATE:-1}
PIP_INDEX_URL=${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple}
PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST:-mirrors.aliyun.com}

cd "${PROJECT_DIR}"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
ok()   { printf "${GREEN}[ ok ]${NC} %s\n" "$*"; }
warn() { printf "${YELLOW}[warn]${NC} %s\n" "$*"; }
fail() { printf "${RED}[fail]${NC} %s\n" "$*"; exit "${2:-1}"; }

echo "=== Mini ChartQA v3 · environment installer ==="
echo "  cwd               = $(pwd)"
echo "  INCLUDE_QWEN3VL   = ${INCLUDE_QWEN3VL}"
echo "  STRICT_VALIDATE   = ${STRICT_VALIDATE}"
echo

# ---------------------------------------------------------------------------- #
# Stage 1 · run the v2 repair script (handles conda activate, pylatexenc,      #
# env vars, cache cleanup, v1 reward smoke, object-array invariant).            #
# ---------------------------------------------------------------------------- #
echo "[1/5] running v2 repair_env_before_train.sh ..."
bash acp-commands/repair_env_before_train.sh
ok "v2 repair script clean"
echo

# repair_env_before_train.sh activates the conda env in its own shell, but
# our subshell doesn't inherit that. Re-activate so the rest of this script
# sees the right Python.
CONDA_SH=${CONDA_SH:-/data/yuexiangyu-folder/wyf/conda.sh}
CONDA_ENV=${CONDA_ENV:-mini_chartqa}
# shellcheck disable=SC1090
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

# ---------------------------------------------------------------------------- #
# Stage 2 · idempotent pip ensure for v3-extra packages                         #
# ---------------------------------------------------------------------------- #
echo "[2/5] ensuring v3 pip deps ..."
ensure_pip() {
    local mod="$1"; local spec="$2"
    if python -c "import importlib; importlib.import_module('${mod}')" >/dev/null 2>&1; then
        ok "${mod} present"
    else
        warn "${mod} missing → pip install ${spec}"
        python -m pip install --no-cache-dir \
            -i "${PIP_INDEX_URL}" --trusted-host "${PIP_TRUSTED_HOST}" \
            "${spec}" \
            || fail "pip install ${spec} failed (check DNS / index reachability)" 12
    fi
}
ensure_pip aiohttp     "aiohttp"
ensure_pip pyarrow     "pyarrow"
ensure_pip pandas      "pandas"
ensure_pip yaml        "PyYAML"
echo

# ---------------------------------------------------------------------------- #
# Stage 3 · v3 module import + Dr.GRPO enum smoke                               #
# ---------------------------------------------------------------------------- #
echo "[3/5] verifying v3 modules import cleanly ..."
python - <<'PY' || { echo "v3 module import failed" >&2; exit 30; }
import importlib.util
import os
import sys

# 1. v3 reward function (G-RA gating)
sys.path.insert(0, os.path.abspath("examples/reward_function"))
import refocus           # v1
import refocus_v2        # v2
import refocus_v3        # v3 G-RA
import refocus_llm       # v1 single-judge baseline
import refocus_judge_panel  # v3 panel cascade
assert callable(refocus_v3.compute_score_llm_batch), "v3 entrypoint missing"
assert callable(refocus_judge_panel.compute_score), "judge panel missing"

# v3 reward smoke: G-RA gate must fire correctly on a known input
out = refocus_v3.compute_score(
    predicts=["ACTION 0:\n```python\npass\n```\nFINAL ANSWER: 42 TERMINATE"],
    ground_truths=["42"],
    queries=[""],
    penalties=[1],
)[0]
assert abs(out["delta_tool"] - 0.10) < 1e-5, f"v3 G-RA tool bonus wrong: {out}"
assert out["shaping_gate"] == 1.0, f"v3 G-RA gate wrong: {out}"

# 2. v3 scripts (post-processing rerankers + data filter)
sys.path.insert(0, os.path.abspath("scripts"))
import scs_rerank
import visualprm_rerank
import filter_shortcut
assert hasattr(scs_rerank, "rerank_one")
assert hasattr(visualprm_rerank, "MockPRMBackend")
assert hasattr(filter_shortcut, "make_baseline")

# 3. Dr.GRPO advantage estimator wired into the trainer
from verl.trainer.ray_trainer import AdvantageEstimator
from verl.trainer import core_algos
assert AdvantageEstimator.DR_GRPO == "dr_grpo", "Dr.GRPO enum missing"
assert hasattr(core_algos, "compute_dr_grpo_outcome_advantage"), "Dr.GRPO impl missing"

print("v3 modules: refocus_v3 ✓ refocus_judge_panel ✓ scs_rerank ✓ "
      "visualprm_rerank ✓ filter_shortcut ✓ Dr.GRPO ✓")
PY
ok "all v3 modules import cleanly"
echo

# ---------------------------------------------------------------------------- #
# Stage 4 · optional Qwen3-VL dep upgrade                                       #
# ---------------------------------------------------------------------------- #
if [[ "${INCLUDE_QWEN3VL}" == "1" ]]; then
    echo "[4/5] upgrading deps for Qwen3-VL parallel branch ..."
    # transformers ≥ 4.56 ships qwen3_vl module; vLLM ≥ 0.10 has Qwen3VL arch.
    NEED_TRANSFORMERS=0
    NEED_VLLM=0
    python -c "
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
import sys; sys.exit(0 if 'qwen3_vl' in CONFIG_MAPPING_NAMES else 1)
" >/dev/null 2>&1 || NEED_TRANSFORMERS=1
    python -c "
from vllm.model_executor.models.registry import ModelRegistry
import sys
qw3 = [m for m in ModelRegistry.get_supported_archs() if 'Qwen3' in m]
sys.exit(0 if qw3 else 1)
" >/dev/null 2>&1 || NEED_VLLM=1

    if [[ "${NEED_TRANSFORMERS}" == "1" ]]; then
        warn "transformers does not know qwen3_vl → upgrading to ≥ 4.56"
        python -m pip install --no-cache-dir \
            -i "${PIP_INDEX_URL}" --trusted-host "${PIP_TRUSTED_HOST}" \
            "transformers>=4.56" \
            || fail "transformers upgrade failed" 40
    else
        ok "transformers already supports qwen3_vl"
    fi

    if [[ "${NEED_VLLM}" == "1" ]]; then
        warn "vLLM has no Qwen3 arch → upgrading to ≥ 0.10"
        python -m pip install --no-cache-dir \
            -i "${PIP_INDEX_URL}" --trusted-host "${PIP_TRUSTED_HOST}" \
            "vllm>=0.10" \
            || fail "vLLM upgrade failed" 40
    else
        ok "vLLM already supports Qwen3"
    fi

    # Re-verify (the upgrade may have worked partially)
    python - <<'PY' || { echo "Qwen3-VL post-upgrade check failed" >&2; exit 40; }
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
assert "qwen3_vl" in CONFIG_MAPPING_NAMES, "transformers still missing qwen3_vl after upgrade"
from vllm.model_executor.models.registry import ModelRegistry
qw3 = [m for m in ModelRegistry.get_supported_archs() if "Qwen3" in m]
assert qw3, "vLLM still has no Qwen3 archs after upgrade"
print(f"Qwen3-VL deps ready: vLLM archs = {qw3}")
PY
    ok "Qwen3-VL deps installed"
    warn "v3 main-line (Qwen2.5-VL) may have shifted on the new versions — \
recommend rerunning v3 smoke before submitting Qwen2.5-VL training jobs from this env"
    echo
else
    echo "[4/5] Qwen3-VL upgrade skipped (set INCLUDE_QWEN3VL=1 to enable)"
    echo
fi

# ---------------------------------------------------------------------------- #
# Stage 5 · final validate.sh as the all-up gate                                #
# ---------------------------------------------------------------------------- #
if [[ "${STRICT_VALIDATE}" == "1" ]]; then
    echo "[5/5] running scripts/validate.sh (all unit tests + smoke) ..."
    bash scripts/validate.sh || fail "validate.sh failed — see output above" 50
    ok "validate.sh passed"
else
    warn "[5/5] STRICT_VALIDATE=0 — validate.sh skipped (use only for the fast iteration loop)"
fi
echo

echo "=== install_env_v3.sh summary ==="
ok "v3 environment ready"
echo
echo "Next steps:"
echo "  • Single-H100 smoke:    bash <(grep -A 100 '^bash train.sh' acp-commands/smoke_single_h100.md)"
echo "  • 8×H100 v3 main runs:  acp-commands/3.md  (experiments 10–14)"
if [[ "${INCLUDE_QWEN3VL}" == "1" ]]; then
echo "  • 8×H100 Qwen3-VL:      acp-commands/3_qwen3vl.md"
fi
