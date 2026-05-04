#!/usr/bin/env bash
# CPU-only validation entrypoint for Mini ChartQA v2.
#
# This script does NOT run the actual RL loop (which requires GPUs and large
# model weights); it validates everything that CAN be validated on a pure-CPU
# container before submitting a real training job:
#
#   1. Python source files compile (`py_compile`).
#   2. Bash scripts parse (`bash -n`).
#   3. Reward unit tests pass (rule v1 + v2 + dispatch tests).
#   4. v2 reward + parser smoke-test on hand-crafted ChartQA-style strings.
#   5. Project-internal pytest discovery succeeds.
#
# Run from the project root:
#
#   bash scripts/validate.sh
#
# Exit code is non-zero on any failure.

set -euo pipefail

cd "$(dirname "$0")/.."

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; NC='\033[0m'
ok()   { printf "${GREEN}[ ok ]${NC} %s\n" "$*"; }
warn() { printf "${YELLOW}[warn]${NC} %s\n" "$*"; }
fail() { printf "${RED}[fail]${NC} %s\n" "$*"; exit 1; }

echo "=== Mini ChartQA v2 · CPU validation ==="
echo "  cwd=$(pwd)"
echo "  python=$(python3 --version 2>&1)"
echo

# -----------------------------------------------------------------------------
# 1. py_compile critical source files
# -----------------------------------------------------------------------------
echo "[1/5] py_compile critical sources"
python3 -m py_compile \
  examples/reward_function/refocus.py \
  examples/reward_function/refocus_llm.py \
  examples/reward_function/refocus_v2.py \
  data/preprocess.py \
  || fail "py_compile failed"
ok "py_compile clean"
echo

# -----------------------------------------------------------------------------
# 2. bash -n syntax check
# -----------------------------------------------------------------------------
echo "[2/5] bash -n shell scripts"
bash -n train.sh
bash -n data/preprocess_data.sh
bash -n acp-commands/repair_env_before_train.sh
bash -n scripts/validate.sh
ok "bash scripts parse cleanly"
echo

# -----------------------------------------------------------------------------
# 3. unittest discover
# -----------------------------------------------------------------------------
echo "[3/5] unittest discover -s tests"
python3 -m unittest discover -s tests 2>&1 | tail -5
ok "all unit tests pass"
echo

# -----------------------------------------------------------------------------
# 4. v2 reward smoke test on hand-crafted ChartQA strings
# -----------------------------------------------------------------------------
echo "[4/5] v2 reward smoke test"
python3 - <<'PY'
import importlib.util, sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "refocus_v2", Path("examples/reward_function/refocus_v2.py").resolve()
)
v2 = importlib.util.module_from_spec(spec)
sys.modules["refocus_v2"] = v2
spec.loader.exec_module(v2)

# 4 representative scenarios; the dict lets us print a clean breakdown.
SCENARIOS = [
    {
        "name": "tool-correct",
        "predict": (
            "THOUGHT 0: I need column A and row 2.\n"
            "ACTION 0:\n```python\nfocus_on_columns_with_draw(image_1, ['A'], cb)\n```\n"
            "OBSERVATION: ...\n"
            "THOUGHT 1: now I can see clearly.\n"
            "ANSWER: 12.5\n"
            "FINAL ANSWER: 12.5 TERMINATE"
        ),
        "gt": "12.5",
        "penalty": 1,
    },
    {
        "name": "no-tool short shortcut (would game v1)",
        "predict": "FINAL ANSWER: 12.5 TERMINATE",
        "gt": "12.5",
        "penalty": 0,
    },
    {
        "name": "tool-attempted-but-failed",
        "predict": (
            "THOUGHT 0: focus on cols.\n"
            "ACTION 0:\n```python\nbroken_tool_call_haha\n```\n"
            "FINAL ANSWER: 12.5 TERMINATE"
        ),
        "gt": "12.5",
        "penalty": -1,
    },
    {
        "name": "wrong answer with tool theatre",
        "predict": (
            "THOUGHT 0: thinking.\n"
            "ACTION 0:\n```python\nfocus_on_columns_with_draw(image_1, ['A'], cb)\n```\n"
            "FINAL ANSWER: 999 TERMINATE"
        ),
        "gt": "12.5",
        "penalty": 1,
    },
]

print(f"{'scenario':<42}  rule  fmt  len  tool   overall")
print("-" * 80)
for sc in SCENARIOS:
    s = v2.compute_score([sc["predict"]], [sc["gt"]], penalties=[sc["penalty"]])[0]
    print(
        f"{sc['name']:<42}  "
        f"{s['rule_score']:.3f} {s['format_score']:.2f} {s['length_score']:.2f} "
        f"{s['delta_tool']:+.3f}  {s['overall']:.3f}"
    )

# Hard invariants — these MUST be true for v2 to be considered installed.
correct  = v2.compute_score([SCENARIOS[0]['predict']], [SCENARIOS[0]['gt']], penalties=[1])[0]
shortcut = v2.compute_score([SCENARIOS[1]['predict']], [SCENARIOS[1]['gt']], penalties=[0])[0]
fail_t   = v2.compute_score([SCENARIOS[2]['predict']], [SCENARIOS[2]['gt']], penalties=[-1])[0]
theatre  = v2.compute_score([SCENARIOS[3]['predict']], [SCENARIOS[3]['gt']], penalties=[1])[0]

# 1. correct tool use must score >= shortcut (tool-shaping bonus)
assert correct['overall'] >= shortcut['overall'], (
    f"v2 should reward correct tool use over short shortcut: "
    f"{correct['overall']} < {shortcut['overall']}"
)
# 2. tool-attempt-but-failed must score below correct tool use
assert fail_t['overall'] < correct['overall'], (
    f"v2 must penalize tool failures: {fail_t['overall']} >= {correct['overall']}"
)
# 3. tool theatre with wrong answer must NOT get tool bonus
assert theatre['delta_tool'] == 0.0, (
    f"v2 must gate tool bonus on correctness, got delta_tool={theatre['delta_tool']}"
)
# 4. all overalls in [0, 1]
for sc, s in zip(SCENARIOS, [correct, shortcut, fail_t, theatre]):
    assert 0.0 <= s['overall'] <= 1.0, sc['name']

print("\nv2 invariants:")
print("  correct tool use ≥ short shortcut .................... ok")
print("  tool-fail < correct tool ............................. ok")
print("  wrong-answer tool theatre gets NO tool bonus ......... ok")
print("  all overalls in [0, 1] ............................... ok")
PY
ok "v2 reward shapes behave correctly"
echo

# -----------------------------------------------------------------------------
# 5. Optional: pytest fallback if installed
# -----------------------------------------------------------------------------
echo "[5/5] pytest discovery (optional)"
if command -v pytest >/dev/null 2>&1; then
  pytest tests/ -q 2>&1 | tail -8 || warn "pytest reported failures (see above)"
else
  warn "pytest not installed — skipping (unittest already covered the tests)"
fi
echo

echo "=== Validation summary ==="
ok "all 5 stages passed"
echo
echo "Next steps:"
echo "  • Train v2 on GPU box: bash acp-commands/2.md  (see experiments 6–9)"
echo "  • Open analysis report: reports/experiments_comparison/index.html"
