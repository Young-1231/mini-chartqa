# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Mini ChartQA reward — v3.

v3 builds directly on ``refocus_v2.py`` and applies two findings from the
2025-2026 RLVR / visual-tool-RL literature, distilled in
``docs/v3_design.md``:

1. **Gated Reward Accumulation (G-RA).** v2 paid the ``tool_shaping`` bonus
   whenever ``penalty == 1 AND rule_score >= 0.5``. The v2 results show this
   was too lax: ``tool_call_ratio`` ended at 0.769 vs the doc target 0.78,
   essentially identical to v1's 0.768. v3 instead pays *every* shaping term
   only when the outcome reward already fires (``rule_score >= 0.5``). This
   removes the "tool theatre" risk that VTool-R1 (ICLR'26, arXiv 2505.19255)
   warned against, while still letting the model learn parseable tool calls.
   With the gating in place we can also raise the tool weight from 0.05 to
   0.10 without re-introducing reward hacking.

2. **Drop ``length_floor`` shaping.** The 2026 reward-hacking literature is
   converging on the rule that any shaping term *without a verifier* is a
   reward-hacking attractor (cf. *Verifiable Composite Rewards*, arXiv
   2509.15557). v2's length floor (≤ 5% deduction when no-tool reply was
   under 20 tokens) hit only 16/20 tok at end of training and didn't change
   accuracy meaningfully — there's no clear win to keep paying for it. v3
   removes the term entirely. The ``length_score`` field is still emitted
   in the diagnostic dict so the SwanLab dashboard / extract_metrics.py
   keep working; it is always 1.0 in v3.

We also drop ``tool_failure_discount`` because, with G-RA gating, a wrong
answer + failed-tool case never enters the bonus path — there's no need to
also subtract from a sample whose shaping contribution is already 0. This
makes the v3 reward simpler and easier to reason about.

The ``min_outcome_for_shaping`` knob (default 0.5) is the single G-RA
gating threshold and replaces v2's ``min_overall_for_tool_bonus`` (which
only gated the tool term). All shaping in v3 — currently just ``format``
and ``tool`` — flows through this gate.

Public API:

    compute_score(predicts, gts, queries, penalties,
                  tool_bonus=0.10,
                  format_weight=0.05,
                  min_outcome_for_shaping=0.5)

Env vars (override defaults at run time, parsed by ``train.sh``):

    REFOCUS_V3_TOOL_BONUS                 default 0.10
    REFOCUS_V3_FORMAT_WEIGHT              default 0.05
    REFOCUS_V3_MIN_OUTCOME_FOR_SHAPING    default 0.5

References (open-source / arXiv):
- Dr.GRPO (length-bias fix)        https://arxiv.org/html/2503.06639v1
- DAPO (clip-higher)               https://arxiv.org/abs/2503.14476
- VTool-R1 (visual tool RL)        https://arxiv.org/abs/2505.19255
- Verifiable Composite Rewards     https://www.arxiv.org/pdf/2509.15557
- Self-Consistency Sampling MLLM   https://arxiv.org/html/2511.10648
- VisualPRM-8B                     https://arxiv.org/abs/2503.10291
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

# verl loads reward functions via ``importlib.util.spec_from_file_location``
# (verl/workers/reward/function.py:55), so this file is imported as the
# top-level module "custom_reward_fn" — relative package imports won't work.
# We add the file's own directory to sys.path and import refocus_v2 by name.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

# Reuse all the answer-extraction / rule-scoring primitives from v2 so that
# v3's rule_score is byte-identical to v2's (and to v1's). Only the
# shaping changes.
import refocus_v2 as _v2  # type: ignore  # noqa: E402

rule_overall = _v2.rule_overall
extract_final_answer = _v2.extract_final_answer
_format_score = _v2._format_score
_tool_used = _v2._tool_used


@dataclass(frozen=True)
class ShapingConfigV3:
    """Defaults tuned for ChartQA + Qwen2.5-VL-3B on Dr.GRPO with rollout_n=5.

    All shaping terms are gated on ``rule_score >= min_outcome_for_shaping``.
    """

    tool_bonus: float = 0.10
    """Reward bump (capped at this value) when the response uses the tool
    legally (``penalty == 1``) AND ``rule_score >= min_outcome_for_shaping``.
    Set to 0 to disable tool shaping. Doubled from v2's 0.05 because G-RA
    gating eliminates the "tool theatre" failure mode."""

    format_weight: float = 0.05
    """Maximum deduction when ``FINAL ANSWER:`` / ``TERMINATE`` are missing,
    AND ``rule_score >= min_outcome_for_shaping``. v2 saw delta_format
    decay 36× (-0.037 → -0.001), so the soft-format signal works."""

    min_outcome_for_shaping: float = 0.5
    """G-RA gating threshold. ALL shaping (format + tool) is multiplied by
    ``1[rule_score >= this]`` so wrong answers can never accidentally be
    paid for tool-theatre or format compliance. Lower this if you want to
    let the model still get format credit on partially-right answers."""


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def load_shaping_from_env() -> ShapingConfigV3:
    return ShapingConfigV3(
        tool_bonus=_env_float("REFOCUS_V3_TOOL_BONUS", ShapingConfigV3.tool_bonus),
        format_weight=_env_float(
            "REFOCUS_V3_FORMAT_WEIGHT", ShapingConfigV3.format_weight
        ),
        min_outcome_for_shaping=_env_float(
            "REFOCUS_V3_MIN_OUTCOME_FOR_SHAPING",
            ShapingConfigV3.min_outcome_for_shaping,
        ),
    )


def _score_one(
    predict: str,
    ground_truth: str,
    penalty: float,
    cfg: ShapingConfigV3,
) -> Dict[str, float]:
    """Compute one (rule + G-RA-gated shaping) score with diagnostic dict.

    Output dict keys are deliberately a strict superset of v2's so SwanLab
    dashboards and extract_metrics.py keep working without changes.
    ``length_score`` and ``delta_length`` are kept for that reason but are
    always 1.0 / 0.0 — v3 has no length shaping.
    """
    rule = rule_overall(predict, ground_truth)
    fmt = _format_score(predict)
    used_tool = _tool_used(predict, penalty)

    try:
        p = int(penalty)
    except (TypeError, ValueError):
        p = 0

    # G-RA gate: 1 when outcome reward already fires, else 0. ALL shaping
    # flows through this single multiplier — that's the whole v3 thesis.
    gate = 1.0 if rule >= cfg.min_outcome_for_shaping else 0.0

    delta_format = gate * (-cfg.format_weight * (1.0 - fmt))
    delta_tool = 0.0
    if p == 1:
        # tool was legally executed; reward only when rule already fires
        delta_tool = gate * (+cfg.tool_bonus)
    # Note: no separate -tool_failure_discount in v3. With G-RA, wrong
    # answers can never be paid for tool theatre regardless of penalty.

    overall = max(0.0, min(1.0, rule + delta_format + delta_tool))

    return {
        "overall": overall,
        "accuracy": 1.0 if rule >= 1.0 else 0.0,
        "partial": rule,
        "rule_score": rule,
        "format_score": fmt,
        "length_score": 1.0,        # v3: no length shaping; kept for dashboard back-compat
        "tool_used": 1.0 if used_tool else 0.0,
        "tool_success": 1.0 if p == 1 else 0.0,
        "delta_format": delta_format,
        "delta_length": 0.0,        # v3: always 0; kept for dashboard back-compat
        "delta_tool": delta_tool,
        "shaping_gate": gate,       # v3-new: 1 if rule >= threshold else 0
    }


def compute_score(
    predicts: List[str],
    ground_truths: List[str],
    queries: Optional[List[str]] = None,
    penalties: Optional[List[float]] = None,
    *,
    tool_bonus: Optional[float] = None,
    format_weight: Optional[float] = None,
    min_outcome_for_shaping: Optional[float] = None,
    format_weight_legacy: float = 0.1,  # ignored; kept for kwargs compat with EasyR1
) -> List[Dict[str, float]]:
    """Compute v3 reward scores for a batch.

    Compatible with both ``BatchRewardFunction`` (no queries / penalties) and
    ``LLMBatchRewardFunction`` (with both). Falls back to "did not use the
    tool" semantics when ``penalties`` is missing.
    """
    del format_weight_legacy  # back-compat shim; intentionally ignored.

    base = load_shaping_from_env()
    cfg = ShapingConfigV3(
        tool_bonus=tool_bonus if tool_bonus is not None else base.tool_bonus,
        format_weight=format_weight if format_weight is not None else base.format_weight,
        min_outcome_for_shaping=min_outcome_for_shaping
        if min_outcome_for_shaping is not None
        else base.min_outcome_for_shaping,
    )

    n = len(predicts)
    if penalties is None:
        penalties = [0.0] * n
    if queries is None:
        queries = [""] * n
    if not (len(ground_truths) == n == len(penalties)):
        raise ValueError(
            f"compute_score: length mismatch predicts={n} gts={len(ground_truths)} "
            f"penalties={len(penalties)}"
        )

    return [_score_one(p, g, pen, cfg) for p, g, pen in zip(predicts, ground_truths, penalties)]


def compute_score_batch(
    predicts: List[str],
    ground_truths: List[str],
    *,
    format_weight: float = 0.1,
) -> List[Dict[str, float]]:
    """``BatchRewardFunction`` entrypoint (no queries / penalties).

    EasyR1 will call this when ``REWARD_TYPE=batch``.
    """
    return compute_score(
        predicts,
        ground_truths,
        queries=None,
        penalties=None,
        format_weight_legacy=format_weight,
    )


def compute_score_llm_batch(
    predicts: List[str],
    ground_truths: List[str],
    queries: List[str],
    penalties: List[float],
    *,
    format_weight: float = 0.1,
) -> List[Dict[str, float]]:
    """``LLMBatchRewardFunction`` entrypoint (with queries / penalties).

    Despite the name, v3 does NOT call any LLM — penalties are routed
    through the trainer's ``llm_batch`` reward manager so we can see the
    tool-call signal. The actual judge call lives in ``refocus_llm.py`` /
    ``refocus_judge_panel.py`` (v3 evaluation pipeline).
    """
    return compute_score(
        predicts,
        ground_truths,
        queries=queries,
        penalties=penalties,
        format_weight_legacy=format_weight,
    )
