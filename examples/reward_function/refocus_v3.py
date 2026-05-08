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
"""Mini ChartQA reward — v3 (Gated Reward Accumulation).

Drop-in replacement for ``refocus_v2.py``. The rule-score path is
byte-identical to v1/v2; only the shaping pipeline changes:

  overall = clamp(rule + gate * (delta_format + delta_tool), 0, 1)
  gate    = 1 if rule_score >= min_outcome_for_shaping else 0

This single multiplicative gate replaces v2's ``min_overall_for_tool_bonus``
(which only gated the tool term) and v2's ``length_floor`` shaping (now
dropped). See ``docs/v3_design.md`` for rationale.

Env vars (override defaults at run time):

    REFOCUS_V3_TOOL_BONUS                 default 0.10
    REFOCUS_V3_FORMAT_WEIGHT              default 0.05
    REFOCUS_V3_MIN_OUTCOME_FOR_SHAPING    default 0.5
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
    """Shaping weights for ChartQA + Qwen2.5-VL-3B; all gated on
    ``rule_score >= min_outcome_for_shaping``."""

    tool_bonus: float = 0.10           # paid when penalty == 1 AND gate is 1
    format_weight: float = 0.05        # max deduction; gated
    min_outcome_for_shaping: float = 0.5  # G-RA gate threshold


_env_float = _v2._env_float  # reuse v2 helper; identical semantics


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
) -> List[Dict[str, float]]:
    """Compute v3 reward scores for a batch.

    Compatible with both ``BatchRewardFunction`` (no queries / penalties) and
    ``LLMBatchRewardFunction`` (with both). Falls back to "did not use the
    tool" semantics when ``penalties`` is missing.
    """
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
    format_weight: float = 0.1,  # noqa: ARG001  EasyR1 yaml shim; v3 reads format weight from env/kwargs
) -> List[Dict[str, float]]:
    """``BatchRewardFunction`` entrypoint (no queries / penalties).

    EasyR1 will call this when ``REWARD_TYPE=batch``.
    """
    return compute_score(predicts, ground_truths, queries=None, penalties=None)


def compute_score_llm_batch(
    predicts: List[str],
    ground_truths: List[str],
    queries: List[str],
    penalties: List[float],
    *,
    format_weight: float = 0.1,  # noqa: ARG001  EasyR1 yaml shim
) -> List[Dict[str, float]]:
    """``LLMBatchRewardFunction`` entrypoint (with queries / penalties).

    Despite the name, v3 does NOT call any LLM — penalties are routed
    through the trainer's ``llm_batch`` reward manager so we can see the
    tool-call signal. The actual judge call lives in ``refocus_llm.py`` /
    ``refocus_judge_panel.py`` (v3 evaluation pipeline).
    """
    return compute_score(predicts, ground_truths, queries=queries, penalties=penalties)
