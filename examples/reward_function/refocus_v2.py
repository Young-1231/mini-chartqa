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
"""Mini ChartQA reward — v2.

This module is a drop-in replacement for ``refocus.py`` and ``refocus_llm.py``
that closes three reward-hacking shortcuts visible in v1 experiments 1–5:

1. **Short-answer shortcut.** Under v1 ``rule`` reward, the no-tool baseline
   collapsed ``response_length/mean`` from 33 → 11 tokens because predicting a
   single number is enough to satisfy the relative-similarity score. v2 adds a
   small length floor below which a tiny penalty is subtracted, only when the
   model did NOT use the tool — so legitimate "no-tool needed" answers are not
   punished, but shortcut-style 1-token outputs are.
2. **Tool-call decay.** Both v1 tool experiments saw ``tool_call_ratio`` drift
   downward (rule 0.82 → 0.77, judge 0.82 → 0.67). v1 reward gave no signal at
   all about tool usage, so the optimizer naturally drifted to "skip the tool".
   v2 adds a small **tool-shaping** bonus when ``penalty == 1`` (tool attempted
   AND legally executed), and a small **tool-failure** discount when
   ``penalty == -1`` (tool attempted but raised). It does NOT subsidize tool
   use when the answer is already wrong — the bonus is gated on partial
   correctness.
3. **Format drift.** v1 reward read ``FINAL ANSWER:`` but did not require
   ``TERMINATE`` or the ``ACTION 0`` tag for tool answers. v2 adds an explicit
   format-compliance signal that subtracts a small amount when the response is
   missing the required structural cues.

The v2 reward stays inside the [0, 1] interval (hard clamp) so it remains
interpretable and so the GRPO advantage normalization still behaves well.
Every shaping component can be turned off independently via kwargs:

    compute_score(predicts, gts, queries, penalties,
                  tool_shaping=0.05,
                  length_floor_tokens=20,
                  length_floor_weight=0.05,
                  format_weight=0.05)

References (open-source / arXiv):
- DeepSeekMath GRPO          https://arxiv.org/abs/2402.03300
- DAPO (clip-higher, dynamic sampling, overlong penalty)
                             https://arxiv.org/abs/2503.14476
- ReFocus visual editing CoT https://zeyofu.github.io/ReFocus/
- VTool-R1 (visual tool RL)  https://arxiv.org/abs/2505.19255
- verl                       https://github.com/volcengine/verl
- EasyR1                     https://github.com/hiyouga/EasyR1
- TRL reward shaping notes   https://github.com/huggingface/trl
"""

from __future__ import annotations

import os
import re
import string
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

# --------------------------------------------------------------------------- #
# 1. Answer extraction & rule-based scoring (back-compat with refocus.py)     #
# --------------------------------------------------------------------------- #

FINAL_ANSWER_RE = re.compile(
    r"FINAL\s+ANSWER\s*:\s*(.*?)(?=(?:\s+TERMINATE\b)|(?:\n[A-Z][A-Z _-]{0,30}:)|\Z)",
    re.IGNORECASE | re.DOTALL,
)
NUMERIC_RE = re.compile(
    r"^\s*[-+]?\s*(?:[$€£¥]\s*)?((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)\s*%?\s*$"
)
ACTION_RE = re.compile(r"\bACTION\s*0\s*:", re.IGNORECASE)
TERMINATE_RE = re.compile(r"\bTERMINATE\b", re.IGNORECASE)
THINK_RE = re.compile(r"\bTHOUGHT\s+\d+\s*:", re.IGNORECASE)


def normalize_text(value: str) -> str:
    value = str(value or "").strip().lower()
    value = re.sub(r"\s+", " ", value)
    return value.strip(string.whitespace + string.punctuation + "，。；：！？、")


def extract_final_answer(predict: str) -> str:
    """Pull the last ``FINAL ANSWER: ...`` segment from the model output.

    Identical semantics to :func:`refocus.extract_final_answer` so v2 numbers
    are directly comparable to v1.
    """
    matches = FINAL_ANSWER_RE.findall(predict or "")
    if not matches:
        return ""
    answer = matches[-1].strip()
    answer = re.sub(r"\s+", " ", answer)
    return answer.strip(" \t\r\n.。")


def split_answers(answer: str, separator: str = "||") -> List[str]:
    seen = set()
    out: List[str] = []
    for part in str(answer or "").split(separator):
        norm = normalize_text(part)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        out.append(part.strip())
    return out


def parse_number(value: str) -> Optional[float]:
    value = str(value or "").strip()
    m = NUMERIC_RE.match(value)
    if not m:
        return None
    return float(m.group(1).replace(",", ""))


def _similarity(a: float, b: float) -> float:
    if a == b:
        return 1.0
    denom = max(abs(a), abs(b))
    if denom == 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - (abs(a - b) / denom)))


def answer_similarity(answer: str, ground_truth: str) -> float:
    a, b = parse_number(answer), parse_number(ground_truth)
    if a is not None and b is not None:
        return _similarity(a, b)
    return 1.0 if normalize_text(answer) == normalize_text(ground_truth) else 0.0


def match_answer_set(answers: Sequence[str], ground_truths: Sequence[str]) -> float:
    if not ground_truths or not answers:
        return 0.0
    pairs = [
        (answer_similarity(a, g), ai, gi)
        for ai, a in enumerate(answers)
        for gi, g in enumerate(ground_truths)
    ]
    used_a, used_g, score = set(), set(), 0.0
    for v, ai, gi in sorted(pairs, reverse=True):
        if v <= 0:
            break
        if ai in used_a or gi in used_g:
            continue
        used_a.add(ai)
        used_g.add(gi)
        score += v
    return max(0.0, min(1.0, score / len(ground_truths)))


def rule_overall(predict: str, ground_truth: str) -> float:
    """Rule-based [0, 1] match, identical to v1 ``refocus.compute_score``."""
    answers = split_answers(extract_final_answer(predict))
    gts = split_answers(ground_truth, separator="|||")
    return match_answer_set(answers, gts)


# --------------------------------------------------------------------------- #
# 2. v2 shaping signals                                                       #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ShapingConfig:
    """Defaults tuned for ChartQA + Qwen2.5-VL-3B on GRPO with rollout_n=5.

    All fields are floats / ints and can be overridden by env vars
    ``REFOCUS_V2_*`` or as kwargs to :func:`compute_score`.
    """

    tool_shaping: float = 0.05
    """Reward bump (capped at this value) when the response uses the tool
    legally (``penalty == 1``) AND the rule answer is at least partially right.
    Set to 0 to disable tool shaping (then v2 ≈ v1)."""

    tool_failure_discount: float = 0.05
    """How much we discount the rule score when the model attempted the tool
    but it raised (``penalty == -1``). Encourages the model to write
    syntactically valid tool calls."""

    length_floor_tokens: int = 20
    """Roughly the 'fewer than this many whitespace-tokens' threshold below
    which we deduct a small penalty *only* if the response did not use the
    tool. 20 is calibrated against the no-tool collapse from 33 → 11 tokens
    seen in experiment 3."""

    length_floor_weight: float = 0.05
    """Maximum deduction (in [0, 1]) when the response is too short.
    Linearly interpolated between 0 (at threshold) and this value (at 0
    tokens)."""

    format_weight: float = 0.05
    """Maximum deduction when ``FINAL ANSWER:`` / ``TERMINATE`` are missing.
    Soft signal, not a hard 0 like format_reward in DeepSeekMath."""

    min_overall_for_tool_bonus: float = 0.5
    """Tool-shaping only activates when the rule score already shows the
    answer is at least half right. This prevents the model from being
    rewarded for "make a syntactically valid tool call and then guess"."""


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def load_shaping_from_env() -> ShapingConfig:
    return ShapingConfig(
        tool_shaping=_env_float("REFOCUS_V2_TOOL_SHAPING", ShapingConfig.tool_shaping),
        tool_failure_discount=_env_float(
            "REFOCUS_V2_TOOL_FAILURE_DISCOUNT", ShapingConfig.tool_failure_discount
        ),
        length_floor_tokens=_env_int(
            "REFOCUS_V2_LENGTH_FLOOR_TOKENS", ShapingConfig.length_floor_tokens
        ),
        length_floor_weight=_env_float(
            "REFOCUS_V2_LENGTH_FLOOR_WEIGHT", ShapingConfig.length_floor_weight
        ),
        format_weight=_env_float("REFOCUS_V2_FORMAT_WEIGHT", ShapingConfig.format_weight),
        min_overall_for_tool_bonus=_env_float(
            "REFOCUS_V2_TOOL_BONUS_MIN_OVERALL", ShapingConfig.min_overall_for_tool_bonus
        ),
    )


def _format_score(predict: str) -> float:
    """1.0 if both ``FINAL ANSWER:`` and ``TERMINATE`` are present, else 0.0.

    We grade on simple structural cues, not regex full-matches, because the
    base prompt only enforces structure loosely and we don't want to cliff
    fight the language model.
    """
    has_final = bool(extract_final_answer(predict))
    has_term = bool(TERMINATE_RE.search(predict or ""))
    return 1.0 if (has_final and has_term) else 0.0


def _length_score(predict: str, used_tool: bool, floor_tokens: int) -> float:
    """1.0 (no penalty) if (tool used) OR (response is reasonably long).

    Returns a fractional score in [0, 1] that linearly interpolates from
    0 (empty response) to 1 (response ≥ floor). Only applied when the model
    did not use a tool — we don't want to push genuine "answer is obvious from
    image" cases away from short answers.
    """
    if used_tool:
        return 1.0
    n_tokens = len(re.findall(r"\S+", predict or ""))
    if floor_tokens <= 0 or n_tokens >= floor_tokens:
        return 1.0
    return max(0.0, n_tokens / float(floor_tokens))


def _tool_used(predict: str, penalty: float) -> bool:
    """True if the trainer thinks the model used a tool (``penalty == 1`` =
    legal call, ``penalty == -1`` = attempted but raised) OR if we can see
    an ``ACTION 0:`` block ourselves."""
    try:
        if int(penalty) in (1, -1):
            return True
    except (TypeError, ValueError):
        pass
    return bool(ACTION_RE.search(predict or ""))


# --------------------------------------------------------------------------- #
# 3. compute_score entrypoints (BatchRewardFunction + LLMBatchRewardFunction) #
# --------------------------------------------------------------------------- #


def _score_one(
    predict: str,
    ground_truth: str,
    penalty: float,
    cfg: ShapingConfig,
) -> Dict[str, float]:
    """Compute one (rule + shaping) score with full diagnostic dict.

    The dict is logged into SwanLab as ``critic/score/...`` and
    ``reward/...``, so all keys are stable across versions.
    """
    rule = rule_overall(predict, ground_truth)
    fmt = _format_score(predict)
    used_tool = _tool_used(predict, penalty)
    length = _length_score(predict, used_tool, cfg.length_floor_tokens)

    # Shaping deltas — each one bounded to its weight.
    delta_format = -cfg.format_weight * (1.0 - fmt)
    delta_length = -cfg.length_floor_weight * (1.0 - length)
    delta_tool = 0.0
    try:
        p = int(penalty)
    except (TypeError, ValueError):
        p = 0
    if p == 1 and rule >= cfg.min_overall_for_tool_bonus:
        delta_tool = +cfg.tool_shaping
    elif p == -1:
        delta_tool = -cfg.tool_failure_discount

    overall = max(0.0, min(1.0, rule + delta_format + delta_length + delta_tool))
    return {
        "overall": overall,
        "accuracy": 1.0 if rule >= 1.0 else 0.0,
        "partial": rule,
        "rule_score": rule,
        "format_score": fmt,
        "length_score": length,
        "tool_used": 1.0 if used_tool else 0.0,
        "tool_success": 1.0 if p == 1 else 0.0,
        "delta_format": delta_format,
        "delta_length": delta_length,
        "delta_tool": delta_tool,
    }


def compute_score(
    predicts: List[str],
    ground_truths: List[str],
    queries: Optional[List[str]] = None,
    penalties: Optional[List[float]] = None,
    *,
    tool_shaping: Optional[float] = None,
    tool_failure_discount: Optional[float] = None,
    length_floor_tokens: Optional[int] = None,
    length_floor_weight: Optional[float] = None,
    format_weight: Optional[float] = None,
    min_overall_for_tool_bonus: Optional[float] = None,
    format_weight_legacy: float = 0.1,  # for ``compute_score(predicts, gts, format_weight=...)`` callers
) -> List[Dict[str, float]]:
    """Compute v2 reward scores for a batch.

    Compatible with both ``BatchRewardFunction`` (no queries / penalties) and
    ``LLMBatchRewardFunction`` (with both). The function never raises on
    missing ``queries`` / ``penalties`` — it just falls back to "the model did
    not use the tool" semantics.

    The ``format_weight_legacy`` keyword is kept so EasyR1's
    ``RewardConfig.reward_function_kwargs={"format_weight": 0.1}`` setup keeps
    working without changes; it is unused here (v2 uses the more granular
    ``format_weight`` shaping signal).
    """
    del format_weight_legacy  # back-compat shim; intentionally ignored.

    base = load_shaping_from_env()
    cfg = ShapingConfig(
        tool_shaping=tool_shaping if tool_shaping is not None else base.tool_shaping,
        tool_failure_discount=tool_failure_discount
        if tool_failure_discount is not None
        else base.tool_failure_discount,
        length_floor_tokens=length_floor_tokens
        if length_floor_tokens is not None
        else base.length_floor_tokens,
        length_floor_weight=length_floor_weight
        if length_floor_weight is not None
        else base.length_floor_weight,
        format_weight=format_weight if format_weight is not None else base.format_weight,
        min_overall_for_tool_bonus=min_overall_for_tool_bonus
        if min_overall_for_tool_bonus is not None
        else base.min_overall_for_tool_bonus,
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

    EasyR1 will call this when ``REWARD_TYPE=batch``. Internally it just
    forwards to :func:`compute_score`.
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

    Even though the function name says "llm", v2 does NOT call any LLM — the
    judge call is left to ``refocus_llm.py``. The "llm_batch" reward type is
    chosen here only because EasyR1 routes ``queries`` / ``penalties`` through
    that manager class, which lets v2 see the trainer's tool-call signal.
    """
    return compute_score(
        predicts,
        ground_truths,
        queries=queries,
        penalties=penalties,
        format_weight_legacy=format_weight,
    )
