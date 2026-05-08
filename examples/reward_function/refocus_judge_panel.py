# Copyright 2024 Bytedance Ltd.
#
# Licensed under the Apache License, Version 2.0
"""Mini ChartQA v3 · 3-layer evaluation cascade.

Replaces the single LLM judge in ``refocus_llm.py`` with a defense-in-depth
pipeline that mitigates the numeric / scoring biases documented in
*Justice or Prejudice* (https://llm-judge-bias.github.io/) and *Scoring
Bias in LLMs* (arXiv 2506.22316):

  Layer 1 — rule scorer (refocus_v1, exact / partial match)
    rule == 1.0                         →  done, accuracy = 1
  Layer 2 — numeric tolerance fallback (default ±5%)
    both numeric AND |pred-gt|/max(|gt|,1) ≤ tol  →  done, accuracy = 1
  Layer 3 — judge panel (M judges, majority vote)
    ≥ ceil(M/2) YES                    →  done, accuracy = 1
    otherwise                           →  accuracy = 0

Compared to the v1 ``refocus_llm.compute_score`` baseline:
  - Layer 1 catches everything rule already gets right (no judge calls).
  - Layer 2 absorbs the "12.4 vs 12.5" near-miss class that judges
    handle inconsistently due to anchoring/scoring bias.
  - Layer 3 reduces single-judge variance via majority vote.

Drop-in for verl's ``llm_batch`` reward manager. Same signature as
``refocus_llm.compute_score``. Selected via launch command::

    REWARD_TYPE=llm_batch
    REWARD_FUNCTION=./examples/reward_function/refocus_judge_panel.py:compute_score

Env vars (all optional):

    REFOCUS_NUMERIC_TOL          default 0.05         (Layer 2 tolerance)
    JUDGE_PANEL_MODELS           default deepseek-v3.2  (comma-separated)
    JUDGE_PANEL_MIN_VOTES        default ceil(M/2)
    JUDGE_OPENROUTER_API_KEY     reused from refocus_llm
    JUDGE_OPENROUTER_BASE_URL    reused from refocus_llm
"""
from __future__ import annotations

import asyncio
import math
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

# verl loads reward fns by file path under module name "custom_reward_fn",
# so relative imports won't work. Add this dir to sys.path and import siblings.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import refocus as _v1                # noqa: E402  Layer 1 + numeric helpers
import refocus_llm as _llm           # noqa: E402  HTTP / judge plumbing


_NUMERIC_RE = re.compile(
    r"([-+]?)\s*[$€£¥]?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)\s*%?"
)


def _to_float(text: str) -> Optional[float]:
    """Best-effort numeric coercion (handles signs, $, %, thousands sep)."""
    if text is None:
        return None
    m = _NUMERIC_RE.search(str(text))
    if not m:
        return None
    sign = m.group(1) or ""
    raw = sign + m.group(2).replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return None


_TOL_EPSILON = 1e-9


def _within_tolerance(pred: str, gt: str, tol: float) -> bool:
    """Layer 2: both pred and gt numeric AND relative diff ≤ tol.

    The +epsilon absorbs binary-float boundary cases like 0.05 + 0.05*1e-15."""
    p = _to_float(pred)
    g = _to_float(gt)
    if p is None or g is None:
        return False
    denom = max(abs(g), 1.0)
    return abs(p - g) / denom <= tol + _TOL_EPSILON


def _parse_panel_models() -> List[str]:
    raw = os.environ.get("JUDGE_PANEL_MODELS", "").strip()
    if not raw:
        # Default: single deepseek judge, identical to refocus_llm baseline.
        return [os.environ.get("JUDGE_OPENROUTER_MODEL", "deepseek-v3.2").strip()]
    return [m.strip() for m in raw.split(",") if m.strip()]


def _min_votes(panel_size: int) -> int:
    raw = os.environ.get("JUDGE_PANEL_MIN_VOTES", "").strip()
    if raw:
        try:
            return max(1, min(panel_size, int(raw)))
        except ValueError:
            pass
    return math.ceil(panel_size / 2)  # simple majority


async def _run_panel_async(prompts: List[str], models: List[str]) -> List[List[bool]]:
    """For each prompt, call every model once in parallel; return per-model YES/NO."""
    if not prompts or not models:
        return [[False] * len(models) for _ in prompts]
    import aiohttp  # local import: tests stub _run_panel and don't need aiohttp

    base_config = dict(_llm._build_runtime_config())
    semaphore = asyncio.Semaphore(_llm.CONCURRENCY)
    timeout = aiohttp.ClientTimeout(
        total=_llm.REQUEST_TIMEOUT_SEC, connect=_llm.CONNECT_TIMEOUT_SEC
    )
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = []
        index_map: List[Tuple[int, int]] = []  # (prompt_idx, model_idx)
        for pi, prompt in enumerate(prompts):
            for mi, model in enumerate(models):
                tasks.append(
                    _llm.fetch(
                        session,
                        prompt,
                        semaphore,
                        str(base_config["url"]),
                        headers=base_config.get("headers"),
                        openrouter_model=model,
                        temperature=float(base_config["temperature"]),
                        max_tokens=int(base_config["max_tokens"]),
                    )
                )
                index_map.append((pi, mi))
        results = await asyncio.gather(*tasks, return_exceptions=True)

    votes: List[List[bool]] = [[False] * len(models) for _ in prompts]
    for (pi, mi), res in zip(index_map, results):
        if isinstance(res, BaseException):
            continue
        text = res.get("text", [""])[0] if isinstance(res, dict) else ""
        votes[pi][mi] = _llm.extract_result(text)
    return votes


def _run_panel(prompts: List[str], models: List[str]) -> List[List[bool]]:
    """Synchronous wrapper around the async panel runner; tests monkey-patch
    this to inject deterministic votes without touching the network."""
    return asyncio.run(_run_panel_async(prompts, models))


def compute_score(
    predicts: List[str],
    ground_truths: List[str],
    queries: List[str],
    penalties: List[str],
    format_weight: float = 0.1,  # noqa: ARG001  EasyR1 yaml shim, unused
) -> List[Dict[str, float]]:
    """3-layer cascade: rule → numeric tolerance → judge panel.

    The output dict has the same keys as ``refocus_llm.compute_score`` plus
    ``layer`` ∈ {"rule", "numeric_tol", "judge_panel"} for diagnostics.
    """
    n = len(predicts)
    tol = float(os.environ.get("REFOCUS_NUMERIC_TOL", "0.05"))
    scores: List[Dict[str, float]] = [{"overall": 0.0, "accuracy": 0.0, "layer": "judge_panel"} for _ in range(n)]

    # Layer 1: rule scorer first — covers every prompt cheaply.
    rule_results = _v1.compute_score(predicts, ground_truths)
    pending: List[int] = []
    for i, r in enumerate(rule_results):
        if r["overall"] >= 1.0:
            scores[i] = {"overall": 1.0, "accuracy": 1.0, "layer": "rule"}
            continue
        # Layer 2: numeric tolerance for the still-failing samples.
        pred_ans = _llm.extract_final_answer(predicts[i])
        if pred_ans and _within_tolerance(pred_ans, str(ground_truths[i]), tol):
            scores[i] = {"overall": 1.0, "accuracy": 1.0, "layer": "numeric_tol"}
            continue
        pending.append(i)

    if not pending:
        return scores

    # Layer 3: build judge prompts only for the still-pending samples.
    panel_models = _parse_panel_models()
    min_votes = _min_votes(len(panel_models))

    judge_prompts_path = "./judge/judge_prompt.txt"
    if not os.path.exists(judge_prompts_path):
        # Without the prompt template we cannot call judges — return rule outputs
        # for the pending samples (overall = partial rule score, accuracy = 0).
        for i in pending:
            scores[i] = {
                "overall": float(rule_results[i].get("overall", 0.0)),
                "accuracy": 0.0,
                "layer": "rule",
            }
        return scores

    with open(judge_prompts_path, "r", encoding="utf-8") as fh:
        judge_template = fh.read()

    judge_prompts: List[str] = []
    judge_targets: List[int] = []  # indices into the original `predicts` list
    for i in pending:
        ans = _llm.extract_final_answer(predicts[i])
        if not ans:
            # Empty answer: judges can't help; leave at 0.
            continue
        prompt = (
            judge_template
            .replace("<question>", queries[i])
            .replace("<gt>", ground_truths[i])
            .replace("<answer>", ans)
        )
        judge_prompts.append(prompt)
        judge_targets.append(i)

    if not judge_prompts:
        return scores

    votes = _run_panel(judge_prompts, panel_models)
    for target_idx, panel_votes in zip(judge_targets, votes):
        n_yes = sum(1 for v in panel_votes if v)
        if n_yes >= min_votes:
            scores[target_idx] = {
                "overall": 1.0,
                "accuracy": 1.0,
                "layer": "judge_panel",
                "judge_votes": float(n_yes),
                "judge_panel_size": float(len(panel_votes)),
            }
        else:
            scores[target_idx] = {
                "overall": 0.0,
                "accuracy": 0.0,
                "layer": "judge_panel",
                "judge_votes": float(n_yes),
                "judge_panel_size": float(len(panel_votes)),
            }

    # log only the panel calls (not Layer 1/2 short-circuits)
    _llm._append_judge_log(judge_prompts, [
        {"text": ["|YES|" if any(v) else "|NO|"]} for v in votes
    ])
    return scores
