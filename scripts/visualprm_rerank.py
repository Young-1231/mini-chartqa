#!/usr/bin/env python3
"""Mini ChartQA v3 · VisualPRM-8B BoN reranker (eval-only).

Inference-time best-of-N reranker using a Process Reward Model. Each
prompt's N rollouts are scored by a pluggable PRM backend; the highest
scoring rollout per prompt is emitted. Compared to the SCS reranker
(majority vote on the answer), VisualPRM looks at the *reasoning chain*
and is reported (arXiv 2503.10291) to add ~3 pp on Qwen2.5-VL-7B
ChartQA evals.

Backends (selected by ``--backend``):

  - ``mock``         deterministic stub for tests / smoke; scores
                     longer responses with FINAL ANSWER higher
  - ``visualprm``    real VisualPRM-8B via HuggingFace transformers
                     (large download; not run in CI)

The interface is intentionally narrow so a future backend (e.g. a
locally-trained PRM head) can plug in:

    class PRMBackend:
        def score(self, query: str, predict: str, image_path: str | None) -> float: ...

Usage::

    python3 scripts/visualprm_rerank.py \\
        --in rollouts.jsonl \\
        --out winners.jsonl \\
        --backend mock

The actual VisualPRM-8B backend is gated behind --backend visualprm and
loads the model lazily; it requires the HuggingFace weights to be present.
"""
from __future__ import annotations

import abc
import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional


# --------------------------------------------------------------------------- #
# Backend interface                                                           #
# --------------------------------------------------------------------------- #


class PRMBackend(abc.ABC):
    @abc.abstractmethod
    def score(self, query: str, predict: str, image_path: Optional[str]) -> float:
        """Return a scalar reward for (query, predict[, image]) — higher is better."""


class MockPRMBackend(PRMBackend):
    """Deterministic stub for tests and CI smoke.

    Heuristic that approximates a real PRM signal without any model load:
      base = number of distinct THOUGHT/ACTION steps detected
      + bonus  if FINAL ANSWER is present
      + bonus  if TERMINATE is present
      − penalty if the response is < 5 tokens (degenerate short answer)

    Deterministic in (predict,) so tests are reproducible.
    """

    _THOUGHT_RE = re.compile(r"\bTHOUGHT\s+\d+\s*:", re.IGNORECASE)
    _ACTION_RE = re.compile(r"\bACTION\s*0\s*:", re.IGNORECASE)
    _FINAL_RE = re.compile(r"\bFINAL\s+ANSWER\s*:", re.IGNORECASE)
    _TERM_RE = re.compile(r"\bTERMINATE\b", re.IGNORECASE)

    def score(self, query: str, predict: str, image_path: Optional[str]) -> float:
        del query, image_path  # mock ignores
        text = predict or ""
        thoughts = len(self._THOUGHT_RE.findall(text))
        actions = len(self._ACTION_RE.findall(text))
        score = float(thoughts + actions)
        if self._FINAL_RE.search(text):
            score += 1.0
        if self._TERM_RE.search(text):
            score += 0.5
        n_tokens = len(text.split())
        if n_tokens < 5:
            score -= 1.0
        return score


class VisualPRMBackend(PRMBackend):
    """Real VisualPRM-8B backend (lazy-loaded HuggingFace transformer).

    Only imports torch / transformers when first used so the rest of the
    script (and its tests) work without those deps installed. This class
    is a deliberate stub for the wiring; the actual scoring loop will be
    filled in when ``OpenGVLab/VisualPRM-8B`` is downloaded into the
    project's HF cache. Until then, it raises NotImplementedError so an
    accidental --backend visualprm in CI fails loudly.
    """

    def __init__(self, model_path: str):
        self.model_path = model_path
        self._model = None
        self._processor = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        # Imports deferred to first use to keep the script importable in
        # environments without torch / transformers installed.
        raise NotImplementedError(
            "VisualPRM-8B backend not yet wired up. To enable it: download "
            "OpenGVLab/VisualPRM-8B into the HF cache and implement "
            "_ensure_loaded + score in scripts/visualprm_rerank.py. The CLI "
            "interface and rerank logic are already complete; only the "
            "model-call body needs to be added."
        )

    def score(self, query: str, predict: str, image_path: Optional[str]) -> float:
        self._ensure_loaded()
        # Reachable only after _ensure_loaded() is implemented.
        raise NotImplementedError("VisualPRM scoring loop not implemented")


def make_backend(name: str, model_path: Optional[str] = None) -> PRMBackend:
    if name == "mock":
        return MockPRMBackend()
    if name == "visualprm":
        if not model_path:
            raise ValueError("--backend visualprm requires --model-path")
        return VisualPRMBackend(model_path)
    raise ValueError(f"unknown backend: {name!r} (choose: mock | visualprm)")


# --------------------------------------------------------------------------- #
# Reranking                                                                   #
# --------------------------------------------------------------------------- #


def rerank_one(rollouts: List[dict], backend: PRMBackend) -> dict:
    if not rollouts:
        raise ValueError("rerank_one called with empty rollouts list")

    scored = []
    for r in rollouts:
        s = backend.score(
            query=str(r.get("query", "")),
            predict=str(r.get("predict", "")),
            image_path=r.get("image_path"),
        )
        scored.append((s, int(r.get("rollout_idx", 0)), r))

    # Highest score wins; ties broken by lower rollout_idx for determinism
    scored.sort(key=lambda t: (-t[0], t[1]))
    best_score, _, best = scored[0]

    out = dict(best)
    out["prm_winner_score"] = best_score
    out["prm_total_candidates"] = len(rollouts)
    out["prm_score_min"] = min(s for s, _, _ in scored)
    out["prm_score_max"] = max(s for s, _, _ in scored)
    return out


def rerank_jsonl(
    in_path: Path,
    out_path: Path,
    backend: PRMBackend,
    group_key: str = "prompt_id",
) -> Dict[str, int]:
    by_prompt: Dict[str, List[dict]] = defaultdict(list)
    with open(in_path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as e:
                print(f"warn line {line_no}: skipping malformed json ({e})", file=sys.stderr)
                continue
            pid = row.get(group_key)
            if pid is None:
                print(f"warn line {line_no}: missing {group_key!r}", file=sys.stderr)
                continue
            by_prompt[str(pid)].append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_in = sum(len(v) for v in by_prompt.values())
    with open(out_path, "w", encoding="utf-8") as f:
        for pid, rollouts in by_prompt.items():
            winner = rerank_one(rollouts, backend)
            f.write(json.dumps(winner, ensure_ascii=False) + "\n")

    return {"prompts": len(by_prompt), "rollouts_in": n_in, "winners_out": len(by_prompt)}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--backend", default="mock", choices=("mock", "visualprm"))
    p.add_argument("--model-path", type=str,
                   help="HF model dir for --backend visualprm.")
    p.add_argument("--group-key", default="prompt_id")
    args = p.parse_args(argv)

    if not args.inp.exists():
        print(f"error: input not found: {args.inp}", file=sys.stderr)
        return 2

    backend = make_backend(args.backend, model_path=args.model_path)
    stats = rerank_jsonl(args.inp, args.out, backend, group_key=args.group_key)
    print(f"backend          : {args.backend}")
    print(f"prompts          : {stats['prompts']}")
    print(f"rollouts in      : {stats['rollouts_in']}")
    print(f"winners written  : {stats['winners_out']} → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
