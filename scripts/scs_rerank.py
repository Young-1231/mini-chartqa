#!/usr/bin/env python3
"""Mini ChartQA v3 · self-consistency sampling (SCS) reranker.

Post-processes a jsonl of N rollouts per prompt (typically N=8) and emits
one rollout per prompt by **majority vote on the extracted FINAL ANSWER**.
This is the cheap inference-time gain documented in arXiv 2511.10648; on
ChartQA-class outcome-RL settings it is reported to add ~5–7 pp over a
single sample with no training change.

Input jsonl shape (one line per rollout)::

    {"prompt_id": "...", "predict": "<full model output>", "ground_truth": "12.5",
     "query": "...", "penalty": 0, "rollout_idx": 0}

Output jsonl shape (one line per prompt, the winning rollout passed through)::

    {"prompt_id": "...", "predict": "<winner output>", "ground_truth": "12.5",
     ..., "scs_winner_votes": 5, "scs_total_votes": 8, "scs_canonical_answer": "12.5"}

Usage::

    python3 scripts/scs_rerank.py --in rollouts.jsonl --out winners.jsonl

Tie-breaking: when two answers tie on votes, prefer the one with the
highest mean rule_score across its supporting rollouts. If the rule
scorer is unavailable (e.g. running on a CPU container without
``examples/reward_function/refocus.py`` importable), tie-break by lowest
rollout_idx for determinism.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "examples", "reward_function"))

try:
    import refocus as _v1  # type: ignore  # noqa: E402
except ImportError:
    _v1 = None


def canonicalize_answer(predict: str) -> str:
    """Extract a canonical FINAL ANSWER and normalize for vote-key comparison.

    Numeric answers are coerced to a normalized float string so that
    "12.5", "12.50", "$12.5" collide on the same vote key. Text answers
    are lowercased + whitespace-collapsed.
    """
    if _v1 is None:
        # Without the rule helpers, just return a stripped version
        return (predict or "").strip().lower()

    answer = _v1.extract_final_answer(predict)
    if not answer:
        return ""

    # Try numeric coercion via v1's normalize_value (handles $ , %)
    try:
        from refocus import NUMERIC_RE  # type: ignore
        m = NUMERIC_RE.match(answer)
        if m:
            num_str = m.group(1).replace(",", "")
            return f"num:{float(num_str):.6g}"
    except (ImportError, AttributeError, ValueError):
        pass

    # Text: lowercase + collapse whitespace
    return "txt:" + " ".join(answer.lower().split())


def _rule_score(predict: str, gt: str) -> float:
    """Per-rollout rule_score for tie-breaking. Returns 0 if v1 unavailable."""
    if _v1 is None:
        return 0.0
    try:
        return float(_v1.compute_score([predict], [gt])[0]["overall"])
    except Exception:
        return 0.0


def rerank_one(rollouts: List[dict]) -> dict:
    """Pick the SCS winner from a list of rollouts for the same prompt."""
    if not rollouts:
        raise ValueError("rerank_one called with empty rollouts list")
    if len(rollouts) == 1:
        winner = dict(rollouts[0])
        winner["scs_winner_votes"] = 1
        winner["scs_total_votes"] = 1
        winner["scs_canonical_answer"] = canonicalize_answer(winner.get("predict", ""))
        return winner

    # Bucket by canonical answer
    buckets: Dict[str, List[dict]] = defaultdict(list)
    for r in rollouts:
        key = canonicalize_answer(r.get("predict", ""))
        buckets[key].append(r)

    # Sort by (votes desc, mean rule_score desc, min rollout_idx asc)
    def bucket_key(item: Tuple[str, List[dict]]):
        key, members = item
        votes = len(members)
        gt = members[0].get("ground_truth", "")
        mean_score = sum(_rule_score(m.get("predict", ""), str(gt)) for m in members) / votes
        min_idx = min(int(m.get("rollout_idx", 0)) for m in members)
        return (-votes, -mean_score, min_idx)

    sorted_buckets = sorted(buckets.items(), key=bucket_key)
    winner_key, winner_members = sorted_buckets[0]
    winner_member = winner_members[0]  # any member of the winning bucket

    out = dict(winner_member)
    out["scs_winner_votes"] = len(winner_members)
    out["scs_total_votes"] = len(rollouts)
    out["scs_canonical_answer"] = winner_key
    return out


def rerank_jsonl(in_path: Path, out_path: Path, group_key: str = "prompt_id") -> Dict[str, int]:
    """Stream-rerank a jsonl. Returns simple stats."""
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
                print(f"warn line {line_no}: row missing {group_key!r}", file=sys.stderr)
                continue
            by_prompt[str(pid)].append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_in = sum(len(v) for v in by_prompt.values())
    n_out = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for pid, rollouts in by_prompt.items():
            winner = rerank_one(rollouts)
            f.write(json.dumps(winner, ensure_ascii=False) + "\n")
            n_out += 1
    return {"prompts": len(by_prompt), "rollouts_in": n_in, "winners_out": n_out}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", required=True, type=Path,
                   help="Input jsonl (one rollout per line).")
    p.add_argument("--out", required=True, type=Path,
                   help="Output jsonl (one winner per prompt).")
    p.add_argument("--group-key", default="prompt_id",
                   help="Field used to group rollouts (default: prompt_id).")
    args = p.parse_args(argv)

    if not args.inp.exists():
        print(f"error: input not found: {args.inp}", file=sys.stderr)
        return 2

    stats = rerank_jsonl(args.inp, args.out, group_key=args.group_key)
    print(f"prompts          : {stats['prompts']}")
    print(f"rollouts in      : {stats['rollouts_in']}")
    print(f"winners written  : {stats['winners_out']} → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
