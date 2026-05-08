#!/usr/bin/env python3
"""Mini ChartQA v3 · offline shortcut detector.

This script audits a parquet split (train_full / val_full) for samples that
can be answered without looking at the chart image, and tags them so that a
v3 launch can either drop them (cleaner train signal) or keep them (full-set
benchmark eval). It DOES NOT delete data — every sample is preserved with an
extra ``is_shortcut`` boolean column appended.

Usage::

    # Dry run on first 100 rows, no GPU, no model load — heuristic only.
    python3 scripts/filter_shortcut.py \\
        --in datasets/train_full.parquet \\
        --out datasets/train_v3.parquet \\
        --limit 100 --heuristic-only --dry-run

    # Full pass with text-only baseline (requires Qwen2.5-VL-3B loaded).
    python3 scripts/filter_shortcut.py \\
        --in datasets/train_full.parquet \\
        --out datasets/train_v3.parquet \\
        --baseline-model /path/to/Qwen2.5-VL-3B-Instruct

We split the detection into two layers:

1. **Heuristic layer (CPU, fast).** Drops the obvious cases without any
   model: (a) the ground-truth string appears as a substring of the
   question text, modulo whitespace/case; (b) the answer is one of {yes,
   no, true, false} for binary questions. These are unambiguous shortcut
   cues — keeping them in the training set is just teaching the model to
   pattern-match the question.

2. **Text-only baseline layer (GPU, slow).** Replaces the chart image with
   a placeholder and runs the same base model used in training. If the
   model answers correctly without seeing the chart, the sample is
   shortcut-detectable. We use the project's *own* base model (rather
   than e.g. a text-only LLM) so the heuristic is calibrated to the model
   actually being trained, not a more capable one.

Output:
- ``--out`` parquet with original columns + ``is_shortcut`` (bool) and
  ``shortcut_reason`` (str: "heuristic_substring" / "heuristic_binary"
  / "baseline_correct" / "" if not shortcut).
- ``--report`` JSON written next to ``--out`` with summary statistics
  ({"n_total", "n_shortcut", "by_reason", ...}).

Design notes (see also ``docs/v3_design.md`` §2.1):
- We deliberately **don't** drop samples whose ``pass@5`` is 0 or 5 here;
  that's already done online by ``algorithm.online_filtering`` at batch
  level (verl/trainer/ray_trainer.py:1262). Doing it offline too would
  shrink the dataset more than necessary.
- Compatible with v1 / v2 ``data/preprocess.py`` output; just appends
  columns, never modifies existing ones.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional


@dataclass
class ShortcutReport:
    n_total: int = 0
    n_heuristic_substring: int = 0
    n_heuristic_binary: int = 0
    n_baseline_correct: int = 0
    n_shortcut_total: int = 0  # union of above (a sample can hit multiple, counted once)


_BINARY_ANS = {"yes", "no", "true", "false", "y", "n", "t", "f"}


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def heuristic_is_shortcut(question: str, answer: str) -> Optional[str]:
    """Return shortcut reason string if the sample is a shortcut, else None."""
    q = _normalize(question)
    a = _normalize(answer)
    if not a:
        return None
    # Layer 1a: ground-truth literally appears in question text
    if a in q and len(a) > 1:
        return "heuristic_substring"
    # Layer 1b: trivial yes/no questions where the answer is just yes/no
    if a in _BINARY_ANS:
        return "heuristic_binary"
    return None


def _try_import_pyarrow():
    try:
        import pyarrow.parquet as pq
        import pyarrow as pa

        return pq, pa
    except ImportError as e:
        print(f"error: pyarrow not installed ({e}); install via "
              f"`pip install pyarrow` or run inside the project conda env",
              file=sys.stderr)
        sys.exit(2)


def _try_import_pandas():
    try:
        import pandas as pd

        return pd
    except ImportError as e:
        print(f"error: pandas not installed ({e})", file=sys.stderr)
        sys.exit(2)


def find_question_column(columns: List[str]) -> str:
    """Auto-detect the question column name across v1/v2 preprocess versions."""
    for c in ("question", "query", "prompt", "text"):
        if c in columns:
            return c
    raise KeyError(
        f"could not find a question-like column among {columns!r}; "
        "expected one of: question / query / prompt / text"
    )


def find_answer_column(columns: List[str]) -> str:
    for c in ("answer", "answers", "ground_truth", "gt", "label"):
        if c in columns:
            return c
    raise KeyError(
        f"could not find an answer-like column among {columns!r}; "
        "expected one of: answer / answers / ground_truth / gt / label"
    )


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", required=True, type=Path,
                   help="Input parquet (e.g. datasets/train_full.parquet).")
    p.add_argument("--out", dest="out", type=Path,
                   help="Output parquet (default: alongside input with _v3 suffix).")
    p.add_argument("--report", type=Path,
                   help="Path to write summary JSON (default: --out with .json suffix).")
    p.add_argument("--limit", type=int, default=0,
                   help="If > 0, only process the first N rows (for smoke testing).")
    p.add_argument("--heuristic-only", action="store_true",
                   help="Skip the GPU baseline layer; CPU-only heuristic.")
    p.add_argument("--baseline-model", type=Path,
                   help="HuggingFace model dir for text-only baseline. "
                        "Ignored if --heuristic-only is set.")
    p.add_argument("--dry-run", action="store_true",
                   help="Compute stats but do not write output files.")
    args = p.parse_args(argv)

    if not args.inp.exists():
        print(f"error: input not found: {args.inp}", file=sys.stderr)
        return 2

    if args.out is None:
        args.out = args.inp.with_name(args.inp.stem + "_v3" + args.inp.suffix)
    if args.report is None:
        args.report = args.out.with_suffix(".filter_report.json")

    pq, pa = _try_import_pyarrow()
    pd = _try_import_pandas()

    print(f"[1/4] loading {args.inp} ...")
    df = pd.read_parquet(args.inp)
    if args.limit > 0:
        df = df.head(args.limit).copy()
    print(f"  rows={len(df)}, columns={list(df.columns)}")

    q_col = find_question_column(list(df.columns))
    a_col = find_answer_column(list(df.columns))
    print(f"  using question column: {q_col!r}, answer column: {a_col!r}")

    print(f"[2/4] running heuristic shortcut detection (CPU)...")
    reasons: List[str] = []
    is_shortcut: List[bool] = []
    report = ShortcutReport(n_total=len(df))
    for q, a in zip(df[q_col].tolist(), df[a_col].tolist()):
        # answer column may be a list (multi-answer) — flatten
        if isinstance(a, (list, tuple)):
            a = "|||".join(str(x) for x in a)
        reason = heuristic_is_shortcut(str(q or ""), str(a or "").split("|||")[0])
        reasons.append(reason or "")
        is_shortcut.append(reason is not None)
        if reason == "heuristic_substring":
            report.n_heuristic_substring += 1
        elif reason == "heuristic_binary":
            report.n_heuristic_binary += 1

    if not args.heuristic_only:
        print(f"[3/4] text-only baseline shortcut detection (GPU layer)")
        if args.baseline_model is None:
            print("  warn: --baseline-model not provided; skipping baseline layer")
        else:
            print(f"  TODO: baseline model {args.baseline_model} not implemented yet")
            print(f"  v3 first-pass uses heuristic layer only; "
                  f"GPU baseline layer is gated behind future PR.")
    else:
        print(f"[3/4] skipped (--heuristic-only)")

    report.n_shortcut_total = sum(is_shortcut)
    print(f"[4/4] summary")
    print(f"  total          : {report.n_total}")
    print(f"  shortcut       : {report.n_shortcut_total} "
          f"({100.0 * report.n_shortcut_total / max(1, report.n_total):.1f}%)")
    print(f"    substring    : {report.n_heuristic_substring}")
    print(f"    binary       : {report.n_heuristic_binary}")

    if args.dry_run:
        print(f"\ndry-run: not writing {args.out} or {args.report}")
        return 0

    df["is_shortcut"] = is_shortcut
    df["shortcut_reason"] = reasons
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"\nwrote {args.out}")

    args.report.write_text(json.dumps(asdict(report), indent=2))
    print(f"wrote {args.report}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
