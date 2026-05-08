#!/usr/bin/env python3
"""Mini ChartQA v3 · offline shortcut detector.

Tags samples in ``train_full.parquet`` that can be answered without looking
at the chart, adding ``is_shortcut`` (bool) and ``shortcut_reason`` (str)
columns. Original data is preserved.

Two layers:

1. **Heuristic layer** (CPU, fast, always on):
   - ``heuristic_substring``: ground-truth string appears in the question
   - ``heuristic_binary``:    answer is yes/no/true/false

2. **Text-only baseline layer** (optional, ``--baseline``):
   Pass each not-yet-flagged sample through a base model with the chart
   image *omitted*. If the model still answers correctly, the sample is
   shortcut-detectable — keeping it in training only teaches pattern
   matching against the question. Two backends:
     - ``--baseline mock``  deterministic stub for tests / smoke
     - ``--baseline vllm``  real vLLM with a HuggingFace VLM
                            (requires ``--baseline-model PATH``)

Usage::

    # Heuristic only (default):
    python3 scripts/filter_shortcut.py --in datasets/train_full.parquet

    # With text-only baseline:
    python3 scripts/filter_shortcut.py --in datasets/train_full.parquet \\
        --baseline vllm \\
        --baseline-model /data/.../Qwen2.5-VL-3B-Instruct
"""
from __future__ import annotations

import abc
import argparse
import json
import os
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


# --------------------------------------------------------------------------- #
# Layer 2 · text-only baseline                                                #
# --------------------------------------------------------------------------- #


class BaselineRunner(abc.ABC):
    """Predict an answer to a question with the chart image omitted."""

    @abc.abstractmethod
    def predict(self, question: str) -> str:
        """Return the model's text answer to ``question`` (no image)."""


class MockBaselineRunner(BaselineRunner):
    """Deterministic stub: returns the empty string so nothing matches.

    Used by tests and CI smoke. The "always-empty" choice is intentional —
    it lets us verify the wiring (Layer-2 code path runs, produces a
    ShortcutReport entry) without any false-positive flagging.
    """

    def predict(self, question: str) -> str:  # noqa: ARG002
        return ""


class VLLMBaselineRunner(BaselineRunner):
    """Lazy-loaded vLLM backend; first ``predict()`` call instantiates the model."""

    def __init__(self, model_path: str, max_tokens: int = 32, temperature: float = 0.0):
        self.model_path = model_path
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._llm = None
        self._sampling = None

    def _ensure_loaded(self):
        if self._llm is not None:
            return
        # Imports deferred — keeps script importable on CPU-only boxes
        from vllm import LLM, SamplingParams  # type: ignore  # noqa: I001
        self._llm = LLM(model=self.model_path, enforce_eager=True, dtype="bfloat16")
        self._sampling = SamplingParams(
            temperature=self.temperature, max_tokens=self.max_tokens
        )

    def predict(self, question: str) -> str:
        self._ensure_loaded()
        prompt = (
            "Answer the following question briefly. If the question requires "
            "looking at a chart you cannot see, give your best guess based on "
            "the question text alone.\nQuestion: " + question + "\nAnswer:"
        )
        outs = self._llm.generate([prompt], self._sampling)
        if not outs or not outs[0].outputs:
            return ""
        return outs[0].outputs[0].text.strip()


def make_baseline(name: str, model_path: Optional[str] = None) -> Optional[BaselineRunner]:
    if name in (None, "", "off"):
        return None
    if name == "mock":
        return MockBaselineRunner()
    if name == "vllm":
        if not model_path:
            raise ValueError("--baseline vllm requires --baseline-model PATH")
        return VLLMBaselineRunner(model_path)
    raise ValueError(f"unknown baseline: {name!r} (choose: off | mock | vllm)")


def _baseline_scores_correct(question: str, gt: str, runner: BaselineRunner) -> bool:
    """Layer-2 verdict: does the text-only baseline answer match gt?

    Uses the v1 rule scorer for the comparison so the threshold matches
    the training-time judgement of "correct". Imports refocus lazily so
    CI without the conda env still imports the script.
    """
    pred = runner.predict(question)
    if not pred:
        return False
    # Normalize the bare answer to a FINAL ANSWER format the rule scorer expects
    framed = f"FINAL ANSWER: {pred} TERMINATE"
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples", "reward_function"))
        import refocus as _v1  # type: ignore
        score = _v1.compute_score([framed], [gt])[0].get("overall", 0.0)
        return float(score) >= 1.0
    except ImportError:
        # Fallback: case-insensitive exact match
        return _normalize(pred) == _normalize(gt)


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
    p.add_argument("--baseline", choices=("off", "mock", "vllm"), default="off",
                   help="Layer-2 text-only baseline backend. Default: off.")
    p.add_argument("--baseline-model", type=Path,
                   help="HF model dir for --baseline vllm.")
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

    n_phases = 3 if args.baseline != "off" else 2
    print(f"[1/{n_phases + 1}] heuristic shortcut detection (CPU)...")
    reasons: List[str] = []
    is_shortcut: List[bool] = []
    report = ShortcutReport(n_total=len(df))
    questions = df[q_col].tolist()
    answers = df[a_col].tolist()
    for q, a in zip(questions, answers):
        if isinstance(a, (list, tuple)):
            a = "|||".join(str(x) for x in a)
        reason = heuristic_is_shortcut(str(q or ""), str(a or "").split("|||")[0])
        reasons.append(reason or "")
        is_shortcut.append(reason is not None)
        if reason == "heuristic_substring":
            report.n_heuristic_substring += 1
        elif reason == "heuristic_binary":
            report.n_heuristic_binary += 1

    if args.baseline != "off":
        runner = make_baseline(args.baseline, model_path=str(args.baseline_model) if args.baseline_model else None)
        if runner is not None:
            print(f"[2/{n_phases + 1}] text-only baseline detection ({args.baseline})...")
            for i, (q, a) in enumerate(zip(questions, answers)):
                if is_shortcut[i]:
                    continue  # already flagged by heuristic
                if isinstance(a, (list, tuple)):
                    a = "|||".join(str(x) for x in a)
                gt_first = str(a or "").split("|||")[0]
                if _baseline_scores_correct(str(q or ""), gt_first, runner):
                    reasons[i] = "baseline_correct"
                    is_shortcut[i] = True
                    report.n_baseline_correct += 1

    report.n_shortcut_total = sum(is_shortcut)
    print(f"[{n_phases}/{n_phases + 1}] summary")
    print(f"  total              : {report.n_total}")
    print(f"  shortcut total     : {report.n_shortcut_total} "
          f"({100.0 * report.n_shortcut_total / max(1, report.n_total):.1f}%)")
    print(f"    heuristic_substring : {report.n_heuristic_substring}")
    print(f"    heuristic_binary    : {report.n_heuristic_binary}")
    if args.baseline != "off":
        print(f"    baseline_correct    : {report.n_baseline_correct}")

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
