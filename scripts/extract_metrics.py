#!/usr/bin/env python3
"""Convert one EasyR1 training log into a metrics-time-series JSON.

This is the helper that produced ``reports/experiments_comparison/metrics.json``
from the v1 experiments. After running v2 experiments 6–9 (see
``acp-commands/2.md``), append the new series with::

    python3 scripts/extract_metrics.py \
        --name rule_v2 \
        --log logs/mini_chartQA_rule_v2-20260512T101010.log \
        --out reports/experiments_comparison/metrics.json --merge

The script handles the Ray-stamped, ANSI-coloured, progress-bar-interleaved
log format produced by EasyR1 / verl. It is **stream-based**, so it works on
the multi-GB training logs without loading them into memory.

Output schema (the report's index.html consumes this exact shape)::

    {
      "<name>": {
        "primary_run_file": "<basename>",
        "earlier_runs": [],
        "merged": [
          {"step": 0, "accuracy_reward": 0.5, "overall_reward": 0.66, ...},
          ...
        ]
      },
      ...
    }
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Match every CSI escape (not just SGR ``...m``).
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
STEP_RE = re.compile(r"^Step\s+(\d+)$")
METRIC_RE = re.compile(r"^([a-zA-Z_]+):\s+([-+]?\d+(?:\.\d+)?)$")

# We only care about val-style metrics for the time-series. Anything else
# (training-time timing, kl_loss, throughput, ...) is logged elsewhere and
# would risk polluting the output (e.g. a metric literally named ``step:``
# from the timing block would override the parsed Step header).
KEEP_KEYS = frozenset({
    "accuracy_reward",
    "overall_reward",
    "partial_reward",
    "reward_score",
    "tool_call_ratio",
    "tool_call_success_rate",
    "format_score",
    "length_score",
    "rule_score",
    "tool_used",
    "tool_success",
    "delta_format",
    "delta_length",
    "delta_tool",
    # v3 (refocus_v3.py G-RA): 1 if rule_score >= min_outcome_for_shaping else 0
    "shaping_gate",
})


def _clean(line: str) -> str:
    """Strip Ray prefixes, ANSI sequences, and progress-bar carriage returns."""
    line = line.rstrip("\n")
    # grep prefixes lines with "<n>:"; drop them so this script also works on the
    # output of a `grep -nE "(Step .+|...:.+)" log` call.
    line = re.sub(r"^\d+:", "", line)
    line = ANSI_RE.sub("", line)
    line = re.sub(r"\r", "", line)
    line = re.sub(r"\(Runner pid=\d+\)\s*", "", line)
    line = re.sub(r"\(WorkerDict pid=\d+\)\s*", "", line)
    return line.strip()


def parse(path: Path) -> List[Tuple[int, Dict[str, float]]]:
    """Return ``[(step, {metric: value, ...}), ...]`` ordered by step.

    Only step blocks that contain at least one ``reward_score`` or
    ``overall_reward`` are returned — these are the val rows.
    """
    out: List[Tuple[int, Dict[str, float]]] = []
    cur_step: int | None = None
    cur: Dict[str, float] = {}
    with open(path, "r", errors="ignore") as f:
        for raw in f:
            s = _clean(raw)
            if not s:
                continue
            m = STEP_RE.match(s)
            if m:
                if cur_step is not None and cur:
                    out.append((cur_step, cur))
                cur_step = int(m.group(1))
                cur = {}
                continue
            mm = METRIC_RE.match(s)
            if mm and mm.group(1) in KEEP_KEYS:
                cur[mm.group(1)] = float(mm.group(2))
    if cur_step is not None and cur:
        out.append((cur_step, cur))
    return [(s, m) for s, m in out if "reward_score" in m or "overall_reward" in m]


def to_series_dict(blocks: List[Tuple[int, Dict[str, float]]]):
    return [{"step": s, **m} for s, m in blocks]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True, help="Experiment name in the metrics JSON.")
    ap.add_argument("--log", required=True, type=Path, help="Path to the EasyR1 training log.")
    ap.add_argument(
        "--out",
        required=True,
        type=Path,
        help="JSON file to write (or merge into when --merge is given).",
    )
    ap.add_argument(
        "--merge",
        action="store_true",
        help="Merge into existing JSON instead of overwriting.",
    )
    ap.add_argument(
        "--test-eval",
        action="store_true",
        help="Treat this run as a single-step test eval (writes a flat val dict).",
    )
    args = ap.parse_args()

    if not args.log.exists():
        print(f"error: log not found: {args.log}", file=sys.stderr)
        return 2

    blocks = parse(args.log)
    if not blocks:
        print(f"warn: no val blocks parsed from {args.log}; nothing to write", file=sys.stderr)
        return 1

    if args.merge and args.out.exists():
        data = json.loads(args.out.read_text())
    else:
        data = {}

    if args.test_eval:
        # Eval runs only have one row; flatten it for the HTML's pickLast().
        step, metrics = blocks[-1]
        data[args.name] = {"step": step, "val": metrics}
        print(f"wrote {args.name} as test-eval point: step={step}, val={metrics}")
    else:
        data[args.name] = {
            "primary_run_file": args.log.name,
            "earlier_runs": [],
            "merged": to_series_dict(blocks),
        }
        first, last = blocks[0], blocks[-1]
        print(
            f"wrote {args.name}: {len(blocks)} val rows · "
            f"step {first[0]}→{last[0]} · "
            f"acc {first[1].get('accuracy_reward', '—')}→{last[1].get('accuracy_reward', '—')}"
        )

    args.out.write_text(json.dumps(data, indent=2))
    print(f"updated {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
