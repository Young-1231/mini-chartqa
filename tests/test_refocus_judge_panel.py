# Copyright 2024 Bytedance Ltd.
#
# Licensed under the Apache License, Version 2.0
"""Tests for examples/reward_function/refocus_judge_panel.py.

The panel cascade is:
  Layer 1 (rule) → Layer 2 (numeric tolerance ±5%) → Layer 3 (judge panel)

Tests pin the layer routing logic without making any network call by
monkey-patching the Layer 3 panel runner with a deterministic stub.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "examples", "reward_function"))
import refocus_judge_panel as panel  # noqa: E402


def _no_judge_call(*args, **kwargs):
    raise AssertionError("Layer 3 must not run when Layers 1 / 2 already settle the sample")


def _all_yes(prompts, models):
    """Stub for the sync _run_panel wrapper: every judge votes YES."""
    return [[True] * len(models) for _ in prompts]


def _all_no(prompts, models):
    return [[False] * len(models) for _ in prompts]


class TestNumericCoercion(unittest.TestCase):
    def test_plain_int(self):
        self.assertEqual(panel._to_float("42"), 42.0)

    def test_decimal(self):
        self.assertEqual(panel._to_float("3.14"), 3.14)

    def test_currency_prefix(self):
        self.assertEqual(panel._to_float("$1,200.50"), 1200.50)

    def test_percent_suffix(self):
        self.assertEqual(panel._to_float("85%"), 85.0)

    def test_negative(self):
        self.assertEqual(panel._to_float("-2.5"), -2.5)

    def test_text_with_number(self):
        # Extracts the first number found
        self.assertEqual(panel._to_float("the answer is 7"), 7.0)

    def test_pure_text(self):
        self.assertIsNone(panel._to_float("zebra"))

    def test_none_input(self):
        self.assertIsNone(panel._to_float(None))


class TestNumericTolerance(unittest.TestCase):
    def test_within_5pct(self):
        self.assertTrue(panel._within_tolerance("12.4", "12.5", 0.05))

    def test_outside_5pct(self):
        self.assertFalse(panel._within_tolerance("100", "150", 0.05))

    def test_exact_match(self):
        self.assertTrue(panel._within_tolerance("42", "42", 0.05))

    def test_with_units(self):
        # $1.05 vs 1.0 → diff 0.05, denom max(|1|,1)=1 → 5% exactly
        self.assertTrue(panel._within_tolerance("$1.05", "1.00", 0.05))

    def test_text_answer_skips(self):
        # Non-numeric on either side should NOT trigger the tolerance shortcut
        self.assertFalse(panel._within_tolerance("Switzerland", "Germany", 0.05))

    def test_zero_gt(self):
        # gt=0, tol=0.05 → denom max(0,1)=1, so |pred-0| ≤ 0.05 wins
        self.assertTrue(panel._within_tolerance("0.04", "0", 0.05))
        self.assertFalse(panel._within_tolerance("0.06", "0", 0.05))


class TestPanelMinVotes(unittest.TestCase):
    def test_majority_default(self):
        self.assertEqual(panel._min_votes(1), 1)
        self.assertEqual(panel._min_votes(2), 1)  # ceil(2/2)
        self.assertEqual(panel._min_votes(3), 2)
        self.assertEqual(panel._min_votes(5), 3)

    def test_env_override(self):
        os.environ["JUDGE_PANEL_MIN_VOTES"] = "2"
        try:
            self.assertEqual(panel._min_votes(3), 2)
            self.assertEqual(panel._min_votes(5), 2)
        finally:
            del os.environ["JUDGE_PANEL_MIN_VOTES"]

    def test_env_clamp(self):
        # Invalid → fall back to majority
        os.environ["JUDGE_PANEL_MIN_VOTES"] = "abc"
        try:
            self.assertEqual(panel._min_votes(3), 2)
        finally:
            del os.environ["JUDGE_PANEL_MIN_VOTES"]


class TestParsePanelModels(unittest.TestCase):
    def test_default_single_judge(self):
        for k in ("JUDGE_PANEL_MODELS",):
            os.environ.pop(k, None)
        models = panel._parse_panel_models()
        self.assertEqual(len(models), 1)

    def test_csv_list(self):
        os.environ["JUDGE_PANEL_MODELS"] = "deepseek-v3.2, gpt-4o-mini, claude-haiku"
        try:
            self.assertEqual(panel._parse_panel_models(),
                             ["deepseek-v3.2", "gpt-4o-mini", "claude-haiku"])
        finally:
            del os.environ["JUDGE_PANEL_MODELS"]

    def test_empty_skipped(self):
        os.environ["JUDGE_PANEL_MODELS"] = "a,,b"
        try:
            self.assertEqual(panel._parse_panel_models(), ["a", "b"])
        finally:
            del os.environ["JUDGE_PANEL_MODELS"]


class TestLayer1ShortCircuit(unittest.TestCase):
    """Layer 1 (rule) hits → must not call Layer 3."""

    def test_exact_match_skips_judge(self):
        with mock.patch.object(panel, "_run_panel", side_effect=_no_judge_call):
            scores = panel.compute_score(
                predicts=["FINAL ANSWER: 42 TERMINATE"],
                ground_truths=["42"],
                queries=["q"],
                penalties=[0],
            )
        self.assertEqual(scores[0]["overall"], 1.0)
        self.assertEqual(scores[0]["accuracy"], 1.0)
        self.assertEqual(scores[0]["layer"], "rule")


class TestLayer2NumericTolerance(unittest.TestCase):
    """Layer 2 fires when rule fails but pred ≈ gt."""

    def test_near_miss_passes_layer2(self):
        # 12.4 vs 12.5 → rule's similarity=0.992 (<1.0), but within 5% tolerance
        with mock.patch.object(panel, "_run_panel", side_effect=_no_judge_call):
            scores = panel.compute_score(
                predicts=["FINAL ANSWER: 12.4 TERMINATE"],
                ground_truths=["12.5"],
                queries=["q"],
                penalties=[0],
            )
        self.assertEqual(scores[0]["overall"], 1.0)
        self.assertEqual(scores[0]["accuracy"], 1.0)
        self.assertEqual(scores[0]["layer"], "numeric_tol")

    def test_far_miss_falls_to_layer3(self):
        # 50 vs 100 → rule fails, tolerance fails → judge panel decides
        with mock.patch.object(panel, "_run_panel", side_effect=_all_no):
            scores = panel.compute_score(
                predicts=["FINAL ANSWER: 50 TERMINATE"],
                ground_truths=["100"],
                queries=["q"],
                penalties=[0],
            )
        self.assertEqual(scores[0]["overall"], 0.0)
        self.assertEqual(scores[0]["layer"], "judge_panel")


class TestLayer3JudgePanel(unittest.TestCase):
    def test_panel_majority_yes_passes(self):
        with mock.patch.object(panel, "_run_panel", side_effect=_all_yes):
            scores = panel.compute_score(
                predicts=["FINAL ANSWER: switzerland TERMINATE"],
                ground_truths=["Germany"],
                queries=["q"],
                penalties=[0],
            )
        self.assertEqual(scores[0]["overall"], 1.0)
        self.assertEqual(scores[0]["layer"], "judge_panel")

    def test_panel_majority_no_fails(self):
        with mock.patch.object(panel, "_run_panel", side_effect=_all_no):
            scores = panel.compute_score(
                predicts=["FINAL ANSWER: switzerland TERMINATE"],
                ground_truths=["Germany"],
                queries=["q"],
                penalties=[0],
            )
        self.assertEqual(scores[0]["overall"], 0.0)
        self.assertEqual(scores[0]["layer"], "judge_panel")


class TestEmptyAnswerSkipsJudge(unittest.TestCase):
    """Predicts without FINAL ANSWER → don't waste a judge call."""

    def test_no_final_answer(self):
        with mock.patch.object(panel, "_run_panel", side_effect=_no_judge_call):
            scores = panel.compute_score(
                predicts=["I have no idea"],  # no FINAL ANSWER cue
                ground_truths=["42"],
                queries=["q"],
                penalties=[0],
            )
        self.assertEqual(scores[0]["overall"], 0.0)


class TestBatchMixedCascade(unittest.TestCase):
    """A batch hitting all 3 layers — make sure routing is independent per sample."""

    def test_three_samples_three_layers(self):
        predicts = [
            "FINAL ANSWER: 42 TERMINATE",       # Layer 1 hit
            "FINAL ANSWER: 12.4 TERMINATE",     # Layer 2 hit (vs 12.5)
            "FINAL ANSWER: zebra TERMINATE",    # Layer 3 only
        ]
        gts = ["42", "12.5", "Switzerland"]

        with mock.patch.object(panel, "_run_panel", side_effect=_all_yes):
            scores = panel.compute_score(
                predicts=predicts,
                ground_truths=gts,
                queries=["q1", "q2", "q3"],
                penalties=[0, 0, 0],
            )

        self.assertEqual(scores[0]["layer"], "rule")
        self.assertEqual(scores[1]["layer"], "numeric_tol")
        self.assertEqual(scores[2]["layer"], "judge_panel")
        for s in scores:
            self.assertEqual(s["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
