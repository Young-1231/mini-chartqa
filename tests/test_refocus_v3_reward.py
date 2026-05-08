# Copyright 2024 Bytedance Ltd.
#
# Licensed under the Apache License, Version 2.0
"""Tests for examples/reward_function/refocus_v3.py.

These tests pin the v3 invariants documented in docs/v3_design.md:
  - G-RA gating: shaping is multiplied by 1[rule >= min_outcome_for_shaping]
  - length_floor is removed (delta_length == 0 always)
  - tool_failure_discount is removed (no negative delta_tool when penalty == -1)
  - format soft-deduction still works when gate is open
  - rule_score is byte-identical to refocus.compute_score (back-compat)

Run with: ``python3 -m unittest tests.test_refocus_v3_reward``.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "examples", "reward_function"))
import refocus_v3 as v3  # noqa: E402
import refocus as v1  # noqa: E402


# Canonical sample outputs covering the cases v3 is supposed to handle.
TOOL_CORRECT = (
    "THOUGHT 1: I'll mask non-relevant rows.\n"
    "ACTION 0:\n```python\nmask_rows([1, 2])\n```\n"
    "OBSERVATION 1: edited_image\n"
    "FINAL ANSWER: 42\nTERMINATE"
)
TOOL_FAILED = (
    "ACTION 0:\n```python\nthis_will_raise()\n```\nFINAL ANSWER: 42\nTERMINATE"
)
NO_TOOL_CORRECT = "FINAL ANSWER: 42\nTERMINATE"
NO_TOOL_SHORT = "42"  # no FINAL ANSWER prefix → rule extracts nothing → 0.0
NO_TOOL_WRONG = "FINAL ANSWER: zebra\nTERMINATE"  # text mismatch → 0.0
WRONG_WITH_TOOL = (
    "ACTION 0:\n```python\nmask_rows([1])\n```\nFINAL ANSWER: zebra\nTERMINATE"
)


def score(predict, gt, penalty):
    return v3.compute_score(
        predicts=[predict],
        ground_truths=[gt],
        queries=[""],
        penalties=[penalty],
    )[0]


class TestRuleBackCompat(unittest.TestCase):
    """v3.rule_score must equal v1's compute_score['overall'] for any input."""

    def test_rule_byte_identical_v1(self):
        cases = [
            (TOOL_CORRECT, "42"),
            (NO_TOOL_CORRECT, "42"),
            (NO_TOOL_SHORT, "42"),
            (NO_TOOL_WRONG, "42"),
            (WRONG_WITH_TOOL, "42"),
            ("FINAL ANSWER: $42.00\nTERMINATE", "42"),  # currency / decimal norm
            ("FINAL ANSWER: 0.42\nTERMINATE", "42"),  # numeric mismatch
            ("FINAL ANSWER: yes\nTERMINATE", "yes"),  # text answer
        ]
        for predict, gt in cases:
            v1_out = v1.compute_score(predicts=[predict], ground_truths=[gt])[0]
            v3_out = v3.compute_score_batch([predict], [gt])[0]
            self.assertAlmostEqual(
                v3_out["rule_score"], v1_out["overall"], places=5,
                msg=f"v3.rule_score != v1.overall on:\n  predict={predict!r}\n  gt={gt!r}",
            )


class TestGRAGating(unittest.TestCase):
    """The core v3 thesis: shaping multiplied by 1[rule >= 0.5]."""

    def test_wrong_answer_gets_no_tool_bonus(self):
        # WRONG_WITH_TOOL: rule=0, penalty=1 (tool succeeded), but gate=0
        out = score(WRONG_WITH_TOOL, "42", penalty=1)
        self.assertEqual(out["rule_score"], 0.0)
        self.assertEqual(out["shaping_gate"], 0.0)
        self.assertEqual(out["delta_tool"], 0.0)
        self.assertEqual(out["overall"], 0.0)

    def test_correct_answer_with_tool_gets_full_bonus(self):
        # TOOL_CORRECT: rule=1, penalty=1, gate=1 → +tool_bonus
        out = score(TOOL_CORRECT, "42", penalty=1)
        self.assertEqual(out["rule_score"], 1.0)
        self.assertEqual(out["shaping_gate"], 1.0)
        self.assertAlmostEqual(out["delta_tool"], 0.10, places=5)
        # overall is clamped to 1.0
        self.assertEqual(out["overall"], 1.0)

    def test_failed_tool_has_no_negative_delta(self):
        """v3 dropped tool_failure_discount; failed tool should be neutral."""
        out = score(TOOL_FAILED, "42", penalty=-1)
        # rule_score may still be 1.0 (FINAL ANSWER matches) but penalty=-1
        # means tool failed; in v2 we'd subtract 0.05; in v3 we don't
        self.assertGreaterEqual(out["delta_tool"], 0.0)

    def test_partially_correct_above_threshold_gets_bonus(self):
        # Multi-answer set: 1 of 2 answers right → rule = 0.5 ≥ threshold
        # so gate fires.
        # Use ground_truth "42|||43" so multi-answer set is {42, 43}.
        # predict has FINAL ANSWER: 42 → matches one → rule = 0.5
        # NOTE: this depends on v1's match_answer_set semantics
        out = v3.compute_score_batch(
            [NO_TOOL_CORRECT], ["42|||43"]
        )[0]
        self.assertEqual(out["rule_score"], 0.5)
        self.assertEqual(out["shaping_gate"], 1.0)


class TestLengthFloorRemoved(unittest.TestCase):
    """v3 removed length_floor entirely."""

    def test_short_answer_no_length_penalty(self):
        # v3 has no length_floor, so even a 1-token raw output stays at 0
        # (no FINAL ANSWER means rule=0; the point is delta_length must be 0).
        out = score(NO_TOOL_SHORT, "42", penalty=0)
        self.assertEqual(out["delta_length"], 0.0)
        self.assertEqual(out["length_score"], 1.0)

    def test_short_correct_no_length_penalty(self):
        """A short but well-formed correct answer must NOT be length-penalized."""
        short_correct = "FINAL ANSWER: 42\nTERMINATE"
        out = score(short_correct, "42", penalty=0)
        self.assertEqual(out["rule_score"], 1.0)
        self.assertEqual(out["delta_length"], 0.0)
        self.assertEqual(out["overall"], 1.0)

    def test_no_tool_correct_no_length_penalty(self):
        out = score(NO_TOOL_CORRECT, "42", penalty=0)
        # rule=1, no tool, no length penalty in v3
        self.assertEqual(out["rule_score"], 1.0)
        self.assertEqual(out["delta_length"], 0.0)


class TestFormatSoftDeduction(unittest.TestCase):
    """format_score should still soft-deduct when gate fires."""

    def test_missing_terminate_with_correct_answer(self):
        # FINAL ANSWER but no TERMINATE
        out = score("FINAL ANSWER: 42", "42", penalty=0)
        self.assertEqual(out["rule_score"], 1.0)
        self.assertEqual(out["shaping_gate"], 1.0)
        self.assertEqual(out["format_score"], 0.0)  # missing TERMINATE
        self.assertAlmostEqual(out["delta_format"], -0.05, places=5)

    def test_format_deduction_blocked_when_gate_closed(self):
        # Wrong text answer + missing TERMINATE → gate=0 → no format penalty
        out = score("FINAL ANSWER: zebra", "42", penalty=0)
        self.assertEqual(out["rule_score"], 0.0)
        self.assertEqual(out["shaping_gate"], 0.0)
        self.assertEqual(out["delta_format"], 0.0)


class TestEnvVarOverrides(unittest.TestCase):
    def test_tool_bonus_env(self):
        os.environ["REFOCUS_V3_TOOL_BONUS"] = "0.20"
        try:
            out = score(TOOL_CORRECT, "42", penalty=1)
            self.assertAlmostEqual(out["delta_tool"], 0.20, places=5)
        finally:
            del os.environ["REFOCUS_V3_TOOL_BONUS"]

    def test_min_outcome_env(self):
        # Lower threshold so partial answers fire the gate
        os.environ["REFOCUS_V3_MIN_OUTCOME_FOR_SHAPING"] = "0.0"
        try:
            out = score(WRONG_WITH_TOOL, "42", penalty=1)
            # rule=0 but threshold=0 → gate fires
            self.assertEqual(out["shaping_gate"], 1.0)
            self.assertAlmostEqual(out["delta_tool"], 0.10, places=5)
        finally:
            del os.environ["REFOCUS_V3_MIN_OUTCOME_FOR_SHAPING"]


class TestKwargOverrides(unittest.TestCase):
    def test_tool_bonus_kwarg_takes_precedence_over_env(self):
        os.environ["REFOCUS_V3_TOOL_BONUS"] = "0.99"
        try:
            out = v3.compute_score(
                predicts=[TOOL_CORRECT],
                ground_truths=["42"],
                queries=[""],
                penalties=[1],
                tool_bonus=0.05,
            )[0]
            self.assertAlmostEqual(out["delta_tool"], 0.05, places=5)
        finally:
            del os.environ["REFOCUS_V3_TOOL_BONUS"]


class TestOverallBounds(unittest.TestCase):
    """overall reward must stay in [0, 1] regardless of shaping."""

    def test_overall_clamped_above(self):
        # Even with extreme tool_bonus, overall stays ≤ 1
        out = v3.compute_score(
            predicts=[TOOL_CORRECT],
            ground_truths=["42"],
            queries=[""],
            penalties=[1],
            tool_bonus=10.0,
        )[0]
        self.assertEqual(out["overall"], 1.0)

    def test_overall_clamped_below(self):
        # Wrong answer gets gate=0, no shaping → overall = max(0, 0) = 0
        out = score(WRONG_WITH_TOOL, "42", penalty=1)
        self.assertEqual(out["overall"], 0.0)


class TestMissingFields(unittest.TestCase):
    def test_no_penalties(self):
        out = v3.compute_score_batch([TOOL_CORRECT], ["42"])[0]
        # No penalties → defaults to 0; tool not "legally executed" by trainer
        self.assertEqual(out["delta_tool"], 0.0)
        # but tool_used can still be detected by ACTION 0: regex
        self.assertEqual(out["tool_used"], 1.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            v3.compute_score(
                predicts=["a", "b"],
                ground_truths=["1"],  # mismatch
                queries=["", ""],
                penalties=[0, 0],
            )


if __name__ == "__main__":
    unittest.main()
