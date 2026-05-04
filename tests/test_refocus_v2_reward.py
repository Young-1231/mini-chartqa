"""Unit tests for ``examples/reward_function/refocus_v2.py``.

Each shaping signal (rule score, format compliance, length floor, tool
shaping) is tested independently so a regression localizes to one rule.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

REWARD_PATH = (
    Path(__file__).resolve().parents[1] / "examples" / "reward_function" / "refocus_v2.py"
)
SPEC = importlib.util.spec_from_file_location("refocus_v2", REWARD_PATH)
v2 = importlib.util.module_from_spec(SPEC)
# dataclasses.fields walks sys.modules during decoration; make this module
# discoverable (matches what verl/workers/reward/function.py does on load).
sys.modules["refocus_v2"] = v2
SPEC.loader.exec_module(v2)


def _full_response(answer="123", *, with_action=False, n_thoughts=2, with_terminate=True):
    """Build a 'well-formed' response with configurable structure."""
    chunks = [f"THOUGHT {i}: thinking about the chart" for i in range(n_thoughts)]
    if with_action:
        chunks.append("ACTION 0:\n```python\nfocus_on_columns_with_draw(image_1, ['A'], cb)\n```")
    chunks.append(f"ANSWER: {answer}.")
    chunks.append(f"FINAL ANSWER: {answer}." + (" TERMINATE" if with_terminate else ""))
    return "\n".join(chunks)


class RuleBackwardCompat(unittest.TestCase):
    """v2 must not regress v1 numbers when shaping weights are zero."""

    def setUp(self):
        self.kwargs = dict(
            tool_shaping=0.0,
            tool_failure_discount=0.0,
            length_floor_weight=0.0,
            format_weight=0.0,
        )

    def _score(self, predict, gt, **extra):
        kw = {**self.kwargs, **extra}
        return v2.compute_score([predict], [gt], **kw)[0]

    def test_currency_dollar_with_commas(self):
        s = self._score("FINAL ANSWER: $364,263. TERMINATE", "364263")
        self.assertEqual(s["rule_score"], 1.0)
        self.assertEqual(s["overall"], 1.0)

    def test_text_case_insensitive(self):
        s = self._score("FINAL ANSWER: Customer Information. TERMINATE", "customer information")
        self.assertEqual(s["overall"], 1.0)

    def test_multi_answer_partial(self):
        s = self._score("FINAL ANSWER: 2||2. TERMINATE", "2|||3")
        self.assertEqual(s["overall"], 0.5)

    def test_missing_final_answer_zero(self):
        s = self._score("ANSWER: 2", "2")
        self.assertEqual(s["overall"], 0.0)

    def test_extra_correct_clamped_to_one(self):
        s = self._score("FINAL ANSWER: 2||3||2. TERMINATE", "2|||3")
        self.assertEqual(s["overall"], 1.0)


class FormatGate(unittest.TestCase):
    """Format weight subtracts up to ``format_weight`` when structure missing."""

    def test_full_format_no_penalty(self):
        s = v2.compute_score(
            [_full_response("4", with_terminate=True)], ["4"],
            format_weight=0.05, length_floor_weight=0.0, tool_shaping=0.0,
        )[0]
        self.assertEqual(s["format_score"], 1.0)
        self.assertEqual(s["delta_format"], 0.0)

    def test_missing_terminate_costs_format_weight(self):
        s = v2.compute_score(
            [_full_response("4", with_terminate=False)], ["4"],
            format_weight=0.05, length_floor_weight=0.0, tool_shaping=0.0,
        )[0]
        self.assertEqual(s["format_score"], 0.0)
        self.assertAlmostEqual(s["delta_format"], -0.05)
        self.assertAlmostEqual(s["overall"], 0.95)

    def test_missing_final_answer_collapses_rule_score(self):
        # No FINAL ANSWER → rule extracts "" → rule_score = 0; format_score = 0 too.
        s = v2.compute_score(
            ["THOUGHT 0: stuff. The answer is 4. TERMINATE"], ["4"],
            format_weight=0.05, length_floor_weight=0.0, tool_shaping=0.0,
        )[0]
        self.assertEqual(s["rule_score"], 0.0)
        self.assertEqual(s["format_score"], 0.0)
        self.assertEqual(s["overall"], 0.0)


class LengthFloor(unittest.TestCase):
    """Length floor only fires when (a) tool not used AND (b) too short.

    Calibrated against experiment 3 where no-tool baseline collapsed to ~11
    tokens to game the rule scorer.
    """

    def test_long_no_tool_response_safe(self):
        long_predict = _full_response("4", n_thoughts=4, with_action=False)
        s = v2.compute_score(
            [long_predict], ["4"],
            length_floor_weight=0.05, length_floor_tokens=20,
            format_weight=0.0, tool_shaping=0.0,
        )[0]
        self.assertEqual(s["length_score"], 1.0)
        self.assertEqual(s["delta_length"], 0.0)

    def test_too_short_no_tool_penalized(self):
        # Total ~6 whitespace-tokens — half the 20-token floor.
        short = "FINAL ANSWER: 4. TERMINATE"
        s = v2.compute_score(
            [short], ["4"],
            length_floor_weight=0.05, length_floor_tokens=20,
            format_weight=0.0, tool_shaping=0.0,
        )[0]
        self.assertLess(s["length_score"], 1.0)
        self.assertLess(s["delta_length"], 0.0)
        self.assertGreater(s["delta_length"], -0.05)
        # Final overall should still be in [0, 1].
        self.assertGreaterEqual(s["overall"], 0.0)
        self.assertLessEqual(s["overall"], 1.0)

    def test_too_short_but_used_tool_NOT_penalized(self):
        """If the model legitimately used the tool, short final answer is fine."""
        short_with_tool = (
            "THOUGHT 0: focus on cols\n"
            "ACTION 0:\n```python\nfocus_on_columns_with_draw(image_1, ['A'], cb)\n```\n"
            "FINAL ANSWER: 4. TERMINATE"
        )
        s = v2.compute_score(
            [short_with_tool], ["4"], penalties=[1],
            length_floor_weight=0.05, length_floor_tokens=20,
            format_weight=0.0, tool_shaping=0.0,
        )[0]
        self.assertEqual(s["length_score"], 1.0)
        self.assertEqual(s["delta_length"], 0.0)

    def test_zero_floor_disables_signal(self):
        s = v2.compute_score(
            ["FINAL ANSWER: 4. TERMINATE"], ["4"],
            length_floor_weight=0.05, length_floor_tokens=0,
            format_weight=0.0, tool_shaping=0.0,
        )[0]
        self.assertEqual(s["length_score"], 1.0)


class ToolShaping(unittest.TestCase):
    """+tool_shaping when penalty==1 and answer is at least half right.

    -tool_failure_discount when penalty==-1 (attempted but raised).
    """

    def test_successful_tool_use_with_correct_answer_gets_bonus(self):
        s = v2.compute_score(
            [_full_response("4", with_action=True)], ["4"], penalties=[1],
            tool_shaping=0.05, length_floor_weight=0.0, format_weight=0.0,
        )[0]
        self.assertEqual(s["rule_score"], 1.0)
        self.assertEqual(s["delta_tool"], 0.05)
        # Bonus is clamped because rule_score is already at 1.0.
        self.assertEqual(s["overall"], 1.0)

    def test_successful_tool_use_with_partial_answer_still_bumped(self):
        # 1 of 2 answers exactly right + numeric near-match on the other.
        # The greedy bipartite matcher gives rule_score ≈ 0.667 here, well
        # above the 0.5 floor for the tool bonus.
        s = v2.compute_score(
            ["FINAL ANSWER: 2||9. TERMINATE\n" + _full_response("2||9", with_action=True)],
            ["2|||3"],
            penalties=[1],
            tool_shaping=0.05,
            length_floor_weight=0.0, format_weight=0.0,
            min_overall_for_tool_bonus=0.5,
        )[0]
        self.assertGreater(s["rule_score"], 0.5)
        self.assertEqual(s["delta_tool"], 0.05)
        self.assertAlmostEqual(s["overall"], min(1.0, s["rule_score"] + 0.05))

    def test_successful_tool_use_with_wrong_answer_NOT_bumped(self):
        """Tool bonus is gated on correctness — no 'tool theatre'."""
        # 999 vs 4 → numeric similarity ≈ 0.004, well below the 0.5 floor.
        s = v2.compute_score(
            [_full_response("999", with_action=True)], ["4"], penalties=[1],
            tool_shaping=0.05,
            length_floor_weight=0.0, format_weight=0.0,
            min_overall_for_tool_bonus=0.5,
        )[0]
        self.assertLess(s["rule_score"], 0.1)
        self.assertEqual(s["delta_tool"], 0.0)
        self.assertLess(s["overall"], 0.1)

    def test_tool_failure_costs_discount(self):
        s = v2.compute_score(
            [_full_response("4", with_action=True)], ["4"], penalties=[-1],
            tool_shaping=0.05, tool_failure_discount=0.05,
            length_floor_weight=0.0, format_weight=0.0,
        )[0]
        self.assertEqual(s["rule_score"], 1.0)
        self.assertEqual(s["delta_tool"], -0.05)
        self.assertAlmostEqual(s["overall"], 0.95)

    def test_no_tool_attempt_no_shaping(self):
        s = v2.compute_score(
            [_full_response("4", with_action=False)], ["4"], penalties=[0],
            tool_shaping=0.05, tool_failure_discount=0.05,
            length_floor_weight=0.0, format_weight=0.0,
        )[0]
        self.assertEqual(s["delta_tool"], 0.0)


class ClampingAndDispatch(unittest.TestCase):
    """Sanity checks: bounded outputs, signature back-compat."""

    def test_overall_always_in_unit_interval(self):
        # Simultaneously trigger format penalty AND length penalty AND wrong answer.
        s = v2.compute_score(
            ["x"], ["4"],
            format_weight=0.5, length_floor_weight=0.5, tool_shaping=0.5,
        )[0]
        self.assertGreaterEqual(s["overall"], 0.0)
        self.assertLessEqual(s["overall"], 1.0)

    def test_batch_dispatch_no_penalties(self):
        scores = v2.compute_score_batch(
            ["FINAL ANSWER: 4. TERMINATE", "FINAL ANSWER: 5. TERMINATE"],
            ["4", "10"],
        )
        self.assertEqual(len(scores), 2)
        self.assertEqual(scores[0]["accuracy"], 1.0)
        self.assertEqual(scores[1]["accuracy"], 0.0)

    def test_llm_batch_dispatch_with_penalties(self):
        scores = v2.compute_score_llm_batch(
            [_full_response("4", with_action=True)], ["4"],
            ["What is the value of A?"], [1],
        )
        self.assertEqual(scores[0]["accuracy"], 1.0)
        self.assertGreaterEqual(scores[0]["delta_tool"], 0.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            v2.compute_score(["a", "b"], ["c"])


class EnvOverrides(unittest.TestCase):
    """Env vars override defaults but kwargs override env."""

    def test_env_disables_tool_shaping(self):
        import os
        old = os.environ.get("REFOCUS_V2_TOOL_SHAPING")
        os.environ["REFOCUS_V2_TOOL_SHAPING"] = "0"
        try:
            s = v2.compute_score(
                [_full_response("4", with_action=True)], ["4"], penalties=[1],
                length_floor_weight=0.0, format_weight=0.0,
            )[0]
            self.assertEqual(s["delta_tool"], 0.0)
        finally:
            if old is None:
                os.environ.pop("REFOCUS_V2_TOOL_SHAPING", None)
            else:
                os.environ["REFOCUS_V2_TOOL_SHAPING"] = old


if __name__ == "__main__":
    unittest.main()
