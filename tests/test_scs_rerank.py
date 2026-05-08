# Copyright 2024 Bytedance Ltd.
#
# Licensed under the Apache License, Version 2.0
"""Tests for scripts/scs_rerank.py.

Pin the SCS majority-vote logic and tie-breaking precedence:
  1. votes (highest wins)
  2. mean rule_score (highest wins)
  3. rollout_idx (lowest wins, deterministic fallback)
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import scs_rerank as scs  # noqa: E402


def _rollout(idx: int, predict: str, gt: str = "12.5", pid: str = "p0") -> dict:
    return {
        "prompt_id": pid,
        "predict": predict,
        "ground_truth": gt,
        "query": "what's the value?",
        "penalty": 0,
        "rollout_idx": idx,
    }


class TestCanonicalize(unittest.TestCase):
    def test_numeric_normalized(self):
        # Different surface forms of the same number map to the same key
        a = scs.canonicalize_answer("FINAL ANSWER: 12.5 TERMINATE")
        b = scs.canonicalize_answer("FINAL ANSWER: 12.50 TERMINATE")
        self.assertEqual(a, b)
        self.assertTrue(a.startswith("num:"))

    def test_currency_stripped(self):
        a = scs.canonicalize_answer("FINAL ANSWER: $12.5 TERMINATE")
        b = scs.canonicalize_answer("FINAL ANSWER: 12.5 TERMINATE")
        self.assertEqual(a, b)

    def test_text_lowercased(self):
        a = scs.canonicalize_answer("FINAL ANSWER: Switzerland TERMINATE")
        b = scs.canonicalize_answer("FINAL ANSWER: switzerland TERMINATE")
        self.assertEqual(a, b)
        self.assertTrue(a.startswith("txt:"))

    def test_no_final_answer(self):
        self.assertEqual(scs.canonicalize_answer("nothing here"), "")

    def test_different_numbers_different_keys(self):
        a = scs.canonicalize_answer("FINAL ANSWER: 12 TERMINATE")
        b = scs.canonicalize_answer("FINAL ANSWER: 13 TERMINATE")
        self.assertNotEqual(a, b)


class TestRerankBasic(unittest.TestCase):
    def test_majority_wins(self):
        # 5 say "42", 3 say "99" → 42 wins
        rollouts = (
            [_rollout(i, "FINAL ANSWER: 42 TERMINATE") for i in range(5)] +
            [_rollout(i + 5, "FINAL ANSWER: 99 TERMINATE") for i in range(3)]
        )
        w = scs.rerank_one(rollouts)
        self.assertIn("42", w["predict"])
        self.assertEqual(w["scs_winner_votes"], 5)
        self.assertEqual(w["scs_total_votes"], 8)
        self.assertTrue(w["scs_canonical_answer"].startswith("num:42"))

    def test_single_rollout_passthrough(self):
        w = scs.rerank_one([_rollout(0, "FINAL ANSWER: 7 TERMINATE")])
        self.assertEqual(w["scs_winner_votes"], 1)
        self.assertEqual(w["scs_total_votes"], 1)

    def test_unanimous(self):
        rollouts = [_rollout(i, "FINAL ANSWER: 42 TERMINATE") for i in range(8)]
        w = scs.rerank_one(rollouts)
        self.assertEqual(w["scs_winner_votes"], 8)


class TestTieBreaking(unittest.TestCase):
    def test_tie_broken_by_correctness(self):
        # 2 vs 2 tie. Correct answer is 12.5; "12.5" should win over "99"
        # because mean rule_score is higher in the "12.5" bucket.
        rollouts = [
            _rollout(0, "FINAL ANSWER: 12.5 TERMINATE", gt="12.5"),
            _rollout(1, "FINAL ANSWER: 12.5 TERMINATE", gt="12.5"),
            _rollout(2, "FINAL ANSWER: 99 TERMINATE",   gt="12.5"),
            _rollout(3, "FINAL ANSWER: 99 TERMINATE",   gt="12.5"),
        ]
        w = scs.rerank_one(rollouts)
        self.assertIn("12.5", w["predict"])

    def test_tie_broken_by_rollout_idx_when_no_v1_signal(self):
        # If both buckets have rule_score=0 (e.g. neither matches gt),
        # tie-break by lowest rollout_idx for determinism.
        rollouts = [
            _rollout(2, "FINAL ANSWER: zebra TERMINATE", gt="lion"),
            _rollout(0, "FINAL ANSWER: tiger TERMINATE", gt="lion"),
            _rollout(3, "FINAL ANSWER: zebra TERMINATE", gt="lion"),
            _rollout(1, "FINAL ANSWER: tiger TERMINATE", gt="lion"),
        ]
        w = scs.rerank_one(rollouts)
        # tiger bucket has min rollout_idx=0 < zebra's min=2
        self.assertIn("tiger", w["predict"])


class TestEmptyAnswers(unittest.TestCase):
    def test_no_final_answer_buckets_together(self):
        # 3 rollouts have no FINAL ANSWER, 2 have "42".
        # Empty bucket has 3 votes, "42" has 2 → empty wins on votes
        # but the empty bucket member is still passed through (caller's choice).
        rollouts = [
            _rollout(0, "I have no idea"),
            _rollout(1, "still confused"),
            _rollout(2, "no answer here"),
            _rollout(3, "FINAL ANSWER: 42 TERMINATE"),
            _rollout(4, "FINAL ANSWER: 42 TERMINATE"),
        ]
        w = scs.rerank_one(rollouts)
        self.assertEqual(w["scs_winner_votes"], 3)
        self.assertEqual(w["scs_canonical_answer"], "")


class TestJsonlEnd2End(unittest.TestCase):
    def test_two_prompts_each_8_rollouts(self):
        prompts_data = []
        # prompt p0: 6/8 say "42"
        for i in range(6):
            prompts_data.append(_rollout(i, "FINAL ANSWER: 42 TERMINATE", pid="p0"))
        for i in range(2):
            prompts_data.append(_rollout(i + 6, "FINAL ANSWER: 99 TERMINATE", pid="p0"))
        # prompt p1: 8/8 say "Switzerland"
        for i in range(8):
            prompts_data.append(
                _rollout(i, "FINAL ANSWER: Switzerland TERMINATE",
                         gt="Switzerland", pid="p1")
            )

        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "in.jsonl"
            out_path = Path(td) / "out.jsonl"
            with open(in_path, "w") as f:
                for r in prompts_data:
                    f.write(json.dumps(r) + "\n")

            stats = scs.rerank_jsonl(in_path, out_path)
            self.assertEqual(stats["prompts"], 2)
            self.assertEqual(stats["rollouts_in"], 16)
            self.assertEqual(stats["winners_out"], 2)

            winners = [json.loads(l) for l in open(out_path)]
            by_pid = {w["prompt_id"]: w for w in winners}
            self.assertIn("42", by_pid["p0"]["predict"])
            self.assertEqual(by_pid["p0"]["scs_winner_votes"], 6)
            self.assertEqual(by_pid["p1"]["scs_winner_votes"], 8)


class TestJsonlBadInput(unittest.TestCase):
    def test_skip_malformed_lines(self):
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "in.jsonl"
            out_path = Path(td) / "out.jsonl"
            with open(in_path, "w") as f:
                f.write(json.dumps(_rollout(0, "FINAL ANSWER: 42 TERMINATE")) + "\n")
                f.write("this is not json\n")
                f.write(json.dumps(_rollout(1, "FINAL ANSWER: 42 TERMINATE")) + "\n")

            stats = scs.rerank_jsonl(in_path, out_path)
            self.assertEqual(stats["rollouts_in"], 2)  # skipped malformed
            self.assertEqual(stats["winners_out"], 1)


if __name__ == "__main__":
    unittest.main()
