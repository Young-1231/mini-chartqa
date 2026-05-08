# Copyright 2024 Bytedance Ltd.
#
# Licensed under the Apache License, Version 2.0
"""Tests for scripts/visualprm_rerank.py.

Pin the backend interface, mock-backend heuristic, and rerank logic. The
real VisualPRM-8B backend is a deliberate NotImplementedError stub until
the model is downloaded — we only test the wiring.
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
import visualprm_rerank as vp  # noqa: E402


def _rollout(idx: int, predict: str, pid: str = "p0", **extra) -> dict:
    base = {
        "prompt_id": pid,
        "predict": predict,
        "ground_truth": "12.5",
        "query": "what's the value?",
        "rollout_idx": idx,
    }
    base.update(extra)
    return base


class TestBackendFactory(unittest.TestCase):
    def test_mock_backend(self):
        b = vp.make_backend("mock")
        self.assertIsInstance(b, vp.MockPRMBackend)

    def test_visualprm_requires_path(self):
        with self.assertRaises(ValueError):
            vp.make_backend("visualprm")

    def test_unknown_backend(self):
        with self.assertRaises(ValueError):
            vp.make_backend("nonsense")


class TestMockBackend(unittest.TestCase):
    def setUp(self):
        self.b = vp.MockPRMBackend()

    def test_long_with_steps_scores_higher(self):
        full = (
            "THOUGHT 1: I should focus on the chart.\n"
            "ACTION 0:\n```python\nfocus()\n```\n"
            "OBSERVATION 1: edited\n"
            "FINAL ANSWER: 12.5\nTERMINATE"
        )
        bare = "12.5"
        self.assertGreater(
            self.b.score("q", full, None),
            self.b.score("q", bare, None),
        )

    def test_short_response_penalized(self):
        # < 5 tokens triggers the short-answer penalty
        self.assertLess(self.b.score("q", "abc", None), 0.0)

    def test_final_answer_bonus(self):
        with_final = "thinking thinking thinking thinking FINAL ANSWER: 1"
        without = "thinking thinking thinking thinking thinking"
        self.assertGreater(
            self.b.score("q", with_final, None),
            self.b.score("q", without, None),
        )

    def test_terminate_bonus(self):
        a = "thinking thinking thinking thinking FINAL ANSWER: 1 TERMINATE"
        b = "thinking thinking thinking thinking FINAL ANSWER: 1"
        self.assertGreater(self.b.score("q", a, None), self.b.score("q", b, None))

    def test_deterministic(self):
        text = "FINAL ANSWER: 42 TERMINATE"
        self.assertEqual(self.b.score("q", text, None), self.b.score("q", text, None))


class TestVisualPRMBackendStub(unittest.TestCase):
    def test_constructs_without_model_load(self):
        # The constructor must not import torch / transformers
        b = vp.VisualPRMBackend("/nonexistent/path")
        self.assertEqual(b.model_path, "/nonexistent/path")

    def test_score_raises_not_implemented(self):
        b = vp.VisualPRMBackend("/nonexistent/path")
        with self.assertRaises(NotImplementedError):
            b.score("q", "FINAL ANSWER: 12.5", None)


class TestRerankBasic(unittest.TestCase):
    def test_picks_highest_scored(self):
        # Two candidates; mock backend prefers the longer one with steps
        rollouts = [
            _rollout(0, "12.5"),  # bare; will score < 0
            _rollout(1, "THOUGHT 1: ok\nACTION 0:\nfoo\nFINAL ANSWER: 12.5\nTERMINATE"),
        ]
        b = vp.MockPRMBackend()
        w = vp.rerank_one(rollouts, b)
        self.assertEqual(w["rollout_idx"], 1)
        self.assertGreater(w["prm_winner_score"], w["prm_score_min"])
        self.assertEqual(w["prm_total_candidates"], 2)

    def test_tie_broken_by_lower_idx(self):
        # Two rollouts with identical text → identical scores → idx tie-break
        same = "THOUGHT 1: ok\nFINAL ANSWER: 7\nTERMINATE"
        rollouts = [_rollout(2, same), _rollout(0, same), _rollout(1, same)]
        b = vp.MockPRMBackend()
        w = vp.rerank_one(rollouts, b)
        self.assertEqual(w["rollout_idx"], 0)

    def test_single_rollout_passthrough(self):
        rollouts = [_rollout(0, "FINAL ANSWER: 1")]
        w = vp.rerank_one(rollouts, vp.MockPRMBackend())
        self.assertEqual(w["prm_total_candidates"], 1)


class TestJsonlEnd2End(unittest.TestCase):
    def test_two_prompts(self):
        # p0: pick the long answer
        # p1: pick the long answer
        rollouts = [
            _rollout(0, "12.5", pid="p0"),
            _rollout(1, "THOUGHT 1: ok\nFINAL ANSWER: 12.5\nTERMINATE", pid="p0"),
            _rollout(0, "x", pid="p1"),
            _rollout(1, "THOUGHT 1: ok\nFINAL ANSWER: 7\nTERMINATE", pid="p1"),
        ]
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "in.jsonl"
            out_path = Path(td) / "out.jsonl"
            with open(in_path, "w") as f:
                for r in rollouts:
                    f.write(json.dumps(r) + "\n")
            stats = vp.rerank_jsonl(in_path, out_path, vp.MockPRMBackend())
            self.assertEqual(stats["prompts"], 2)
            self.assertEqual(stats["winners_out"], 2)

            with open(out_path) as f:
                winners = [json.loads(l) for l in f]
            by_pid = {w["prompt_id"]: w for w in winners}
            self.assertEqual(by_pid["p0"]["rollout_idx"], 1)
            self.assertEqual(by_pid["p1"]["rollout_idx"], 1)


class TestPRMInterface(unittest.TestCase):
    """Ensure PRMBackend ABC is well-defined; future plug-in PRMs subclass it."""

    def test_subclass_must_implement_score(self):
        class Incomplete(vp.PRMBackend):
            pass
        with self.assertRaises(TypeError):
            Incomplete()  # type: ignore[abstract]

    def test_subclass_with_score_works(self):
        class Custom(vp.PRMBackend):
            def score(self, query, predict, image_path):
                return float(len(predict))

        c = Custom()
        self.assertEqual(c.score("q", "abc", None), 3.0)


if __name__ == "__main__":
    unittest.main()
