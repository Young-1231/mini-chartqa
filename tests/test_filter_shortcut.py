# Copyright 2024 Bytedance Ltd.
#
# Licensed under the Apache License, Version 2.0
"""Tests for scripts/filter_shortcut.py.

Cover the heuristic layer + Layer-2 baseline wiring (with the mock backend
so no GPU is needed).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import filter_shortcut as fs  # noqa: E402


class TestHeuristic(unittest.TestCase):
    def test_substring(self):
        # gt "Switzerland" appears literally in the question
        r = fs.heuristic_is_shortcut("What country is Switzerland near?", "Switzerland")
        self.assertEqual(r, "heuristic_substring")

    def test_binary_yes(self):
        r = fs.heuristic_is_shortcut("Did sales rise?", "yes")
        self.assertEqual(r, "heuristic_binary")

    def test_binary_no(self):
        r = fs.heuristic_is_shortcut("Did sales rise?", "no")
        self.assertEqual(r, "heuristic_binary")

    def test_no_shortcut(self):
        # Numeric chart answer that doesn't appear in question
        r = fs.heuristic_is_shortcut(
            "How many championships did Ferrari win by 2021?", "16"
        )
        self.assertIsNone(r)

    def test_single_char_substring_ignored(self):
        # 1-char "y" in "yacht" should not flag as substring
        r = fs.heuristic_is_shortcut("yacht question", "y")
        # "y" is in _BINARY_ANS so it does flag as binary
        self.assertEqual(r, "heuristic_binary")

    def test_empty_answer(self):
        r = fs.heuristic_is_shortcut("anything", "")
        self.assertIsNone(r)


class TestBaselineFactory(unittest.TestCase):
    def test_off(self):
        self.assertIsNone(fs.make_baseline("off"))
        self.assertIsNone(fs.make_baseline(""))
        self.assertIsNone(fs.make_baseline(None))

    def test_mock(self):
        b = fs.make_baseline("mock")
        self.assertIsInstance(b, fs.MockBaselineRunner)

    def test_vllm_requires_path(self):
        with self.assertRaises(ValueError):
            fs.make_baseline("vllm")

    def test_vllm_constructor_no_model_load(self):
        # Should not actually import vLLM until predict() is called
        b = fs.make_baseline("vllm", model_path="/nonexistent")
        self.assertIsInstance(b, fs.VLLMBaselineRunner)
        self.assertEqual(b.model_path, "/nonexistent")
        self.assertIsNone(b._llm)

    def test_unknown_backend(self):
        with self.assertRaises(ValueError):
            fs.make_baseline("nonsense")


class TestMockBaselineRunner(unittest.TestCase):
    def test_returns_empty(self):
        r = fs.MockBaselineRunner()
        self.assertEqual(r.predict("any question"), "")


class TestBaselineScoresCorrect(unittest.TestCase):
    def test_correct_prediction(self):
        # A baseline that always returns "42" should mark gt="42" correct
        class Always42(fs.BaselineRunner):
            def predict(self, question):
                return "42"

        self.assertTrue(fs._baseline_scores_correct("q", "42", Always42()))

    def test_wrong_prediction(self):
        class AlwaysWrong(fs.BaselineRunner):
            def predict(self, question):
                return "99"

        self.assertFalse(fs._baseline_scores_correct("q", "42", AlwaysWrong()))

    def test_empty_prediction(self):
        # Mock baseline always returns "" — must NOT flag anything
        self.assertFalse(
            fs._baseline_scores_correct("q", "42", fs.MockBaselineRunner())
        )


class TestEnd2EndPipeline(unittest.TestCase):
    """Build a tiny in-memory parquet, run the script, verify columns + report."""

    def _make_parquet(self, td: Path) -> Path:
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("pandas not available")
        df = pd.DataFrame([
            {"query": "Is the sky blue?",                 "answer": "yes"},
            {"query": "What country is Switzerland near?", "answer": "Switzerland"},
            {"query": "How many goals?",                  "answer": "42"},
        ])
        path = td / "tiny.parquet"
        df.to_parquet(path, index=False)
        return path

    def test_heuristic_only(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            inp = self._make_parquet(td)
            out = td / "tiny_v3.parquet"
            rep = td / "tiny_v3.filter_report.json"
            rc = fs.main([
                "--in", str(inp), "--out", str(out), "--report", str(rep),
            ])
            self.assertEqual(rc, 0)
            report = json.loads(rep.read_text())
            self.assertEqual(report["n_total"], 3)
            self.assertEqual(report["n_heuristic_binary"], 1)
            self.assertEqual(report["n_heuristic_substring"], 1)
            self.assertEqual(report["n_shortcut_total"], 2)
            self.assertEqual(report["n_baseline_correct"], 0)

            # Check the parquet has the new columns
            import pandas as pd
            df = pd.read_parquet(out)
            self.assertIn("is_shortcut", df.columns)
            self.assertIn("shortcut_reason", df.columns)
            self.assertEqual(df["is_shortcut"].sum(), 2)

    def test_with_mock_baseline(self):
        # Mock baseline always returns "" → won't flag anything new
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            inp = self._make_parquet(td)
            out = td / "tiny_v3.parquet"
            rep = td / "tiny_v3.filter_report.json"
            rc = fs.main([
                "--in", str(inp), "--out", str(out), "--report", str(rep),
                "--baseline", "mock",
            ])
            self.assertEqual(rc, 0)
            report = json.loads(rep.read_text())
            # No baseline-correct flags from the mock (returns empty)
            self.assertEqual(report["n_baseline_correct"], 0)
            # Heuristic counts unchanged
            self.assertEqual(report["n_shortcut_total"], 2)

    def test_with_stub_baseline_flags_extra(self):
        # Patch the v1 path so the baseline runner can flag a row that
        # heuristic missed. Use an injected runner that returns "42".
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            inp = self._make_parquet(td)
            out = td / "tiny_v3.parquet"
            rep = td / "tiny_v3.filter_report.json"

            class Always42(fs.BaselineRunner):
                def predict(self, question):
                    return "42"

            # Patch make_baseline to return our stub when --baseline mock is set
            with mock.patch.object(fs, "make_baseline", return_value=Always42()):
                rc = fs.main([
                    "--in", str(inp), "--out", str(out), "--report", str(rep),
                    "--baseline", "mock",
                ])
            self.assertEqual(rc, 0)
            report = json.loads(rep.read_text())
            # Sample 3 (gt=42) is now flagged by baseline
            self.assertEqual(report["n_baseline_correct"], 1)
            self.assertEqual(report["n_shortcut_total"], 3)


if __name__ == "__main__":
    unittest.main()
