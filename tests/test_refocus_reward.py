import unittest
import importlib.util
from pathlib import Path


REWARD_PATH = Path(__file__).resolve().parents[1] / "examples" / "reward_function" / "refocus.py"
SPEC = importlib.util.spec_from_file_location("refocus_reward", REWARD_PATH)
reward_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reward_module)

compute_score = reward_module.compute_score
extract_final_answer = reward_module.extract_final_answer


class RefocusRewardTest(unittest.TestCase):
    def score(self, predict, ground_truth):
        return compute_score([predict], [ground_truth])[0]["overall"]

    def test_extracts_final_answer_without_terminal_period(self):
        predict = "THOUGHT 1: done\nANSWER: x FINAL ANSWER: Customer Information TERMINATE"
        self.assertEqual(extract_final_answer(predict), "Customer Information")

    def test_numeric_answers_accept_commas_and_currency(self):
        self.assertEqual(self.score("FINAL ANSWER: $364,263. TERMINATE", "364263"), 1.0)

    def test_text_answers_are_case_and_punctuation_insensitive(self):
        self.assertEqual(self.score("FINAL ANSWER: Customer Information. TERMINATE", "customer information"), 1.0)

    def test_duplicate_predictions_do_not_inflate_multi_answer_score(self):
        self.assertEqual(self.score("FINAL ANSWER: 2||2. TERMINATE", "2|||3"), 0.5)

    def test_extra_correct_predictions_are_clamped_to_one(self):
        self.assertEqual(self.score("FINAL ANSWER: 2||3||2. TERMINATE", "2|||3"), 1.0)

    def test_missing_final_answer_scores_zero(self):
        self.assertEqual(self.score("ANSWER: 2", "2"), 0.0)


if __name__ == "__main__":
    unittest.main()
