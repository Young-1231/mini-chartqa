# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
import string
from typing import Dict, List, Optional

try:
    from mathruler.grader import extract_boxed_content, grade_answer
except ModuleNotFoundError:
    def extract_boxed_content(predict: str) -> str:
        match = re.search(r"\\boxed\{(.*?)\}", predict or "")
        return match.group(1) if match else ""

    def grade_answer(answer: str, ground_truth: str) -> bool:
        return normalize_text(answer) == normalize_text(ground_truth)


FINAL_ANSWER_RE = re.compile(
    r"FINAL\s+ANSWER\s*:\s*(.*?)(?=(?:\s+TERMINATE\b)|(?:\n[A-Z][A-Z _-]{0,30}:)|\Z)",
    re.IGNORECASE | re.DOTALL,
)
NUMERIC_RE = re.compile(
    r"^\s*[-+]?\s*(?:[$€£¥]\s*)?((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)\s*%?\s*$"
)


def format_reward(predict: str) -> float:
    pattern = re.compile(r"<think>.*</think>.*\\boxed\{.*\}.*", re.DOTALL)
    format_match = re.fullmatch(pattern, predict)
    return 1.0 if format_match else 0.0


def accuracy_reward(predict: str, ground_truth: str) -> float:
    answer = extract_boxed_content(predict)
    return 1.0 if grade_answer(answer, ground_truth) else 0.0


def extract_final_answer(predict: str) -> str:
    matches = FINAL_ANSWER_RE.findall(predict or "")
    if not matches:
        return ""
    answer = matches[-1].strip()
    answer = re.sub(r"\s+", " ", answer)
    return answer.strip(" \t\r\n.。")


def split_answers(answer: str, separator: str = "||") -> List[str]:
    seen = set()
    values = []
    for part in str(answer or "").split(separator):
        normalized = normalize_text(part)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        values.append(part.strip())
    return values


def normalize_text(value: str) -> str:
    value = str(value or "").strip().lower()
    value = re.sub(r"\s+", " ", value)
    return value.strip(string.whitespace + string.punctuation + "，。；：！？、")


def parse_number(value: str) -> Optional[float]:
    value = str(value or "").strip()
    match = NUMERIC_RE.match(value)
    if not match:
        return None
    return float(match.group(1).replace(",", ""))


def similarity_score(a: float, b: float) -> float:
    if a == b:
        return 1.0
    denom = max(abs(a), abs(b))
    if denom == 0:
        return 0.0
    return max(0.0, min(1.0, 1 - (abs(a - b) / denom)))


def answer_similarity(answer: str, ground_truth: str) -> float:
    answer_number = parse_number(answer)
    gt_number = parse_number(ground_truth)
    if answer_number is not None and gt_number is not None:
        return similarity_score(answer_number, gt_number)
    return 1.0 if normalize_text(answer) == normalize_text(ground_truth) else 0.0


def match_answer_set(answers: List[str], ground_truths: List[str]) -> float:
    if not ground_truths:
        return 0.0
    if not answers:
        return 0.0

    pairs = []
    for answer_idx, answer in enumerate(answers):
        for gt_idx, ground_truth in enumerate(ground_truths):
            pairs.append((answer_similarity(answer, ground_truth), answer_idx, gt_idx))

    used_answers = set()
    used_gts = set()
    score = 0.0
    for value, answer_idx, gt_idx in sorted(pairs, reverse=True):
        if value <= 0:
            break
        if answer_idx in used_answers or gt_idx in used_gts:
            continue
        used_answers.add(answer_idx)
        used_gts.add(gt_idx)
        score += value

    return max(0.0, min(1.0, score / len(ground_truths)))


def compute_score(predicts: List[str], ground_truths: List[str], format_weight: float = 0.1) -> List[Dict[str, float]]:
    scores = []
    for predict, ground_truth in zip(predicts, ground_truths):
        extracted_answer = extract_final_answer(predict)
        answers = split_answers(extracted_answer)
        sub_gts = split_answers(ground_truth, separator="|||")
        overall_score = match_answer_set(answers, sub_gts)
        scores.append(
            {
                "overall": overall_score,
                "accuracy": 1.0 if overall_score >= 1.0 else 0.0,
                "partial": overall_score,
            }
        )

    return scores
