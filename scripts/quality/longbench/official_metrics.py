"""Frozen selected-8 metrics.

Dispatch and metric functions correspond to THUDM/LongBench
commit 2e00731f8d0bff23dc4325161044d0ed8af94c1e:
https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py

ROUGE-L follows the `rouge` package used there, commit
6b73c4513ab0a723bd3027187b98f90fb6abe911.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Callable, Sequence

from rouge import Rouge

SCORE_SCALE = "0-100"
RULES = {
    "narrativeqa": ("qa_f1_score", False),
    "qasper": ("qa_f1_score", False),
    "multifieldqa_en": ("qa_f1_score", False),
    "2wikimqa": ("qa_f1_score", False),
    "qmsum": ("rouge_score", False),
    "triviaqa": ("qa_f1_score", True),
    "passage_count": ("count_score", False),
    "passage_retrieval_en": ("retrieval_score", False),
}


def _normalize(text: str) -> str:
    text = text.lower()
    text = "".join(char for char in text if char not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def qa_f1_score(prediction: str, reference: str) -> float:
    prediction_tokens = _normalize(prediction).split()
    reference_tokens = _normalize(reference).split()
    common = Counter(prediction_tokens) & Counter(reference_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(prediction_tokens), same / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def count_score(prediction: str, reference: str) -> float:
    numbers = re.findall(r"\d+", prediction)
    return 0.0 if not numbers else numbers.count(str(reference)) / len(numbers)


def retrieval_score(prediction: str, reference: str) -> float:
    target = re.findall(r"Paragraph (\d+)", reference)[0]
    numbers = re.findall(r"\d+", prediction)
    return 0.0 if not numbers else numbers.count(target) / len(numbers)


def rouge_score(prediction: str, reference: str) -> float:
    try:
        return Rouge().get_scores(
            [prediction], [reference], avg=True
        )["rouge-l"]["f"]
    except Exception:
        return 0.0


METRICS: dict[str, Callable[[str, str], float]] = {
    "qa_f1_score": qa_f1_score,
    "rouge_score": rouge_score,
    "count_score": count_score,
    "retrieval_score": retrieval_score,
}


def process_prediction(task: str, prediction: str) -> str:
    return prediction.lstrip("\n").split("\n")[0] if RULES[task][1] else prediction


def score_example(task: str, prediction: str, references: Sequence[str]) -> float:
    processed = process_prediction(task, prediction)
    metric = METRICS[RULES[task][0]]
    return 100 * max(metric(processed, str(reference)) for reference in references)
