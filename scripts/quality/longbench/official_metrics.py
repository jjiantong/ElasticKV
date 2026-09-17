"""Frozen standard LongBench v1 metrics.

Dispatch, prediction processing, and metric functions correspond to
THUDM/LongBench commit 2e00731f8d0bff23dc4325161044d0ed8af94c1e:
https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py

ROUGE-L follows the ``rouge`` package used by that implementation.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

from rouge import Rouge

SCORE_SCALE = "0-100"
RULES = {
    "narrativeqa": ("qa_f1_score", False),
    "qasper": ("qa_f1_score", False),
    "multifieldqa_en": ("qa_f1_score", False),
    "multifieldqa_zh": ("qa_f1_zh_score", False),
    "hotpotqa": ("qa_f1_score", False),
    "2wikimqa": ("qa_f1_score", False),
    "musique": ("qa_f1_score", False),
    "dureader": ("rouge_zh_score", False),
    "gov_report": ("rouge_score", False),
    "qmsum": ("rouge_score", False),
    "multi_news": ("rouge_score", False),
    "vcsum": ("rouge_zh_score", False),
    "trec": ("classification_score", True),
    "triviaqa": ("qa_f1_score", True),
    "samsum": ("rouge_score", True),
    "lsht": ("classification_score", True),
    "passage_retrieval_en": ("retrieval_score", False),
    "passage_count": ("count_score", False),
    "passage_retrieval_zh": ("retrieval_zh_score", False),
    "lcc": ("code_sim_score", False),
    "repobench-p": ("code_sim_score", False),
}


def normalize_answer(value: str) -> str:
    """Lower text and remove English punctuation, articles, and whitespace."""

    value = value.lower()
    value = "".join(char for char in value if char not in set(string.punctuation))
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def normalize_zh_answer(value: str) -> str:
    """Lower text and remove Chinese/English punctuation and whitespace."""

    cn_punctuation = (
        "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》"
        "「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."
    )
    all_punctuation = set(string.punctuation + cn_punctuation)
    value = "".join(char for char in value.lower() if char not in all_punctuation)
    return "".join(value.split())


def count_score(prediction: str, ground_truth: str, **_: object) -> float:
    numbers = re.findall(r"\d+", prediction)
    right_num = sum(str(number) == str(ground_truth) for number in numbers)
    return 0.0 if not numbers else float(right_num / len(numbers))


def retrieval_score(prediction: str, ground_truth: str, **_: object) -> float:
    ground_truth_id = re.findall(r"Paragraph (\d+)", ground_truth)[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = sum(str(number) == str(ground_truth_id) for number in numbers)
    return 0.0 if not numbers else float(right_num / len(numbers))


def retrieval_zh_score(prediction: str, ground_truth: str, **_: object) -> float:
    ground_truth_id = re.findall(r"段落(\d+)", ground_truth)[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = sum(str(number) == str(ground_truth_id) for number in numbers)
    return 0.0 if not numbers else float(right_num / len(numbers))


def code_sim_score(prediction: str, ground_truth: str, **_: object) -> float:
    from fuzzywuzzy import fuzz

    all_lines = prediction.lstrip("\n").split("\n")
    prediction = ""
    for line in all_lines:
        if "`" not in line and "#" not in line and "//" not in line:
            prediction = line
            break
    return fuzz.ratio(prediction, ground_truth) / 100


def classification_score(prediction: str, ground_truth: str, **kwargs: Any) -> float:
    em_match_list = []
    all_classes = kwargs["all_classes"]
    for class_name in all_classes:
        if class_name in prediction:
            em_match_list.append(class_name)
    for match_term in em_match_list:
        if match_term in ground_truth and match_term != ground_truth:
            em_match_list.remove(match_term)
    return 1.0 / len(em_match_list) if ground_truth in em_match_list else 0.0


def rouge_score(prediction: str, ground_truth: str, **_: object) -> float:
    try:
        scores = Rouge().get_scores([prediction], [ground_truth], avg=True)
    except Exception:
        return 0.0
    return scores["rouge-l"]["f"]


def rouge_zh_score(prediction: str, ground_truth: str, **_: object) -> float:
    import jieba

    prediction = " ".join(jieba.cut(prediction, cut_all=False))
    ground_truth = " ".join(jieba.cut(ground_truth, cut_all=False))
    return rouge_score(prediction, ground_truth)


def f1_score(
    prediction: Sequence[str], ground_truth: Sequence[str], **_: object
) -> float:
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction)
    recall = num_same / len(ground_truth)
    return 2 * precision * recall / (precision + recall)


def qa_f1_score(prediction: str, ground_truth: str, **_: object) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    return f1_score(prediction_tokens, ground_truth_tokens)


def qa_f1_zh_score(prediction: str, ground_truth: str, **_: object) -> float:
    import jieba

    prediction_tokens = [
        normalize_zh_answer(token) for token in jieba.cut(prediction, cut_all=False)
    ]
    ground_truth_tokens = [
        normalize_zh_answer(token) for token in jieba.cut(ground_truth, cut_all=False)
    ]
    prediction_tokens = [token for token in prediction_tokens if token]
    ground_truth_tokens = [token for token in ground_truth_tokens if token]
    return f1_score(prediction_tokens, ground_truth_tokens)


METRICS: dict[str, Callable[..., float]] = {
    "qa_f1_score": qa_f1_score,
    "qa_f1_zh_score": qa_f1_zh_score,
    "rouge_score": rouge_score,
    "rouge_zh_score": rouge_zh_score,
    "classification_score": classification_score,
    "retrieval_score": retrieval_score,
    "retrieval_zh_score": retrieval_zh_score,
    "count_score": count_score,
    "code_sim_score": code_sim_score,
}


def process_prediction(task: str, prediction: str) -> str:
    return prediction.lstrip("\n").split("\n")[0] if RULES[task][1] else prediction


def score_example(
    task: str,
    prediction: str,
    references: Sequence[str],
    all_classes: Sequence[str] | None = None,
) -> float:
    processed = process_prediction(task, prediction)
    metric = METRICS[RULES[task][0]]
    return 100 * max(
        metric(processed, str(reference), all_classes=all_classes)
        for reference in references
    )
