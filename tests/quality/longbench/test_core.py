from __future__ import annotations

import copy

import pytest
from rouge import Rouge

from scripts.quality.longbench.config import resolve_config
from scripts.quality.longbench.official_metrics import (
    SCORE_SCALE,
    classification_score,
    code_sim_score,
    count_score,
    process_prediction,
    qa_f1_score,
    qa_f1_zh_score,
    retrieval_score,
    retrieval_zh_score,
    rouge_score,
    rouge_zh_score,
    score_example,
)
from scripts.quality.longbench.prepare import (
    NO_CHAT_TASKS,
    build_rows,
    middle_truncate,
    prepare_task,
    sample_indices,
    task_paths,
    uses_chat_wrapper,
    validate_prepared,
)
from scripts.quality.longbench.run import build_request_payload

from .conftest import CONFIG, FakeTokenizer

FULL_CONFIG = CONFIG.parent / "experiment_full_21.yaml"


class PolicyTokenizer:
    def __init__(self, chat_ids=(101, 102, 103), error=None):
        self.chat_ids = list(chat_ids)
        self.error = error
        self.encode_calls = []
        self.chat_calls = []

    def encode(self, prompt, *, add_special_tokens):
        self.encode_calls.append((prompt, add_special_tokens))
        return [1, 2]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        self.chat_calls.append((messages, tokenize, add_generation_prompt))
        if self.error:
            raise self.error
        return self.chat_ids


class QwenPolicyTokenizer(PolicyTokenizer):
    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
        enable_thinking,
    ):
        self.chat_calls.append(
            (messages, tokenize, add_generation_prompt, enable_thinking)
        )
        if self.error:
            raise self.error
        return self.chat_ids


class BudgetTokenizer:
    bos_token_id = 99

    def encode(self, prompt, *, add_special_tokens):
        ids = [int(value) for value in prompt.split()]
        return ([self.bos_token_id] if add_special_tokens else []) + ids

    def decode(self, ids, *, skip_special_tokens):
        values = [int(value) for value in ids]
        if skip_special_tokens:
            values = [value for value in values if value != self.bos_token_id]
        return " ".join(str(value) for value in values)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is True and add_generation_prompt is True
        content = self.encode(messages[0]["content"], add_special_tokens=False)
        return [100, *content, 200]


class SamsumTokenizer(BudgetTokenizer):
    eos_token_id = 128001

    def encode(self, prompt, *, add_special_tokens):
        if prompt == "\n":
            assert add_special_tokens is False
            return [198]
        return super().encode(prompt, add_special_tokens=add_special_tokens)


def _examples(count):
    return [
        {
            "context": f"context {index}",
            "input": "question",
            "answers": ["right answer"],
        }
        for index in range(count)
    ]


def test_prompt_policy_defaults_to_raw_and_keeps_encode(config):
    resolved = resolve_config(CONFIG, "llama31_8b_instruct", "native_fp16")
    assert resolved["experiment"]["prompt_policy"] == "official_raw"
    tokenizer = PolicyTokenizer()
    task = copy.deepcopy(config["suite"]["tasks"][1])
    task["prompt"] = "{context} {input}"
    rows = build_rows(_examples(1), tokenizer, task, config)
    assert rows[0]["prompt_token_ids"] == [1, 2]
    assert tokenizer.encode_calls == [("context 0 question", False)]
    assert tokenizer.chat_calls == []


def test_chat_policy_uses_template_and_separate_path(config):
    raw_path = task_paths(config, "qasper")[0]
    config["experiment"]["prompt_policy"] = "model_chat_template"
    tokenizer = PolicyTokenizer(chat_ids=(9, 8, 7))
    task = copy.deepcopy(config["suite"]["tasks"][1])
    task["prompt"] = "{context} {input}"
    rows = build_rows(_examples(1), tokenizer, task, config)
    assert rows[0]["prompt_token_ids"] == [9, 8, 7]
    assert tokenizer.chat_calls == [
        ([{"role": "user", "content": "context 0 question"}], True, True)
    ]
    chat_path = task_paths(config, "qasper")[0]
    assert chat_path != raw_path
    assert chat_path.parent.name == "model_chat_template"


def test_qwen_full21_chat_template_disables_thinking():
    config = resolve_config(FULL_CONFIG, "qwen3_8b", "native_fp16")
    tokenizer = QwenPolicyTokenizer(chat_ids=(9, 8, 7))
    task = copy.deepcopy(
        next(t for t in config["suite"]["tasks"] if t["id"] == "qasper")
    )
    task["prompt"] = "{context} {input}"
    rows = build_rows(_examples(1), tokenizer, task, config)
    assert rows[0]["prompt_token_ids"] == [9, 8, 7]
    assert tokenizer.chat_calls == [
        (
            [{"role": "user", "content": "context 0 question"}],
            True,
            True,
            False,
        )
    ]
    assert "/no_think" not in tokenizer.chat_calls[0][0][0]["content"]


def test_qwen_full21_no_chat_task_stays_raw():
    config = resolve_config(FULL_CONFIG, "qwen3_8b", "native_fp16")
    tokenizer = QwenPolicyTokenizer(error=AssertionError("chat template called"))
    task = copy.deepcopy(next(t for t in config["suite"]["tasks"] if t["id"] == "trec"))
    task["prompt"] = "{input}"
    rows = build_rows(
        [
            {
                "input": "classify this",
                "answers": ["description"],
                "all_classes": ["description", "entity"],
            }
        ],
        tokenizer,
        task,
        config,
    )
    assert rows[0]["prompt_token_ids"] == [1, 2]
    assert tokenizer.chat_calls == []


def test_chat_policy_reports_missing_template(config):
    config["experiment"]["prompt_policy"] = "model_chat_template"
    task = copy.deepcopy(config["suite"]["tasks"][1])
    task["prompt"] = "{context} {input}"
    with pytest.raises(ValueError, match="prompt adaptation failed"):
        build_rows(
            _examples(1), PolicyTokenizer(error=ValueError("missing")), task, config
        )


def test_chat_policy_middle_truncates_raw_prompt_before_wrapper(config):
    config["experiment"]["prompt_policy"] = "model_chat_template"
    task = copy.deepcopy(config["suite"]["tasks"][1])
    task["prompt"] = "{context}"
    task["max_prompt_tokens"] = 5
    examples = [{"context": "1 2 3 4 5 6", "answers": ["answer"]}]
    rows = build_rows(examples, BudgetTokenizer(), task, config)
    assert rows[0]["prompt_token_ids"] == [100, 1, 5, 6, 200]
    assert rows[0]["prompt_length"] == 5
    assert rows[0]["original_prompt_length"] == 8
    assert rows[0]["truncated"] is True


def test_triviaqa_uses_official_no_chat_path(config):
    config["experiment"]["prompt_policy"] = "model_chat_template"
    task = copy.deepcopy(config["suite"]["tasks"][5])
    task["prompt"] = "{context}"
    task["max_prompt_tokens"] = 2
    examples = [{"context": "1", "answers": ["answer"]}]
    rows = build_rows(examples, BudgetTokenizer(), task, config)
    assert uses_chat_wrapper(config, task) is False
    assert rows[0]["prompt_token_ids"] == [99, 1]


def test_official_no_chat_task_set():
    assert {
        "trec",
        "triviaqa",
        "samsum",
        "lsht",
        "lcc",
        "repobench-p",
    } == NO_CHAT_TASKS


def test_samsum_uses_official_generation_controls(config):
    config["experiment"]["prompt_policy"] = "model_chat_template"
    task = {
        "id": "samsum",
        "prompt": "{dialogue}",
        "metric": "rouge_score",
        "max_prompt_tokens": 64,
        "max_new_tokens": 128,
    }
    rows = build_rows(
        [{"dialogue": "1 2", "answers": ["summary"]}],
        SamsumTokenizer(),
        task,
        config,
    )
    assert uses_chat_wrapper(config, task) is False
    assert rows[0]["min_tokens"] == 1
    assert rows[0]["stop_token_ids"] == [128001, 198]
    payload = build_request_payload(config, task, rows[0])
    assert payload["min_tokens"] == 1
    assert payload["stop_token_ids"] == [128001, 198]


def test_classification_rows_preserve_official_classes(config):
    task = {
        "id": "trec",
        "prompt": "{input}",
        "metric": "classification_score",
        "max_prompt_tokens": 64,
        "max_new_tokens": 64,
    }
    rows = build_rows(
        [
            {
                "input": "question",
                "answers": ["description"],
                "all_classes": ["description", "entity"],
            }
        ],
        FakeTokenizer(),
        task,
        config,
    )
    assert rows[0]["all_classes"] == ["description", "entity"]


def test_sampling_uses_all_150_multifield_examples(config):
    task = next(x for x in config["suite"]["tasks"] if x["id"] == "multifieldqa_en")
    rows = build_rows(_examples(150), FakeTokenizer(), task, config)
    assert len(rows) == 150
    assert [row["source_index"] for row in rows] == list(range(150))


def test_sampling_is_deterministic_and_middle_truncates():
    assert sample_indices(300, 200, 7) == sample_indices(300, 200, 7)
    assert sample_indices(300, 200, 7) != sample_indices(300, 200, 8)
    assert sample_indices(3, 200, 7) == [0, 1, 2]
    assert middle_truncate(range(10), 5) == ([0, 1, 7, 8, 9], True)


def test_prepared_hashes_are_stable(config):
    task = copy.deepcopy(config["suite"]["tasks"][1])
    task["prompt"] = "{context} {input}"
    metadata = {
        "dataset_repo": "fixture/data",
        "dataset_requested_revision": "requested",
        "dataset_resolved_revision": "dataset-sha",
        "archive_filename": "data.zip",
        "archive_sha256": "archive-sha",
        "task_jsonl_sha256": {task["id"]: "task-sha"},
    }
    revisions = {
        "model_resolved_revision": "model-sha",
        "tokenizer_resolved_revision": "tokenizer-sha",
    }
    config["suite"]["sampling"]["max_examples_per_task"] = 2
    first = prepare_task(
        config, task, _examples(3), FakeTokenizer(), metadata, revisions
    )
    second = prepare_task(
        config, task, _examples(3), FakeTokenizer(), metadata, revisions
    )
    for key in (
        "prepared_input_sha256",
        "source_indices_sha256",
        "token_ids_sha256",
        "protocol_sha256",
    ):
        assert first[key] == second[key]


def test_frozen_official_metrics_and_scale():
    assert process_prediction("triviaqa", "\nright\nwrong") == "right"
    assert process_prediction("trec", "label\nexplanation") == "label"
    assert process_prediction("samsum", "summary\nmore") == "summary"
    assert process_prediction("lsht", "类别\n解释") == "类别"
    assert process_prediction("2wikimqa", "first\nsecond") == "first\nsecond"
    assert qa_f1_score("The blue, whale", "blue whale") == 1
    expected = Rouge().get_scores(["a a b"], ["a b"], avg=True)["rouge-l"]["f"]
    assert rouge_score("a a b", "a b") == expected
    assert count_score("3 or 4", "3") == 0.5
    assert retrieval_score("Paragraph 7 or 8", "Paragraph 7") == 0.5
    assert retrieval_zh_score("段落7或段落8", "段落7") == 0.5
    assert qa_f1_zh_score("北京大学。", "北京大学") == 1
    assert rouge_zh_score("北京大学", "北京大学") == pytest.approx(1)
    assert classification_score(
        "coarse label", "coarse label", all_classes=["coarse", "coarse label"]
    ) == 1
    assert code_sim_score("```\n# comment\nreturn value\n```", "return value") == 1
    assert score_example("qasper", "right answer", ["wrong", "right answer"]) == 100
    assert score_example(
        "trec",
        "coarse label\nexplanation",
        ["coarse label"],
        all_classes=["coarse", "coarse label"],
    ) == 100
    assert SCORE_SCALE == "0-100"


def test_prepared_rejects_changed_dataset_revision(config):
    task = copy.deepcopy(config["suite"]["tasks"][1])
    task["prompt"] = "{context} {input}"
    metadata = {
        "dataset_repo": config["suite"]["dataset"]["repo_id"],
        "dataset_requested_revision": config["suite"]["dataset"]["revision"],
        "dataset_resolved_revision": "dataset-sha",
        "archive_filename": config["suite"]["dataset"]["archive_filename"],
        "archive_sha256": "archive-sha",
        "task_jsonl_sha256": {task["id"]: "task-sha"},
    }
    revisions = {
        "model_resolved_revision": "model-sha",
        "tokenizer_resolved_revision": "tokenizer-sha",
    }
    prepare_task(config, task, _examples(2), FakeTokenizer(), metadata, revisions)
    config["suite"]["dataset"]["revision"] = "different-revision"
    with pytest.raises(ValueError, match="dataset_requested_revision"):
        validate_prepared(config, task)
