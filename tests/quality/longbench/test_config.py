from __future__ import annotations

import shutil

import pytest
import yaml

from scripts.quality.longbench.config import (
    OFFICIAL_SAMPLE_COUNT,
    OFFICIAL_TASK_SAMPLE_COUNTS,
    OFFICIAL_TASKS,
    TASK_RULES,
    TASKS,
    ConfigError,
    resolve_config,
)
from scripts.quality.longbench.official_metrics import RULES

from .conftest import CONFIG

FULL_CONFIG = CONFIG.parent / "experiment_full_21.yaml"


def test_config_resolves_frozen_tasks_and_prompt_budgets():
    config = resolve_config(CONFIG, "llama31_8b_instruct", "native_fp16")
    assert tuple(task["id"] for task in config["suite"]["tasks"]) == TASKS
    for task in config["suite"]["tasks"]:
        assert task["max_prompt_tokens"] == (
            config["suite"]["max_model_len"] - task["max_new_tokens"]
        )
    assert config["suite"]["dataset"]["archive_filename"] == "data.zip"


def test_unknown_config_field_fails(tmp_path):
    copied = tmp_path / "longbench"
    shutil.copytree(CONFIG.parent, copied)
    path = copied / "experiment.yaml"
    value = yaml.safe_load(path.read_text())
    value["client"]["unused_future_option"] = True
    path.write_text(yaml.safe_dump(value), encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown fields"):
        resolve_config(path, "llama31_8b_instruct", "native_fp16")


def test_full_standard_suite_resolves_all_4750_examples():
    config = resolve_config(FULL_CONFIG, "llama31_8b_instruct", "native_fp16")
    tasks = config["suite"]["tasks"]
    assert tuple(task["id"] for task in tasks) == OFFICIAL_TASKS
    assert len(tasks) == len(TASK_RULES) == len(RULES) == 21
    assert sum(OFFICIAL_TASK_SAMPLE_COUNTS.values()) == OFFICIAL_SAMPLE_COUNT == 4750
    assert config["suite"]["sampling"]["max_examples_per_task"] >= max(
        OFFICIAL_TASK_SAMPLE_COUNTS.values()
    )
    assert {
        task["id"]: (task["metric"], task["postprocess"] == "first_line")
        for task in tasks
    } == RULES
