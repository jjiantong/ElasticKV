from __future__ import annotations

import shutil

import pytest
import yaml

from scripts.quality.longbench.config import (
    OFFICIAL_SAMPLE_COUNT,
    OFFICIAL_TASK_SAMPLE_COUNTS,
    OFFICIAL_TASKS,
    TASK_RULES,
    ConfigError,
    resolve_config,
    selected_tasks,
)
from scripts.quality.longbench.official_metrics import RULES

from .conftest import CONFIG


def test_config_resolves_frozen_tasks_and_prompt_budgets():
    config = resolve_config(CONFIG, "llama31_8b_instruct", "elastickv")
    task, = selected_tasks(config, ["2wikimqa"])
    assert task["id"] == "2wikimqa"
    assert task["metric"] == "qa_f1_score"
    assert task["max_new_tokens"] == 32
    for task in config["suite"]["tasks"]:
        assert task["max_prompt_tokens"] == (
            config["suite"]["max_model_len"] - task["max_new_tokens"]
        )
    assert config["suite"]["dataset"]["archive_filename"] == "data.zip"


def test_unknown_config_field_fails(tmp_path):
    copied = tmp_path / "longbench"
    shutil.copytree(CONFIG.parent, copied)
    path = copied / CONFIG.name
    value = yaml.safe_load(path.read_text())
    value["client"]["unused_future_option"] = True
    path.write_text(yaml.safe_dump(value), encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown fields"):
        resolve_config(path, "llama31_8b_instruct", "elastickv")


def test_full_standard_suite_resolves_all_4750_examples():
    config = resolve_config(CONFIG, "llama31_8b_instruct", "elastickv")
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


@pytest.mark.parametrize(
    "model",
    ("llama31_8b_instruct", "qwen3_8b"),
)
def test_elastickv_models_resolve(model):
    config = resolve_config(CONFIG, model, "elastickv")
    assert config["model"]["id"] == model
    assert config["mode"]["id"] == "elastickv"
    assert config["experiment"]["prompt_policy"] == "model_chat_template"
    if model == "qwen3_8b":
        assert config["model"]["chat_template_kwargs"] == {"enable_thinking": False}
    else:
        assert "chat_template_kwargs" not in config["model"]
