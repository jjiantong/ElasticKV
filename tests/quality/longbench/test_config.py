from __future__ import annotations

import shutil

import pytest
import yaml

from scripts.quality.longbench.config import ConfigError, TASKS, resolve_config

from .conftest import CONFIG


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
