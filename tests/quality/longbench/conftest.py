from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.quality.longbench.config import resolve_config, selected_tasks

CONFIG = ROOT / "configs/quality/longbench/experiment_full_21.yaml"


@pytest.fixture
def config(tmp_path):
    value = copy.deepcopy(
        resolve_config(CONFIG, "llama31_8b_instruct", "elastickv")
    )
    # Small synthetic fixtures use raw prompts and a subset of the official tasks.
    value["experiment"]["prompt_policy"] = "official_raw"
    value["suite"]["tasks"] = selected_tasks(
        value, ["narrativeqa", "qasper", "multifieldqa_en", "triviaqa"]
    )
    value["model"].update(
        id="fixture_model", model_id="fixture/model", tokenizer_id="fixture/tokenizer"
    )
    value["output"]["prepared_data_root"] = str(tmp_path / "prepared")
    value["output"]["results_root"] = str(tmp_path / "results")
    value["client"].update(request_timeout_seconds=5, max_retries=0)
    return value


class FakeTokenizer:
    def encode(self, prompt, *, add_special_tokens):
        assert add_special_tokens is False
        return list(range(len(prompt.split())))
