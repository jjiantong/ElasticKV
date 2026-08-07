"""Resolve the small, frozen LongBench Phase 1 configuration."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

TASKS = (
    "narrativeqa",
    "qasper",
    "multifieldqa_en",
    "2wikimqa",
    "qmsum",
    "triviaqa",
    "passage_count",
    "passage_retrieval_en",
)
TASK_RULES = {
    "narrativeqa": ("qa_f1_score", "none"),
    "qasper": ("qa_f1_score", "none"),
    "multifieldqa_en": ("qa_f1_score", "none"),
    "2wikimqa": ("qa_f1_score", "none"),
    "qmsum": ("rouge_score", "none"),
    "triviaqa": ("qa_f1_score", "first_line"),
    "passage_count": ("count_score", "none"),
    "passage_retrieval_en": ("retrieval_score", "none"),
}


class ConfigError(ValueError):
    pass


def _load(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot load {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"{path} must contain a mapping")
    return value


def _fields(
    value: Any, required: set[str], context: str, optional: set[str] | None = None
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{context} must be a mapping")
    allowed = required | (optional or set())
    missing, unknown = required - value.keys(), value.keys() - allowed
    if missing:
        raise ConfigError(f"{context} missing fields: {', '.join(sorted(missing))}")
    if unknown:
        raise ConfigError(f"{context} unknown fields: {', '.join(sorted(unknown))}")
    return dict(value)


def _document(path: Path, key: str) -> dict[str, Any]:
    doc = _fields(_load(path), {"schema_version", key}, str(path))
    if doc["schema_version"] != 1:
        raise ConfigError(f"{path}: schema_version must be 1")
    return doc[key]


def _path(base: Path, value: Any, context: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{context} must be a path string")
    path = Path(value)
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _model(path: Path) -> dict[str, Any]:
    model = _fields(
        _document(path, "model"),
        {
            "id",
            "display_name",
            "model_id",
            "tokenizer_id",
            "revision",
            "tokenizer_revision",
            "trust_remote_code",
        },
        f"{path}:model",
    )
    if not isinstance(model["trust_remote_code"], bool):
        raise ConfigError(f"{path}: trust_remote_code must be boolean")
    return model


def _mode(path: Path) -> dict[str, Any]:
    return _fields(
        _document(path, "mode"), {"id", "display_name"}, f"{path}:mode"
    )


def _suite(
    path: Path, config_dir: Path, prompts: dict[str, str], maxlens: dict[str, int]
) -> dict[str, Any]:
    suite = _fields(
        _document(path, "suite"),
        {
            "id",
            "display_name",
            "dataset",
            "sampling",
            "max_model_len",
            "tasks",
        },
        f"{path}:suite",
    )
    dataset = _fields(
        suite["dataset"],
        {"repo_id", "revision", "archive_filename", "cache_root"},
        f"{path}:suite.dataset",
    )
    dataset["cache_root"] = str(
        _path(config_dir, dataset["cache_root"], "suite.dataset.cache_root")
    )
    sampling = _fields(
        suite["sampling"],
        {"max_examples_per_task", "use_all_if_fewer", "seed"},
        f"{path}:suite.sampling",
    )
    if sampling["use_all_if_fewer"] is not True:
        raise ConfigError("sampling.use_all_if_fewer must be true")
    if (
        isinstance(sampling["max_examples_per_task"], bool)
        or not isinstance(sampling["max_examples_per_task"], int)
        or sampling["max_examples_per_task"] <= 0
    ):
        raise ConfigError("sampling.max_examples_per_task must be an integer")
    if not isinstance(suite["max_model_len"], int) or suite["max_model_len"] <= 0:
        raise ConfigError("suite.max_model_len must be positive")
    if not isinstance(suite["tasks"], list):
        raise ConfigError("suite.tasks must be a list")
    tasks = []
    for index, raw in enumerate(suite["tasks"]):
        task = _fields(
            raw,
            {"id", "max_new_tokens", "metric", "postprocess"},
            f"{path}:suite.tasks[{index}]",
        )
        task_id = task["id"]
        if task_id not in TASK_RULES:
            raise ConfigError(f"unknown task: {task_id}")
        if (task["metric"], task["postprocess"]) != TASK_RULES[task_id]:
            raise ConfigError(f"{task_id}: metric/postprocess differs from LongBench")
        if task["max_new_tokens"] != maxlens.get(task_id):
            raise ConfigError(f"{task_id}: max_new_tokens differs from upstream JSON")
        task["max_prompt_tokens"] = (
            suite["max_model_len"] - task["max_new_tokens"]
        )
        if task["max_prompt_tokens"] <= 0 or task_id not in prompts:
            raise ConfigError(f"{task_id}: invalid prompt token budget or missing prompt")
        task["prompt"] = prompts[task_id]
        tasks.append(task)
    if tuple(task["id"] for task in tasks) != TASKS:
        raise ConfigError(f"suite tasks must be the frozen selected-8 order: {TASKS}")
    suite.update(dataset=dataset, sampling=sampling, tasks=tasks)
    return suite


def resolve_config(path: str | Path, model_name: str, mode_name: str) -> dict[str, Any]:
    path = Path(path).resolve()
    base = path.parent
    root = _fields(
        _load(path),
        {"schema_version", "experiment", "generation", "client", "output"},
        str(path),
    )
    if root["schema_version"] != 1:
        raise ConfigError("experiment schema_version must be 1")
    experiment = _fields(
        root["experiment"],
        {"id", "display_name", "suite", "models", "modes"},
        "experiment",
        {"prompt_policy"},
    )
    prompt_policy = experiment.get("prompt_policy", "official_raw")
    if prompt_policy not in {"official_raw", "model_chat_template"}:
        raise ConfigError(f"unknown prompt policy: {prompt_policy}")
    model_paths = _fields(experiment["models"], set(), "experiment.models", set(experiment["models"]))
    mode_paths = _fields(experiment["modes"], set(), "experiment.modes", set(experiment["modes"]))
    if model_name not in model_paths or mode_name not in mode_paths:
        raise ConfigError(f"unknown model/mode: {model_name}/{mode_name}")
    generation = _fields(
        root["generation"], {"temperature", "top_p", "seed", "concurrency"}, "generation"
    )
    if generation["temperature"] != 0 or generation["top_p"] != 1:
        raise ConfigError("Phase 1 requires temperature=0 and top_p=1")
    if not isinstance(generation["concurrency"], int) or generation["concurrency"] <= 0:
        raise ConfigError("generation.concurrency must be positive")
    client = _fields(
        root["client"],
        {"external_server", "request_timeout_seconds", "max_retries"},
        "client",
    )
    output = _fields(
        root["output"], {"prepared_data_root", "results_root"}, "output"
    )
    prompts = _load(base / "upstream/dataset2prompt.json")
    maxlens = _load(base / "upstream/dataset2maxlen.json")
    suite = _suite(_path(base, experiment["suite"], "suite"), base, prompts, maxlens)
    model = _model(_path(base, model_paths[model_name], "model"))
    mode = _mode(_path(base, mode_paths[mode_name], "mode"))
    if model["id"] != model_name or mode["id"] != mode_name:
        raise ConfigError("selected model/mode ID differs from referenced file")
    output = {key: str(_path(base, value, f"output.{key}")) for key, value in output.items()}
    return {
        "schema_version": 1,
        "experiment": {
            "id": experiment["id"],
            "display_name": experiment["display_name"],
            "prompt_policy": prompt_policy,
        },
        "model": model,
        "mode": mode,
        "suite": suite,
        "generation": generation,
        "client": client,
        "output": output,
    }


def selected_tasks(config: dict[str, Any], names: list[str] | None) -> list[dict[str, Any]]:
    if not names:
        return config["suite"]["tasks"]
    by_id = {task["id"]: task for task in config["suite"]["tasks"]}
    unknown = set(names) - by_id.keys()
    if unknown:
        raise ConfigError(f"unknown tasks: {', '.join(sorted(unknown))}")
    return [copy.deepcopy(by_id[name]) for name in names]
