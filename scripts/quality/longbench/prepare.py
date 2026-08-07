"""Prepare deterministic LongBench token IDs from data.zip."""

from __future__ import annotations

import random
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from .utils import hash_file, hash_json, read_json, read_jsonl, write_json, write_jsonl

PREPARED_SCHEMA = 1
def sample_indices(total: int, maximum: int, seed: int) -> list[int]:
    if total <= maximum:
        return list(range(total))
    indices = list(range(total))
    random.Random(seed).shuffle(indices)
    return indices[:maximum]


def middle_truncate(ids: Sequence[int], maximum: int) -> tuple[list[int], bool]:
    ids = [int(value) for value in ids]
    if len(ids) <= maximum:
        return ids, False
    left = maximum // 2
    return ids[:left] + ids[-(maximum - left) :], True


def task_paths(config: Mapping[str, Any], task: str) -> tuple[Path, Path]:
    root = (
        Path(config["output"]["prepared_data_root"])
        / config["suite"]["id"]
        / config["model"]["id"]
    )
    if config["experiment"]["prompt_policy"] == "model_chat_template":
        root /= "model_chat_template"
    return root / f"{task}.jsonl", root / f"{task}.manifest.json"


def _resolve_revision(repo_id: str, revision: str | None, repo_type: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    info = (
        api.dataset_info(repo_id, revision=revision)
        if repo_type == "dataset"
        else api.model_info(repo_id, revision=revision)
    )
    if not info.sha:
        raise RuntimeError(f"cannot resolve immutable revision for {repo_id}")
    return info.sha


def load_archive_tasks(
    config: Mapping[str, Any], task_names: Sequence[str]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    dataset = config["suite"]["dataset"]
    revision = _resolve_revision(dataset["repo_id"], dataset["revision"], "dataset")
    cache = Path(dataset["cache_root"])
    archive = Path(
        hf_hub_download(
            repo_id=dataset["repo_id"],
            repo_type="dataset",
            filename=dataset["archive_filename"],
            revision=revision,
            cache_dir=cache / "hub",
        )
    )
    archive_hash = hash_file(archive)
    extracted = cache / "extracted" / revision
    task_files: dict[str, Path] = {}
    with zipfile.ZipFile(archive) as bundle:
        members = set(bundle.namelist())
        for task in task_names:
            member = f"data/{task}.jsonl"
            if member not in members:
                raise RuntimeError(f"{archive.name} does not contain {member}")
            destination = extracted / member
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".jsonl.tmp")
            with bundle.open(member) as source, temporary.open("wb") as target:
                target.write(source.read())
            temporary.replace(destination)
            task_files[task] = destination
    examples = {task: read_jsonl(path) for task, path in task_files.items()}
    metadata = {
        "dataset_repo": dataset["repo_id"],
        "dataset_requested_revision": dataset["revision"],
        "dataset_resolved_revision": revision,
        "archive_filename": dataset["archive_filename"],
        "archive_sha256": archive_hash,
        "task_jsonl_sha256": {
            task: hash_file(path) for task, path in task_files.items()
        },
    }
    return examples, metadata


def load_tokenizer(config: Mapping[str, Any]) -> tuple[Any, dict[str, str]]:
    from transformers import AutoTokenizer

    model = config["model"]
    model_revision = _resolve_revision(model["model_id"], model["revision"], "model")
    tokenizer_revision = _resolve_revision(
        model["tokenizer_id"], model["tokenizer_revision"], "model"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model["tokenizer_id"],
        revision=tokenizer_revision,
        trust_remote_code=model["trust_remote_code"],
        use_fast=True,
    )
    return tokenizer, {
        "model_resolved_revision": model_revision,
        "tokenizer_resolved_revision": tokenizer_revision,
    }


def build_rows(
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    task: Mapping[str, Any],
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    sampling = config["suite"]["sampling"]
    prompt_policy = config["experiment"]["prompt_policy"]
    indices = sample_indices(
        len(examples), sampling["max_examples_per_task"], sampling["seed"]
    )
    rows = []
    for ordinal, source_index in enumerate(indices):
        example = examples[source_index]
        try:
            prompt = task["prompt"].format(**example)
        except KeyError as exc:
            raise ValueError(f"{task['id']} row {source_index} lacks {exc.args[0]}") from exc
        if prompt_policy == "official_raw":
            original = tokenizer.encode(prompt, add_special_tokens=False)
            token_ids, truncated = middle_truncate(original, task["max_prompt_tokens"])
        else:
            try:
                original = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            except Exception as exc:
                raise ValueError(
                    f"{task['id']} tokenizer has no usable chat template: {exc}"
                ) from exc
            token_ids = [int(value) for value in original]
            if len(token_ids) > task["max_prompt_tokens"]:
                raise ValueError(
                    f"{task['id']} row {source_index} chat prompt has "
                    f"{len(token_ids)} tokens, exceeds {task['max_prompt_tokens']}"
                )
            original, truncated = token_ids, False
        answers = example.get("answers")
        if not isinstance(answers, list) or not answers:
            raise ValueError(f"{task['id']} row {source_index} has no answers")
        rows.append(
            {
                "schema_version": PREPARED_SCHEMA,
                "ordinal": ordinal,
                "source_index": source_index,
                "task": task["id"],
                "prompt_token_ids": token_ids,
                "prompt_length": len(token_ids),
                "original_prompt_length": len(original),
                "truncated": truncated,
                "answers": answers,
            }
        )
    return rows


def _hashes(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    return {
        "prepared_input_sha256": hash_json(list(rows)),
        "source_indices_sha256": hash_json([row["source_index"] for row in rows]),
        "token_ids_sha256": hash_json(
            [
                [row["source_index"], row["prompt_token_ids"]]
                for row in rows
            ]
        ),
    }


def _protocol(
    config: Mapping[str, Any],
    task: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> str:
    return hash_json(
        {
            "dataset_repo": manifest["dataset_repo"],
            "dataset_revision": manifest["dataset_resolved_revision"],
            "archive_sha256": manifest["archive_sha256"],
            "task_jsonl_sha256": manifest["task_jsonl_sha256"],
            "model_id": config["model"]["model_id"],
            "model_revision": manifest["model_resolved_revision"],
            "tokenizer_id": config["model"]["tokenizer_id"],
            "tokenizer_revision": manifest["tokenizer_resolved_revision"],
            "prompt_policy": config["experiment"]["prompt_policy"],
            "prompt_sha256": hash_json(task["prompt"]),
            "source_indices_sha256": manifest["source_indices_sha256"],
            "max_model_len": config["suite"]["max_model_len"],
            "max_new_tokens": task["max_new_tokens"],
            "generation": config["generation"],
        }
    )


def prepare_task(
    config: Mapping[str, Any],
    task: Mapping[str, Any],
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    dataset_meta: Mapping[str, Any],
    revisions: Mapping[str, str],
) -> dict[str, Any]:
    rows = build_rows(examples, tokenizer, task, config)
    data_path, manifest_path = task_paths(config, task["id"])
    write_jsonl(data_path, rows)
    manifest = {
        "schema_version": PREPARED_SCHEMA,
        "suite_id": config["suite"]["id"],
        "model_config_id": config["model"]["id"],
        "model_id": config["model"]["model_id"],
        "tokenizer_id": config["model"]["tokenizer_id"],
        "model_requested_revision": config["model"]["revision"],
        "tokenizer_requested_revision": config["model"]["tokenizer_revision"],
        "task": task["id"],
        "sample_count": len(rows),
        "prompt_policy": config["experiment"]["prompt_policy"],
        "max_model_len": config["suite"]["max_model_len"],
        "max_new_tokens": task["max_new_tokens"],
        "max_prompt_tokens": task["max_prompt_tokens"],
        **dataset_meta,
        "task_jsonl_sha256": dataset_meta["task_jsonl_sha256"][task["id"]],
        **revisions,
        **_hashes(rows),
    }
    manifest["protocol_sha256"] = _protocol(config, task, manifest)
    write_json(manifest_path, manifest)
    return manifest


def prepare(config: Mapping[str, Any], tasks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    names = [task["id"] for task in tasks]
    examples, dataset_meta = load_archive_tasks(config, names)
    tokenizer, revisions = load_tokenizer(config)
    manifests = []
    for task in tasks:
        manifest = prepare_task(
            config, task, examples[task["id"]], tokenizer, dataset_meta, revisions
        )
        print(f"{task['id']}: {manifest['sample_count']} examples")
        manifests.append(manifest)
    return manifests


def validate_prepared(
    config: Mapping[str, Any], task: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data_path, manifest_path = task_paths(config, task["id"])
    rows, manifest = read_jsonl(data_path), read_json(manifest_path)
    expected = {
        "schema_version": PREPARED_SCHEMA,
        "suite_id": config["suite"]["id"],
        "model_config_id": config["model"]["id"],
        "model_id": config["model"]["model_id"],
        "tokenizer_id": config["model"]["tokenizer_id"],
        "model_requested_revision": config["model"]["revision"],
        "tokenizer_requested_revision": config["model"]["tokenizer_revision"],
        "dataset_repo": config["suite"]["dataset"]["repo_id"],
        "dataset_requested_revision": config["suite"]["dataset"]["revision"],
        "archive_filename": config["suite"]["dataset"]["archive_filename"],
        "task": task["id"],
        "sample_count": len(rows),
        "prompt_policy": config["experiment"]["prompt_policy"],
        "max_model_len": config["suite"]["max_model_len"],
        "max_new_tokens": task["max_new_tokens"],
        "max_prompt_tokens": task["max_prompt_tokens"],
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"{task['id']} prepared manifest mismatch: {key}")
    if len(rows) > config["suite"]["sampling"]["max_examples_per_task"]:
        raise ValueError(f"{task['id']} sample count exceeds configured maximum")
    if [row["ordinal"] for row in rows] != list(range(len(rows))):
        raise ValueError(f"{task['id']} ordinals are not continuous")
    indices = [row["source_index"] for row in rows]
    if len(indices) != len(set(indices)):
        raise ValueError(f"{task['id']} source_index is not unique")
    for row in rows:
        if row.get("schema_version") != PREPARED_SCHEMA or row.get("task") != task["id"]:
            raise ValueError(f"{task['id']} row schema/task mismatch")
        if row["prompt_length"] != len(row["prompt_token_ids"]):
            raise ValueError(f"{task['id']} prompt_length mismatch")
        if row["prompt_length"] > task["max_prompt_tokens"]:
            raise ValueError(f"{task['id']} prompt exceeds token budget")
    for key, value in _hashes(rows).items():
        if manifest.get(key) != value:
            raise ValueError(f"{task['id']} hash mismatch: {key}")
    if manifest.get("protocol_sha256") != _protocol(config, task, manifest):
        raise ValueError(f"{task['id']} protocol hash mismatch")
    return rows, manifest
