"""Prepare deterministic LongBench token IDs from data.zip."""

from __future__ import annotations

import random
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import OFFICIAL_TASK_SAMPLE_COUNTS, OFFICIAL_TASKS
from .utils import hash_file, hash_json, read_json, read_jsonl, write_json, write_jsonl

PREPARED_SCHEMA = 1
NO_CHAT_TASKS = frozenset(
    {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}
)
TRUNCATION_POLICY = "longbench_raw_prompt_middle_before_model_adaptation"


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


def uses_chat_wrapper(config: Mapping[str, Any], task: Mapping[str, Any]) -> bool:
    return (
        config["experiment"]["prompt_policy"] == "model_chat_template"
        and task["id"] not in NO_CHAT_TASKS
    )


def _apply_chat_template(
    tokenizer: Any,
    prompt: str,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> list[int]:
    return [
        int(value)
        for value in tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            **(chat_template_kwargs or {}),
        )
    ]


def _chat_prompt_ids(
    tokenizer: Any,
    prompt: str,
    raw_ids: Sequence[int],
    maximum: int,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> tuple[list[int], list[int], bool]:
    original = _apply_chat_template(tokenizer, prompt, chat_template_kwargs)
    if len(original) <= maximum:
        return original, original, False

    # LongBench truncates the official formatted prompt before model-specific
    # chat adaptation. Reserve the exact deterministic wrapper cost by reducing
    # the raw middle-truncation budget until the rendered model input fits.
    raw_budget = min(len(raw_ids), maximum)
    while raw_budget > 0:
        candidate_ids, _ = middle_truncate(raw_ids, raw_budget)
        candidate_prompt = tokenizer.decode(candidate_ids, skip_special_tokens=True)
        candidate = _apply_chat_template(
            tokenizer, candidate_prompt, chat_template_kwargs
        )
        excess = len(candidate) - maximum
        if excess <= 0:
            # Recover any token unnecessarily reserved by decode/re-tokenize
            # boundary effects, while keeping truncation on the raw prompt.
            while raw_budget < min(len(raw_ids), maximum):
                next_ids, _ = middle_truncate(raw_ids, raw_budget + 1)
                next_prompt = tokenizer.decode(next_ids, skip_special_tokens=True)
                next_candidate = _apply_chat_template(
                    tokenizer, next_prompt, chat_template_kwargs
                )
                if len(next_candidate) > maximum:
                    break
                raw_budget += 1
                candidate = next_candidate
            return candidate, original, True
        raw_budget -= max(1, excess)
    raise ValueError("chat template alone exceeds the prompt token budget")


def _no_chat_prompt_ids(
    tokenizer: Any, raw_ids: Sequence[int], maximum: int
) -> tuple[list[int], list[int], bool]:
    original = [int(value) for value in raw_ids]
    candidate_ids, truncated = middle_truncate(original, maximum)
    if not truncated:
        return candidate_ids, original, False
    candidate_prompt = tokenizer.decode(candidate_ids, skip_special_tokens=True)
    token_ids = [
        int(value)
        for value in tokenizer.encode(candidate_prompt, add_special_tokens=True)
    ]
    if len(token_ids) > maximum:
        raise ValueError(
            "no-chat prompt exceeds the token budget after re-tokenization"
        )
    return token_ids, original, True


def _task_generation_fields(tokenizer: Any, task_id: str) -> dict[str, Any]:
    if task_id != "samsum":
        return {}
    newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    eos_token_id = tokenizer.eos_token_id
    if not newline_ids or not isinstance(eos_token_id, int):
        raise ValueError("samsum requires tokenizer newline and EOS token IDs")
    return {
        # Official pred.py uses min_length=context_length+1 and treats both
        # EOS and the tokenizer's final newline token as generation EOS.
        "min_tokens": 1,
        "stop_token_ids": [eos_token_id, int(newline_ids[-1])],
    }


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
    generation_fields = _task_generation_fields(tokenizer, task["id"])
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
            raw_ids = tokenizer.encode(prompt, add_special_tokens=True)
            try:
                if uses_chat_wrapper(config, task):
                    token_ids, original, truncated = _chat_prompt_ids(
                        tokenizer,
                        prompt,
                        raw_ids,
                        task["max_prompt_tokens"],
                        config["model"].get("chat_template_kwargs"),
                    )
                else:
                    token_ids, original, truncated = _no_chat_prompt_ids(
                        tokenizer, raw_ids, task["max_prompt_tokens"]
                    )
            except Exception as exc:
                raise ValueError(
                    f"{task['id']} tokenizer/model prompt adaptation failed: {exc}"
                ) from exc
            if len(token_ids) > task["max_prompt_tokens"]:
                raise ValueError(
                    f"{task['id']} row {source_index} model prompt has "
                    f"{len(token_ids)} tokens, exceeds {task['max_prompt_tokens']}"
                )
        answers = example.get("answers")
        if not isinstance(answers, list) or not answers:
            raise ValueError(f"{task['id']} row {source_index} has no answers")
        row = {
            "schema_version": PREPARED_SCHEMA,
            "ordinal": ordinal,
            "source_index": source_index,
            "task": task["id"],
            "prompt_token_ids": token_ids,
            "prompt_length": len(token_ids),
            "original_prompt_length": len(original),
            "truncated": truncated,
            "answers": answers,
            **generation_fields,
        }
        if task["metric"] == "classification_score":
            all_classes = example.get("all_classes")
            if (
                not isinstance(all_classes, list)
                or not all_classes
                or not all(isinstance(value, str) for value in all_classes)
            ):
                raise ValueError(
                    f"{task['id']} row {source_index} has invalid all_classes"
                )
            row["all_classes"] = list(all_classes)
        rows.append(row)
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
    protocol = {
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
    if config["experiment"]["prompt_policy"] == "model_chat_template":
        protocol.update(
            {
                "chat_wrapper": uses_chat_wrapper(config, task),
                "truncation_policy": TRUNCATION_POLICY,
            }
        )
        if (
            uses_chat_wrapper(config, task)
            and config["model"].get("chat_template_kwargs") is not None
        ):
            protocol["chat_template_kwargs"] = config["model"]["chat_template_kwargs"]
    if task["id"] == "samsum":
        protocol["task_generation"] = "official_samsum_min_one_newline_stop"
    return hash_json(protocol)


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
    if "chat_template_kwargs" in config["model"]:
        manifest["chat_template_kwargs"] = config["model"]["chat_template_kwargs"]
    manifest["protocol_sha256"] = _protocol(config, task, manifest)
    write_json(manifest_path, manifest)
    return manifest


def prepare(config: Mapping[str, Any], tasks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    names = [task["id"] for task in tasks]
    examples, dataset_meta = load_archive_tasks(config, names)
    if tuple(task["id"] for task in config["suite"]["tasks"]) == OFFICIAL_TASKS:
        for name in names:
            expected = OFFICIAL_TASK_SAMPLE_COUNTS[name]
            if len(examples[name]) != expected:
                raise ValueError(
                    f"{name}: standard data.zip has {len(examples[name])} examples; "
                    f"expected {expected}"
                )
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
    if "chat_template_kwargs" in config["model"]:
        expected["chat_template_kwargs"] = config["model"]["chat_template_kwargs"]
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"{task['id']} prepared manifest mismatch: {key}")
    if len(rows) > config["suite"]["sampling"]["max_examples_per_task"]:
        raise ValueError(f"{task['id']} sample count exceeds configured maximum")
    if tuple(item["id"] for item in config["suite"]["tasks"]) == OFFICIAL_TASKS:
        expected_count = OFFICIAL_TASK_SAMPLE_COUNTS[task["id"]]
        if len(rows) != expected_count:
            raise ValueError(
                f"{task['id']} full-suite sample count is {len(rows)}; "
                f"expected {expected_count}"
            )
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
        if task["id"] == "samsum":
            stop_token_ids = row.get("stop_token_ids")
            if (
                row.get("min_tokens") != 1
                or not isinstance(stop_token_ids, list)
                or len(stop_token_ids) != 2
                or not all(isinstance(value, int) for value in stop_token_ids)
            ):
                raise ValueError("samsum official generation controls are missing")
        elif "min_tokens" in row or "stop_token_ids" in row:
            raise ValueError(f"{task['id']} has unexpected generation controls")
        if task["metric"] == "classification_score":
            all_classes = row.get("all_classes")
            if (
                not isinstance(all_classes, list)
                or not all_classes
                or not all(isinstance(value, str) for value in all_classes)
            ):
                raise ValueError(f"{task['id']} all_classes is missing or invalid")
    for key, value in _hashes(rows).items():
        if manifest.get(key) != value:
            raise ValueError(f"{task['id']} hash mismatch: {key}")
    if manifest.get("protocol_sha256") != _protocol(config, task, manifest):
        raise ValueError(f"{task['id']} protocol hash mismatch")
    return rows, manifest
