"""Score complete predictions with frozen official LongBench v1 metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .official_metrics import (
    RULES,
    SCORE_SCALE,
    process_prediction,
    score_example,
)
from .utils import read_jsonl, write_json, write_jsonl

METRIC_SCHEMA = 1


def validate_scoring_artifacts(
    config: Mapping[str, Any],
    tasks: Sequence[Mapping[str, Any]],
    prepared: Mapping[
        str, tuple[Sequence[Mapping[str, Any]], Mapping[str, Any]]
    ],
    predictions_path: str | Path,
    run_dir: str | Path,
    run_manifest: Mapping[str, Any],
) -> dict[tuple[Any, Any], Mapping[str, Any]]:
    task_ids = [task["id"] for task in tasks]
    expected_run = {
        "experiment_id": config["experiment"]["id"],
        "suite_id": config["suite"]["id"],
        "model_id": config["model"]["model_id"],
        "mode": config["mode"]["id"],
        "tasks": task_ids,
    }
    for key, value in expected_run.items():
        if run_manifest.get(key) != value:
            raise ValueError(f"run manifest mismatch: {key}")
    if run_manifest.get("status") != "success":
        raise ValueError("run manifest mismatch: status")
    if not isinstance(run_manifest.get("client_git_commit"), str):
        raise ValueError("run manifest mismatch: client_git_commit")
    recorded_model_revision = run_manifest.get("server_model_revision")
    if (
        recorded_model_revision is not None
        and recorded_model_revision != config["model"]["revision"]
    ):
        raise ValueError("run manifest mismatch: server_model_revision")
    if run_manifest.get("server_provenance_verified") is True:
        for key in ("server_git_commit", "server_worktree", "server_model_revision"):
            if not isinstance(run_manifest.get(key), str) or not run_manifest[key]:
                raise ValueError(f"run manifest mismatch: {key}")

    run_dir = Path(run_dir).resolve()
    predictions_path = Path(predictions_path).resolve()
    if predictions_path != run_dir / "predictions.jsonl":
        raise ValueError("predictions path is outside the run directory")

    protocols = run_manifest.get("protocols")
    if not isinstance(protocols, dict) or set(protocols) != set(task_ids):
        raise ValueError("run manifest mismatch: protocols/task coverage")

    expected_rows: dict[tuple[str, Any], Mapping[str, Any]] = {}
    prepared_manifests: dict[str, Mapping[str, Any]] = {}
    for task in tasks:
        task_id = task["id"]
        if task_id not in prepared:
            raise ValueError(f"{task_id}: prepared data is missing")
        rows, prepared_manifest = prepared[task_id]
        prepared_manifests[task_id] = prepared_manifest
        if protocols.get(task_id) != prepared_manifest.get("protocol_sha256"):
            raise ValueError(f"{task_id}: run manifest protocol mismatch")
        for row in rows:
            key = (task_id, row.get("source_index"))
            if key in expected_rows:
                raise ValueError(f"{task_id}: duplicate prepared source index")
            expected_rows[key] = row

    if not predictions_path.is_file():
        raise ValueError(f"missing predictions: {predictions_path}")
    predictions = read_jsonl(predictions_path)
    indexed: dict[tuple[Any, Any], Mapping[str, Any]] = {}
    for prediction in predictions:
        if not isinstance(prediction, dict):
            raise ValueError("prediction row is not an object")
        key = (prediction.get("task"), prediction.get("source_index"))
        if key in indexed:
            raise ValueError(f"duplicate prediction: {key}")
        indexed[key] = prediction

    expected_keys, actual_keys = set(expected_rows), set(indexed)
    if actual_keys != expected_keys:
        missing = len(expected_keys - actual_keys)
        unexpected = len(actual_keys - expected_keys)
        raise ValueError(
            "prediction task/source coverage mismatch: "
            f"missing={missing}, unexpected={unexpected}"
        )

    for key, row in expected_rows.items():
        task_id = key[0]
        prediction = indexed[key]
        prepared_manifest = prepared_manifests[task_id]
        if prediction.get("ordinal") != row.get("ordinal"):
            raise ValueError(f"{task_id}: prediction ordinal mismatch")
        if prediction.get("error") is not None:
            raise ValueError(f"{task_id}: failed prediction cannot be scored")
        if not isinstance(prediction.get("raw_generated_text"), str):
            raise ValueError(f"{task_id}: generated text is not a string")
        if prediction.get("prepared_input_sha256") != prepared_manifest.get(
            "prepared_input_sha256"
        ):
            raise ValueError(f"{task_id}: prediction input hash mismatch")
        if prediction.get("protocol_sha256") != prepared_manifest.get(
            "protocol_sha256"
        ):
            raise ValueError(f"{task_id}: prediction protocol hash mismatch")

    return indexed


def score_run(
    config: Mapping[str, Any],
    tasks: Sequence[Mapping[str, Any]],
    prepared: Mapping[
        str, tuple[Sequence[Mapping[str, Any]], Mapping[str, Any]]
    ],
    predictions_path: str | Path,
    run_dir: str | Path,
    run_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    indexed = validate_scoring_artifacts(
        config,
        tasks,
        prepared,
        predictions_path,
        run_dir,
        run_manifest,
    )
    per_example, summaries = [], []
    for task in tasks:
        task_id = task["id"]
        rows, prepared_manifest = prepared[task_id]
        scores = []
        for row in rows:
            prediction = indexed[(task_id, row["source_index"])]
            raw = prediction["raw_generated_text"]
            score = score_example(
                task_id,
                raw,
                row["answers"],
                all_classes=row.get("all_classes"),
            )
            scores.append(score)
            per_example.append(
                {
                    "schema_version": METRIC_SCHEMA,
                    "task": task_id,
                    "ordinal": row["ordinal"],
                    "source_index": row["source_index"],
                    "raw_prediction": raw,
                    "processed_prediction": process_prediction(task_id, raw),
                    "references": row["answers"],
                    "score": score,
                    "score_scale": SCORE_SCALE,
                    "protocol_sha256": prepared_manifest["protocol_sha256"],
                }
            )
        summaries.append(
            {
                "task": task_id,
                "num_examples": len(scores),
                "metric": RULES[task_id][0],
                "score": round(sum(scores) / len(scores), 2),
                "score_scale": SCORE_SCALE,
                "protocol_sha256": prepared_manifest["protocol_sha256"],
                "prepared_input_sha256": prepared_manifest["prepared_input_sha256"],
            }
        )
    metrics = {
        "schema_version": METRIC_SCHEMA,
        "experiment_id": config["experiment"]["id"],
        "suite_id": config["suite"]["id"],
        "run_id": run_manifest["run_id"],
        "model_id": config["model"]["model_id"],
        "mode": config["mode"]["id"],
        "client_git_commit": run_manifest["client_git_commit"],
        "server_git_commit": run_manifest["server_git_commit"],
        "server_provenance_verified": run_manifest["server_provenance_verified"],
        "external_server": True,
        "status": "success",
        "tasks": summaries,
    }
    run_dir = Path(run_dir)
    write_jsonl(run_dir / "per_example_metrics.jsonl", per_example)
    write_json(run_dir / "metrics.json", metrics)
    return metrics
