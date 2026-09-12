"""Score complete predictions with frozen official LongBench v1 metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .official_metrics import (
    RULES,
    SCORE_SCALE,
    process_prediction,
    score_example,
)
from .utils import read_jsonl, write_json, write_jsonl

METRIC_SCHEMA = 1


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
    expected_run = {
        "experiment_id": config["experiment"]["id"],
        "suite_id": config["suite"]["id"],
        "model_id": config["model"]["model_id"],
        "mode": config["mode"]["id"],
        "status": "success",
    }
    for key, value in expected_run.items():
        if run_manifest.get(key) != value:
            raise ValueError(f"run manifest mismatch: {key}")
    predictions = read_jsonl(predictions_path)
    indexed = {}
    for prediction in predictions:
        key = (prediction.get("task"), prediction.get("source_index"))
        if key in indexed:
            raise ValueError(f"duplicate prediction: {key}")
        indexed[key] = prediction
    per_example, summaries = [], []
    for task in tasks:
        task_id = task["id"]
        rows, prepared_manifest = prepared[task_id]
        if run_manifest.get("protocols", {}).get(task_id) != prepared_manifest[
            "protocol_sha256"
        ]:
            raise ValueError(f"{task_id}: run manifest protocol mismatch")
        expected_indices = [row["source_index"] for row in rows]
        actual = [
            key[1] for key in indexed if key[0] == task_id
        ]
        if len(actual) != len(expected_indices) or set(actual) != set(expected_indices):
            raise ValueError(f"{task_id}: prediction count/source indices mismatch")
        scores = []
        for row in rows:
            prediction = indexed[(task_id, row["source_index"])]
            if prediction.get("error"):
                raise ValueError(f"{task_id}: failed prediction cannot be scored")
            if prediction.get("prepared_input_sha256") != prepared_manifest[
                "prepared_input_sha256"
            ]:
                raise ValueError(f"{task_id}: prediction input hash mismatch")
            if prediction.get("protocol_sha256") != prepared_manifest["protocol_sha256"]:
                raise ValueError(f"{task_id}: prediction protocol hash mismatch")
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
