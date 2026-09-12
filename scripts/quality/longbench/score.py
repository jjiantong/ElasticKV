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
from .recovery import validate_scoring_artifacts
from .utils import write_json, write_jsonl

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
    *,
    allowed_statuses: frozenset[str] = frozenset({"success"}),
) -> dict[str, Any]:
    validation = validate_scoring_artifacts(
        config,
        tasks,
        prepared,
        predictions_path,
        run_dir,
        run_manifest,
        allowed_statuses=allowed_statuses,
    )
    indexed = validation["indexed"]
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
