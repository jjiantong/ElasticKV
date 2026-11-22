"""Minimal LongBench Phase 1 stage runner for an external vLLM server."""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "scripts.quality.longbench"

from scripts.benchmarks.collect_environment import (
    collect_client_environment,
    utc_now,
)

from .config import resolve_config, selected_tasks
from .prepare import prepare, task_paths, validate_prepared
from .recovery import (
    load_resolved_config,
    validate_config_snapshot,
    validate_recovery_candidate,
    validate_scoring_artifacts,
)
from .run import run_requests
from .score import score_run
from .summarize import summarize
from .utils import hash_file, hash_json, read_json, write_json


def _run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return f"{timestamp}-{uuid.uuid4().hex[:8]}"


def _load_prepared(
    config: Mapping[str, Any], tasks: Sequence[Mapping[str, Any]]
) -> dict[str, tuple[list[dict[str, Any]], dict[str, Any]]]:
    return {task["id"]: validate_prepared(config, task) for task in tasks}


def _prepare_or_load(
    config: Mapping[str, Any], tasks: Sequence[Mapping[str, Any]]
) -> dict[str, tuple[list[dict[str, Any]], dict[str, Any]]]:
    states = [
        all(path.exists() for path in task_paths(config, task["id"]))
        for task in tasks
    ]
    if all(states):
        return _load_prepared(config, tasks)
    if any(states):
        raise ValueError("prepared task set is partial; run --stage prepare")
    prepare(config, tasks)
    return _load_prepared(config, tasks)


def _new_run_dir(config: Mapping[str, Any], run_id: str) -> Path:
    return (
        Path(config["output"]["results_root"])
        / "runs"
        / config["experiment"]["id"]
        / config["model"]["id"]
        / config["mode"]["id"]
        / run_id
    )


def _start_manifest(
    config: Mapping[str, Any],
    tasks: Sequence[Mapping[str, Any]],
    prepared: Mapping[str, tuple[Any, Mapping[str, Any]]],
    run_id: str,
    endpoint: str,
    request_concurrency: int | None = None,
    server_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    client = collect_client_environment(
        Path(__file__).resolve().parents[3], [sys.executable, *sys.argv]
    )
    manifest = {
        "schema_version": 1,
        "experiment_id": config["experiment"]["id"],
        "suite_id": config["suite"]["id"],
        "run_id": run_id,
        "model_id": config["model"]["model_id"],
        "mode": config["mode"]["id"],
        "request_concurrency": (
            config["generation"]["concurrency"]
            if request_concurrency is None
            else request_concurrency
        ),
        "tasks": [task["id"] for task in tasks],
        "protocols": {
            task: manifest["protocol_sha256"]
            for task, (_, manifest) in prepared.items()
        },
        "external_server": True,
        "external_server_url": endpoint,
        "server_git_branch": None,
        "server_git_commit": None,
        "server_git_dirty": None,
        "server_worktree": None,
        "server_model_revision": None,
        "server_attention_backend": None,
        "server_provenance_verified": False,
        **client,
        "start_time": utc_now(),
        "end_time": None,
        "status": "running",
        "exception": None,
        "failed_stage": None,
        "inference_completed": False,
        "inference_end_time": None,
        "prediction_count": None,
        "predictions_sha256": None,
    }
    if server_provenance:
        manifest.update(server_provenance)
    return manifest


def _write_resolved(path: Path, config: Mapping[str, Any]) -> None:
    path.write_text(
        yaml.safe_dump(dict(config), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def _run_stage(
    config: Mapping[str, Any],
    tasks: Sequence[Mapping[str, Any]],
    prepared: Mapping[str, tuple[list[dict[str, Any]], dict[str, Any]]],
    endpoint: str,
    request_concurrency: int | None = None,
    server_provenance: Mapping[str, Any] | None = None,
    *, http_connector_limit: int | None = None,
) -> tuple[Path, dict[str, Any]]:
    run_id = _run_id()
    run_dir = _new_run_dir(config, run_id)
    run_dir.mkdir(parents=True)
    _write_resolved(run_dir / "resolved_config.yaml", config)
    manifest = _start_manifest(
        config,
        tasks,
        prepared,
        run_id,
        endpoint,
        request_concurrency,
        server_provenance,
    )
    write_json(run_dir / "run_manifest.json", manifest)
    # Emit the durable run location before inference so shell runners can report
    # and diagnose it even when a later stage raises.
    print(f"run_dir={run_dir}", flush=True)
    try:
        client_options = (
            {"http_connector_limit": http_connector_limit}
            if http_connector_limit is not None else {}
        )
        predictions = asyncio.run(
            run_requests(
                config,
                prepared,
                run_dir / "predictions.jsonl",
                endpoint,
                request_concurrency,
                **client_options,
            )
        )
        manifest.update(
            inference_completed=True,
            inference_end_time=utc_now(),
            prediction_count=len(predictions),
            predictions_sha256=hash_file(run_dir / "predictions.jsonl"),
        )
        write_json(run_dir / "run_manifest.json", manifest)
    except BaseException as exc:
        manifest["status"] = "failure"
        manifest["exception"] = f"{type(exc).__name__}: {exc}"
        manifest["failed_stage"] = "run"
        manifest["end_time"] = utc_now()
        write_json(run_dir / "run_manifest.json", manifest)
        raise
    return run_dir, manifest


def _score_configuration(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    stored = load_resolved_config(run_dir)
    supplied = (args.config, args.model, args.mode)
    if any(supplied):
        if not all(supplied):
            raise SystemExit(
                "--stage score requires either all of --config/--model/--mode "
                "or none of them"
            )
        requested = resolve_config(args.config, args.model, args.mode)
        # A run-local --results-root override is recorded only in the resolved
        # snapshot. Reuse it unless the caller explicitly supplies the override.
        requested["output"]["results_root"] = str(
            Path(
                args.results_root or stored["output"]["results_root"]
            ).resolve()
        )
        if hash_json(requested) != hash_json(stored):
            raise ValueError(
                "resolved run config differs from requested configuration"
            )
    elif args.results_root and Path(args.results_root).resolve() != Path(
        stored["output"]["results_root"]
    ).resolve():
        raise ValueError("--results-root differs from resolved run config")
    return stored


def _recover_score(
    config: Mapping[str, Any],
    tasks: Sequence[Mapping[str, Any]],
    prepared: Mapping[str, tuple[list[dict[str, Any]], dict[str, Any]]],
    run_dir: Path,
    manifest: dict[str, Any],
) -> None:
    validation = validate_recovery_candidate(
        config, tasks, prepared, run_dir, manifest
    )
    history = manifest.setdefault("recovery_history", [])
    if not isinstance(history, list):
        raise ValueError("run manifest recovery_history is not a list")
    attempt = {
        "kind": "offline_score_and_summarize",
        "start_time": utc_now(),
        "end_time": None,
        "status": "running",
        "failed_stage": None,
        "previous_status": manifest.get("status"),
        "previous_exception": manifest.get("exception"),
        "previous_failed_stage": manifest.get("failed_stage"),
        "previous_end_time": manifest.get("end_time"),
        "prediction_count": validation["prediction_count"],
        "predictions_sha256": validation["predictions_sha256"],
        "client": collect_client_environment(
            Path(__file__).resolve().parents[3], [sys.executable, *sys.argv]
        ),
    }
    history.append(attempt)
    manifest.update(
        inference_completed=True,
        prediction_count=validation["prediction_count"],
        predictions_sha256=validation["predictions_sha256"],
    )
    write_json(run_dir / "run_manifest.json", manifest)

    active_stage = "score"
    try:
        score_run(
            config,
            tasks,
            prepared,
            run_dir / "predictions.jsonl",
            run_dir,
            manifest,
            allowed_statuses=frozenset({"failure"}),
        )
        if hash_file(run_dir / "predictions.jsonl") != validation[
            "predictions_sha256"
        ]:
            raise RuntimeError("predictions changed during offline scoring")
        manifest.update(status="success", exception=None, failed_stage=None)
        write_json(run_dir / "run_manifest.json", manifest)

        active_stage = "summarize"
        protocols = {
            task: item[1]["protocol_sha256"] for task, item in prepared.items()
        }
        rows = summarize(config, protocols)
        attempt.update(
            status="success",
            end_time=utc_now(),
            summary_rows=len(rows),
        )
        manifest["recovered_offline"] = True
        manifest["end_time"] = attempt["end_time"]
        write_json(run_dir / "run_manifest.json", manifest)
        print(
            f"recovered run: {run_dir} "
            f"({validation['prediction_count']} predictions, {len(rows)} summary rows)"
        )
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
        attempt.update(
            status="failure",
            end_time=utc_now(),
            failed_stage=active_stage,
            exception=failure,
        )
        manifest.update(
            status="failure",
            exception=failure,
            failed_stage=active_stage,
            end_time=attempt["end_time"],
        )
        write_json(run_dir / "run_manifest.json", manifest)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--model")
    parser.add_argument("--mode")
    parser.add_argument("--tasks")
    parser.add_argument(
        "--stage",
        choices=("prepare", "run", "score", "summarize", "all"),
        required=True,
    )
    parser.add_argument("--external-server")
    parser.add_argument("--request-concurrency", type=int)
    parser.add_argument("--results-root")
    parser.add_argument("--server-git-branch")
    parser.add_argument("--server-git-commit")
    parser.add_argument("--server-git-dirty", choices=("true", "false"))
    parser.add_argument("--server-worktree")
    parser.add_argument("--server-model-revision")
    parser.add_argument("--server-attention-backend")
    parser.add_argument("--server-provenance-verified", action="store_true")
    parser.add_argument("--run-dir")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.request_concurrency is not None and args.request_concurrency <= 0:
        raise SystemExit("--request-concurrency must be a positive integer")
    if args.stage == "score":
        if not args.run_dir:
            raise SystemExit("--stage score requires --run-dir")
        run_dir = Path(args.run_dir).resolve()
        config = _score_configuration(args, run_dir)
        names = args.tasks.split(",") if args.tasks else None
        tasks = selected_tasks(config, names)
        prepared = _load_prepared(config, tasks)
        manifest = read_json(run_dir / "run_manifest.json")
        if manifest.get("status") == "failure":
            _recover_score(config, tasks, prepared, run_dir, manifest)
        else:
            validate_config_snapshot(config, run_dir)
            validate_scoring_artifacts(
                config,
                tasks,
                prepared,
                run_dir / "predictions.jsonl",
                run_dir,
                manifest,
                enforce_run_location=True,
            )
            score_run(
                config,
                tasks,
                prepared,
                run_dir / "predictions.jsonl",
                run_dir,
                manifest,
            )
        return 0

    if not all((args.config, args.model, args.mode)):
        raise SystemExit(
            f"--stage {args.stage} requires --config, --model, and --mode"
        )
    config = resolve_config(args.config, args.model, args.mode)
    if args.results_root:
        config["output"]["results_root"] = str(Path(args.results_root).resolve())
    names = args.tasks.split(",") if args.tasks else None
    tasks = selected_tasks(config, names)
    if args.stage == "prepare":
        prepare(config, tasks)
        return 0
    prepared = (
        _prepare_or_load(config, tasks)
        if args.stage == "all"
        else _load_prepared(config, tasks)
    )
    if args.stage == "summarize":
        protocols = {
            task: manifest["protocol_sha256"]
            for task, (_, manifest) in prepared.items()
        }
        rows = summarize(config, protocols)
        print(f"summary: {len(rows)} rows")
        return 0
    endpoint = args.external_server or config["client"]["external_server"]
    server_provenance = {
        key: value
        for key, value in {
            "server_git_branch": args.server_git_branch,
            "server_git_commit": args.server_git_commit,
            "server_git_dirty": (
                args.server_git_dirty == "true"
                if args.server_git_dirty is not None
                else None
            ),
            "server_worktree": args.server_worktree,
            "server_model_revision": args.server_model_revision,
            "server_attention_backend": args.server_attention_backend,
            "server_provenance_verified": args.server_provenance_verified,
        }.items()
        if value is not None
    }
    if args.server_provenance_verified and not all(
        (args.server_git_commit, args.server_worktree, args.server_model_revision)
    ):
        raise SystemExit(
            "--server-provenance-verified requires server commit, worktree, "
            "and model revision"
        )
    run_dir, manifest = _run_stage(
        config,
        tasks,
        prepared,
        endpoint,
        args.request_concurrency,
        server_provenance,
    )
    active_stage = "run"
    try:
        manifest["status"] = "success"
        if args.stage == "all":
            active_stage = "score"
            score_run(
                config,
                tasks,
                prepared,
                run_dir / "predictions.jsonl",
                run_dir,
                manifest,
            )
            protocols = {
                task: item[1]["protocol_sha256"] for task, item in prepared.items()
            }
            active_stage = "summarize"
            summarize(config, protocols)
        manifest["status"] = "success"
        manifest["exception"] = None
        manifest["failed_stage"] = None
    except BaseException as exc:
        manifest["status"] = "failure"
        manifest["exception"] = f"{type(exc).__name__}: {exc}"
        manifest["failed_stage"] = active_stage
        raise
    finally:
        manifest["end_time"] = utc_now()
        write_json(run_dir / "run_manifest.json", manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
