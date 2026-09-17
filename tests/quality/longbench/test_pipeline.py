from __future__ import annotations

import asyncio
import copy
from pathlib import Path

import pytest
from aiohttp import web

from scripts.quality.longbench import run_suite
from scripts.quality.longbench.prepare import (
    prepare_task,
    validate_prepared,
)
from scripts.quality.longbench.run import run_requests
from scripts.quality.longbench.run_suite import _start_manifest
from scripts.quality.longbench.score import score_run
from scripts.quality.longbench.summarize import summarize
from scripts.quality.longbench.utils import read_jsonl, write_json, write_jsonl

from .conftest import FakeTokenizer


def test_external_provenance_and_two_request_pipeline(config, monkeypatch):
    task = copy.deepcopy(config["suite"]["tasks"][1])
    task["prompt"] = "{context} {input}"
    config["suite"]["sampling"]["max_examples_per_task"] = 2
    examples = [
        {"context": f"context {i}", "input": "question", "answers": ["answer"]}
        for i in range(2)
    ]
    metadata = {
        "dataset_repo": config["suite"]["dataset"]["repo_id"],
        "dataset_requested_revision": config["suite"]["dataset"]["revision"],
        "dataset_resolved_revision": "dataset-sha",
        "archive_filename": "data.zip",
        "archive_sha256": "archive-sha",
        "task_jsonl_sha256": {task["id"]: "task-sha"},
    }
    revisions = {
        "model_resolved_revision": "model-sha",
        "tokenizer_resolved_revision": "tokenizer-sha",
    }
    prepare_task(
        config, task, examples, FakeTokenizer(), metadata, revisions
    )
    rows, prepared_manifest = validate_prepared(config, task)
    prepared = {task["id"]: (rows, prepared_manifest)}
    monkeypatch.setattr(
        "scripts.quality.longbench.run_suite.collect_client_environment",
        lambda *_: {
            "client_git_branch": "client-branch",
            "client_git_commit": "client-commit",
            "client_git_dirty": True,
        },
    )
    manifest = _start_manifest(
        config, [task], prepared, "fixture-run", "http://external", 2
    )
    assert manifest["client_git_commit"] == "client-commit"
    assert manifest["server_git_commit"] is None
    assert manifest["server_model_revision"] is None
    assert manifest["server_provenance_verified"] is False
    assert manifest["request_concurrency"] == 2
    assert _start_manifest(
        config, [task], prepared, "default-run", "http://external"
    )["request_concurrency"] == config["generation"]["concurrency"]

    async def exercise(request_concurrency, run_name):
        received = []
        completion_order = []
        active = max_active = 0
        second_started = asyncio.Event()

        async def completion(request):
            nonlocal active, max_active
            payload = await request.json()
            request_number = len(received)
            received.append(payload)
            active += 1
            max_active = max(max_active, active)
            if request_concurrency == 2:
                if request_number == 0:
                    await second_started.wait()
                    await asyncio.sleep(0.01)
                else:
                    second_started.set()
            completion_order.append(request_number)
            active -= 1
            return web.json_response(
                {
                    "choices": [{"text": "answer", "token_ids": [1]}],
                    "usage": {"completion_tokens": 1},
                }
            )

        app = web.Application()
        app.router.add_post("/v1/completions", completion)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        run_dir = (
            Path(config["output"]["results_root"])
            / "runs"
            / config["experiment"]["id"]
            / config["model"]["id"]
            / config["mode"]["id"]
            / run_name
        )
        try:
            predictions = await run_requests(
                config,
                prepared,
                run_dir / "predictions.jsonl",
                f"http://127.0.0.1:{port}",
                request_concurrency,
            )
        finally:
            await runner.cleanup()
        return run_dir, predictions, received, completion_order, max_active

    _, default_predictions, _, default_order, default_max_active = asyncio.run(
        exercise(None, "default-run")
    )
    assert default_max_active == 1
    assert default_order == [0, 1]
    run_dir, predictions, received, completion_order, max_active = asyncio.run(
        exercise(2, "fixture-run")
    )
    assert len(predictions) == len(received) == 2
    assert max_active == 2
    assert completion_order == [1, 0]
    assert [row["ordinal"] for row in predictions] == [0, 1]
    assert [row["source_index"] for row in predictions] == [0, 1]
    assert [row["ordinal"] for row in default_predictions] == [0, 1]
    assert all(request["add_special_tokens"] is False for request in received)
    assert all("min_tokens" not in request for request in received)
    assert all("stop_token_ids" not in request for request in received)
    assert all(
        row["prepared_input_sha256"] == prepared_manifest["prepared_input_sha256"]
        and row["protocol_sha256"] == prepared_manifest["protocol_sha256"]
        for row in predictions
    )
    manifest["status"] = "success"
    write_json(run_dir / "run_manifest.json", manifest)
    metrics = score_run(
        config,
        [task],
        prepared,
        run_dir / "predictions.jsonl",
        run_dir,
        manifest,
    )
    assert metrics["tasks"][0]["score"] == 100
    assert len(read_jsonl(run_dir / "per_example_metrics.jsonl")) == 2

    failed = copy.deepcopy(metrics)
    failed["status"] = "failure"
    failed_path = run_dir.parent / "failed" / "metrics.json"
    write_json(failed_path, failed)
    mismatch = copy.deepcopy(metrics)
    mismatch["tasks"][0]["protocol_sha256"] = "other-protocol"
    write_json(run_dir.parent / "mismatch" / "metrics.json", mismatch)
    summary = summarize(
        config, {task["id"]: prepared_manifest["protocol_sha256"]}
    )
    assert len(summary) == 1
    assert summary[0]["request_concurrency"] == 2
    assert summary[0]["base_ratio"] is None
    manifest["base_ratio"] = 0.05
    write_json(run_dir / "run_manifest.json", manifest)
    assert summarize(config, {task["id"]: prepared_manifest["protocol_sha256"]})[
        0
    ]["base_ratio"] == 0.05


def test_empty_predictions_are_successful_and_score_zero(config, tmp_path):
    task = config["suite"]["tasks"][0]
    rows = [
        {
            "ordinal": index,
            "source_index": index,
            "prompt_token_ids": [index + 1],
            "answers": ["answer"],
        }
        for index in range(2)
    ]
    prepared_manifest = {
        "prepared_input_sha256": "input-sha",
        "protocol_sha256": "protocol-sha",
    }
    prepared = {task["id"]: (rows, prepared_manifest)}
    config["client"]["max_retries"] = 2
    predictions_path = tmp_path / "predictions.jsonl"
    calls = 0

    async def exercise():
        nonlocal calls

        async def completion(_request):
            nonlocal calls
            text = ("", " \n\t")[calls]
            finish_reason = ("stop", "length")[calls]
            calls += 1
            return web.json_response(
                {
                    "choices": [
                        {
                            "text": text,
                            "token_ids": [],
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {"completion_tokens": 0},
                }
            )

        app = web.Application()
        app.router.add_post("/v1/completions", completion)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            return await run_requests(
                config,
                prepared,
                predictions_path,
                f"http://127.0.0.1:{port}",
            )
        finally:
            await runner.cleanup()

    predictions = asyncio.run(exercise())
    assert calls == 2
    assert [row["raw_generated_text"] for row in predictions] == ["", " \n\t"]
    assert [row["finish_reason"] for row in predictions] == ["stop", "length"]
    assert all(row["error"] is None for row in predictions)
    assert read_jsonl(predictions_path) == predictions

    run_manifest = {
        "experiment_id": config["experiment"]["id"],
        "suite_id": config["suite"]["id"],
        "model_id": config["model"]["model_id"],
        "mode": config["mode"]["id"],
        "status": "success",
        "tasks": [task["id"]],
        "protocols": {task["id"]: "protocol-sha"},
        "run_id": "empty-predictions",
        "client_git_commit": "client-commit",
        "server_git_commit": "server-commit",
        "server_worktree": "/fixture/server",
        "server_model_revision": config["model"]["revision"],
        "server_provenance_verified": True,
    }
    metrics = score_run(
        config,
        [task],
        prepared,
        predictions_path,
        tmp_path,
        run_manifest,
    )
    assert metrics["tasks"][0]["score"] == 0
    scores = [
        row["score"]
        for row in read_jsonl(tmp_path / "per_example_metrics.jsonl")
    ]
    assert scores == [
        0,
        0,
    ]


def test_classification_scoring_uses_prepared_all_classes(config, tmp_path):
    task = {"id": "trec"}
    prepared = {
        "trec": (
            [
                {
                    "ordinal": 0,
                    "source_index": 0,
                    "answers": ["coarse label"],
                    "all_classes": ["coarse", "coarse label"],
                }
            ],
            {
                "prepared_input_sha256": "input-sha",
                "protocol_sha256": "protocol-sha",
            },
        )
    }
    predictions_path = tmp_path / "predictions.jsonl"
    write_jsonl(
        predictions_path,
        [
            {
                "task": "trec",
                "ordinal": 0,
                "source_index": 0,
                "raw_generated_text": "coarse label\nexplanation",
                "error": None,
                "prepared_input_sha256": "input-sha",
                "protocol_sha256": "protocol-sha",
            }
        ],
    )
    manifest = {
        "experiment_id": config["experiment"]["id"],
        "suite_id": config["suite"]["id"],
        "model_id": config["model"]["model_id"],
        "mode": config["mode"]["id"],
        "status": "success",
        "tasks": ["trec"],
        "protocols": {"trec": "protocol-sha"},
        "run_id": "classification",
        "client_git_commit": "client-commit",
        "server_git_commit": "server-commit",
        "server_worktree": "/fixture/server",
        "server_model_revision": config["model"]["revision"],
        "server_provenance_verified": True,
    }
    metrics = score_run(
        config,
        [task],
        prepared,
        predictions_path,
        tmp_path,
        manifest,
    )
    assert metrics["tasks"][0]["score"] == 100


@pytest.mark.parametrize(
    ("status", "text", "expected_error", "expected_finish_reason"),
    [
        (200, None, "generated text is not a string", "stop"),
        (500, "answer", "HTTP 500", None),
    ],
)
def test_invalid_completion_responses_still_fail(
    config,
    tmp_path,
    status,
    text,
    expected_error,
    expected_finish_reason,
):
    task = config["suite"]["tasks"][0]
    rows = [
        {
            "ordinal": 0,
            "source_index": 0,
            "prompt_token_ids": [1],
            "answers": ["answer"],
        }
    ]
    prepared = {
        task["id"]: (
            rows,
            {
                "prepared_input_sha256": "input-sha",
                "protocol_sha256": "protocol-sha",
            },
        )
    }
    config["client"]["max_retries"] = 1
    predictions_path = tmp_path / "predictions.jsonl"
    calls = 0

    async def exercise():
        nonlocal calls

        async def completion(_request):
            nonlocal calls
            calls += 1
            return web.json_response(
                {
                    "choices": [
                        {
                            "text": text,
                            "token_ids": [],
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"completion_tokens": 0},
                },
                status=status,
            )

        app = web.Application()
        app.router.add_post("/v1/completions", completion)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            await run_requests(
                config,
                prepared,
                predictions_path,
                f"http://127.0.0.1:{port}",
            )
        finally:
            await runner.cleanup()

    with pytest.raises(RuntimeError, match=r"request\(s\) failed"):
        asyncio.run(exercise())
    assert calls == 2
    artifact = read_jsonl(predictions_path)[0]
    assert expected_error in artifact["error"]
    assert artifact["finish_reason"] == expected_finish_reason


def test_stage_all_marks_manifest_failed_when_score_fails(
    config, tmp_path, monkeypatch
):
    task = config["suite"]["tasks"][1]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = {"run_id": "run", "status": "running", "exception": None}
    monkeypatch.setattr(run_suite, "resolve_config", lambda *_: config)
    monkeypatch.setattr(run_suite, "selected_tasks", lambda *_: [task])
    monkeypatch.setattr(run_suite, "_prepare_or_load", lambda *_: {"qasper": ([], {})})
    monkeypatch.setattr(
        run_suite, "_run_stage", lambda *_: (run_dir, manifest)
    )
    monkeypatch.setattr(
        run_suite,
        "score_run",
        lambda *_: (_ for _ in ()).throw(RuntimeError("score failed")),
    )
    with pytest.raises(RuntimeError, match="score failed"):
        run_suite.main(
            [
                "--config", "unused",
                "--model", "llama31_8b_instruct",
                "--mode", "native_fp16",
                "--stage", "all",
            ]
        )
    saved = __import__("json").loads((run_dir / "run_manifest.json").read_text())
    assert saved["status"] == "failure"
    assert saved["exception"] == "RuntimeError: score failed"
    assert saved["failed_stage"] == "score"
    assert saved["end_time"]
