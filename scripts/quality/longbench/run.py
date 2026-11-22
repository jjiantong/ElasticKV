"""Call an external vLLM /v1/completions server without resume semantics."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import aiohttp

from .utils import write_jsonl


def build_request_payload(
    config: Mapping[str, Any],
    task: Mapping[str, Any],
    row: Mapping[str, Any],
) -> dict[str, Any]:
    payload = {
        "model": config["model"]["model_id"],
        "prompt": row["prompt_token_ids"],
        "add_special_tokens": False,
        "max_tokens": task["max_new_tokens"],
        "temperature": config["generation"]["temperature"],
        "top_p": config["generation"]["top_p"],
        "seed": config["generation"]["seed"],
        "stream": False,
    }
    for field in ("min_tokens", "stop_token_ids"):
        if field in row:
            payload[field] = row[field]
    return payload


async def _one(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    endpoint: str,
    config: Mapping[str, Any],
    task: Mapping[str, Any],
    row: Mapping[str, Any],
    input_hash: str,
    protocol_hash: str,
) -> dict[str, Any]:
    payload = build_request_payload(config, task, row)
    status, error, body, finish_reason = None, None, None, None
    started = time.perf_counter()
    async with semaphore:
        for attempt in range(config["client"]["max_retries"] + 1):
            finish_reason = None
            try:
                async with session.post(endpoint, json=payload) as response:
                    status = response.status
                    body = await response.json()
                    if not 200 <= status < 300:
                        raise RuntimeError(f"HTTP {status}: {body}")
                choice = body["choices"][0]
                text = choice["text"]
                finish_reason = choice.get("finish_reason")
                if not isinstance(text, str):
                    raise RuntimeError("generated text is not a string")
                output_tokens = (body.get("usage") or {}).get("completion_tokens")
                if not isinstance(output_tokens, int):
                    raise RuntimeError("response lacks completion_tokens")
                return {
                    "schema_version": 1,
                    "task": task["id"],
                    "ordinal": row["ordinal"],
                    "source_index": row["source_index"],
                    "raw_generated_text": text,
                    "generated_token_ids": choice.get("token_ids"),
                    "finish_reason": finish_reason,
                    "output_token_count": output_tokens,
                    "request_latency_seconds": time.perf_counter() - started,
                    "http_status": status,
                    "error": None,
                    "prepared_input_sha256": input_hash,
                    "protocol_sha256": protocol_hash,
                }
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                if attempt < config["client"]["max_retries"]:
                    await asyncio.sleep(min(2**attempt, 5))
    return {
        "schema_version": 1,
        "task": task["id"],
        "ordinal": row["ordinal"],
        "source_index": row["source_index"],
        "raw_generated_text": None,
        "generated_token_ids": None,
        "finish_reason": finish_reason,
        "output_token_count": None,
        "request_latency_seconds": time.perf_counter() - started,
        "http_status": status,
        "error": error,
        "prepared_input_sha256": input_hash,
        "protocol_sha256": protocol_hash,
    }


async def run_requests(
    config: Mapping[str, Any],
    prepared: Mapping[
        str, tuple[Sequence[Mapping[str, Any]], Mapping[str, Any]]
    ],
    output: str | Path,
    external_server: str | None = None,
    request_concurrency: int | None = None,
    http_connector_limit: int | None = None,
) -> list[dict[str, Any]]:
    endpoint = (
        external_server or config["client"]["external_server"]
    ).rstrip("/") + "/v1/completions"
    timeout = aiohttp.ClientTimeout(total=config["client"]["request_timeout_seconds"])
    concurrency = (
        config["generation"]["concurrency"]
        if request_concurrency is None
        else request_concurrency
    )
    if not isinstance(concurrency, int) or concurrency <= 0:
        raise ValueError("request concurrency must be a positive integer")
    semaphore = asyncio.Semaphore(concurrency)
    client_options = {}
    if http_connector_limit is not None:
        if type(http_connector_limit) is not int or http_connector_limit <= 0:
            raise ValueError("HTTP connector limit must be a positive integer")
        client_options["connector"] = aiohttp.TCPConnector(limit=http_connector_limit)
    tasks_by_id = {task["id"]: task for task in config["suite"]["tasks"]}
    calls = []
    async with aiohttp.ClientSession(timeout=timeout, **client_options) as session:
        for task_id, (rows, manifest) in prepared.items():
            for row in rows:
                calls.append(
                    _one(
                        session,
                        semaphore,
                        endpoint,
                        config,
                        tasks_by_id[task_id],
                        row,
                        manifest["prepared_input_sha256"],
                        manifest["protocol_sha256"],
                    )
                )
        results = await asyncio.gather(*calls)
    results.sort(key=lambda row: (list(prepared).index(row["task"]), row["ordinal"]))
    write_jsonl(output, results)
    failures = [row for row in results if row["error"]]
    if failures:
        raise RuntimeError(
            f"{len(failures)} request(s) failed; first error: {failures[0]['error']}"
        )
    return results
