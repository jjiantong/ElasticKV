# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import msgspec
import numpy as np

import vllm.envs as envs
from vllm.entrypoints.openai import api_server as api_server_module
from vllm.v1.core.elastic_block_state import (
    ElasticBlockRepresentation,
    LogicalBlockStateTable,
)
from vllm.v1.core.kv_cache_manager import (
    HotpathNativeFullDemotionCandidate,
    KVCacheManager,
)
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import (
    EngineCoreOutputs,
    EngineCoreOutputsWithWorkloadTelemetry,
)
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.kv_offload.elastic_restore import ElasticKVRestoreCompletedEvent


REPO_ROOT = Path(__file__).resolve().parents[2]
CLIENT_PATH = REPO_ROOT / "scripts/evaluation/7_mooncake_trace_client.py"


def _load_eval7_client():
    module_name = "eval7_workload_telemetry_client_test_module"
    spec = importlib.util.spec_from_file_location(module_name, CLIENT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    evaluation_dir = str(CLIENT_PATH.parent)
    sys.path.insert(0, evaluation_dir)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(evaluation_dir)
    return module


CLIENT = _load_eval7_client()


def _trace_request(output_length: int = 4):
    return CLIENT.TraceRequest(
        source_line=1,
        ordinal=0,
        raw_timestamp_ms=Decimal("0"),
        input_length=1,
        output_length=output_length,
        request_key="request-0",
        metadata={},
    )


def _prepared_request(output_length: int = 4):
    return CLIENT.PreparedRequest(
        source_line=1,
        ordinal=0,
        request_key="request-0",
        raw_timestamp_ms="0",
        target_arrival_s=0.0,
        input_length=1,
        output_length=output_length,
        total_length=1 + output_length,
        prompt_token_sha256="digest",
        request_body=b"{}",
    )


def _sse(payload: object) -> bytes:
    if payload == "[DONE]":
        body = "[DONE]"
    else:
        body = json.dumps(payload, separators=(",", ":"))
    return f"data: {body}\n\n".encode()


def _token_chunk(token_ids: list[int], *, text: str = "x") -> bytes:
    return _sse(
        {
            "choices": [
                {
                    "index": 0,
                    "text": text,
                    "token_ids": token_ids,
                    "finish_reason": None,
                }
            ]
        }
    )


def _finished_stream(completion_tokens: int) -> bytes:
    return b"".join(
        (
            _sse(
                {
                    "choices": [
                        {
                            "index": 0,
                            "text": "",
                            "token_ids": [],
                            "finish_reason": "length",
                        }
                    ]
                }
            ),
            _sse(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": completion_tokens,
                        "total_tokens": 1 + completion_tokens,
                    },
                }
            ),
            _sse("[DONE]"),
        )
    )


class _FakeContent:
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks

    async def iter_any(self):
        for chunk in self.chunks:
            yield chunk


class _FakeResponse:
    def __init__(self, chunks: list[bytes]) -> None:
        self.status = 200
        self.content = _FakeContent(chunks)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def text(self) -> str:
        return ""


class _FakeSession:
    def __init__(self, chunks: list[bytes]) -> None:
        self.response = _FakeResponse(chunks)

    def post(self, *args: object, **kwargs: object) -> _FakeResponse:
        return self.response


async def _dispatch(
    chunks: list[bytes],
    raw_telemetry: Any | None,
    *,
    output_length: int = 4,
):
    start_event = asyncio.Event()
    origin_holder = [asyncio.get_running_loop().time()]
    start_event.set()
    progress = {"total": 1, "completed": 0, "successful": 0, "failed": 0}
    return await CLIENT.dispatch_request(
        _prepared_request(output_length),
        _FakeSession(chunks),
        "http://127.0.0.1/v1/completions",
        start_event,
        origin_holder,
        progress,
        100,
        raw_telemetry,
    )


def test_unified_gate_and_payload_are_default_off(monkeypatch) -> None:
    for value in (None, "", "0", "false", "FALSE", "unexpected"):
        if value is None:
            monkeypatch.delenv(CLIENT.WORKLOAD_TELEMETRY_ENV, raising=False)
        else:
            monkeypatch.setenv(CLIENT.WORKLOAD_TELEMETRY_ENV, value)
        assert CLIENT.workload_telemetry_enabled() is False

    for value in ("1", "true", "TRUE"):
        monkeypatch.setenv(CLIENT.WORKLOAD_TELEMETRY_ENV, value)
        assert CLIENT.workload_telemetry_enabled() is True

    getter = envs.environment_variables["ELASTICKV_WORKLOAD_TELEMETRY"]
    monkeypatch.delenv("ELASTICKV_WORKLOAD_TELEMETRY", raising=False)
    assert getter() is False
    monkeypatch.setenv("ELASTICKV_WORKLOAD_TELEMETRY", "true")
    assert getter() is True

    off = CLIENT.prepare_requests(
        [_trace_request()], Decimal("0"), CLIENT.MODEL, [17], 0
    )
    on = CLIENT.prepare_requests(
        [_trace_request()],
        Decimal("0"),
        CLIENT.MODEL,
        [17],
        0,
        workload_telemetry=True,
    )
    assert "return_token_ids" not in json.loads(off[0].request_body)
    assert json.loads(on[0].request_body)["return_token_ids"] is True


def test_client_coalescing_split_sse_and_token_count_validation(monkeypatch) -> None:
    first_read = _token_chunk([10, 11], text="") + _token_chunk([12])
    split_event = _token_chunk([13])
    chunks = [
        first_read,
        split_event[:11],
        split_event[11:] + _finished_stream(4),
    ]
    clock_values = iter((100, 200, 300, 400))
    monkeypatch.setattr(CLIENT.time, "monotonic_ns", lambda: next(clock_values))
    raw = CLIENT.RequestWorkloadTelemetry(ordinal=0, request_key="request-0")

    result = asyncio.run(_dispatch(chunks, raw))

    assert result.success, result.error
    assert raw.actual_dispatch_monotonic_ns == 100
    assert raw.token_arrivals == [(200, 2), (200, 1), (400, 1)]
    assert raw.delta_token_count == result.actual_generated_tokens == 4


def test_client_mismatch_is_explicit_failure_and_off_calls_no_raw_clock(
    monkeypatch,
) -> None:
    mismatch_chunks = [_token_chunk([10, 11, 12]) + _finished_stream(4)]
    values = iter((100, 200))
    monkeypatch.setattr(CLIENT.time, "monotonic_ns", lambda: next(values))
    raw = CLIENT.RequestWorkloadTelemetry(ordinal=0, request_key="request-0")
    mismatch = asyncio.run(_dispatch(mismatch_chunks, raw))
    assert not mismatch.success
    assert "telemetry delta token mismatch" in mismatch.error
    assert "telemetry traced output mismatch" in mismatch.error

    def _unexpected_clock() -> int:
        raise AssertionError("telemetry clock called while disabled")

    monkeypatch.setattr(CLIENT.time, "monotonic_ns", _unexpected_clock)
    complete_chunks = [_token_chunk([10, 11, 12, 13]) + _finished_stream(4)]
    off = asyncio.run(_dispatch(complete_chunks, None))
    assert off.success, off.error


def test_client_npz_is_raw_and_compact(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(CLIENT.socket, "gethostname", lambda: "same-node")
    first = CLIENT.RequestWorkloadTelemetry(
        ordinal=1,
        request_key="b",
        actual_dispatch_monotonic_ns=20,
        token_arrivals=[(30, 2)],
        delta_token_count=2,
    )
    second = CLIENT.RequestWorkloadTelemetry(
        ordinal=0,
        request_key="a",
        actual_dispatch_monotonic_ns=10,
        token_arrivals=[(11, 1), (12, 1)],
        delta_token_count=2,
    )
    path = tmp_path / "workload_telemetry.npz"
    CLIENT.write_workload_telemetry(path, 5, [first, second])

    with np.load(path, allow_pickle=False) as artifact:
        assert set(artifact.files) == {
            "schema_version",
            "hostname",
            "replay_origin_monotonic_ns",
            "request_ordinals",
            "request_keys",
            "actual_dispatch_monotonic_ns",
            "event_offsets",
            "event_arrival_monotonic_ns",
            "delta_token_counts",
        }
        assert artifact["hostname"].item() == "same-node"
        assert artifact["request_ordinals"].tolist() == [0, 1]
        assert artifact["event_offsets"].tolist() == [0, 2, 3]
        assert artifact["event_arrival_monotonic_ns"].tolist() == [11, 12, 30]
        assert artifact["delta_token_counts"].tolist() == [1, 1, 2]
        assert not any(
            "tbt" in field or "ratio" in field or "effective" in field
            for field in artifact.files
        )


def _resident_oracle(table: LogicalBlockStateTable) -> tuple[int, int]:
    base = 0
    full = 0
    for pair in table.pairs_by_id.values():
        if not table._pair_is_complete(pair.pair_id):
            continue
        if pair.representation == ElasticBlockRepresentation.BASE:
            base += 1
        elif pair.representation in (
            ElasticBlockRepresentation.NATIVE_FULL,
            ElasticBlockRepresentation.ELASTIC_FULL,
        ):
            full += 1
    return base, full


def _assert_resident_counts(table: LogicalBlockStateTable) -> None:
    assert table.get_workload_telemetry_resident_pair_counts() == _resident_oracle(
        table
    )


class _DemotionBlockPool:
    def __init__(self) -> None:
        self.null_block = KVCacheBlock(-1, is_null=True)
        self.evicted: set[int] = set()
        self.freed: list[int] = []

    def evict_blocks(self, block_ids: set[int]) -> None:
        self.evicted.update(block_ids)

    def free_blocks(self, blocks: list[KVCacheBlock]) -> None:
        self.freed.extend(block.block_id for block in blocks)


def _demote_complete_pair(
    table: LogicalBlockStateTable,
    request_id: str,
    block_ids: tuple[int, int],
) -> tuple[KVCacheManager, int]:
    pair = table.get_pair_by_request_pair_id_in_req(request_id, 0)
    assert pair is not None
    manager = object.__new__(KVCacheManager)
    manager.logical_block_state_table = table
    manager._workload_telemetry_enabled = True
    manager.block_pool = _DemotionBlockPool()
    request_blocks = [KVCacheBlock(block_ids[0]), KVCacheBlock(block_ids[1])]
    manager._get_request_block_list = lambda queried: request_blocks
    manager.classify_hotpath_demotion_candidate_staleness = (
        lambda candidate, historical_computed_frontier=None: None
    )
    demoted_pairs, freed_blocks = manager.commit_hotpath_native_full_pairs_to_base(
        [
            HotpathNativeFullDemotionCandidate(
                request_id=request_id,
                pair_id=pair.pair_id,
                pair_id_in_req=0,
                pair_gpu_block_id1=block_ids[0],
                pair_gpu_block_id2=block_ids[1],
            )
        ]
    )
    assert (demoted_pairs, freed_blocks) == (1, 1)
    return manager, pair.pair_id


def _register_full_pair(
    table: LogicalBlockStateTable,
    request_id: str,
    block_ids: tuple[int, int],
) -> int:
    table.register_native_block(request_id, 0, block_ids[0])
    _assert_resident_counts(table)
    assert table.get_workload_telemetry_resident_pair_counts() == (0, 0)
    table.register_native_block(request_id, 1, block_ids[1])
    _assert_resident_counts(table)
    pair = table.get_pair_by_request_pair_id_in_req(request_id, 0)
    assert pair is not None
    return pair.pair_id


def test_resident_counters_committed_transitions_and_async_restore() -> None:
    table = LogicalBlockStateTable(workload_telemetry_enabled=True)
    pair_id = _register_full_pair(table, "request", (10, 11))
    assert table.get_workload_telemetry_resident_pair_counts() == (0, 1)
    for slot, block_id in enumerate((10, 11)):
        assert (
            table.mark_cpu_full_backup_completed(
                "request", slot, block_id, 100 + slot, slot
            )
            == "applied"
        )

    transition = SimpleNamespace(
        pair_id=pair_id,
        task_type="GPU_NATIVE_TO_ELASTIC",
        success=True,
    )
    assert table.apply_transition_completion(transition) == "applied"
    _assert_resident_counts(table)
    assert table.get_workload_telemetry_resident_pair_counts() == (0, 1)
    transition.task_type = "GPU_ELASTIC_TO_NATIVE"
    assert table.apply_transition_completion(transition) == "applied"
    _assert_resident_counts(table)
    assert table.get_workload_telemetry_resident_pair_counts() == (0, 1)

    manager, pair_id = _demote_complete_pair(table, "request", (10, 11))
    _assert_resident_counts(table)
    assert table.get_workload_telemetry_resident_pair_counts() == (1, 0)
    assert manager.block_pool.freed == [11]

    table.mark_restore_submitted(
        pair_id, target_gpu_block_id1=20, target_gpu_block_id2=21
    )
    _assert_resident_counts(table)
    assert table.get_workload_telemetry_resident_pair_counts() == (1, 0)
    failed = ElasticKVRestoreCompletedEvent("request", pair_id, 20, 21, False)
    assert table.apply_restore_completion(failed) == "failed"
    _assert_resident_counts(table)
    assert table.get_workload_telemetry_resident_pair_counts() == (1, 0)

    table.mark_restore_submitted(
        pair_id, target_gpu_block_id1=30, target_gpu_block_id2=31
    )
    succeeded = ElasticKVRestoreCompletedEvent("request", pair_id, 30, 31, True)
    assert table.apply_restore_completion(succeeded) == "applied"
    _assert_resident_counts(table)
    assert table.get_workload_telemetry_resident_pair_counts() == (0, 1)

    table.remove_request("request")
    _assert_resident_counts(table)
    assert table.get_workload_telemetry_resident_pair_counts() == (0, 0)
    assert table.apply_restore_completion(succeeded) == "missing"
    _assert_resident_counts(table)


def test_resident_counters_removal_cleanup_and_off_gate() -> None:
    off = LogicalBlockStateTable()
    off.register_native_block("off", 0, 1)
    off.register_native_block("off", 1, 2)
    assert off.get_workload_telemetry_resident_pair_counts() is None
    assert off._current_resident_base_pairs is None
    assert off._current_resident_full_pairs is None

    full = LogicalBlockStateTable(workload_telemetry_enabled=True)
    _register_full_pair(full, "full", (1, 2))
    full.remove_by_request_block("full", 0)
    _assert_resident_counts(full)
    assert full.get_workload_telemetry_resident_pair_counts() == (0, 0)
    full.remove_by_request_block("full", 1)
    _assert_resident_counts(full)

    base = LogicalBlockStateTable(workload_telemetry_enabled=True)
    _register_full_pair(base, "base", (3, 4))
    _demote_complete_pair(base, "base", (3, 4))
    base.remove_by_request_block("base", 1)
    _assert_resident_counts(base)
    assert base.get_workload_telemetry_resident_pair_counts() == (0, 0)

    cleaned = LogicalBlockStateTable(workload_telemetry_enabled=True)
    _register_full_pair(cleaned, "cleanup", (5, 6))
    manager = object.__new__(KVCacheManager)
    manager.logical_block_state_table = cleaned
    freed: list[str] = []
    manager.coordinator = SimpleNamespace(free=freed.append)
    manager.free(SimpleNamespace(request_id="cleanup"))
    assert freed == ["cleanup"]
    _assert_resident_counts(cleaned)
    assert cleaned.get_workload_telemetry_resident_pair_counts() == (0, 0)

    pending = LogicalBlockStateTable(workload_telemetry_enabled=True)
    pending_pair_id = _register_full_pair(pending, "pending", (7, 8))
    for slot, block_id in enumerate((7, 8)):
        pending.mark_cpu_full_backup_completed(
            "pending", slot, block_id, 200 + slot, slot
        )
    _demote_complete_pair(pending, "pending", (7, 8))
    pending.mark_restore_submitted(
        pending_pair_id,
        target_gpu_block_id1=40,
        target_gpu_block_id2=41,
    )
    pending.remove_request("pending")
    late_completion = ElasticKVRestoreCompletedEvent(
        "pending", pending_pair_id, 40, 41, True
    )
    assert pending.apply_restore_completion(late_completion) == "missing"
    _assert_resident_counts(pending)
    assert pending.get_workload_telemetry_resident_pair_counts() == (0, 0)


class _TelemetryKVManager:
    def __init__(self) -> None:
        self.resident_reads = 0
        self.free_reads = 0

    def get_workload_telemetry_resident_pair_counts(self) -> tuple[int, int]:
        self.resident_reads += 1
        return 7, 9

    def get_num_free_blocks(self) -> int:
        self.free_reads += 1
        return 11


def test_scheduler_scalar_handoff_is_gated_and_o1() -> None:
    scheduler = object.__new__(Scheduler)
    scheduler.log_stats = False
    scheduler.running = [object(), object()]
    scheduler.waiting = [object()]
    manager = _TelemetryKVManager()
    scheduler.kv_cache_manager = manager

    scheduler._workload_telemetry_enabled = False
    assert scheduler.make_workload_telemetry_snapshot() is None
    assert manager.resident_reads == manager.free_reads == 0

    scheduler._workload_telemetry_enabled = True
    snapshot = scheduler.make_workload_telemetry_snapshot()
    assert snapshot == (2, 1, 7, 9, 11)
    assert manager.resident_reads == manager.free_reads == 1


def test_engine_output_omits_disabled_snapshot_and_round_trips_enabled() -> None:
    disabled = EngineCoreOutputs(timestamp=1.0)
    disabled_payload = msgspec.msgpack.encode(disabled)
    disabled_wire = msgspec.msgpack.decode(disabled_payload)
    assert len(disabled_wire) == 8
    decoded_disabled = msgspec.msgpack.decode(
        disabled_payload, type=EngineCoreOutputsWithWorkloadTelemetry
    )
    assert decoded_disabled.workload_telemetry is None

    enabled = EngineCoreOutputsWithWorkloadTelemetry(
        timestamp=1.0,
        workload_telemetry=(2, 3, 5, 7, 11),
    )
    decoder = msgspec.msgpack.Decoder(EngineCoreOutputsWithWorkloadTelemetry)
    decoded = decoder.decode(msgspec.msgpack.encode(enabled))
    assert decoded.workload_telemetry == (2, 3, 5, 7, 11)


def test_lifecycle_record_has_only_raw_schema(monkeypatch) -> None:
    engine = object.__new__(AsyncLLM)
    engine._workload_telemetry_latest_snapshot = {0: (2, 3, 5, 7, 11)}
    logged: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "vllm.v1.engine.async_llm.time.monotonic_ns", lambda: 123456
    )
    monkeypatch.setattr(
        "vllm.v1.engine.async_llm.logger.info",
        lambda prefix, payload: logged.append((prefix, payload)),
    )

    asyncio.run(engine.do_log_workload_telemetry())

    assert len(logged) == 1
    assert logged[0][0] == "ELASTICKV_WORKLOAD_TELEMETRY %s"
    record = json.loads(logged[0][1])
    assert record == {
        "engine_index": 0,
        "sample_monotonic_ns": 123456,
        "running_requests": 2,
        "waiting_requests": 3,
        "resident_base_pairs": 5,
        "resident_full_pairs": 7,
        "free_gpu_physical_blocks": 11,
    }
    assert not any("ratio" in field for field in record)


def test_lifecycle_record_names_every_dp_engine(monkeypatch) -> None:
    """DP replicas are independent: one record per engine, each naming its engine."""
    engine = object.__new__(AsyncLLM)
    engine._workload_telemetry_latest_snapshot = {
        1: (13, 17, 19, 23, 29),
        0: (2, 3, 5, 7, 11),
    }
    logged: list[str] = []
    clock = iter([1000, 2000])
    monkeypatch.setattr(
        "vllm.v1.engine.async_llm.time.monotonic_ns", lambda: next(clock)
    )
    monkeypatch.setattr(
        "vllm.v1.engine.async_llm.logger.info",
        lambda prefix, payload: logged.append(payload),
    )

    asyncio.run(engine.do_log_workload_telemetry())

    records = [json.loads(payload) for payload in logged]
    assert [record["engine_index"] for record in records] == [0, 1]
    assert [record["running_requests"] for record in records] == [2, 13]
    assert [record["free_gpu_physical_blocks"] for record in records] == [11, 29]
    assert [record["sample_monotonic_ns"] for record in records] == [1000, 2000]


def test_lifecycle_record_off_does_no_clock_or_log(monkeypatch) -> None:
    engine = object.__new__(AsyncLLM)
    engine._workload_telemetry_latest_snapshot = None

    def _unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("disabled lifecycle telemetry performed work")

    monkeypatch.setattr(
        "vllm.v1.engine.async_llm.time.monotonic_ns", _unexpected
    )
    monkeypatch.setattr("vllm.v1.engine.async_llm.logger.info", _unexpected)
    asyncio.run(engine.do_log_workload_telemetry())


def test_api_lifespan_off_creates_no_telemetry_task(monkeypatch) -> None:
    monkeypatch.setattr(
        api_server_module,
        "envs",
        SimpleNamespace(ELASTICKV_WORKLOAD_TELEMETRY=False),
    )
    monkeypatch.setattr(api_server_module, "freeze_gc_heap", lambda: None)
    app = SimpleNamespace(state=SimpleNamespace(log_stats=False))

    async def _enter_lifespan() -> None:
        async with api_server_module.lifespan(app):
            assert not api_server_module._running_tasks

    asyncio.run(_enter_lifespan())


def test_lifecycle_cadence_is_fixed_without_changing_normal_stats() -> None:
    source = inspect.getsource(api_server_module.lifespan)
    assert source.count("await asyncio.sleep(5.0)") == 1
    assert source.count("await asyncio.sleep(envs.VLLM_LOG_STATS_INTERVAL)") == 1
