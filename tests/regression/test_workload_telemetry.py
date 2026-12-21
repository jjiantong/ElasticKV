# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import asyncio
import inspect
import json
from types import SimpleNamespace

import msgspec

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


def test_workload_telemetry_is_default_off(monkeypatch) -> None:
    getter = envs.environment_variables["ELASTICKV_WORKLOAD_TELEMETRY"]
    monkeypatch.delenv("ELASTICKV_WORKLOAD_TELEMETRY", raising=False)
    assert getter() is False
    monkeypatch.setenv("ELASTICKV_WORKLOAD_TELEMETRY", "true")
    assert getter() is True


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
