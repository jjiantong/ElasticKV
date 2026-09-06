# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import dataclasses
import importlib.util
import pathlib
import sys
import types
from types import SimpleNamespace

import pytest


ROOT = pathlib.Path(__file__).resolve().parents[2]


def _ensure_package(monkeypatch, name: str) -> None:
    package = types.ModuleType(name)
    package.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, name, package)


def _load_module(monkeypatch, name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_completion_modules(monkeypatch):
    for package_name in (
        "vllm",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.kv_offload",
    ):
        _ensure_package(monkeypatch, package_name)

    config_mod = types.ModuleType("vllm.config")
    config_mod.VllmConfig = object
    config_mod.get_current_vllm_config = lambda: None
    config_mod.get_layers_from_vllm_config = lambda *args, **kwargs: {}
    monkeypatch.setitem(sys.modules, "vllm.config", config_mod)

    factory_mod = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.factory")
    factory_mod.KVConnectorFactory = object
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.kv_transfer.kv_connector.factory",
        factory_mod,
    )

    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda name: SimpleNamespace(
        debug=lambda *args, **kwargs: None,
        info_once=lambda *args, **kwargs: None,
    )
    monkeypatch.setitem(sys.modules, "vllm.logger", logger_mod)

    layer_mod = types.ModuleType("vllm.model_executor.layers.attention_layer_base")
    layer_mod.AttentionLayerBase = object
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.attention_layer_base",
        layer_mod,
    )

    backend_mod = types.ModuleType("vllm.v1.attention.backend")
    backend_mod.AttentionBackend = object
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backend", backend_mod)

    cpu_backing_mod = _load_module(
        monkeypatch,
        "vllm.v1.kv_offload.elastic_cpu_backing",
        ROOT / "vllm/v1/kv_offload/elastic_cpu_backing.py",
    )
    restore_mod = _load_module(
        monkeypatch,
        "vllm.v1.kv_offload.elastic_restore",
        ROOT / "vllm/v1/kv_offload/elastic_restore.py",
    )

    @dataclasses.dataclass
    class KVConnectorOutput:
        finished_sending: set[str] | None = None
        finished_recving: set[str] | None = None
        kv_connector_stats: object | None = None
        kv_cache_events: object | None = None
        elastic_backup_events: list[object] = dataclasses.field(default_factory=list)
        elastic_transition_completed_events: list[object] = dataclasses.field(
            default_factory=list
        )
        elastic_restore_completed_events: list[object] = dataclasses.field(
            default_factory=list
        )
        elastic_restore_debug_snapshot: dict[str, int | float] | None = None
        invalid_block_ids: set[int] = dataclasses.field(default_factory=set)
        expected_finished_count: int = 0

    @dataclasses.dataclass
    class ModelRunnerOutput:
        kv_connector_output: KVConnectorOutput | None = None

    outputs_mod = types.ModuleType("vllm.v1.outputs")
    outputs_mod.KVConnectorOutput = KVConnectorOutput
    outputs_mod.ModelRunnerOutput = ModelRunnerOutput
    monkeypatch.setitem(sys.modules, "vllm.v1.outputs", outputs_mod)

    utils_mod = _load_module(
        monkeypatch,
        "elastic_tp_completion_utils_under_test",
        ROOT / "vllm/distributed/kv_transfer/kv_connector/utils.py",
    )
    return utils_mod, cpu_backing_mod, restore_mod, KVConnectorOutput, ModelRunnerOutput


def _aggregate_step(
    aggregator,
    output_types,
    *,
    participant_count: int = 4,
    backup_events: dict[int, list[object]] | None = None,
    restore_events: dict[int, list[object]] | None = None,
):
    kv_output_type, model_output_type = output_types
    outputs = []
    for participant_idx in range(participant_count):
        outputs.append(
            model_output_type(
                kv_connector_output=kv_output_type(
                    elastic_backup_events=(backup_events or {}).get(
                        participant_idx, []
                    ),
                    elastic_restore_completed_events=(restore_events or {}).get(
                        participant_idx, []
                    ),
                )
            )
        )
    return aggregator.aggregate(outputs)


@pytest.mark.parametrize("participant_count", [2, 4])
def test_backup_tp_quorum_duplicate_stale_and_payload_invariant(
    monkeypatch, participant_count
):
    utils, backing, _, kv_output_type, model_output_type = _load_completion_modules(
        monkeypatch
    )
    aggregator = utils.KVOutputAggregator(
        participant_count,
        expected_elastic_participant_count=participant_count,
    )

    def event(operation_id: int, *, native_block_id: int = 11):
        return backing.ElasticKVBackupCompletedEvent(
            request_id="request",
            logical_block_id_in_req=0,
            native_block_id=native_block_id,
            cpu_block_id=101,
            cpu_block_sub_index=0,
            logical_content_hash=b"logical",
            offloaded_block_hash=b"offloaded",
            operation_id=operation_id,
        )

    output_types = (kv_output_type, model_output_type)
    assert not _aggregate_step(
        aggregator,
        output_types,
        participant_count=participant_count,
        backup_events={0: [event(100)]},
    ).kv_connector_output.elastic_backup_events
    # A duplicate from participant 0 must not count as participant 1.
    assert not _aggregate_step(
        aggregator,
        output_types,
        participant_count=participant_count,
        backup_events={0: [event(100)]},
    ).kv_connector_output.elastic_backup_events
    for participant_idx in range(1, participant_count - 1):
        assert not _aggregate_step(
            aggregator,
            output_types,
            participant_count=participant_count,
            backup_events={participant_idx: [event(100)]},
        ).kv_connector_output.elastic_backup_events
    completed = _aggregate_step(
        aggregator,
        output_types,
        participant_count=participant_count,
        backup_events={participant_count - 1: [event(100)]},
    ).kv_connector_output.elastic_backup_events
    assert completed == [event(100)]

    # A post-terminal duplicate is stale and cannot emit twice.
    assert not _aggregate_step(
        aggregator,
        output_types,
        participant_count=participant_count,
        backup_events={participant_count - 1: [event(100)]},
    ).kv_connector_output.elastic_backup_events

    assert not _aggregate_step(
        aggregator,
        output_types,
        participant_count=participant_count,
        backup_events={0: [event(101)]},
    ).kv_connector_output.elastic_backup_events
    with pytest.raises(RuntimeError, match="payload mismatch"):
        _aggregate_step(
            aggregator,
            output_types,
            participant_count=participant_count,
            backup_events={1: [event(101, native_block_id=12)]},
        )


@pytest.mark.parametrize("participant_count", [2, 4])
def test_restore_tp_waits_for_all_terminal_and_aggregates_failure(
    monkeypatch, participant_count
):
    utils, _, restore, kv_output_type, model_output_type = _load_completion_modules(
        monkeypatch
    )
    aggregator = utils.KVOutputAggregator(
        participant_count,
        expected_elastic_participant_count=participant_count,
    )

    def event(
        operation_id: int,
        *,
        success: bool = True,
        error_message: str | None = None,
    ):
        return restore.ElasticKVRestoreCompletedEvent(
            request_id="request",
            pair_id=7,
            target_gpu_block_id1=201,
            target_gpu_block_id2=202,
            success=success,
            error_message=error_message,
            operation_id=operation_id,
        )

    output_types = (kv_output_type, model_output_type)
    for participant_idx in range(participant_count - 1):
        assert not _aggregate_step(
            aggregator,
            output_types,
            participant_count=participant_count,
            restore_events={participant_idx: [event(199)]},
        ).kv_connector_output.elastic_restore_completed_events
    success = _aggregate_step(
        aggregator,
        output_types,
        participant_count=participant_count,
        restore_events={participant_count - 1: [event(199)]},
    ).kv_connector_output.elastic_restore_completed_events
    assert success == [event(199)]

    for participant_idx in range(participant_count - 2):
        assert not _aggregate_step(
            aggregator,
            output_types,
            participant_count=participant_count,
            restore_events={participant_idx: [event(200)]},
        ).kv_connector_output.elastic_restore_completed_events
    failing_participant = participant_count - 2
    # Failure is terminal for one rank, but target pages cannot be released
    # while the final participant may still be writing them.
    assert not _aggregate_step(
        aggregator,
        output_types,
        participant_count=participant_count,
        restore_events={
            failing_participant: [
                event(200, success=False, error_message="rank failed")
            ]
        },
    ).kv_connector_output.elastic_restore_completed_events
    completed = _aggregate_step(
        aggregator,
        output_types,
        participant_count=participant_count,
        restore_events={participant_count - 1: [event(200)]},
    ).kv_connector_output.elastic_restore_completed_events
    assert len(completed) == 1
    assert completed[0].operation_id == 200
    assert completed[0].success is False
    assert completed[0].error_message == "rank failed"


@pytest.mark.parametrize("participant_count", [2, 4])
def test_restore_retry_ignores_terminal_generation_without_touching_new_one(
    monkeypatch, participant_count
):
    utils, _, restore, kv_output_type, model_output_type = _load_completion_modules(
        monkeypatch
    )
    aggregator = utils.KVOutputAggregator(
        participant_count,
        expected_elastic_participant_count=participant_count,
    )

    def event(operation_id: int):
        return restore.ElasticKVRestoreCompletedEvent(
            request_id="request",
            pair_id=7,
            target_gpu_block_id1=201 + operation_id,
            target_gpu_block_id2=202 + operation_id,
            success=True,
            operation_id=operation_id,
        )

    output_types = (kv_output_type, model_output_type)
    for participant_idx in range(participant_count):
        _aggregate_step(
            aggregator,
            output_types,
            participant_count=participant_count,
            restore_events={participant_idx: [event(100)]},
        )

    # Start retry generation 101, then inject a late event for generation 100.
    _aggregate_step(
        aggregator,
        output_types,
        participant_count=participant_count,
        restore_events={0: [event(101)]},
    )
    stale_output = _aggregate_step(
        aggregator,
        output_types,
        participant_count=participant_count,
        restore_events={1: [event(100)]},
    )
    assert not stale_output.kv_connector_output.elastic_restore_completed_events

    for participant_idx in range(1, participant_count - 1):
        output = _aggregate_step(
            aggregator,
            output_types,
            participant_count=participant_count,
            restore_events={participant_idx: [event(101)]},
        )
        assert not output.kv_connector_output.elastic_restore_completed_events
    completed = _aggregate_step(
        aggregator,
        output_types,
        participant_count=participant_count,
        restore_events={participant_count - 1: [event(101)]},
    ).kv_connector_output.elastic_restore_completed_events
    assert completed == [event(101)]


def test_tp1_aggregator_path_is_direct_and_requires_no_operation_id(monkeypatch):
    (
        utils,
        backing,
        restore,
        kv_output_type,
        model_output_type,
    ) = _load_completion_modules(monkeypatch)
    aggregator = utils.KVOutputAggregator.from_connector(
        SimpleNamespace(get_finished_count=lambda: 0),
        world_size=1,
        elastic_participant_count=1,
    )
    assert aggregator._elastic_tp_completion_aggregator is None

    backup = backing.ElasticKVBackupCompletedEvent(
        request_id="request",
        logical_block_id_in_req=0,
        native_block_id=11,
        operation_id=None,
    )
    restored = restore.ElasticKVRestoreCompletedEvent(
        request_id="request",
        pair_id=7,
        target_gpu_block_id1=201,
        target_gpu_block_id2=202,
        success=True,
        operation_id=None,
    )
    output = _aggregate_step(
        aggregator,
        (kv_output_type, model_output_type),
        participant_count=1,
        backup_events={0: [backup]},
        restore_events={0: [restored]},
    )
    assert output.kv_connector_output.elastic_backup_events == [backup]
    assert output.kv_connector_output.elastic_restore_completed_events == [restored]


def test_native_world_and_elastic_tp_participant_counts_are_distinct(monkeypatch):
    utils, _, _, _, _ = _load_completion_modules(monkeypatch)

    connector = SimpleNamespace(get_finished_count=lambda: 0)
    aggregator = utils.KVOutputAggregator.from_connector(
        connector,
        world_size=8,
        elastic_participant_count=4,
    )

    assert aggregator._expected_finished_count == 8
    assert aggregator._elastic_tp_completion_aggregator.expected_participant_count == 4


@pytest.mark.parametrize("participant_count", [2, 4])
def test_tp_completion_requires_complete_worker_output_list(
    monkeypatch, participant_count
):
    utils, _, _, kv_output_type, model_output_type = _load_completion_modules(
        monkeypatch
    )
    aggregator = utils.KVOutputAggregator(
        participant_count,
        expected_elastic_participant_count=participant_count,
    )
    with pytest.raises(RuntimeError, match="unexpected worker output count"):
        _aggregate_step(
            aggregator,
            (kv_output_type, model_output_type),
            participant_count=participant_count - 1,
        )


@pytest.mark.parametrize("participant_count", [2, 4])
def test_two_dp_replicas_have_independent_tp_quorums(monkeypatch, participant_count):
    utils, backing, restore, _, _ = _load_completion_modules(monkeypatch)
    replica_a = utils._ElasticTPCompletionAggregator(participant_count)
    replica_b = utils._ElasticTPCompletionAggregator(participant_count)

    def event(request_id: str):
        return backing.ElasticKVBackupCompletedEvent(
            request_id=request_id,
            logical_block_id_in_req=0,
            native_block_id=11,
            cpu_block_id=101,
            cpu_block_sub_index=0,
            logical_content_hash=b"logical",
            offloaded_block_hash=b"offloaded",
            operation_id=10,
        )

    event_a = event("replica-a")
    event_b = event("replica-b")
    for participant_idx in range(participant_count - 1):
        assert replica_a.add_backup_completion(participant_idx, event_a) is None
        assert replica_b.add_backup_completion(participant_idx, event_b) is None

    assert replica_a.add_backup_completion(participant_count - 1, event_a) == event_a
    # A reaching quorum must not advance B, even though both replicas use the
    # same replica-local operation ID.
    assert replica_b.add_backup_completion(0, event_b) is None
    assert replica_b.add_backup_completion(participant_count - 1, event_b) == event_b

    restore_a = restore.ElasticKVRestoreCompletedEvent(
        request_id="replica-a",
        pair_id=7,
        target_gpu_block_id1=201,
        target_gpu_block_id2=202,
        success=True,
        operation_id=11,
    )
    restore_b = dataclasses.replace(restore_a, request_id="replica-b")
    for participant_idx in range(participant_count - 1):
        assert replica_a.add_restore_completion(participant_idx, restore_a) is None
        assert replica_b.add_restore_completion(participant_idx, restore_b) is None
    assert (
        replica_a.add_restore_completion(participant_count - 1, restore_a) == restore_a
    )
    assert replica_b.add_restore_completion(0, restore_b) is None
    assert (
        replica_b.add_restore_completion(participant_count - 1, restore_b) == restore_b
    )
