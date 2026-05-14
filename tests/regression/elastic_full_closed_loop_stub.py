# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import contextlib
import dataclasses
import enum
import importlib.util
import pathlib
import sys
import types
from types import SimpleNamespace

import pytest


ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _ensure_package(name: str):
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        module.__path__ = []  # type: ignore[attr-defined]
        sys.modules[name] = module
    return module


def _install_logger_stub() -> None:
    logger_mod = types.ModuleType("vllm.logger")

    class _Logger:
        def info(self, *args, **kwargs):
            return None

        def info_once(self, *args, **kwargs):
            return None

        def warning(self, *args, **kwargs):
            return None

        def warning_once(self, *args, **kwargs):
            return None

        def debug(self, *args, **kwargs):
            return None

        def error(self, *args, **kwargs):
            return None

    logger_mod.init_logger = lambda name: _Logger()
    sys.modules["vllm.logger"] = logger_mod


def _install_core_packages() -> None:
    for name in (
        "vllm",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.core",
        "vllm.v1.core.sched",
        "vllm.v1.kv_offload",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
        "vllm.distributed.ec_transfer",
        "vllm.distributed.ec_transfer.ec_connector",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.fused_moe",
        "vllm.multimodal",
        "vllm.v1.metrics",
        "vllm.v1.spec_decode",
    ):
        _ensure_package(name)
    _install_logger_stub()


def _load_state_modules():
    _install_core_packages()

    bc_mod = types.ModuleType("vllm._bc_linter")
    bc_mod.bc_linter_include = lambda obj: obj
    sys.modules["vllm._bc_linter"] = bc_mod

    elastic_metadata_mod = _load_module(
        "vllm.v1.attention.elastic_metadata",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    elastic_block_state_mod = _load_module(
        "vllm.v1.core.elastic_block_state",
        ROOT / "vllm/v1/core/elastic_block_state.py",
    )
    elastic_restore_mod = _load_module(
        "vllm.v1.kv_offload.elastic_restore",
        ROOT / "vllm/v1/kv_offload/elastic_restore.py",
    )
    transition_mod = _load_module(
        "elastic_transition_engine_closed_loop_stub",
        ROOT / "vllm/v1/worker/elastic_transition_engine.py",
    )
    return (
        elastic_metadata_mod,
        elastic_block_state_mod,
        elastic_restore_mod,
        transition_mod,
    )


def _load_output_module():
    _load_state_modules()
    return _load_module(
        "vllm.v1.core.sched.output",
        ROOT / "vllm/v1/core/sched/output.py",
    )


def _install_kv_cache_manager_stubs():
    _load_output_module()

    kv_events_mod = types.ModuleType("vllm.distributed.kv_events")
    kv_events_mod.KVCacheEvent = object
    sys.modules["vllm.distributed.kv_events"] = kv_events_mod

    coord_mod = types.ModuleType("vllm.v1.core.kv_cache_coordinator")
    coord_mod.get_kv_cache_coordinator = lambda **kwargs: None
    sys.modules["vllm.v1.core.kv_cache_coordinator"] = coord_mod

    metrics_mod = types.ModuleType("vllm.v1.core.kv_cache_metrics")
    metrics_mod.KVCacheMetricsCollector = object
    sys.modules["vllm.v1.core.kv_cache_metrics"] = metrics_mod

    @dataclasses.dataclass
    class KVCacheBlock:
        block_id: int
        ref_cnt: int = 0
        is_null: bool = False

    kv_utils_mod = types.ModuleType("vllm.v1.core.kv_cache_utils")
    kv_utils_mod.KVCacheBlock = KVCacheBlock
    sys.modules["vllm.v1.core.kv_cache_utils"] = kv_utils_mod

    kv_interface_mod = types.ModuleType("vllm.v1.kv_cache_interface")

    class CrossAttentionSpec:
        pass

    kv_interface_mod.CrossAttentionSpec = CrossAttentionSpec
    kv_interface_mod.KVCacheConfig = object
    sys.modules["vllm.v1.kv_cache_interface"] = kv_interface_mod

    cpu_backing_mod = types.ModuleType("vllm.v1.kv_offload.elastic_cpu_backing")

    @dataclasses.dataclass
    class ElasticKVBackupCompletedEvent:
        request_id: str
        logical_block_id_in_req: int
        native_block_id: int
        cpu_block_id: int
        cpu_block_sub_index: int

    cpu_backing_mod.ElasticKVBackupCompletedEvent = ElasticKVBackupCompletedEvent
    sys.modules["vllm.v1.kv_offload.elastic_cpu_backing"] = cpu_backing_mod

    stats_mod = types.ModuleType("vllm.v1.metrics.stats")

    @dataclasses.dataclass
    class PrefixCacheStats:
        hits: int = 0

    stats_mod.PrefixCacheStats = PrefixCacheStats
    sys.modules["vllm.v1.metrics.stats"] = stats_mod

    request_mod = types.ModuleType("vllm.v1.request")
    request_mod.Request = object
    sys.modules["vllm.v1.request"] = request_mod

    return KVCacheBlock


def _load_kv_cache_manager_module():
    KVCacheBlock = _install_kv_cache_manager_stubs()
    module = _load_module(
        "vllm.v1.core.kv_cache_manager",
        ROOT / "vllm/v1/core/kv_cache_manager.py",
    )
    return module, KVCacheBlock


def _install_scheduler_stubs():
    kv_manager_mod, _ = _load_kv_cache_manager_module()

    envs_mod = types.ModuleType("vllm.envs")
    sys.modules["vllm.envs"] = envs_mod

    cuda_graph_mod = types.ModuleType("vllm.compilation.cuda_graph")
    cuda_graph_mod.CUDAGraphStat = object
    sys.modules["vllm.compilation.cuda_graph"] = cuda_graph_mod

    config_mod = types.ModuleType("vllm.config")
    config_mod.VllmConfig = object
    sys.modules["vllm.config"] = config_mod

    ec_base_mod = types.ModuleType("vllm.distributed.ec_transfer.ec_connector.base")

    class ECConnectorRole(enum.Enum):
        SCHEDULER = "scheduler"

    ec_base_mod.ECConnectorMetadata = object
    ec_base_mod.ECConnectorRole = ECConnectorRole
    sys.modules["vllm.distributed.ec_transfer.ec_connector.base"] = ec_base_mod

    ec_factory_mod = types.ModuleType(
        "vllm.distributed.ec_transfer.ec_connector.factory"
    )
    ec_factory_mod.ECConnectorFactory = SimpleNamespace(
        create_connector=lambda **kwargs: None
    )
    sys.modules[
        "vllm.distributed.ec_transfer.ec_connector.factory"
    ] = ec_factory_mod

    kv_events_mod = types.ModuleType("vllm.distributed.kv_events")
    kv_events_mod.EventPublisherFactory = SimpleNamespace(
        create=lambda *args, **kwargs: None
    )
    kv_events_mod.KVEventBatch = object
    sys.modules["vllm.distributed.kv_events"] = kv_events_mod

    kv_factory_mod = types.ModuleType(
        "vllm.distributed.kv_transfer.kv_connector.factory"
    )
    kv_factory_mod.KVConnectorFactory = SimpleNamespace(
        create_connector=lambda **kwargs: None
    )
    sys.modules[
        "vllm.distributed.kv_transfer.kv_connector.factory"
    ] = kv_factory_mod

    kv_v1_mod = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1")

    class KVConnectorRole(enum.Enum):
        SCHEDULER = "scheduler"

    kv_v1_mod.KVConnectorBase_V1 = object
    kv_v1_mod.KVConnectorRole = KVConnectorRole
    kv_v1_mod.SupportsHMA = object
    sys.modules["vllm.distributed.kv_transfer.kv_connector.v1"] = kv_v1_mod

    kv_v1_base_mod = types.ModuleType(
        "vllm.distributed.kv_transfer.kv_connector.v1.base"
    )
    kv_v1_base_mod.KVConnectorMetadata = object
    sys.modules[
        "vllm.distributed.kv_transfer.kv_connector.v1.base"
    ] = kv_v1_base_mod

    kv_v1_metrics_mod = types.ModuleType(
        "vllm.distributed.kv_transfer.kv_connector.v1.metrics"
    )
    kv_v1_metrics_mod.KVConnectorStats = object
    sys.modules[
        "vllm.distributed.kv_transfer.kv_connector.v1.metrics"
    ] = kv_v1_metrics_mod

    routed_mod = types.ModuleType(
        "vllm.model_executor.layers.fused_moe.routed_experts_capturer"
    )
    routed_mod.RoutedExpertsReader = object
    sys.modules[
        "vllm.model_executor.layers.fused_moe.routed_experts_capturer"
    ] = routed_mod

    multimodal_mod = types.ModuleType("vllm.multimodal")
    multimodal_mod.MULTIMODAL_REGISTRY = None
    multimodal_mod.MultiModalRegistry = object
    sys.modules["vllm.multimodal"] = multimodal_mod

    encoder_cache_mod = types.ModuleType("vllm.v1.core.encoder_cache_manager")
    encoder_cache_mod.EncoderCacheManager = object
    encoder_cache_mod.EncoderDecoderCacheManager = object
    encoder_cache_mod.compute_encoder_budget = lambda *args, **kwargs: 0
    sys.modules["vllm.v1.core.encoder_cache_manager"] = encoder_cache_mod

    kv_metrics_mod = types.ModuleType("vllm.v1.core.kv_cache_metrics")
    kv_metrics_mod.KVCacheMetricsCollector = object
    sys.modules["vllm.v1.core.kv_cache_metrics"] = kv_metrics_mod

    sched_interface_mod = types.ModuleType("vllm.v1.core.sched.interface")
    sched_interface_mod.SchedulerInterface = object
    sys.modules["vllm.v1.core.sched.interface"] = sched_interface_mod

    request_queue_mod = types.ModuleType("vllm.v1.core.sched.request_queue")

    class SchedulingPolicy(enum.Enum):
        PRIORITY = "priority"
        FCFS = "fcfs"

    request_queue_mod.SchedulingPolicy = SchedulingPolicy
    request_queue_mod.create_request_queue = lambda *args, **kwargs: []
    sys.modules["vllm.v1.core.sched.request_queue"] = request_queue_mod

    sched_utils_mod = types.ModuleType("vllm.v1.core.sched.utils")
    sched_utils_mod.check_stop = lambda *args, **kwargs: None
    sched_utils_mod.remove_all = lambda *args, **kwargs: None
    sys.modules["vllm.v1.core.sched.utils"] = sched_utils_mod

    engine_mod = types.ModuleType("vllm.v1.engine")
    engine_mod.EngineCoreEventType = object
    engine_mod.EngineCoreOutput = object
    engine_mod.EngineCoreOutputs = object
    sys.modules["vllm.v1.engine"] = engine_mod

    kv_interface_mod = sys.modules["vllm.v1.kv_cache_interface"]
    kv_interface_mod.MambaSpec = object

    perf_mod = types.ModuleType("vllm.v1.metrics.perf")
    perf_mod.ModelMetrics = object
    perf_mod.PerfStats = object
    sys.modules["vllm.v1.metrics.perf"] = perf_mod

    stats_mod = sys.modules["vllm.v1.metrics.stats"]
    stats_mod.SchedulerStats = object

    outputs_mod = types.ModuleType("vllm.v1.outputs")
    outputs_mod.DraftTokenIds = list
    outputs_mod.KVConnectorOutput = object
    outputs_mod.ModelRunnerOutput = object
    sys.modules["vllm.v1.outputs"] = outputs_mod

    request_mod = types.ModuleType("vllm.v1.request")
    request_mod.Request = object

    class RequestStatus:
        @staticmethod
        def is_finished(status) -> bool:
            return status == "finished"

    request_mod.RequestStatus = RequestStatus
    request_mod.StreamingUpdate = object
    sys.modules["vllm.v1.request"] = request_mod

    spec_decode_mod = types.ModuleType("vllm.v1.spec_decode.metrics")
    spec_decode_mod.SpecDecodingStats = object
    sys.modules["vllm.v1.spec_decode.metrics"] = spec_decode_mod

    structured_output_mod = types.ModuleType("vllm.v1.structured_output")
    structured_output_mod.StructuredOutputManager = object
    sys.modules["vllm.v1.structured_output"] = structured_output_mod

    utils_mod = types.ModuleType("vllm.v1.utils")
    utils_mod.record_function_or_nullcontext = contextlib.nullcontext
    sys.modules["vllm.v1.utils"] = utils_mod

    sys.modules["vllm.v1.core.kv_cache_manager"] = kv_manager_mod


def _load_scheduler_module():
    _install_scheduler_stubs()
    return _load_module(
        "vllm.v1.core.sched.scheduler",
        ROOT / "vllm/v1/core/sched/scheduler.py",
    )


def _make_table_with_three_blocks(state_mod):
    table = state_mod.LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate((101, 102, 301)):
        table.register_native_block(
            request_id="req-1",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
    return table


def test_incomplete_tail_readiness_and_metadata():
    elastic_metadata_mod, state_mod, _, _ = _load_state_modules()
    table = _make_table_with_three_blocks(state_mod)

    assert (
        table.mark_cpu_full_backup_completed(
            request_id="req-1",
            block_id_in_req=0,
            native_block_id=101,
            cpu_block_id=700,
            cpu_block_sub_index=0,
        )
        == "applied"
    )
    assert (
        table.mark_cpu_full_backup_completed(
            request_id="req-1",
            block_id_in_req=1,
            native_block_id=102,
            cpu_block_id=701,
            cpu_block_sub_index=1,
        )
        == "applied"
    )

    pair0 = table.get_pair_by_request_pair_id_in_req("req-1", 0)
    pair1 = table.get_pair_by_request_pair_id_in_req("req-1", 1)
    assert pair0 is not None and pair1 is not None

    assert table.get_gpu_prepare_eligible_pair_ids("req-1") == (pair0.pair_id,)
    assert table.get_restore_candidate_pair_ids("req-1") == ()
    assert pair1.pair_id not in table.get_gpu_prepare_eligible_pair_ids("req-1")

    pair0.representation = state_mod.ElasticBlockRepresentation.BASE
    pair0.pair_gpu_block_id2 = None
    table._refresh_request_entry("req-1")

    assert table.get_request_readiness("req-1") == state_mod.ElasticRequestReadiness.BASE_READY
    assert table.mark_base_pair_executed(pair0.pair_id) is True
    assert table.get_restore_candidate_pair_ids("req-1") == (pair0.pair_id,)
    assert table.mark_base_pair_executed(pair1.pair_id) is False

    metadata = table.get_elastic_attention_request_metadata("req-1")
    dense_block_table, block_mode_table, base_slot_table, has_base = (
        elastic_metadata_mod.build_block_mode_tables_for_request(
            native_block_table_row=[101, 102, 301],
            num_logical_blocks=3,
            elastic_metadata=metadata,
        )
    )
    assert has_base is True
    assert dense_block_table == [101, 101, 301]
    assert block_mode_table == [
        elastic_metadata_mod.BASE,
        elastic_metadata_mod.BASE,
        elastic_metadata_mod.NATIVE_FULL,
    ]
    assert base_slot_table == [0, 1, 0]


def test_gpu_prepare_eligibility_and_transition_completion():
    _, state_mod, _, transition_mod = _load_state_modules()
    table = state_mod.LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate((401, 402, 501, 502)):
        table.register_native_block(
            request_id="req-prepare",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
    for block_id_in_req, cpu_block_id in enumerate((801, 802, 901, 902)):
        assert (
            table.mark_cpu_full_backup_completed(
                request_id="req-prepare",
                block_id_in_req=block_id_in_req,
                native_block_id=(401 + block_id_in_req)
                if block_id_in_req < 2
                else (499 + block_id_in_req),
                cpu_block_id=cpu_block_id,
                cpu_block_sub_index=block_id_in_req % 2,
            )
            == "applied"
        )

    pair0 = table.get_pair_by_request_pair_id_in_req("req-prepare", 0)
    pair1 = table.get_pair_by_request_pair_id_in_req("req-prepare", 1)
    assert pair0 is not None and pair1 is not None
    assert table.get_gpu_prepare_eligible_pair_ids("req-prepare") == (
        pair0.pair_id,
        pair1.pair_id,
    )
    added_before = table.gpu_prepare_candidates_added_total
    table._refresh_request_entry("req-prepare")
    assert table.gpu_prepare_candidates_added_total == added_before

    table.mark_transition_submitted(
        pair0.pair_id, transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC
    )
    success_event = transition_mod.ElasticTransitionCompletedEvent(
        request_id="req-prepare",
        pair_id=pair0.pair_id,
        task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
        success=True,
        elapsed_ms=1.0,
        pair_gpu_block_id1=401,
        pair_gpu_block_id2=402,
    )
    assert table.apply_transition_completion(success_event) == "applied"
    assert pair0.representation == state_mod.ElasticBlockRepresentation.ELASTIC_FULL
    assert pair0.in_flight is False
    assert pair0.pair_id in table.get_request_entry("req-prepare").demotable_pair_ids

    table.mark_transition_submitted(
        pair1.pair_id, transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC
    )
    failure_event = transition_mod.ElasticTransitionCompletedEvent(
        request_id="req-prepare",
        pair_id=pair1.pair_id,
        task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
        success=False,
        elapsed_ms=1.0,
        error_message="boom",
        pair_gpu_block_id1=501,
        pair_gpu_block_id2=502,
    )
    assert table.apply_transition_completion(failure_event) == "failed"
    assert pair1.representation == state_mod.ElasticBlockRepresentation.NATIVE_FULL
    assert pair1.in_flight is False


def test_native_full_without_cpu_backing_is_exact_ready():
    _, state_mod, _, _ = _load_state_modules()
    table = state_mod.LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate((61, 62)):
        table.register_native_block(
            request_id="req-native-only",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )

    pair = table.get_pair_by_request_pair_id_in_req("req-native-only", 0)
    assert pair is not None
    assert pair.cpu_representation is None
    assert table.get_request_readiness("req-native-only") == (
        state_mod.ElasticRequestReadiness.EXACT_READY
    )


def test_manager_free_demotion_and_restore_cow():
    _, state_mod, restore_mod, transition_mod = _load_state_modules()
    kv_manager_mod, KVCacheBlock = _load_kv_cache_manager_module()

    table = state_mod.LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate((11, 12)):
        table.register_native_block(
            request_id="req-restore",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
    assert (
        table.mark_cpu_full_backup_completed(
            request_id="req-restore",
            block_id_in_req=0,
            native_block_id=11,
            cpu_block_id=300,
            cpu_block_sub_index=0,
        )
        == "applied"
    )
    assert (
        table.mark_cpu_full_backup_completed(
            request_id="req-restore",
            block_id_in_req=1,
            native_block_id=12,
            cpu_block_id=301,
            cpu_block_sub_index=1,
        )
        == "applied"
    )
    pair = table.get_pair_by_request_pair_id_in_req("req-restore", 0)
    assert pair is not None

    table.mark_transition_submitted(
        pair.pair_id, transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC
    )
    table.apply_transition_completion(
        transition_mod.ElasticTransitionCompletedEvent(
            request_id="req-restore",
            pair_id=pair.pair_id,
            task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
            success=True,
            elapsed_ms=1.0,
            pair_gpu_block_id1=11,
            pair_gpu_block_id2=12,
        )
    )

    class FakeBlockPool:
        def __init__(self):
            self.null_block = KVCacheBlock(-1, is_null=True)
            self.freed_block_ids: list[int] = []
            self._next_block_id = 1000

        def free_blocks(self, blocks):
            self.freed_block_ids.extend(block.block_id for block in blocks)

        def get_num_free_blocks(self):
            return 8

        def get_new_blocks(self, n: int):
            blocks = [KVCacheBlock(self._next_block_id + i) for i in range(n)]
            self._next_block_id += n
            return blocks

    request_blocks = [KVCacheBlock(11), KVCacheBlock(12)]

    class FakeCoordinator:
        def get_blocks(self, request_id: str):
            assert request_id == "req-restore"
            return (request_blocks,)

    manager = object.__new__(kv_manager_mod.KVCacheManager)
    manager.logical_block_state_table = table
    manager.block_pool = FakeBlockPool()
    manager.coordinator = FakeCoordinator()
    manager._logical_block_canonical_group_index = 0
    manager._pending_restore_targets = {}
    manager.free_demotion_attempts = 0
    manager.free_demotion_successes = 0
    manager.free_demoted_pairs = 0
    manager.free_demoted_blocks = 0
    manager.restore_candidates_checked = 0
    manager.restore_intents_emitted = 0
    manager.restore_load_tasks_submitted = 0
    manager.restore_load_tasks_completed = 0
    manager.restore_load_tasks_failed = 0
    manager.restore_success_pairs = 0
    manager.restore_failed_pairs = 0
    manager.restore_cow_swaps = 0
    manager.restore_old_base_blocks_freed = 0
    manager.restore_skipped_cpu_not_native_full = 0
    manager.restore_skipped_no_gpu_blocks = 0

    assert manager.free_demote_pair(pair.pair_id) == 1
    assert pair.representation == state_mod.ElasticBlockRepresentation.BASE
    assert pair.pair_gpu_block_id2 is None
    assert request_blocks[1].is_null is True
    assert manager.free_demoted_blocks == 1

    assert table.mark_base_pair_executed(pair.pair_id) is True
    restore_intent = manager.build_restore_intent("req-restore", pair.pair_id)
    assert restore_intent is not None
    assert restore_intent.pair_cpu_block_sub_index1 == 0
    assert restore_intent.pair_cpu_block_sub_index2 == 1
    assert pair.in_flight is True

    manager.apply_elastic_restore_events(
        [
            restore_mod.ElasticKVRestoreCompletedEvent(
                request_id="req-restore",
                pair_id=pair.pair_id,
                success=True,
                target_gpu_block_id1=restore_intent.target_gpu_block_id1,
                target_gpu_block_id2=restore_intent.target_gpu_block_id2,
            )
        ]
    )
    assert pair.representation == state_mod.ElasticBlockRepresentation.NATIVE_FULL
    assert request_blocks[0].block_id == restore_intent.target_gpu_block_id1
    assert request_blocks[1].block_id == restore_intent.target_gpu_block_id2
    assert manager.restore_cow_swaps == 1
    assert manager.restore_old_base_blocks_freed == 1

    pair.representation = state_mod.ElasticBlockRepresentation.BASE
    pair.pair_gpu_block_id1 = request_blocks[0].block_id
    pair.pair_gpu_block_id2 = None
    table._refresh_request_entry("req-restore")
    assert table.mark_base_pair_executed(pair.pair_id) is True
    failed_restore_intent = manager.build_restore_intent("req-restore", pair.pair_id)
    assert failed_restore_intent is not None
    manager.apply_elastic_restore_events(
        [
            restore_mod.ElasticKVRestoreCompletedEvent(
                request_id="req-restore",
                pair_id=pair.pair_id,
                success=False,
                target_gpu_block_id1=failed_restore_intent.target_gpu_block_id1,
                target_gpu_block_id2=failed_restore_intent.target_gpu_block_id2,
            )
        ]
    )
    assert pair.representation == state_mod.ElasticBlockRepresentation.BASE
    assert pair.pair_gpu_block_id1 == request_blocks[0].block_id
    assert manager.restore_failed_pairs == 1


def test_scheduler_needs_elastic_decision_demotes_to_base():
    _, state_mod, _, _ = _load_state_modules()
    output_mod = _load_output_module()
    scheduler_mod = _load_scheduler_module()

    table = state_mod.LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate((21, 22)):
        table.register_native_block(
            request_id="req-sched",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
    table.mark_cpu_full_backup_completed(
        request_id="req-sched",
        block_id_in_req=0,
        native_block_id=21,
        cpu_block_id=901,
        cpu_block_sub_index=0,
    )
    table.mark_cpu_full_backup_completed(
        request_id="req-sched",
        block_id_in_req=1,
        native_block_id=22,
        cpu_block_id=902,
        cpu_block_sub_index=1,
    )
    pair = table.get_pair_by_request_pair_id_in_req("req-sched", 0)
    assert pair is not None
    pair.representation = state_mod.ElasticBlockRepresentation.ELASTIC_FULL
    table._refresh_request_entry("req-sched")

    class FakeManager:
        def __init__(self):
            self.logical_block_state_table = table

        def get_request_readiness(self, request_id: str):
            return table.get_request_readiness(request_id)

        def free_demote_pair(self, pair_id: int) -> int:
            pair = table.get_pair_by_id(pair_id)
            assert pair is not None
            if pair.representation != state_mod.ElasticBlockRepresentation.ELASTIC_FULL:
                return 0
            pair.representation = state_mod.ElasticBlockRepresentation.BASE
            pair.pair_gpu_block_id2 = None
            table._refresh_request_entry(pair.request_id)
            return 1

        def build_elastic_transition_intent(self, pair_id: int, task_type: str):
            return output_mod.ElasticTransitionTaskIntent(
                request_id="req-sched",
                pair_id=pair_id,
                task_type=task_type,
            )

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler.kv_cache_manager = FakeManager()
    scheduler._elastic_backend_enabled = True
    scheduler._base_ready_requests_detected = 0
    scheduler._needs_elastic_decision_requests = 0
    scheduler._unavailable_requests = 0

    readiness = scheduler._resolve_request_readiness(
        SimpleNamespace(request_id="req-sched"),
        [],
    )
    assert readiness == state_mod.ElasticRequestReadiness.BASE_READY
    assert table.get_request_readiness("req-sched") == state_mod.ElasticRequestReadiness.BASE_READY
    assert scheduler._needs_elastic_decision_requests == 1
    assert scheduler._base_ready_requests_detected == 1


def test_request_readiness_reports_needs_elastic_decision_for_active_elastic_full_pair():
    _, state_mod, _, _ = _load_state_modules()
    table = state_mod.LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate((211, 212, 213, 214)):
        table.register_native_block(
            request_id="req-needs",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
    for block_id_in_req, cpu_block_id in enumerate((1211, 1212)):
        assert (
            table.mark_cpu_full_backup_completed(
                request_id="req-needs",
                block_id_in_req=block_id_in_req,
                native_block_id=211 + block_id_in_req,
                cpu_block_id=cpu_block_id,
                cpu_block_sub_index=block_id_in_req,
            )
            == "applied"
        )

    elastic_pair = table.get_pair_by_request_pair_id_in_req("req-needs", 0)
    native_pair = table.get_pair_by_request_pair_id_in_req("req-needs", 1)
    assert elastic_pair is not None and native_pair is not None
    elastic_pair.representation = state_mod.ElasticBlockRepresentation.ELASTIC_FULL
    table._refresh_request_entry("req-needs")

    assert native_pair.representation == state_mod.ElasticBlockRepresentation.NATIVE_FULL
    assert table.get_request_readiness("req-needs") == (
        state_mod.ElasticRequestReadiness.NEEDS_ELASTIC_DECISION
    )
    request_entry = table.get_request_entry("req-needs")
    assert request_entry is not None
    assert request_entry.num_elastic_full_pairs == 1


def test_scheduler_bypasses_readiness_for_request_without_metadata():
    _, state_mod, _, _ = _load_state_modules()
    scheduler_mod = _load_scheduler_module()

    class FakeManager:
        def __init__(self):
            self.logical_block_state_table = state_mod.LogicalBlockStateTable()

        def get_request_readiness(self, request_id: str):
            raise AssertionError("No-metadata request should bypass state-table readiness")

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler.kv_cache_manager = FakeManager()
    scheduler._elastic_backend_enabled = True
    scheduler._base_ready_requests_detected = 0
    scheduler._needs_elastic_decision_requests = 0
    scheduler._unavailable_requests = 0
    scheduler._skipped_due_to_readiness = 0
    scheduler._skipped_due_to_backend_guard = 0
    scheduler._skipped_due_to_inflight = 0

    readiness = scheduler._resolve_request_readiness(
        SimpleNamespace(request_id="req-new"),
        [],
    )
    assert readiness == state_mod.ElasticRequestReadiness.EXACT_READY
    assert scheduler._skipped_due_to_readiness == 0


def test_scheduler_allocate_fail_tries_demotion_before_preempt():
    _, state_mod, _, _ = _load_state_modules()
    scheduler_mod = _load_scheduler_module()

    table = state_mod.LogicalBlockStateTable()
    for req_id, base_gpu in (("victim", 100), ("target", 200)):
        for block_id_in_req, gpu_block_id in enumerate((base_gpu, base_gpu + 1)):
            table.register_native_block(
                request_id=req_id,
                block_id_in_req=block_id_in_req,
                native_block_id=gpu_block_id,
            )
        table.mark_cpu_full_backup_completed(
            request_id=req_id,
            block_id_in_req=0,
            native_block_id=base_gpu,
            cpu_block_id=base_gpu + 1000,
            cpu_block_sub_index=0,
        )
        table.mark_cpu_full_backup_completed(
            request_id=req_id,
            block_id_in_req=1,
            native_block_id=base_gpu + 1,
            cpu_block_id=base_gpu + 1001,
            cpu_block_sub_index=1,
        )
    victim_pair = table.get_pair_by_request_pair_id_in_req("victim", 0)
    assert victim_pair is not None
    victim_pair.representation = state_mod.ElasticBlockRepresentation.ELASTIC_FULL
    table._refresh_request_entry("victim")

    class FakeManager:
        def __init__(self):
            self.logical_block_state_table = table
            self.allocate_calls = 1
            self.elastic_demotion_hook_calls = 0
            self.free_demotion_victim_candidates_checked = 0
            self.free_demotion_retry_allocate_successes = 0
            self.free_demotion_retry_allocate_failures = 0
            self.free_demotion_no_demotable_victim = 0
            self.free_demotion_no_elastic_full_pairs = 0
            self.free_demotion_victims_prepared_before = 0
            self.free_demotion_victims_with_elastic_full = 0
            self.free_demotion_victims_without_elastic_full = 0

        def free_demote_pair(self, pair_id: int) -> int:
            pair = table.get_pair_by_id(pair_id)
            assert pair is not None
            if pair.representation != state_mod.ElasticBlockRepresentation.ELASTIC_FULL:
                return 0
            pair.representation = state_mod.ElasticBlockRepresentation.BASE
            pair.pair_gpu_block_id2 = None
            table._refresh_request_entry(pair.request_id)
            return 1

        def allocate_slots(self, request, num_new_tokens: int, num_lookahead_tokens: int):
            self.allocate_calls += 1
            return None if self.allocate_calls == 1 else SimpleNamespace(ok=True)

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler.kv_cache_manager = FakeManager()
    scheduler.running = [
        SimpleNamespace(
            request_id="victim",
            priority=0,
            arrival_time=0,
            status="running",
        )
    ]
    scheduler.policy = scheduler_mod.SchedulingPolicy.FCFS
    scheduler.num_lookahead_tokens = 0
    scheduler._elastic_preempt_avoided_count = 0
    scheduler._free_demotion_before_preempt_success_count = 0
    scheduler._gpu_prepare_submitted_request_ids = set()

    retry_blocks = scheduler._try_elastic_demotion_before_preempt(
        SimpleNamespace(request_id="target", status="running"),
        4,
        set(),
    )
    assert retry_blocks is not None
    assert scheduler._elastic_preempt_avoided_count == 1
    assert scheduler._free_demotion_before_preempt_success_count == 1
    assert scheduler.kv_cache_manager.free_demotion_no_elastic_full_pairs == 0
    assert table.get_request_readiness("victim") == state_mod.ElasticRequestReadiness.BASE_READY


def test_no_pressure_does_not_emit_gpu_prepare_or_demote_exact_ready():
    _, state_mod, _, _ = _load_state_modules()
    scheduler_mod = _load_scheduler_module()

    table = state_mod.LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate((71, 72)):
        table.register_native_block(
            request_id="req-no-pressure",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
    pair = table.get_pair_by_request_pair_id_in_req("req-no-pressure", 0)
    assert pair is not None

    class FakeManager:
        def __init__(self):
            self.logical_block_state_table = table
            self.usage = 0.10
            self.gpu_prepare_candidates_checked = 0
            self.gpu_prepare_intents_emitted = 0
            self.free_demotion_calls = 0

        def get_request_readiness(self, request_id: str):
            return table.get_request_readiness(request_id)

        def get_gpu_prepare_eligible_pair_ids(self, request_id: str):
            return (pair.pair_id,)

        def build_elastic_transition_intent(self, pair_id: int, task_type: str):
            raise AssertionError("No-pressure path should not emit GPU prepare intents")

        def free_demote_pair(self, pair_id: int) -> int:
            self.free_demotion_calls += 1
            return 0

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler.kv_cache_manager = FakeManager()
    scheduler.running = [
        SimpleNamespace(
            request_id="req-no-pressure",
            priority=0,
            arrival_time=0,
            status="running",
        )
    ]
    scheduler.policy = scheduler_mod.SchedulingPolicy.FCFS
    scheduler._elastic_prepare_start_watermark = 0.80
    scheduler._elastic_prepare_high_watermark = 0.95
    scheduler._elastic_demotable_inventory_target_blocks = 32
    scheduler._elastic_backend_enabled = True
    scheduler._base_ready_requests_detected = 0
    scheduler._needs_elastic_decision_requests = 0
    scheduler._unavailable_requests = 0
    scheduler._skipped_due_to_readiness = 0
    scheduler._skipped_due_to_backend_guard = 0
    scheduler._skipped_due_to_inflight = 0

    readiness = scheduler._resolve_request_readiness(
        SimpleNamespace(request_id="req-no-pressure"),
        [],
    )
    assert readiness == state_mod.ElasticRequestReadiness.EXACT_READY
    assert scheduler.kv_cache_manager.free_demotion_calls == 0

    elastic_transition_tasks: list[object] = []
    scheduler._emit_gpu_prepare_intents(
        {"req-no-pressure"},
        elastic_transition_tasks,
    )
    assert elastic_transition_tasks == []
    assert scheduler.kv_cache_manager.gpu_prepare_intents_emitted == 0


def test_gpu_prepare_candidates_only_include_running_victims():
    _, state_mod, _, _ = _load_state_modules()
    output_mod = _load_output_module()
    scheduler_mod = _load_scheduler_module()

    table = state_mod.LogicalBlockStateTable()
    for req_id, base_gpu in (("victim-running", 601), ("victim-waiting", 701)):
        for block_id_in_req, gpu_block_id in enumerate((base_gpu, base_gpu + 1)):
            table.register_native_block(
                request_id=req_id,
                block_id_in_req=block_id_in_req,
                native_block_id=gpu_block_id,
            )
            table.mark_cpu_full_backup_completed(
                request_id=req_id,
                block_id_in_req=block_id_in_req,
                native_block_id=gpu_block_id,
                cpu_block_id=base_gpu + 1000 + block_id_in_req,
                cpu_block_sub_index=block_id_in_req,
            )

    class FakeManager:
        def __init__(self):
            self.logical_block_state_table = table
            self.usage = 0.90
            self.gpu_prepare_candidates_checked = 0
            self.gpu_prepare_intents_emitted = 0

        def get_gpu_prepare_eligible_pair_ids(self, request_id: str):
            return table.get_gpu_prepare_eligible_pair_ids(request_id)

        def build_elastic_transition_intent(self, pair_id: int, task_type: str):
            pair = table.get_pair_by_id(pair_id)
            assert pair is not None
            return output_mod.ElasticTransitionTaskIntent(
                request_id=pair.request_id,
                pair_id=pair_id,
                task_type=task_type,
            )

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler.kv_cache_manager = FakeManager()
    scheduler.running = [
        SimpleNamespace(
            request_id="victim-running",
            priority=0,
            arrival_time=0,
            status="running",
            num_tokens=16,
            num_computed_tokens=8,
            num_output_tokens=8,
            max_tokens=32,
            is_finished=lambda: False,
            get_finished_reason=lambda: None,
        ),
        SimpleNamespace(
            request_id="victim-waiting",
            priority=0,
            arrival_time=1,
            status="waiting",
            num_tokens=16,
            num_computed_tokens=8,
            num_output_tokens=8,
            max_tokens=32,
            is_finished=lambda: False,
            get_finished_reason=lambda: None,
        ),
    ]
    scheduler.policy = scheduler_mod.SchedulingPolicy.FCFS
    scheduler._elastic_prepare_start_watermark = 0.80
    scheduler._elastic_prepare_high_watermark = 0.95
    scheduler._elastic_demotable_inventory_target_blocks = 32
    scheduler._scheduler_steps = 5
    scheduler._gpu_prepare_submitted_on_running_request = 0
    scheduler._gpu_prepare_submitted_on_non_running_request = 0
    scheduler._gpu_prepare_completion_on_running_request = 0
    scheduler._gpu_prepare_completion_on_non_running_request = 0
    scheduler._gpu_prepare_submitted_then_completed_after_request_left_running = 0
    scheduler._gpu_prepare_submit_to_completion_steps_max = 0
    scheduler._gpu_prepare_request_intents_emitted = 0
    scheduler._gpu_prepare_pairs_submitted = 0
    scheduler._gpu_prepare_pairs_per_request_sum = 0
    scheduler._gpu_prepare_pairs_per_request_count = 0
    scheduler._gpu_prepare_pairs_per_request_max = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_sum = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_count = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_max = 0
    scheduler._gpu_prepare_skipped_scheduled_request = 0
    scheduler._gpu_prepare_scan_stopped_at_scheduled_request = 0
    scheduler._gpu_prepare_requests_after_scheduled_stop_not_scanned = 0
    scheduler._gpu_prepare_skipped_not_running = 0
    scheduler._gpu_prepare_skipped_finished_or_finishing = 0
    scheduler._gpu_prepare_skipped_no_eligible_pairs = 0
    scheduler._gpu_prepare_skipped_no_cpu_native_full = 0
    scheduler._gpu_prepare_skipped_inflight = 0
    scheduler._gpu_prepare_skipped_keep_full = 0
    scheduler._gpu_prepare_skipped_pair_budget_full = 0
    scheduler._gpu_prepare_skipped_unknown_reason = 0
    scheduler._gpu_prepare_selected_request_queue_index_sum = 0
    scheduler._gpu_prepare_selected_request_queue_index_count = 0
    scheduler._gpu_prepare_selected_request_queue_index_min = None
    scheduler._gpu_prepare_selected_request_queue_index_max = 0
    scheduler._gpu_prepare_selected_requests_count = 0
    scheduler._gpu_prepare_selected_requests_near_finish = 0
    scheduler._gpu_prepare_selected_remaining_tokens_sum = 0
    scheduler._gpu_prepare_selected_remaining_tokens_count = 0
    scheduler._gpu_prepare_selected_num_output_tokens_sum = 0
    scheduler._gpu_prepare_selected_max_tokens_sum = 0
    scheduler._gpu_prepare_selected_request_eligible_pairs_sum = 0
    scheduler._gpu_prepare_selected_request_eligible_pairs_count = 0
    scheduler._gpu_prepare_scanned_request_eligible_pairs_sum = 0
    scheduler._gpu_prepare_scanned_request_eligible_pairs_count = 0
    scheduler._gpu_prepare_submitted_on_finished_request = 0
    scheduler._gpu_prepare_submitted_on_finishing_request = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_sum = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_count = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_min = None
    scheduler._gpu_prepare_submitted_num_output_tokens_sum = 0
    scheduler._gpu_prepare_submitted_num_output_tokens_count = 0
    scheduler._gpu_prepare_submitted_max_tokens_sum = 0
    scheduler._gpu_prepare_submitted_max_tokens_count = 0
    scheduler._gpu_prepare_submitted_finish_reason_present = 0
    scheduler._gpu_prepare_scheduled_exclusion_set_size = 0
    scheduler._gpu_prepare_candidate_running_set_size = 0
    scheduler._gpu_prepare_submission_running_by_pair_id = {}
    scheduler._gpu_prepare_submission_step_by_pair_id = {}
    scheduler._gpu_prepare_completion_step_by_pair_id = {}
    scheduler._gpu_prepare_submitted_request_ids = set()
    scheduler._gpu_prepare_unique_submitted_request_ids = set()
    scheduler._gpu_prepare_unique_completed_request_ids = set()

    elastic_transition_tasks: list[object] = []
    scheduler._emit_gpu_prepare_intents(set(), elastic_transition_tasks)
    assert len(elastic_transition_tasks) == 1
    assert elastic_transition_tasks[0].request_id == "victim-running"
    assert elastic_transition_tasks[0].submitted_from_running is True
    assert elastic_transition_tasks[0].submission_scheduler_step == 5
    assert scheduler._gpu_prepare_submitted_on_running_request == 1
    assert scheduler._gpu_prepare_submitted_on_non_running_request == 0
    assert scheduler._gpu_prepare_skipped_not_running == 1
    assert scheduler._gpu_prepare_first_selected_request_scan_index_sum == 2


def test_gpu_prepare_excludes_current_step_scheduled_requests():
    _, state_mod, _, _ = _load_state_modules()
    output_mod = _load_output_module()
    scheduler_mod = _load_scheduler_module()

    table = state_mod.LogicalBlockStateTable()
    for req_id, base_gpu in (("req-A", 801), ("req-B", 901)):
        for block_id_in_req, gpu_block_id in enumerate((base_gpu, base_gpu + 1)):
            table.register_native_block(
                request_id=req_id,
                block_id_in_req=block_id_in_req,
                native_block_id=gpu_block_id,
            )
            table.mark_cpu_full_backup_completed(
                request_id=req_id,
                block_id_in_req=block_id_in_req,
                native_block_id=gpu_block_id,
                cpu_block_id=base_gpu + 1000 + block_id_in_req,
                cpu_block_sub_index=block_id_in_req,
            )

    class FakeManager:
        def __init__(self):
            self.logical_block_state_table = table
            self.usage = 0.90
            self.gpu_prepare_candidates_checked = 0
            self.gpu_prepare_intents_emitted = 0

        def get_gpu_prepare_eligible_pair_ids(self, request_id: str):
            return table.get_gpu_prepare_eligible_pair_ids(request_id)

        def build_elastic_transition_intent(self, pair_id: int, task_type: str):
            pair = table.get_pair_by_id(pair_id)
            assert pair is not None
            return output_mod.ElasticTransitionTaskIntent(
                request_id=pair.request_id,
                pair_id=pair_id,
                task_type=task_type,
            )

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler.kv_cache_manager = FakeManager()
    scheduler.running = [
        SimpleNamespace(
            request_id="req-A",
            priority=0,
            arrival_time=0,
            status="running",
            num_tokens=16,
            num_computed_tokens=8,
            num_output_tokens=8,
            max_tokens=32,
            is_finished=lambda: False,
            get_finished_reason=lambda: None,
        ),
        SimpleNamespace(
            request_id="req-B",
            priority=1,
            arrival_time=1,
            status="running",
            num_tokens=16,
            num_computed_tokens=8,
            num_output_tokens=8,
            max_tokens=32,
            is_finished=lambda: False,
            get_finished_reason=lambda: None,
        ),
    ]
    scheduler.policy = scheduler_mod.SchedulingPolicy.FCFS
    scheduler._elastic_prepare_start_watermark = 0.80
    scheduler._elastic_prepare_high_watermark = 0.95
    scheduler._elastic_demotable_inventory_target_blocks = 32
    scheduler._scheduler_steps = 6
    scheduler._gpu_prepare_submitted_on_running_request = 0
    scheduler._gpu_prepare_submitted_on_non_running_request = 0
    scheduler._gpu_prepare_scheduled_exclusion_set_size = 0
    scheduler._gpu_prepare_candidate_running_set_size = 0
    scheduler._gpu_prepare_completion_on_running_request = 0
    scheduler._gpu_prepare_completion_on_non_running_request = 0
    scheduler._gpu_prepare_submitted_then_completed_after_request_left_running = 0
    scheduler._gpu_prepare_submit_to_completion_steps_max = 0
    scheduler._gpu_prepare_request_intents_emitted = 0
    scheduler._gpu_prepare_pairs_submitted = 0
    scheduler._gpu_prepare_pairs_per_request_sum = 0
    scheduler._gpu_prepare_pairs_per_request_count = 0
    scheduler._gpu_prepare_pairs_per_request_max = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_sum = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_count = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_max = 0
    scheduler._gpu_prepare_skipped_scheduled_request = 0
    scheduler._gpu_prepare_scan_stopped_at_scheduled_request = 0
    scheduler._gpu_prepare_requests_after_scheduled_stop_not_scanned = 0
    scheduler._gpu_prepare_skipped_not_running = 0
    scheduler._gpu_prepare_skipped_finished_or_finishing = 0
    scheduler._gpu_prepare_skipped_no_eligible_pairs = 0
    scheduler._gpu_prepare_skipped_no_cpu_native_full = 0
    scheduler._gpu_prepare_skipped_inflight = 0
    scheduler._gpu_prepare_skipped_keep_full = 0
    scheduler._gpu_prepare_skipped_pair_budget_full = 0
    scheduler._gpu_prepare_skipped_unknown_reason = 0
    scheduler._gpu_prepare_selected_request_queue_index_sum = 0
    scheduler._gpu_prepare_selected_request_queue_index_count = 0
    scheduler._gpu_prepare_selected_request_queue_index_min = None
    scheduler._gpu_prepare_selected_request_queue_index_max = 0
    scheduler._gpu_prepare_selected_requests_count = 0
    scheduler._gpu_prepare_selected_requests_near_finish = 0
    scheduler._gpu_prepare_selected_remaining_tokens_sum = 0
    scheduler._gpu_prepare_selected_remaining_tokens_count = 0
    scheduler._gpu_prepare_selected_num_output_tokens_sum = 0
    scheduler._gpu_prepare_selected_max_tokens_sum = 0
    scheduler._gpu_prepare_selected_request_eligible_pairs_sum = 0
    scheduler._gpu_prepare_selected_request_eligible_pairs_count = 0
    scheduler._gpu_prepare_scanned_request_eligible_pairs_sum = 0
    scheduler._gpu_prepare_scanned_request_eligible_pairs_count = 0
    scheduler._gpu_prepare_submitted_on_finished_request = 0
    scheduler._gpu_prepare_submitted_on_finishing_request = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_sum = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_count = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_min = None
    scheduler._gpu_prepare_submitted_num_output_tokens_sum = 0
    scheduler._gpu_prepare_submitted_num_output_tokens_count = 0
    scheduler._gpu_prepare_submitted_max_tokens_sum = 0
    scheduler._gpu_prepare_submitted_max_tokens_count = 0
    scheduler._gpu_prepare_submitted_finish_reason_present = 0
    scheduler._gpu_prepare_submission_running_by_pair_id = {}
    scheduler._gpu_prepare_submission_step_by_pair_id = {}
    scheduler._gpu_prepare_completion_step_by_pair_id = {}
    scheduler._gpu_prepare_submitted_request_ids = set()
    scheduler._gpu_prepare_unique_submitted_request_ids = set()
    scheduler._gpu_prepare_unique_completed_request_ids = set()

    elastic_transition_tasks: list[object] = []
    scheduler._emit_gpu_prepare_intents({"req-A"}, elastic_transition_tasks)
    assert len(elastic_transition_tasks) == 1
    assert elastic_transition_tasks[0].request_id == "req-B"
    assert scheduler._gpu_prepare_scheduled_exclusion_set_size == 1
    assert scheduler._gpu_prepare_candidate_running_set_size == 2
    assert scheduler._gpu_prepare_skipped_scheduled_request == 1
    assert scheduler._gpu_prepare_scan_stopped_at_scheduled_request == 1
    assert scheduler._gpu_prepare_requests_after_scheduled_stop_not_scanned == 0
    assert scheduler._gpu_prepare_first_selected_request_scan_index_sum == 1


def test_gpu_prepare_scan_order_hits_first_eligible_request_after_tail_skips():
    _, state_mod, _, _ = _load_state_modules()
    output_mod = _load_output_module()
    scheduler_mod = _load_scheduler_module()

    table = state_mod.LogicalBlockStateTable()
    for req_id, base_gpu in (
        ("R0", 1001),
        ("R1", 1101),
        ("R2", 1201),
        ("R3", 1301),
    ):
        for block_id_in_req, gpu_block_id in enumerate((base_gpu, base_gpu + 1)):
            table.register_native_block(
                request_id=req_id,
                block_id_in_req=block_id_in_req,
                native_block_id=gpu_block_id,
            )

    for req_id, base_cpu in (("R0", 2001), ("R1", 2101)):
        for block_id_in_req in (0, 1):
            gpu_block_id = (1001 if req_id == "R0" else 1101) + block_id_in_req
            table.mark_cpu_full_backup_completed(
                request_id=req_id,
                block_id_in_req=block_id_in_req,
                native_block_id=gpu_block_id,
                cpu_block_id=base_cpu + block_id_in_req,
                cpu_block_sub_index=block_id_in_req,
            )

    class FakeManager:
        def __init__(self):
            self.logical_block_state_table = table
            self.usage = 0.90
            self.gpu_prepare_candidates_checked = 0
            self.gpu_prepare_intents_emitted = 0

        def get_gpu_prepare_eligible_pair_ids(self, request_id: str):
            return table.get_gpu_prepare_eligible_pair_ids(request_id)

        def build_elastic_transition_intent(self, pair_id: int, task_type: str):
            pair = table.get_pair_by_id(pair_id)
            assert pair is not None
            return output_mod.ElasticTransitionTaskIntent(
                request_id=pair.request_id,
                pair_id=pair_id,
                task_type=task_type,
            )

    def _req(req_id: str, arrival: int):
        return SimpleNamespace(
            request_id=req_id,
            priority=0,
            arrival_time=arrival,
            status="running",
            num_tokens=16,
            num_computed_tokens=8,
            num_output_tokens=8,
            max_tokens=32,
            is_finished=lambda: False,
            get_finished_reason=lambda: None,
        )

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler.kv_cache_manager = FakeManager()
    scheduler.running = [_req("R0", 0), _req("R1", 1), _req("R2", 2), _req("R3", 3)]
    scheduler.policy = scheduler_mod.SchedulingPolicy.FCFS
    scheduler._elastic_prepare_start_watermark = 0.80
    scheduler._elastic_prepare_high_watermark = 0.95
    scheduler._elastic_demotable_inventory_target_blocks = 32
    scheduler._scheduler_steps = 10
    scheduler._gpu_prepare_submitted_on_running_request = 0
    scheduler._gpu_prepare_submitted_on_non_running_request = 0
    scheduler._gpu_prepare_completion_on_running_request = 0
    scheduler._gpu_prepare_completion_on_non_running_request = 0
    scheduler._gpu_prepare_submitted_then_completed_after_request_left_running = 0
    scheduler._gpu_prepare_submit_to_completion_steps_max = 0
    scheduler._gpu_prepare_request_intents_emitted = 0
    scheduler._gpu_prepare_pairs_submitted = 0
    scheduler._gpu_prepare_pairs_per_request_sum = 0
    scheduler._gpu_prepare_pairs_per_request_count = 0
    scheduler._gpu_prepare_pairs_per_request_max = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_sum = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_count = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_max = 0
    scheduler._gpu_prepare_skipped_scheduled_request = 0
    scheduler._gpu_prepare_skipped_not_running = 0
    scheduler._gpu_prepare_skipped_finished_or_finishing = 0
    scheduler._gpu_prepare_skipped_no_eligible_pairs = 0
    scheduler._gpu_prepare_skipped_no_cpu_native_full = 0
    scheduler._gpu_prepare_skipped_inflight = 0
    scheduler._gpu_prepare_skipped_keep_full = 0
    scheduler._gpu_prepare_skipped_pair_budget_full = 0
    scheduler._gpu_prepare_skipped_unknown_reason = 0
    scheduler._gpu_prepare_selected_request_queue_index_sum = 0
    scheduler._gpu_prepare_selected_request_queue_index_count = 0
    scheduler._gpu_prepare_selected_request_queue_index_min = None
    scheduler._gpu_prepare_selected_request_queue_index_max = 0
    scheduler._gpu_prepare_selected_requests_count = 0
    scheduler._gpu_prepare_selected_requests_near_finish = 0
    scheduler._gpu_prepare_selected_remaining_tokens_sum = 0
    scheduler._gpu_prepare_selected_remaining_tokens_count = 0
    scheduler._gpu_prepare_selected_num_output_tokens_sum = 0
    scheduler._gpu_prepare_selected_max_tokens_sum = 0
    scheduler._gpu_prepare_selected_request_eligible_pairs_sum = 0
    scheduler._gpu_prepare_selected_request_eligible_pairs_count = 0
    scheduler._gpu_prepare_scanned_request_eligible_pairs_sum = 0
    scheduler._gpu_prepare_scanned_request_eligible_pairs_count = 0
    scheduler._gpu_prepare_submitted_on_finished_request = 0
    scheduler._gpu_prepare_submitted_on_finishing_request = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_sum = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_count = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_min = None
    scheduler._gpu_prepare_submitted_num_output_tokens_sum = 0
    scheduler._gpu_prepare_submitted_num_output_tokens_count = 0
    scheduler._gpu_prepare_submitted_max_tokens_sum = 0
    scheduler._gpu_prepare_submitted_max_tokens_count = 0
    scheduler._gpu_prepare_submitted_finish_reason_present = 0
    scheduler._gpu_prepare_scheduled_exclusion_set_size = 0
    scheduler._gpu_prepare_candidate_running_set_size = 0
    scheduler._gpu_prepare_submission_running_by_pair_id = {}
    scheduler._gpu_prepare_submission_step_by_pair_id = {}
    scheduler._gpu_prepare_completion_step_by_pair_id = {}
    scheduler._gpu_prepare_submitted_request_ids = set()
    scheduler._gpu_prepare_unique_submitted_request_ids = set()
    scheduler._gpu_prepare_unique_completed_request_ids = set()

    elastic_transition_tasks: list[object] = []
    scheduler._emit_gpu_prepare_intents(set(), elastic_transition_tasks)
    assert [task.request_id for task in elastic_transition_tasks] == ["R1", "R0"]
    assert scheduler._gpu_prepare_first_selected_request_scan_index_sum == 3
    assert scheduler._gpu_prepare_first_selected_request_scan_index_count == 1
    assert scheduler._gpu_prepare_skipped_no_eligible_pairs == 2
    assert scheduler._gpu_prepare_skipped_no_cpu_native_full == 2
    assert scheduler._gpu_prepare_selected_request_queue_index_sum == 1
    assert scheduler._gpu_prepare_selected_request_queue_index_count == 2
    assert scheduler._gpu_prepare_selected_request_queue_index_min == 0
    assert scheduler._gpu_prepare_selected_request_queue_index_max == 1


def test_gpu_prepare_stops_scanning_at_first_scheduled_request():
    _, state_mod, _, _ = _load_state_modules()
    output_mod = _load_output_module()
    scheduler_mod = _load_scheduler_module()

    table = state_mod.LogicalBlockStateTable()
    for req_id, base_gpu in (
        ("R0", 3001),
        ("R1", 3101),
        ("R2", 3201),
        ("R3", 3301),
        ("R4", 3401),
    ):
        for block_id_in_req, gpu_block_id in enumerate((base_gpu, base_gpu + 1)):
            table.register_native_block(
                request_id=req_id,
                block_id_in_req=block_id_in_req,
                native_block_id=gpu_block_id,
            )

    for req_id, base_cpu in (("R0", 4001), ("R1", 4101), ("R2", 4201)):
        for block_id_in_req in (0, 1):
            gpu_block_id = {
                "R0": 3001,
                "R1": 3101,
                "R2": 3201,
            }[req_id] + block_id_in_req
            table.mark_cpu_full_backup_completed(
                request_id=req_id,
                block_id_in_req=block_id_in_req,
                native_block_id=gpu_block_id,
                cpu_block_id=base_cpu + block_id_in_req,
                cpu_block_sub_index=block_id_in_req,
            )

    class FakeManager:
        def __init__(self):
            self.logical_block_state_table = table
            self.usage = 0.90
            self.gpu_prepare_candidates_checked = 0
            self.gpu_prepare_intents_emitted = 0

        def get_gpu_prepare_eligible_pair_ids(self, request_id: str):
            return table.get_gpu_prepare_eligible_pair_ids(request_id)

        def build_elastic_transition_intent(self, pair_id: int, task_type: str):
            pair = table.get_pair_by_id(pair_id)
            assert pair is not None
            return output_mod.ElasticTransitionTaskIntent(
                request_id=pair.request_id,
                pair_id=pair_id,
                task_type=task_type,
            )

    def _req(req_id: str, arrival: int):
        return SimpleNamespace(
            request_id=req_id,
            priority=0,
            arrival_time=arrival,
            status="running",
            num_tokens=16,
            num_computed_tokens=8,
            num_output_tokens=8,
            max_tokens=32,
            is_finished=lambda: False,
            get_finished_reason=lambda: None,
        )

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler.kv_cache_manager = FakeManager()
    scheduler.running = [
        _req("R0", 0),
        _req("R1", 1),
        _req("R2", 2),
        _req("R3", 3),
        _req("R4", 4),
    ]
    scheduler.policy = scheduler_mod.SchedulingPolicy.FCFS
    scheduler._elastic_prepare_start_watermark = 0.80
    scheduler._elastic_prepare_high_watermark = 0.95
    scheduler._elastic_demotable_inventory_target_blocks = 32
    scheduler._scheduler_steps = 11
    scheduler._gpu_prepare_submitted_on_running_request = 0
    scheduler._gpu_prepare_submitted_on_non_running_request = 0
    scheduler._gpu_prepare_completion_on_running_request = 0
    scheduler._gpu_prepare_completion_on_non_running_request = 0
    scheduler._gpu_prepare_submitted_then_completed_after_request_left_running = 0
    scheduler._gpu_prepare_submit_to_completion_steps_max = 0
    scheduler._gpu_prepare_request_intents_emitted = 0
    scheduler._gpu_prepare_pairs_submitted = 0
    scheduler._gpu_prepare_pairs_per_request_sum = 0
    scheduler._gpu_prepare_pairs_per_request_count = 0
    scheduler._gpu_prepare_pairs_per_request_max = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_sum = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_count = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_max = 0
    scheduler._gpu_prepare_skipped_scheduled_request = 0
    scheduler._gpu_prepare_scan_stopped_at_scheduled_request = 0
    scheduler._gpu_prepare_requests_after_scheduled_stop_not_scanned = 0
    scheduler._gpu_prepare_skipped_not_running = 0
    scheduler._gpu_prepare_skipped_finished_or_finishing = 0
    scheduler._gpu_prepare_skipped_no_eligible_pairs = 0
    scheduler._gpu_prepare_skipped_no_cpu_native_full = 0
    scheduler._gpu_prepare_skipped_inflight = 0
    scheduler._gpu_prepare_skipped_keep_full = 0
    scheduler._gpu_prepare_skipped_pair_budget_full = 0
    scheduler._gpu_prepare_skipped_unknown_reason = 0
    scheduler._gpu_prepare_selected_request_queue_index_sum = 0
    scheduler._gpu_prepare_selected_request_queue_index_count = 0
    scheduler._gpu_prepare_selected_request_queue_index_min = None
    scheduler._gpu_prepare_selected_request_queue_index_max = 0
    scheduler._gpu_prepare_selected_requests_count = 0
    scheduler._gpu_prepare_selected_requests_near_finish = 0
    scheduler._gpu_prepare_selected_remaining_tokens_sum = 0
    scheduler._gpu_prepare_selected_remaining_tokens_count = 0
    scheduler._gpu_prepare_selected_num_output_tokens_sum = 0
    scheduler._gpu_prepare_selected_max_tokens_sum = 0
    scheduler._gpu_prepare_selected_request_eligible_pairs_sum = 0
    scheduler._gpu_prepare_selected_request_eligible_pairs_count = 0
    scheduler._gpu_prepare_scanned_request_eligible_pairs_sum = 0
    scheduler._gpu_prepare_scanned_request_eligible_pairs_count = 0
    scheduler._gpu_prepare_submitted_on_finished_request = 0
    scheduler._gpu_prepare_submitted_on_finishing_request = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_sum = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_count = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_min = None
    scheduler._gpu_prepare_submitted_num_output_tokens_sum = 0
    scheduler._gpu_prepare_submitted_num_output_tokens_count = 0
    scheduler._gpu_prepare_submitted_max_tokens_sum = 0
    scheduler._gpu_prepare_submitted_max_tokens_count = 0
    scheduler._gpu_prepare_submitted_finish_reason_present = 0
    scheduler._gpu_prepare_scheduled_exclusion_set_size = 0
    scheduler._gpu_prepare_candidate_running_set_size = 0
    scheduler._gpu_prepare_submission_running_by_pair_id = {}
    scheduler._gpu_prepare_submission_step_by_pair_id = {}
    scheduler._gpu_prepare_completion_step_by_pair_id = {}
    scheduler._gpu_prepare_submitted_request_ids = set()
    scheduler._gpu_prepare_unique_submitted_request_ids = set()
    scheduler._gpu_prepare_unique_completed_request_ids = set()

    elastic_transition_tasks: list[object] = []
    scheduler._emit_gpu_prepare_intents({"R3"}, elastic_transition_tasks)
    assert elastic_transition_tasks == []
    assert scheduler._gpu_prepare_skipped_no_eligible_pairs == 1
    assert scheduler._gpu_prepare_skipped_no_cpu_native_full == 1
    assert scheduler._gpu_prepare_skipped_scheduled_request == 1
    assert scheduler._gpu_prepare_scan_stopped_at_scheduled_request == 1
    assert scheduler._gpu_prepare_requests_after_scheduled_stop_not_scanned == 3


def test_gpu_prepare_completion_running_counters_can_differ_from_submit_time():
    _, _, _, transition_mod = _load_state_modules()
    scheduler_mod = _load_scheduler_module()

    class FakeManager:
        def apply_elastic_transition_events(self, events):
            return None

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler.kv_cache_manager = FakeManager()
    scheduler.connector = None
    scheduler.running = []
    scheduler.requests = {
        "req-complete": SimpleNamespace(request_id="req-complete", status="finished")
    }
    scheduler._scheduler_steps = 9
    scheduler._gpu_prepare_submitted_on_running_request = 1
    scheduler._gpu_prepare_submitted_on_non_running_request = 0
    scheduler._gpu_prepare_completion_on_running_request = 0
    scheduler._gpu_prepare_completion_on_non_running_request = 0
    scheduler._gpu_prepare_submitted_then_completed_after_request_left_running = 0
    scheduler._gpu_prepare_submit_to_completion_steps_max = 0
    scheduler._gpu_prepare_request_intents_emitted = 1
    scheduler._gpu_prepare_pairs_submitted = 1
    scheduler._gpu_prepare_pairs_per_request_sum = 1
    scheduler._gpu_prepare_pairs_per_request_count = 1
    scheduler._gpu_prepare_pairs_per_request_max = 1
    scheduler._gpu_prepare_unique_submitted_request_ids = {"req-complete"}
    scheduler._gpu_prepare_unique_completed_request_ids = set()
    scheduler._gpu_prepare_success_on_running_request = 0
    scheduler._gpu_prepare_success_on_non_running_request = 0
    scheduler._gpu_prepare_submission_running_by_pair_id = {77: True}
    scheduler._gpu_prepare_submission_step_by_pair_id = {77: 4}
    scheduler._gpu_prepare_completion_step_by_pair_id = {}
    scheduler._gpu_prepare_cleanup_reason_finished = 0
    scheduler._gpu_prepare_cleanup_reason_preempted = 0
    scheduler._gpu_prepare_cleanup_reason_aborted = 0
    scheduler._gpu_prepare_cleanup_reason_removed_unknown = 0

    scheduler._update_from_kv_xfer_finished(
        SimpleNamespace(
            elastic_transition_completed_events=[
                transition_mod.ElasticTransitionCompletedEvent(
                    request_id="req-complete",
                    pair_id=77,
                    task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
                    success=True,
                    elapsed_ms=1.0,
                    pair_gpu_block_id1=1,
                    pair_gpu_block_id2=2,
                )
            ],
            elastic_backup_events=[],
            elastic_restore_completed_events=[],
            finished_recving=None,
            finished_sending=None,
        )
    )
    assert scheduler._gpu_prepare_submitted_on_running_request == 1
    assert scheduler._gpu_prepare_completion_on_running_request == 0
    assert scheduler._gpu_prepare_completion_on_non_running_request == 1
    assert scheduler._gpu_prepare_submitted_then_completed_after_request_left_running == 1
    assert scheduler._gpu_prepare_submit_to_completion_steps_max == 5
    assert scheduler._gpu_prepare_unique_completed_request_ids == {"req-complete"}


def test_cow_restore_inflight_base_pair_remains_base_ready():
    _, state_mod, _, _ = _load_state_modules()
    table = state_mod.LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate((81, 82)):
        table.register_native_block(
            request_id="req-cow",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
    table.mark_cpu_full_backup_completed(
        request_id="req-cow",
        block_id_in_req=0,
        native_block_id=81,
        cpu_block_id=1801,
        cpu_block_sub_index=0,
    )
    table.mark_cpu_full_backup_completed(
        request_id="req-cow",
        block_id_in_req=1,
        native_block_id=82,
        cpu_block_id=1802,
        cpu_block_sub_index=1,
    )
    pair = table.get_pair_by_request_pair_id_in_req("req-cow", 0)
    assert pair is not None
    pair.representation = state_mod.ElasticBlockRepresentation.BASE
    pair.pair_gpu_block_id2 = None
    table._refresh_request_entry("req-cow")

    table.mark_restore_submitted(
        pair.pair_id,
        target_gpu_block_id1=9001,
        target_gpu_block_id2=9002,
    )
    assert pair.in_flight is True
    assert table.get_request_readiness("req-cow") == (
        state_mod.ElasticRequestReadiness.BASE_READY
    )


def test_scheduler_backend_guard_and_source_hooks():
    _, state_mod, _, _ = _load_state_modules()
    output_mod = _load_output_module()
    scheduler_mod = _load_scheduler_module()

    table = state_mod.LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate((31, 32)):
        table.register_native_block(
            request_id="req-guard",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
    pair = table.get_pair_by_request_pair_id_in_req("req-guard", 0)
    assert pair is not None
    pair.representation = state_mod.ElasticBlockRepresentation.BASE
    pair.pair_gpu_block_id2 = None
    table._refresh_request_entry("req-guard")

    class FakeManager:
        def get_request_readiness(self, request_id: str):
            return table.get_request_readiness(request_id)

        logical_block_state_table = table

        def build_elastic_transition_intent(self, pair_id: int, task_type: str):
            return output_mod.ElasticTransitionTaskIntent(
                request_id="req-guard",
                pair_id=pair_id,
                task_type=task_type,
            )

        def free_demote_pair(self, pair_id: int) -> int:
            return 0

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler.kv_cache_manager = FakeManager()
    scheduler._elastic_backend_enabled = False
    scheduler._base_ready_requests_detected = 0
    scheduler._needs_elastic_decision_requests = 0
    scheduler._unavailable_requests = 0
    scheduler._skipped_due_to_readiness = 0
    scheduler._skipped_due_to_backend_guard = 0
    scheduler._skipped_due_to_inflight = 0
    with pytest.raises(RuntimeError, match="ELASTIC_TRITON_ATTN"):
        scheduler._resolve_request_readiness(
            SimpleNamespace(request_id="req-guard"),
            [],
        )

    scheduler_source = (
        ROOT / "vllm/v1/core/sched/scheduler.py"
    ).read_text()
    assert scheduler_source.count("_try_elastic_demotion_before_preempt(") >= 3
    assert "ElasticKV BASE_READY execution requires" in scheduler_source
    assert "self._submit_elastic_transition_tasks(scheduler_output)" in (
        ROOT / "vllm/v1/worker/gpu_model_runner.py"
    ).read_text()
    assert "self._submit_elastic_transition_tasks(scheduler_output)" in (
        ROOT / "vllm/v1/worker/gpu/model_runner.py"
    ).read_text()


def test_debug_env_defaults_off_and_do_not_log(monkeypatch):
    monkeypatch.delenv("ELASTICKV_CLOSED_LOOP_DEBUG", raising=False)
    monkeypatch.delenv("BACKUP_STORE_DEBUG", raising=False)
    scheduler_mod = _load_scheduler_module()
    kv_manager_mod, _ = _load_kv_cache_manager_module()

    assert scheduler_mod._elastic_closed_loop_debug_enabled_from_env() is False
    assert kv_manager_mod._elastic_backup_debug_enabled_from_env() is False

    logged: list[str] = []

    class FakeLogger:
        def info(self, msg, *args):
            logged.append(msg % args if args else msg)

    scheduler_logger = scheduler_mod.logger
    manager_logger = kv_manager_mod.logger
    scheduler_mod.logger = FakeLogger()
    kv_manager_mod.logger = FakeLogger()
    try:
        scheduler = object.__new__(scheduler_mod.Scheduler)
        scheduler._closed_loop_debug_enabled = False
        scheduler._last_closed_loop_debug_log_at = None
        scheduler._closed_loop_debug_interval_sec = 20.0
        scheduler._scheduler_steps = 1
        scheduler.waiting = []
        scheduler.running = []
        scheduler._needs_elastic_decision_requests = 0
        scheduler._unavailable_requests = 0
        scheduler._skipped_due_to_readiness = 0
        scheduler._skipped_due_to_backend_guard = 0
        scheduler._skipped_due_to_inflight = 0
        scheduler._skipped_due_to_allocation_failure = 0
        scheduler._base_ready_requests_scheduled = 0
        scheduler._running_requests_with_elastic_full = 0
        scheduler._gpu_prepare_submitted_on_running_request = 0
        scheduler._gpu_prepare_submitted_on_non_running_request = 0
        scheduler._gpu_prepare_completion_on_running_request = 0
        scheduler._gpu_prepare_completion_on_non_running_request = 0
        scheduler._gpu_prepare_submitted_then_completed_after_request_left_running = 0
        scheduler._gpu_prepare_submit_to_completion_steps_max = 0
        scheduler._gpu_prepare_request_intents_emitted = 0
        scheduler._gpu_prepare_pairs_submitted = 0
        scheduler._gpu_prepare_pairs_per_request_sum = 0
        scheduler._gpu_prepare_pairs_per_request_count = 0
        scheduler._gpu_prepare_pairs_per_request_max = 0
        scheduler._gpu_prepare_first_selected_request_scan_index_sum = 0
        scheduler._gpu_prepare_first_selected_request_scan_index_count = 0
        scheduler._gpu_prepare_first_selected_request_scan_index_max = 0
        scheduler._gpu_prepare_skipped_scheduled_request = 0
        scheduler._gpu_prepare_scan_stopped_at_scheduled_request = 0
        scheduler._gpu_prepare_requests_after_scheduled_stop_not_scanned = 0
        scheduler._gpu_prepare_skipped_not_running = 0
        scheduler._gpu_prepare_skipped_finished_or_finishing = 0
        scheduler._gpu_prepare_skipped_no_eligible_pairs = 0
        scheduler._gpu_prepare_skipped_no_cpu_native_full = 0
        scheduler._gpu_prepare_skipped_inflight = 0
        scheduler._gpu_prepare_skipped_keep_full = 0
        scheduler._gpu_prepare_skipped_pair_budget_full = 0
        scheduler._gpu_prepare_skipped_unknown_reason = 0
        scheduler._gpu_prepare_selected_request_queue_index_sum = 0
        scheduler._gpu_prepare_selected_request_queue_index_count = 0
        scheduler._gpu_prepare_selected_request_queue_index_min = 0
        scheduler._gpu_prepare_selected_request_queue_index_max = 0
        scheduler._gpu_prepare_selected_requests_count = 0
        scheduler._gpu_prepare_selected_requests_near_finish = 0
        scheduler._gpu_prepare_selected_remaining_tokens_sum = 0
        scheduler._gpu_prepare_selected_remaining_tokens_count = 0
        scheduler._gpu_prepare_selected_num_output_tokens_sum = 0
        scheduler._gpu_prepare_selected_max_tokens_sum = 0
        scheduler._gpu_prepare_selected_request_eligible_pairs_sum = 0
        scheduler._gpu_prepare_selected_request_eligible_pairs_count = 0
        scheduler._gpu_prepare_scanned_request_eligible_pairs_sum = 0
        scheduler._gpu_prepare_scanned_request_eligible_pairs_count = 0
        scheduler._gpu_prepare_submitted_on_finished_request = 0
        scheduler._gpu_prepare_submitted_on_finishing_request = 0
        scheduler._gpu_prepare_submitted_remaining_tokens_sum = 0
        scheduler._gpu_prepare_submitted_remaining_tokens_count = 0
        scheduler._gpu_prepare_submitted_remaining_tokens_min = 0
        scheduler._gpu_prepare_submitted_num_output_tokens_sum = 0
        scheduler._gpu_prepare_submitted_num_output_tokens_count = 0
        scheduler._gpu_prepare_submitted_max_tokens_sum = 0
        scheduler._gpu_prepare_submitted_max_tokens_count = 0
        scheduler._gpu_prepare_submitted_finish_reason_present = 0
        scheduler._gpu_prepare_scheduled_exclusion_set_size = 0
        scheduler._gpu_prepare_candidate_running_set_size = 0
        scheduler._gpu_prepare_unique_submitted_request_ids = set()
        scheduler._gpu_prepare_unique_completed_request_ids = set()
        scheduler._gpu_prepare_success_on_running_request = 0
        scheduler._gpu_prepare_success_on_non_running_request = 0
        scheduler._gpu_prepare_success_then_request_finished = 0
        scheduler._gpu_prepare_success_then_pair_removed = 0
        scheduler._gpu_prepare_success_then_cleanup_same_step = 0
        scheduler._gpu_prepare_success_lifetime_steps_sum = 0
        scheduler._gpu_prepare_success_lifetime_steps_count = 0
        scheduler._gpu_prepare_cleanup_reason_finished = 0
        scheduler._gpu_prepare_cleanup_reason_preempted = 0
        scheduler._gpu_prepare_cleanup_reason_aborted = 0
        scheduler._gpu_prepare_cleanup_reason_removed_unknown = 0
        scheduler.kv_cache_manager = SimpleNamespace(
            gpu_prepare_intents_emitted=0,
            free_demotion_attempts=0,
            restore_intents_emitted=0,
            gpu_prepare_tasks_succeeded=0,
            gpu_prepare_tasks_failed=0,
            gpu_prepare_completion_stale=0,
            gpu_elastic_full_pairs_cleared_by_request_cleanup=0,
            gpu_elastic_full_pairs_cleared_by_state_transition=0,
            allocate_slots_failures_total=0,
            elastic_demotion_hook_calls=0,
            free_demotion_no_demotable_victim=0,
            free_demotion_no_elastic_full_pairs=0,
            free_demotion_victim_candidates_checked=0,
            free_demotion_retry_allocate_successes=0,
            free_demotion_retry_allocate_failures=0,
            free_demotion_victims_prepared_before=0,
            free_demotion_victims_with_elastic_full=0,
            free_demotion_victims_without_elastic_full=0,
            logical_block_state_table=SimpleNamespace(
                get_backup_debug_snapshot=lambda: {
                    "gpu_elastic_full_pairs_current": 0,
                    "demotable_pairs_current": 0,
                    "active_requests_with_elastic_full": 0,
                }
            ),
        )
        scheduler._maybe_log_closed_loop_debug_summary(
            scheduled_requests_this_step=0,
            step_exact_ready_requests=0,
            step_base_ready_requests=0,
        )

        manager = object.__new__(kv_manager_mod.KVCacheManager)
        manager._backup_debug_enabled = False
        manager._last_backup_debug_log_at = None
        manager._backup_debug_interval_sec = 20.0
        manager._maybe_log_backup_debug_summary()
    finally:
        scheduler_mod.logger = scheduler_logger
        kv_manager_mod.logger = manager_logger

    assert logged == []


def test_closed_loop_debug_summary_string_and_env(monkeypatch):
    monkeypatch.setenv("ELASTICKV_CLOSED_LOOP_DEBUG", "1")
    monkeypatch.setenv("ELASTICKV_CLOSED_LOOP_DEBUG_INTERVAL_SEC", "20")
    scheduler_mod = _load_scheduler_module()

    assert scheduler_mod._elastic_closed_loop_debug_enabled_from_env() is True
    assert scheduler_mod._elastic_closed_loop_debug_interval_sec_from_env() == 20.0

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler._scheduler_steps = 7
    scheduler.waiting = [1, 2]
    scheduler.running = [1]
    scheduler._needs_elastic_decision_requests = 3
    scheduler._unavailable_requests = 4
    scheduler._skipped_due_to_readiness = 5
    scheduler._skipped_due_to_backend_guard = 6
    scheduler._skipped_due_to_inflight = 7
    scheduler._skipped_due_to_allocation_failure = 8
    scheduler._base_ready_requests_scheduled = 9
    scheduler._running_requests_with_elastic_full = 21
    scheduler._gpu_prepare_submitted_on_running_request = 22
    scheduler._gpu_prepare_submitted_on_non_running_request = 23
    scheduler._gpu_prepare_completion_on_running_request = 24
    scheduler._gpu_prepare_completion_on_non_running_request = 25
    scheduler._gpu_prepare_submitted_then_completed_after_request_left_running = 26
    scheduler._gpu_prepare_submit_to_completion_steps_max = 12
    scheduler._gpu_prepare_request_intents_emitted = 27
    scheduler._gpu_prepare_pairs_submitted = 28
    scheduler._gpu_prepare_pairs_per_request_sum = 29
    scheduler._gpu_prepare_pairs_per_request_count = 10
    scheduler._gpu_prepare_pairs_per_request_max = 6
    scheduler._gpu_prepare_first_selected_request_scan_index_sum = 9
    scheduler._gpu_prepare_first_selected_request_scan_index_count = 3
    scheduler._gpu_prepare_first_selected_request_scan_index_max = 5
    scheduler._gpu_prepare_skipped_scheduled_request = 1
    scheduler._gpu_prepare_scan_stopped_at_scheduled_request = 2
    scheduler._gpu_prepare_requests_after_scheduled_stop_not_scanned = 6
    scheduler._gpu_prepare_skipped_not_running = 2
    scheduler._gpu_prepare_skipped_finished_or_finishing = 3
    scheduler._gpu_prepare_skipped_no_eligible_pairs = 4
    scheduler._gpu_prepare_skipped_no_cpu_native_full = 5
    scheduler._gpu_prepare_skipped_inflight = 6
    scheduler._gpu_prepare_skipped_keep_full = 7
    scheduler._gpu_prepare_skipped_pair_budget_full = 8
    scheduler._gpu_prepare_skipped_unknown_reason = 9
    scheduler._gpu_prepare_selected_request_queue_index_sum = 11
    scheduler._gpu_prepare_selected_request_queue_index_count = 4
    scheduler._gpu_prepare_selected_request_queue_index_min = 1
    scheduler._gpu_prepare_selected_request_queue_index_max = 5
    scheduler._gpu_prepare_selected_requests_count = 4
    scheduler._gpu_prepare_selected_requests_near_finish = 2
    scheduler._gpu_prepare_selected_remaining_tokens_sum = 12
    scheduler._gpu_prepare_selected_remaining_tokens_count = 4
    scheduler._gpu_prepare_selected_num_output_tokens_sum = 200
    scheduler._gpu_prepare_selected_max_tokens_sum = 256
    scheduler._gpu_prepare_selected_request_eligible_pairs_sum = 10
    scheduler._gpu_prepare_selected_request_eligible_pairs_count = 4
    scheduler._gpu_prepare_scanned_request_eligible_pairs_sum = 18
    scheduler._gpu_prepare_scanned_request_eligible_pairs_count = 9
    scheduler._gpu_prepare_submitted_on_finished_request = 0
    scheduler._gpu_prepare_submitted_on_finishing_request = 3
    scheduler._gpu_prepare_submitted_remaining_tokens_sum = 44
    scheduler._gpu_prepare_submitted_remaining_tokens_count = 11
    scheduler._gpu_prepare_submitted_remaining_tokens_min = 1
    scheduler._gpu_prepare_submitted_num_output_tokens_sum = 55
    scheduler._gpu_prepare_submitted_num_output_tokens_count = 11
    scheduler._gpu_prepare_submitted_max_tokens_sum = 110
    scheduler._gpu_prepare_submitted_max_tokens_count = 11
    scheduler._gpu_prepare_submitted_finish_reason_present = 2
    scheduler._gpu_prepare_scheduled_exclusion_set_size = 14
    scheduler._gpu_prepare_candidate_running_set_size = 15
    scheduler._gpu_prepare_unique_submitted_request_ids = set(range(13))
    scheduler._gpu_prepare_unique_completed_request_ids = set(range(8))
    scheduler._gpu_prepare_success_on_running_request = 30
    scheduler._gpu_prepare_success_on_non_running_request = 31
    scheduler._gpu_prepare_success_then_request_finished = 32
    scheduler._gpu_prepare_success_then_pair_removed = 33
    scheduler._gpu_prepare_success_then_cleanup_same_step = 36
    scheduler._gpu_prepare_success_lifetime_steps_sum = 37
    scheduler._gpu_prepare_success_lifetime_steps_count = 38
    scheduler._gpu_prepare_cleanup_reason_finished = 43
    scheduler._gpu_prepare_cleanup_reason_preempted = 44
    scheduler._gpu_prepare_cleanup_reason_aborted = 45
    scheduler._gpu_prepare_cleanup_reason_removed_unknown = 46
    scheduler.kv_cache_manager = SimpleNamespace(
        gpu_prepare_intents_emitted=10,
        free_demotion_attempts=11,
        restore_intents_emitted=12,
        gpu_prepare_tasks_succeeded=16,
        gpu_prepare_tasks_failed=17,
        gpu_prepare_completion_stale=18,
        gpu_elastic_full_pairs_cleared_by_request_cleanup=34,
        gpu_elastic_full_pairs_cleared_by_state_transition=35,
        allocate_slots_failures_total=19,
        elastic_demotion_hook_calls=20,
        free_demotion_no_demotable_victim=22,
        free_demotion_no_elastic_full_pairs=23,
        free_demotion_victim_candidates_checked=24,
        free_demotion_retry_allocate_successes=25,
        free_demotion_retry_allocate_failures=26,
        free_demotion_victims_prepared_before=39,
        free_demotion_victims_with_elastic_full=40,
        free_demotion_victims_without_elastic_full=41,
        logical_block_state_table=SimpleNamespace(
            get_backup_debug_snapshot=lambda: {
                "gpu_elastic_full_pairs_current": 27,
                "demotable_pairs_current": 28,
                "active_requests_with_elastic_full": 29,
            }
        ),
    )

    summary = scheduler._format_closed_loop_debug_summary(
        scheduled_requests_this_step=13,
        step_exact_ready_requests=14,
        step_base_ready_requests=15,
    )
    assert "[ElasticKV][ClosedLoopDebug]" in summary
    assert "scheduler_steps=7" in summary
    assert "scheduled_requests_this_step=13" in summary
    assert "gpu_prepare_intents_emitted=10" in summary
    assert "gpu_prepare_tasks_succeeded=16" in summary
    assert "allocate_slots_failures_total=19" in summary
    assert "running_requests_with_elastic_full=21" in summary
    assert "gpu_prepare_submitted_on_running_request=22" in summary
    assert "gpu_prepare_completion_on_non_running_request=25" in summary
    assert "gpu_prepare_request_intents_emitted=27" in summary
    assert "gpu_prepare_pairs_per_request_avg=2.900" in summary
    assert "gpu_prepare_first_selected_request_scan_index_avg=3.000" in summary
    assert "gpu_prepare_skipped_no_eligible_pairs=4" in summary
    assert "gpu_prepare_scan_stopped_at_scheduled_request=2" in summary
    assert "gpu_prepare_requests_after_scheduled_stop_not_scanned=6" in summary
    assert "gpu_prepare_selected_request_queue_index_avg=2.750" in summary
    assert "gpu_prepare_selected_remaining_tokens_avg=3.000" in summary
    assert "gpu_prepare_selected_request_eligible_pairs_avg=2.500" in summary
    assert "gpu_prepare_scanned_request_eligible_pairs_avg=2.000" in summary
    assert "gpu_prepare_submitted_on_finishing_request=3" in summary
    assert "gpu_prepare_submitted_remaining_tokens_avg=4.000" in summary
    assert "gpu_prepare_submitted_remaining_tokens_min=1" in summary
    assert "gpu_prepare_submitted_num_output_tokens_avg=5.000" in summary
    assert "gpu_prepare_submitted_max_tokens_avg=10.000" in summary
    assert "gpu_prepare_submitted_finish_reason_present=2" in summary
    assert "gpu_prepare_unique_requests_submitted=13" in summary
    assert "gpu_prepare_success_on_running_request=30" in summary
    assert "gpu_prepare_success_lifetime_steps_sum=37" in summary
    assert "gpu_prepare_cleanup_reason_finished=43" in summary
    assert "gpu_elastic_full_pairs_cleared_by_request_cleanup=34" in summary


def test_backup_store_debug_not_replaced_and_both_envs_can_enable(monkeypatch):
    monkeypatch.setenv("ELASTICKV_CLOSED_LOOP_DEBUG", "1")
    monkeypatch.setenv("BACKUP_STORE_DEBUG", "1")
    scheduler_mod = _load_scheduler_module()
    kv_manager_mod, _ = _load_kv_cache_manager_module()

    assert scheduler_mod._elastic_closed_loop_debug_enabled_from_env() is True
    assert kv_manager_mod._elastic_backup_debug_enabled_from_env() is True
    assert kv_manager_mod._elastic_backup_debug_interval_sec_from_env() == 20.0

    manager = object.__new__(kv_manager_mod.KVCacheManager)
    manager.logical_block_state_table = SimpleNamespace(
        get_backup_debug_snapshot=lambda: {
            "logical_blocks_registered_total": 4,
            "pairs_created_total": 2,
            "complete_pairs_total": 2,
            "cpu_full_backup_blocks_recorded_total": 2,
            "cpu_native_full_pairs_total": 1,
            "gpu_prepare_candidates_added_total": 0,
            "restore_candidates_added_total": 0,
            "gpu_elastic_full_pairs_current": 0,
            "demotable_pairs_current": 0,
            "active_requests_with_elastic_full": 0,
        }
    )
    manager._cpu_full_backup_block_events_total = 3
    manager._cpu_full_backup_duplicate_events_total = 0
    manager._cpu_full_backup_mismatch_events_total = 0
    manager._elastic_transition_events_applied_total = 0
    manager.gpu_prepare_tasks_succeeded = 0
    manager.gpu_prepare_tasks_failed = 0
    manager.gpu_prepare_completion_stale = 0
    manager.gpu_elastic_full_pairs_cleared_by_request_cleanup = 0
    manager.gpu_elastic_full_pairs_cleared_by_state_transition = 0
    backup_summary = manager._format_backup_debug_summary()
    assert "[ElasticKV][BackupStoreDebug][control]" in backup_summary
    assert "[ElasticKV][ClosedLoopDebug]" not in backup_summary

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler._scheduler_steps = 1
    scheduler.waiting = []
    scheduler.running = []
    scheduler._needs_elastic_decision_requests = 0
    scheduler._unavailable_requests = 0
    scheduler._skipped_due_to_readiness = 0
    scheduler._skipped_due_to_backend_guard = 0
    scheduler._skipped_due_to_inflight = 0
    scheduler._skipped_due_to_allocation_failure = 0
    scheduler._base_ready_requests_scheduled = 0
    scheduler._running_requests_with_elastic_full = 0
    scheduler._gpu_prepare_submitted_on_running_request = 0
    scheduler._gpu_prepare_submitted_on_non_running_request = 0
    scheduler._gpu_prepare_completion_on_running_request = 0
    scheduler._gpu_prepare_completion_on_non_running_request = 0
    scheduler._gpu_prepare_submitted_then_completed_after_request_left_running = 0
    scheduler._gpu_prepare_submit_to_completion_steps_max = 0
    scheduler._gpu_prepare_request_intents_emitted = 0
    scheduler._gpu_prepare_pairs_submitted = 0
    scheduler._gpu_prepare_pairs_per_request_sum = 0
    scheduler._gpu_prepare_pairs_per_request_count = 0
    scheduler._gpu_prepare_pairs_per_request_max = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_sum = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_count = 0
    scheduler._gpu_prepare_first_selected_request_scan_index_max = 0
    scheduler._gpu_prepare_skipped_scheduled_request = 0
    scheduler._gpu_prepare_scan_stopped_at_scheduled_request = 0
    scheduler._gpu_prepare_requests_after_scheduled_stop_not_scanned = 0
    scheduler._gpu_prepare_skipped_not_running = 0
    scheduler._gpu_prepare_skipped_finished_or_finishing = 0
    scheduler._gpu_prepare_skipped_no_eligible_pairs = 0
    scheduler._gpu_prepare_skipped_no_cpu_native_full = 0
    scheduler._gpu_prepare_skipped_inflight = 0
    scheduler._gpu_prepare_skipped_keep_full = 0
    scheduler._gpu_prepare_skipped_pair_budget_full = 0
    scheduler._gpu_prepare_skipped_unknown_reason = 0
    scheduler._gpu_prepare_selected_request_queue_index_sum = 0
    scheduler._gpu_prepare_selected_request_queue_index_count = 0
    scheduler._gpu_prepare_selected_request_queue_index_min = 0
    scheduler._gpu_prepare_selected_request_queue_index_max = 0
    scheduler._gpu_prepare_selected_requests_count = 0
    scheduler._gpu_prepare_selected_requests_near_finish = 0
    scheduler._gpu_prepare_selected_remaining_tokens_sum = 0
    scheduler._gpu_prepare_selected_remaining_tokens_count = 0
    scheduler._gpu_prepare_selected_num_output_tokens_sum = 0
    scheduler._gpu_prepare_selected_max_tokens_sum = 0
    scheduler._gpu_prepare_selected_request_eligible_pairs_sum = 0
    scheduler._gpu_prepare_selected_request_eligible_pairs_count = 0
    scheduler._gpu_prepare_scanned_request_eligible_pairs_sum = 0
    scheduler._gpu_prepare_scanned_request_eligible_pairs_count = 0
    scheduler._gpu_prepare_submitted_on_finished_request = 0
    scheduler._gpu_prepare_submitted_on_finishing_request = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_sum = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_count = 0
    scheduler._gpu_prepare_submitted_remaining_tokens_min = 0
    scheduler._gpu_prepare_submitted_num_output_tokens_sum = 0
    scheduler._gpu_prepare_submitted_num_output_tokens_count = 0
    scheduler._gpu_prepare_submitted_max_tokens_sum = 0
    scheduler._gpu_prepare_submitted_max_tokens_count = 0
    scheduler._gpu_prepare_submitted_finish_reason_present = 0
    scheduler._gpu_prepare_scheduled_exclusion_set_size = 0
    scheduler._gpu_prepare_candidate_running_set_size = 0
    scheduler._gpu_prepare_unique_submitted_request_ids = set()
    scheduler._gpu_prepare_unique_completed_request_ids = set()
    scheduler._gpu_prepare_success_on_running_request = 0
    scheduler._gpu_prepare_success_on_non_running_request = 0
    scheduler._gpu_prepare_success_then_request_finished = 0
    scheduler._gpu_prepare_success_then_pair_removed = 0
    scheduler._gpu_prepare_success_then_cleanup_same_step = 0
    scheduler._gpu_prepare_success_lifetime_steps_sum = 0
    scheduler._gpu_prepare_success_lifetime_steps_count = 0
    scheduler._gpu_prepare_cleanup_reason_finished = 0
    scheduler._gpu_prepare_cleanup_reason_preempted = 0
    scheduler._gpu_prepare_cleanup_reason_aborted = 0
    scheduler._gpu_prepare_cleanup_reason_removed_unknown = 0
    scheduler.kv_cache_manager = SimpleNamespace(
        gpu_prepare_intents_emitted=0,
        free_demotion_attempts=0,
        restore_intents_emitted=0,
        gpu_prepare_tasks_succeeded=0,
        gpu_prepare_tasks_failed=0,
        gpu_prepare_completion_stale=0,
        gpu_elastic_full_pairs_cleared_by_request_cleanup=0,
        gpu_elastic_full_pairs_cleared_by_state_transition=0,
        allocate_slots_failures_total=0,
        elastic_demotion_hook_calls=0,
        free_demotion_no_demotable_victim=0,
        free_demotion_no_elastic_full_pairs=0,
        free_demotion_victim_candidates_checked=0,
        free_demotion_retry_allocate_successes=0,
        free_demotion_retry_allocate_failures=0,
        free_demotion_victims_prepared_before=0,
        free_demotion_victims_with_elastic_full=0,
        free_demotion_victims_without_elastic_full=0,
        logical_block_state_table=SimpleNamespace(
            get_backup_debug_snapshot=lambda: {
                "gpu_elastic_full_pairs_current": 0,
                "demotable_pairs_current": 0,
                "active_requests_with_elastic_full": 0,
            }
        ),
    )
    closed_loop_summary = scheduler._format_closed_loop_debug_summary(
        scheduled_requests_this_step=0,
        step_exact_ready_requests=0,
        step_base_ready_requests=0,
    )
    assert "[ElasticKV][ClosedLoopDebug]" in closed_loop_summary
    assert "[ElasticKV][BackupStoreDebug]" not in closed_loop_summary


def test_manager_transition_events_track_prepare_success_failure_and_stale():
    _, state_mod, _, transition_mod = _load_state_modules()
    kv_manager_mod, _ = _load_kv_cache_manager_module()

    table = state_mod.LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate((301, 302, 303, 304)):
        table.register_native_block(
            request_id="req-transition",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
    for block_id_in_req, cpu_block_id in enumerate((1301, 1302, 1303, 1304)):
        assert (
            table.mark_cpu_full_backup_completed(
                request_id="req-transition",
                block_id_in_req=block_id_in_req,
                native_block_id=301 + block_id_in_req,
                cpu_block_id=cpu_block_id,
                cpu_block_sub_index=block_id_in_req % 2,
            )
            == "applied"
        )

    pair0 = table.get_pair_by_request_pair_id_in_req("req-transition", 0)
    pair1 = table.get_pair_by_request_pair_id_in_req("req-transition", 1)
    assert pair0 is not None and pair1 is not None
    table.mark_transition_submitted(
        pair0.pair_id, transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC
    )
    table.mark_transition_submitted(
        pair1.pair_id, transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC
    )

    manager = object.__new__(kv_manager_mod.KVCacheManager)
    manager.logical_block_state_table = table
    manager._elastic_transition_events_applied_total = 0
    manager._elastic_transition_failed_event_count = 0
    manager.gpu_prepare_tasks_completed = 0
    manager.gpu_prepare_tasks_failed = 0
    manager.gpu_prepare_tasks_succeeded = 0
    manager.gpu_prepare_completion_stale = 0
    manager._backup_debug_enabled = False
    manager._elastic_cpu_backup_warning_counts = {}

    manager.apply_elastic_transition_events(
        [
            transition_mod.ElasticTransitionCompletedEvent(
                request_id="req-transition",
                pair_id=pair0.pair_id,
                task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
                success=True,
                elapsed_ms=1.0,
                pair_gpu_block_id1=301,
                pair_gpu_block_id2=302,
            ),
            transition_mod.ElasticTransitionCompletedEvent(
                request_id="req-transition",
                pair_id=pair1.pair_id,
                task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
                success=False,
                elapsed_ms=1.0,
                error_message="boom",
                pair_gpu_block_id1=303,
                pair_gpu_block_id2=304,
            ),
            transition_mod.ElasticTransitionCompletedEvent(
                request_id="req-missing",
                pair_id=999999,
                task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
                success=True,
                elapsed_ms=1.0,
                pair_gpu_block_id1=1,
                pair_gpu_block_id2=2,
            ),
        ]
    )

    assert manager._elastic_transition_events_applied_total == 3
    assert manager.gpu_prepare_tasks_completed == 1
    assert manager.gpu_prepare_tasks_succeeded == 1
    assert manager.gpu_prepare_tasks_failed == 1
    assert manager.gpu_prepare_completion_stale == 1
    assert table.get_request_entry("req-transition").num_elastic_full_pairs == 1
