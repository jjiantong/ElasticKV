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

    retry_blocks = scheduler._try_elastic_demotion_before_preempt(
        SimpleNamespace(request_id="target", status="running"),
        4,
        set(),
    )
    assert retry_blocks is not None
    assert scheduler._elastic_preempt_avoided_count == 1
    assert scheduler._free_demotion_before_preempt_success_count == 1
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
    assert "_try_elastic_demotion_before_preempt(" in scheduler_source
    assert "ElasticKV BASE_READY execution requires" in scheduler_source
    assert "self._submit_elastic_transition_tasks(scheduler_output)" in (
        ROOT / "vllm/v1/worker/gpu_model_runner.py"
    ).read_text()
    assert "self._submit_elastic_transition_tasks(scheduler_output)" in (
        ROOT / "vllm/v1/worker/gpu/model_runner.py"
    ).read_text()
