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
        "vllm.utils",
    ):
        _ensure_package(name)
    _install_logger_stub()

    platform_utils_mod = types.ModuleType("vllm.utils.platform_utils")
    platform_utils_mod.is_pin_memory_available = lambda: False
    sys.modules["vllm.utils.platform_utils"] = platform_utils_mod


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

    class FullAttentionSpec:
        def __init__(self, *, block_size: int):
            self.block_size = block_size

    kv_interface_mod.CrossAttentionSpec = CrossAttentionSpec
    kv_interface_mod.FullAttentionSpec = FullAttentionSpec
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
        logical_content_hash: bytes | None = None
        offloaded_block_hash: bytes | None = None
        source: str = "backup"
        operation_id: int | None = None

    @dataclasses.dataclass
    class ElasticKVCPUBackingInvalidatedEvent:
        offloaded_block_hash: bytes

    @dataclasses.dataclass
    class ElasticKVReloadTarget:
        request_id: str
        logical_block_id_in_req: int
        native_block_id: int
        cpu_block_id: int
        cpu_block_sub_index: int
        logical_content_hash: bytes
        offloaded_block_hash: bytes
        operation_id: int | None = None

    cpu_backing_mod.ElasticKVBackupCompletedEvent = ElasticKVBackupCompletedEvent
    cpu_backing_mod.ElasticKVCPUBackingInvalidatedEvent = (
        ElasticKVCPUBackingInvalidatedEvent
    )
    cpu_backing_mod.ElasticKVReloadTarget = ElasticKVReloadTarget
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
    _load_module(
        "vllm.v1.runtime_overhead_profile",
        ROOT / "vllm/v1/runtime_overhead_profile.py",
    )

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


def _make_demotion_protection_harness(
    *,
    num_complete_pairs: int,
    sink_protect_pairs: int = 1,
    recent_protect_pairs: int = 4,
    include_incomplete_tail: bool = False,
):
    kv_manager_mod, KVCacheBlock = _load_kv_cache_manager_module()
    table = kv_manager_mod.LogicalBlockStateTable()
    request_id = "req-protection"
    num_logical_blocks = num_complete_pairs * 2 + int(include_incomplete_tail)
    request_blocks = [
        KVCacheBlock(10_000 + block_id_in_req, ref_cnt=1)
        for block_id_in_req in range(num_logical_blocks)
    ]
    for block_id_in_req, block in enumerate(request_blocks):
        table.register_native_block(
            request_id=request_id,
            block_id_in_req=block_id_in_req,
            native_block_id=block.block_id,
        )
    for block_id_in_req, block in enumerate(
        request_blocks[: num_complete_pairs * 2]
    ):
        assert (
            table.mark_cpu_full_backup_completed(
                request_id=request_id,
                block_id_in_req=block_id_in_req,
                native_block_id=block.block_id,
                cpu_block_id=20_000 + block_id_in_req,
                cpu_block_sub_index=block_id_in_req % 2,
            )
            == "applied"
        )

    class FakeBlockPool:
        def __init__(self):
            self.null_block = KVCacheBlock(-1, is_null=True)
            self.evicted_block_ids: set[int] = set()
            self.freed_block_ids: list[int] = []

        def evict_blocks(self, block_ids):
            self.evicted_block_ids.update(block_ids)

        def free_blocks(self, blocks):
            self.freed_block_ids.extend(block.block_id for block in blocks)

    class FakeCoordinator:
        def get_blocks(self, actual_request_id: str):
            assert actual_request_id == request_id
            return (request_blocks,)

    manager = object.__new__(kv_manager_mod.KVCacheManager)
    manager.logical_block_state_table = table
    manager.block_pool = FakeBlockPool()
    manager.coordinator = FakeCoordinator()
    manager._canonical_block_size = 16
    manager._logical_block_canonical_group_index = 0
    manager.sink_protect_pairs = sink_protect_pairs
    manager.recent_protect_pairs = recent_protect_pairs
    return SimpleNamespace(
        kv_manager_mod=kv_manager_mod,
        manager=manager,
        request_id=request_id,
        request_blocks=request_blocks,
        table=table,
    )


def _candidate_for_pair(harness, pair_id_in_req: int):
    pair = harness.table.get_pair_by_request_pair_id_in_req(
        harness.request_id, pair_id_in_req
    )
    assert pair is not None
    assert pair.pair_gpu_block_id1 is not None
    assert pair.pair_gpu_block_id2 is not None
    return harness.kv_manager_mod.HotpathNativeFullDemotionCandidate(
        request_id=harness.request_id,
        pair_id=pair.pair_id,
        pair_id_in_req=pair.pair_id_in_req,
        pair_gpu_block_id1=pair.pair_gpu_block_id1,
        pair_gpu_block_id2=pair.pair_gpu_block_id2,
    )


def _init_hotpath_demotion_debug_fields(scheduler) -> None:
    scheduler._hotpath_demotion_attempt_steps = 0
    scheduler._hotpath_demotion_demoted_pairs_sum = 0
    scheduler._hotpath_demotion_freed_blocks_sum = 0
    scheduler._hotpath_demotion_failed_steps = 0


def _init_run_summary_fields(scheduler) -> None:
    scheduler._per_request_exposure = None
    scheduler.async_kv_reload_declined_total = 0
    scheduler.async_kv_reload_deferred_total = 0
    scheduler._run_summary_prev_busy = False
    scheduler._run_summary_seen_activity = False
    scheduler._run_summary_scheduler_steps = 0
    scheduler._run_summary_shortage_estimator_predicted_pressure_steps = 0
    scheduler._run_summary_shortage_estimator_positive_shortage_blocks_sum = 0
    scheduler._run_summary_shortage_estimator_total_time_ms = 0.0
    scheduler._run_summary_hotpath_demotion_freed_blocks_sum = 0
    scheduler._run_summary_hotpath_demotion_demoted_pairs_min = 0
    scheduler._run_summary_hotpath_demotion_demoted_pairs_max = 0
    scheduler._run_summary_restore_pairs_submitted_sum = 0
    scheduler._run_summary_restore_pairs_completed_sum = 0
    scheduler._run_summary_restore_pairs_failed_sum = 0
    scheduler._run_summary_restore_pairs_missing_backing_sum = 0
    scheduler._run_summary_exact_ready_steps = 0
    scheduler._run_summary_base_ready_steps = 0
    scheduler._run_summary_post_schedule_free_gpu_blocks_sum = 0
    scheduler._run_summary_post_schedule_free_gpu_blocks_steps = 0
    scheduler._run_summary_post_schedule_free_gpu_blocks_max = 0
    scheduler._run_summary_pressure_post_schedule_free_gpu_blocks_sum = 0
    scheduler._run_summary_pressure_post_schedule_free_gpu_blocks_steps = 0
    scheduler._run_summary_pressure_post_schedule_free_gpu_blocks_min = 0
    scheduler._run_summary_pressure_post_schedule_free_gpu_blocks_max = 0


def _parse_summary_fields(summary: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for token in summary.split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        fields[key] = value
    return fields


def _make_hotpath_stale_counter_namespace():
    return dict(base_metadata_unsafe_base_pairs_detected=0)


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

    pair0.representation = state_mod.ElasticBlockRepresentation.BASE
    pair0.pair_gpu_block_id2 = None
    table._refresh_request_entry("req-1")

    assert table.get_request_readiness("req-1") == state_mod.ElasticRequestReadiness.BASE_READY

    metadata = table.get_elastic_attention_request_metadata(
        "req-1", block_size=16, historical_computed_frontier=32
    )
    dense_block_table, pair_mode_table, has_base = (
        elastic_metadata_mod.build_pair_mode_table_for_request(
            native_block_table_row=[101, 102, 301],
            num_logical_blocks=3,
            elastic_metadata=metadata,
        )
    )
    assert has_base is True
    assert dense_block_table == [101, 101, 301]
    assert pair_mode_table == [
        elastic_metadata_mod.BASE,
        elastic_metadata_mod.NATIVE_FULL,
    ]
    assert [(logical_block_idx & 1) for logical_block_idx in range(3)] == [0, 1, 0]


def test_base_metadata_requires_historical_prefix_frontier():
    _, state_mod, _, _ = _load_state_modules()
    table = state_mod.LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate((101, 102, 201, 202)):
        table.register_native_block(
            request_id="req-prefix",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )

    pair0 = table.get_pair_by_request_pair_id_in_req("req-prefix", 0)
    pair1 = table.get_pair_by_request_pair_id_in_req("req-prefix", 1)
    assert pair0 is not None and pair1 is not None
    pair0.representation = state_mod.ElasticBlockRepresentation.BASE
    pair0.pair_gpu_block_id2 = None
    pair1.representation = state_mod.ElasticBlockRepresentation.BASE
    pair1.pair_gpu_block_id2 = None
    table._refresh_request_entry("req-prefix")

    assert (
        table.get_elastic_attention_request_metadata(
            "req-prefix", block_size=16, historical_computed_frontier=31
        )
        is None
    )

    metadata_eq = table.get_elastic_attention_request_metadata(
        "req-prefix", block_size=16, historical_computed_frontier=32
    )
    assert metadata_eq is not None
    assert metadata_eq.base_pair_ids_in_req == (0,)
    assert metadata_eq.base_pair_block_ids == (101,)

    metadata_lt = table.get_elastic_attention_request_metadata(
        "req-prefix", block_size=16, historical_computed_frontier=64
    )
    assert metadata_lt is not None
    assert metadata_lt.base_pair_ids_in_req == (0, 1)
    assert metadata_lt.base_pair_block_ids == (101, 201)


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
    table.mark_transition_submitted(
        pair0.pair_id, transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC
    )
    success_event = transition_mod.ElasticTransitionCompletedEvent(
        request_id="req-prepare",
        pair_id=pair0.pair_id,
        task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
        success=True,
        pair_gpu_block_id1=401,
        pair_gpu_block_id2=402,
    )
    assert table.apply_transition_completion(success_event) == "applied"
    assert pair0.representation == state_mod.ElasticBlockRepresentation.ELASTIC_FULL
    assert table.get_request_readiness("req-prepare") == (
        state_mod.ElasticRequestReadiness.UNAVAILABLE
    )

    table.mark_transition_submitted(
        pair1.pair_id, transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC
    )
    failure_event = transition_mod.ElasticTransitionCompletedEvent(
        request_id="req-prepare",
        pair_id=pair1.pair_id,
        task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
        success=False,
        error_message="boom",
        pair_gpu_block_id1=501,
        pair_gpu_block_id2=502,
    )
    assert table.apply_transition_completion(failure_event) == "failed"
    assert pair1.representation == state_mod.ElasticBlockRepresentation.NATIVE_FULL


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


def test_manager_restore_cow_from_base_pair():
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
            offloaded_block_hash=b"restore-store-0",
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
            offloaded_block_hash=b"restore-store-1",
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

    pair.representation = state_mod.ElasticBlockRepresentation.BASE
    pair.pair_gpu_block_id2 = None
    request_blocks[1] = manager.block_pool.null_block
    manager.logical_block_state_table.gpu_block_to_pair_slot.pop(12, None)
    table._refresh_request_entry("req-restore")
    assert pair.representation == state_mod.ElasticBlockRepresentation.BASE
    assert pair.pair_gpu_block_id2 is None
    assert request_blocks[1].is_null is True

    restore_intent = manager.build_restore_intent("req-restore", pair.pair_id)
    assert restore_intent is not None
    assert restore_intent.pair_cpu_block_sub_index1 == 0
    assert restore_intent.pair_cpu_block_sub_index2 == 1
    assert restore_intent.pair_cpu_store_hash1 == b"restore-store-0"
    assert restore_intent.pair_cpu_store_hash2 == b"restore-store-1"
    assert pair.restore_target_gpu_block_id1 == restore_intent.target_gpu_block_id1
    assert pair.restore_target_gpu_block_id2 == restore_intent.target_gpu_block_id2
    assert pair.representation == state_mod.ElasticBlockRepresentation.BASE
    assert request_blocks[0].block_id == 11
    assert request_blocks[1].is_null is True

    block_table_remaps = manager.apply_elastic_restore_events(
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
    assert pair.restore_target_gpu_block_id1 is None
    assert pair.restore_target_gpu_block_id2 is None
    assert request_blocks[0].block_id == restore_intent.target_gpu_block_id1
    assert request_blocks[1].block_id == restore_intent.target_gpu_block_id2
    assert manager.restore_cow_swaps == 1
    assert manager.restore_old_base_blocks_freed == 0
    manager.acknowledge_elastic_block_table_remaps(block_table_remaps)
    assert manager.restore_old_base_blocks_freed == 1
    assert manager.restore_events_completed == 1
    assert manager.restore_events_applied_success == 1

    pair.representation = state_mod.ElasticBlockRepresentation.BASE
    pair.pair_gpu_block_id1 = request_blocks[0].block_id
    pair.pair_gpu_block_id2 = None
    table._refresh_request_entry("req-restore")
    failed_restore_intent = manager.build_restore_intent(
        "req-restore", pair.pair_id, operation_id=100
    )
    assert failed_restore_intent is not None
    manager.apply_elastic_restore_events(
        [
            restore_mod.ElasticKVRestoreCompletedEvent(
                request_id="req-restore",
                pair_id=pair.pair_id,
                success=False,
                target_gpu_block_id1=failed_restore_intent.target_gpu_block_id1,
                target_gpu_block_id2=failed_restore_intent.target_gpu_block_id2,
                operation_id=100,
            )
        ]
    )
    assert pair.representation == state_mod.ElasticBlockRepresentation.BASE
    assert pair.pair_gpu_block_id1 == request_blocks[0].block_id
    assert manager.restore_failed_pairs == 1
    assert pair.restore_target_gpu_block_id1 is None
    assert pair.restore_target_gpu_block_id2 is None

    retry_intent = manager.build_restore_intent(
        "req-restore", pair.pair_id, operation_id=101
    )
    assert retry_intent is not None
    retry_key = ("req-restore", pair.pair_id)
    retry_pending = manager._pending_restore_targets[retry_key]
    freed_before_stale_event = list(manager.block_pool.freed_block_ids)
    manager.apply_elastic_restore_events(
        [
            restore_mod.ElasticKVRestoreCompletedEvent(
                request_id="req-restore",
                pair_id=pair.pair_id,
                success=True,
                target_gpu_block_id1=failed_restore_intent.target_gpu_block_id1,
                target_gpu_block_id2=failed_restore_intent.target_gpu_block_id2,
                operation_id=100,
            )
        ]
    )
    assert manager._pending_restore_targets[retry_key] == retry_pending
    assert manager.block_pool.freed_block_ids == freed_before_stale_event
    assert pair.representation == state_mod.ElasticBlockRepresentation.BASE
    assert pair.restore_target_gpu_block_id1 == retry_intent.target_gpu_block_id1
    assert pair.restore_target_gpu_block_id2 == retry_intent.target_gpu_block_id2


def test_manager_restore_invalid_event_frees_target_blocks():
    _, state_mod, restore_mod, _ = _load_state_modules()
    kv_manager_mod, KVCacheBlock = _load_kv_cache_manager_module()

    table = state_mod.LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate((41, 42)):
        table.register_native_block(
            request_id="req-invalid-restore",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
    table.mark_cpu_full_backup_completed(
        request_id="req-invalid-restore",
        block_id_in_req=0,
        native_block_id=41,
        cpu_block_id=500,
        cpu_block_sub_index=0,
        offloaded_block_hash=b"invalid-restore-store-0",
    )
    table.mark_cpu_full_backup_completed(
        request_id="req-invalid-restore",
        block_id_in_req=1,
        native_block_id=42,
        cpu_block_id=501,
        cpu_block_sub_index=1,
        offloaded_block_hash=b"invalid-restore-store-1",
    )
    pair = table.get_pair_by_request_pair_id_in_req("req-invalid-restore", 0)
    assert pair is not None
    pair.representation = state_mod.ElasticBlockRepresentation.BASE
    pair.pair_gpu_block_id2 = None
    table._refresh_request_entry("req-invalid-restore")
    class FakeBlockPool:
        def __init__(self):
            self.null_block = KVCacheBlock(-1, is_null=True)
            self.freed_block_ids: list[int] = []
            self._next_block_id = 2000

        def free_blocks(self, blocks):
            self.freed_block_ids.extend(block.block_id for block in blocks)

        def get_num_free_blocks(self):
            return 8

        def get_new_blocks(self, n: int):
            blocks = [KVCacheBlock(self._next_block_id + i) for i in range(n)]
            self._next_block_id += n
            return blocks

    class FakeCoordinator:
        def get_blocks(self, request_id: str):
            raise AssertionError("invalid restore should not remap request blocks")

    manager = object.__new__(kv_manager_mod.KVCacheManager)
    manager.logical_block_state_table = table
    manager.block_pool = FakeBlockPool()
    manager.coordinator = FakeCoordinator()
    manager._logical_block_canonical_group_index = 0
    manager._pending_restore_targets = {}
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

    restore_intent = manager.build_restore_intent(
        "req-invalid-restore",
        pair.pair_id,
    )
    assert restore_intent is not None
    table.remove_request("req-invalid-restore")

    manager.apply_elastic_restore_events(
        [
            restore_mod.ElasticKVRestoreCompletedEvent(
                request_id="req-invalid-restore",
                pair_id=pair.pair_id,
                success=True,
                target_gpu_block_id1=restore_intent.target_gpu_block_id1,
                target_gpu_block_id2=restore_intent.target_gpu_block_id2,
            )
        ]
    )
    assert manager.block_pool.freed_block_ids == [
        restore_intent.target_gpu_block_id2,
        restore_intent.target_gpu_block_id1,
    ]
    assert manager.restore_events_completed == 1
    assert manager.restore_events_dropped_invalid == 1
    assert manager.restore_events_applied_success == 0
    assert manager._pending_restore_targets == {}


def test_scheduler_opportunistic_restore_respects_free_budget_cap_and_inflight():
    _, state_mod, restore_mod, _ = _load_state_modules()
    scheduler_mod = _load_scheduler_module()

    table = state_mod.LogicalBlockStateTable()
    request_id = "req-cap"
    for block_id_in_req in range(22):
        gpu_block_id = 100 + block_id_in_req
        table.register_native_block(
            request_id=request_id,
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
        table.mark_cpu_full_backup_completed(
            request_id=request_id,
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
            cpu_block_id=1000 + block_id_in_req,
            cpu_block_sub_index=block_id_in_req % 2,
        )

    request_entry = table.get_request_entry(request_id)
    assert request_entry is not None
    for pair_id in request_entry.pair_ids:
        pair = table.get_pair_by_id(pair_id)
        assert pair is not None
        pair.representation = state_mod.ElasticBlockRepresentation.BASE
        pair.pair_gpu_block_id2 = None

    inflight_pair = table.get_pair_by_request_pair_id_in_req(request_id, 0)
    assert inflight_pair is not None
    inflight_pair.restore_target_gpu_block_id1 = 9001
    inflight_pair.restore_target_gpu_block_id2 = 9002
    no_cpu_pair = table.get_pair_by_request_pair_id_in_req(request_id, 1)
    assert no_cpu_pair is not None
    no_cpu_pair.cpu_representation = None
    no_cpu_pair.pair_cpu_block_id1 = None
    no_cpu_pair.pair_cpu_block_id2 = None
    table._refresh_request_entry(request_id)

    class PoisonPairIds:
        def __iter__(self):
            raise AssertionError("restore pass should reuse attention metadata")

        def __reversed__(self):
            raise AssertionError("restore pass should reuse attention metadata")

    request_entry = table.get_request_entry(request_id)
    assert request_entry is not None
    request_entry.pair_ids = PoisonPairIds()

    class FakeManager:
        def __init__(self):
            self.logical_block_state_table = table
            self._restore_debug_enabled = True
            self.restore_pairs_visited = 0
            self.restore_candidate_requests_visited = 0
            self.restore_early_stop_budget_hit = 0
            self.restore_skipped_no_gpu_blocks = 0
            self.restore_skipped_cap_limit = 0
            self.restore_skipped_inflight = 0
            self.restore_skipped_cpu_not_native_full = 0
            self.restore_skipped_invalid_or_finished = 0
            self.emitted_pair_ids: list[int] = []
            self._next_target = 3000

        def get_num_free_blocks(self):
            return 40

        def build_restore_intent(
            self,
            request_id: str,
            pair_id: int,
            *,
            operation_id: int | None = None,
            refresh_request_entry: bool = True,
        ):
            assert refresh_request_entry is False
            self.emitted_pair_ids.append(pair_id)
            pair = self.logical_block_state_table.get_pair_by_id(pair_id)
            assert pair is not None
            pair.restore_target_gpu_block_id1 = self._next_target
            pair.restore_target_gpu_block_id2 = self._next_target + 1
            intent = restore_mod.ElasticKVRestoreTarget(
                request_id=request_id,
                pair_id=pair_id,
                pair_id_in_req=pair.pair_id_in_req,
                pair_cpu_block_id1=pair.pair_cpu_block_id1,
                pair_cpu_block_sub_index1=0,
                pair_cpu_block_id2=pair.pair_cpu_block_id2,
                pair_cpu_block_sub_index2=1,
                target_gpu_block_id1=self._next_target,
                target_gpu_block_id2=self._next_target + 1,
                operation_id=operation_id,
            )
            self._next_target += 2
            return intent

        def maybe_log_restore_debug_summary(self):
            return None

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler._elastic_backend_enabled = True
    scheduler.requests = {
        request_id: SimpleNamespace(is_finished=lambda: False),
    }
    scheduler.kv_cache_manager = FakeManager()
    scheduler.max_restore_pairs_per_step = 8
    scheduler._elastic_restore_operation_counter = iter(range(100, 108))

    restore_tasks: list[object] = []
    scheduler._emit_restore_intents(
        [request_id],
        restore_tasks,
        elastic_attention_request_metadata={
            request_id: SimpleNamespace(base_pair_ids_in_req=tuple(range(11)))
        },
    )

    assert len(restore_tasks) == 8
    assert [intent.operation_id for intent in restore_tasks] == list(range(100, 108))
    assert scheduler.kv_cache_manager.restore_pairs_visited == 8
    assert scheduler.kv_cache_manager.restore_candidate_requests_visited == 1
    assert scheduler.kv_cache_manager.restore_early_stop_budget_hit == 1
    assert scheduler.kv_cache_manager.restore_skipped_inflight == 0
    assert scheduler.kv_cache_manager.restore_skipped_cpu_not_native_full == 0
    assert scheduler.kv_cache_manager.restore_skipped_cap_limit == 1
    pair_ids_in_req = [
        table.get_pair_by_id(intent.pair_id).pair_id_in_req for intent in restore_tasks
    ]
    assert pair_ids_in_req == [10, 9, 8, 7, 6, 5, 4, 3]
    assert all(
        intent.target_gpu_block_id2 == intent.target_gpu_block_id1 + 1
        for intent in restore_tasks
    )
    assert all(
        table.get_pair_by_id(intent.pair_id).representation
        == state_mod.ElasticBlockRepresentation.BASE
        for intent in restore_tasks
    )


def test_scheduler_opportunistic_restore_skips_when_free_blocks_too_low():
    _, state_mod, _, _ = _load_state_modules()
    scheduler_mod = _load_scheduler_module()

    table = state_mod.LogicalBlockStateTable()
    request_id = "req-low-free"
    for block_id_in_req in range(6):
        gpu_block_id = 210 + block_id_in_req
        table.register_native_block(
            request_id=request_id,
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
        table.mark_cpu_full_backup_completed(
            request_id=request_id,
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
            cpu_block_id=1200 + block_id_in_req,
            cpu_block_sub_index=block_id_in_req % 2,
        )
    request_entry = table.get_request_entry(request_id)
    assert request_entry is not None
    for pair_id in tuple(request_entry.pair_ids):
        pair = table.get_pair_by_id(pair_id)
        assert pair is not None
        pair.representation = state_mod.ElasticBlockRepresentation.BASE
        pair.pair_gpu_block_id2 = None
    table._refresh_request_entry(request_id)

    class PoisonPairIds:
        def __iter__(self):
            raise AssertionError("restore pass should skip pair scanning without budget")

        def __reversed__(self):
            raise AssertionError("restore pass should skip pair scanning without budget")

    request_entry = table.get_request_entry(request_id)
    assert request_entry is not None
    request_entry.pair_ids = PoisonPairIds()

    class FakeManager:
        def __init__(self):
            self.logical_block_state_table = table
            self._restore_debug_enabled = True
            self.restore_pairs_visited = 0
            self.restore_candidate_requests_visited = 0
            self.restore_early_stop_budget_hit = 0
            self.restore_skipped_no_gpu_blocks = 0
            self.restore_skipped_cap_limit = 0
            self.restore_skipped_inflight = 0
            self.restore_skipped_cpu_not_native_full = 0
            self.restore_skipped_invalid_or_finished = 0

        def get_num_free_blocks(self):
            return 1

        def build_restore_intent(
            self,
            request_id: str,
            pair_id: int,
            *,
            operation_id: int | None = None,
            refresh_request_entry: bool = True,
        ):
            raise AssertionError("should not build restore intents without 2 free blocks")

        def maybe_log_restore_debug_summary(self):
            return None

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler._elastic_backend_enabled = True
    scheduler.requests = {
        request_id: SimpleNamespace(is_finished=lambda: False),
    }
    scheduler.kv_cache_manager = FakeManager()
    scheduler.max_restore_pairs_per_step = 8

    restore_tasks: list[object] = []
    scheduler._emit_restore_intents([request_id], restore_tasks)

    assert restore_tasks == []
    assert scheduler.kv_cache_manager.restore_pairs_visited == 0
    assert scheduler.kv_cache_manager.restore_candidate_requests_visited == 0
    assert scheduler.kv_cache_manager.restore_skipped_no_gpu_blocks == 0
    assert scheduler.kv_cache_manager.restore_skipped_cap_limit == 0


def test_scheduler_opportunistic_restore_skips_when_cap_disabled():
    _, state_mod, _, _ = _load_state_modules()
    scheduler_mod = _load_scheduler_module()

    table = state_mod.LogicalBlockStateTable()
    request_id = "req-cap-zero"
    for block_id_in_req in range(4):
        gpu_block_id = 310 + block_id_in_req
        table.register_native_block(
            request_id=request_id,
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
        table.mark_cpu_full_backup_completed(
            request_id=request_id,
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
            cpu_block_id=1300 + block_id_in_req,
            cpu_block_sub_index=block_id_in_req % 2,
        )
    request_entry = table.get_request_entry(request_id)
    assert request_entry is not None
    for pair_id in tuple(request_entry.pair_ids):
        pair = table.get_pair_by_id(pair_id)
        assert pair is not None
        pair.representation = state_mod.ElasticBlockRepresentation.BASE
        pair.pair_gpu_block_id2 = None
    table._refresh_request_entry(request_id)

    class PoisonPairIds:
        def __iter__(self):
            raise AssertionError("restore pass should skip pair scanning when cap is zero")

        def __reversed__(self):
            raise AssertionError("restore pass should skip pair scanning when cap is zero")

    request_entry = table.get_request_entry(request_id)
    assert request_entry is not None
    request_entry.pair_ids = PoisonPairIds()

    class FakeManager:
        def __init__(self):
            self.logical_block_state_table = table
            self._restore_debug_enabled = True
            self.restore_pairs_visited = 0
            self.restore_candidate_requests_visited = 0
            self.restore_early_stop_budget_hit = 0
            self.restore_skipped_no_gpu_blocks = 0
            self.restore_skipped_cap_limit = 0
            self.restore_skipped_inflight = 0
            self.restore_skipped_cpu_not_native_full = 0
            self.restore_skipped_invalid_or_finished = 0

        def get_num_free_blocks(self):
            return 40

        def build_restore_intent(
            self,
            request_id: str,
            pair_id: int,
            *,
            operation_id: int | None = None,
            refresh_request_entry: bool = True,
        ):
            raise AssertionError("should not build restore intents when cap is zero")

        def maybe_log_restore_debug_summary(self):
            return None

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler._elastic_backend_enabled = True
    scheduler.requests = {
        request_id: SimpleNamespace(is_finished=lambda: False),
    }
    scheduler.kv_cache_manager = FakeManager()
    scheduler.max_restore_pairs_per_step = 0

    restore_tasks: list[object] = []
    scheduler._emit_restore_intents([request_id], restore_tasks)

    assert restore_tasks == []
    assert scheduler.kv_cache_manager.restore_pairs_visited == 0
    assert scheduler.kv_cache_manager.restore_candidate_requests_visited == 0


def test_scheduler_opportunistic_restore_falls_back_to_bounded_pair_scan_without_metadata():
    _, state_mod, restore_mod, _ = _load_state_modules()
    scheduler_mod = _load_scheduler_module()

    table = state_mod.LogicalBlockStateTable()
    request_id = "req-fallback"
    for block_id_in_req in range(8):
        gpu_block_id = 410 + block_id_in_req
        table.register_native_block(
            request_id=request_id,
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
        table.mark_cpu_full_backup_completed(
            request_id=request_id,
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
            cpu_block_id=1400 + block_id_in_req,
            cpu_block_sub_index=block_id_in_req % 2,
        )
    request_entry = table.get_request_entry(request_id)
    assert request_entry is not None
    for pair_id in tuple(request_entry.pair_ids):
        pair = table.get_pair_by_id(pair_id)
        assert pair is not None
        pair.representation = state_mod.ElasticBlockRepresentation.BASE
        pair.pair_gpu_block_id2 = None
    table._refresh_request_entry(request_id)

    class FakeManager:
        def __init__(self):
            self.logical_block_state_table = table
            self._restore_debug_enabled = True
            self.restore_pairs_visited = 0
            self.restore_candidate_requests_visited = 0
            self.restore_early_stop_budget_hit = 0
            self.restore_skipped_no_gpu_blocks = 0
            self.restore_skipped_cap_limit = 0
            self.restore_skipped_inflight = 0
            self.restore_skipped_cpu_not_native_full = 0
            self.restore_skipped_invalid_or_finished = 0
            self.emitted_pair_ids: list[int] = []
            self._next_target = 5000

        def get_num_free_blocks(self):
            return 40

        def build_restore_intent(
            self,
            request_id: str,
            pair_id: int,
            *,
            operation_id: int | None = None,
            refresh_request_entry: bool = True,
        ):
            assert refresh_request_entry is False
            self.emitted_pair_ids.append(pair_id)
            pair = self.logical_block_state_table.get_pair_by_id(pair_id)
            assert pair is not None
            pair.restore_target_gpu_block_id1 = self._next_target
            pair.restore_target_gpu_block_id2 = self._next_target + 1
            intent = restore_mod.ElasticKVRestoreTarget(
                request_id=request_id,
                pair_id=pair_id,
                pair_id_in_req=pair.pair_id_in_req,
                pair_cpu_block_id1=pair.pair_cpu_block_id1,
                pair_cpu_block_sub_index1=0,
                pair_cpu_block_id2=pair.pair_cpu_block_id2,
                pair_cpu_block_sub_index2=1,
                target_gpu_block_id1=self._next_target,
                target_gpu_block_id2=self._next_target + 1,
                operation_id=operation_id,
            )
            self._next_target += 2
            return intent

        def maybe_log_restore_debug_summary(self):
            return None

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler._elastic_backend_enabled = True
    scheduler.requests = {
        request_id: SimpleNamespace(is_finished=lambda: False),
    }
    scheduler.kv_cache_manager = FakeManager()
    scheduler.max_restore_pairs_per_step = 2

    restore_tasks: list[object] = []
    scheduler._emit_restore_intents([request_id], restore_tasks)

    assert [table.get_pair_by_id(intent.pair_id).pair_id_in_req for intent in restore_tasks] == [3, 2]
    assert scheduler.kv_cache_manager.restore_pairs_visited == 2
    assert scheduler.kv_cache_manager.restore_candidate_requests_visited == 1
    assert scheduler.kv_cache_manager.restore_early_stop_budget_hit == 1


def test_hotpath_demotion_and_base_metadata_require_historical_prefix():
    _, state_mod, _, _ = _load_state_modules()
    kv_manager_mod, KVCacheBlock = _load_kv_cache_manager_module()

    table = state_mod.LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate((11, 12, 21, 22)):
        table.register_native_block(
            request_id="req-chunked",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
        assert (
            table.mark_cpu_full_backup_completed(
                request_id="req-chunked",
                block_id_in_req=block_id_in_req,
                native_block_id=gpu_block_id,
                cpu_block_id=1000 + block_id_in_req,
                cpu_block_sub_index=block_id_in_req % 2,
            )
            == "applied"
        )

    class FakeBlockPool:
        def __init__(self):
            self.null_block = KVCacheBlock(-1, is_null=True)

    class FakeCoordinator:
        block_size = 16

        def get_blocks(self, request_id: str):
            assert request_id == "req-chunked"
            return (
                [
                    KVCacheBlock(11, ref_cnt=1),
                    KVCacheBlock(12, ref_cnt=1),
                    KVCacheBlock(21, ref_cnt=1),
                    KVCacheBlock(22, ref_cnt=1),
                ],
            )

    manager = object.__new__(kv_manager_mod.KVCacheManager)
    manager.logical_block_state_table = table
    manager.block_pool = FakeBlockPool()
    manager.coordinator = FakeCoordinator()
    manager._canonical_block_size = 16
    manager._closed_loop_debug_enabled = True
    manager.base_metadata_unsafe_base_pairs_detected = 0
    manager._logical_block_canonical_group_index = 0
    manager.sink_protect_pairs = 0
    manager.recent_protect_pairs = 0

    pair0 = table.get_pair_by_request_pair_id_in_req("req-chunked", 0)
    pair1 = table.get_pair_by_request_pair_id_in_req("req-chunked", 1)
    assert pair0 is not None and pair1 is not None

    candidates = manager.collect_hotpath_demotion_candidate_pairs(
        ["req-chunked"],
        target_pairs=4,
        request_historical_frontiers={"req-chunked": 48},
    )
    assert [candidate.pair_id for candidate in candidates] == [pair0.pair_id]

    pair0.representation = state_mod.ElasticBlockRepresentation.BASE
    pair0.pair_gpu_block_id2 = None
    pair1.representation = state_mod.ElasticBlockRepresentation.BASE
    pair1.pair_gpu_block_id2 = None
    table._refresh_request_entry("req-chunked")

    metadata = manager.get_elastic_attention_request_metadata(
        "req-chunked", historical_computed_frontier=48
    )
    assert metadata is not None
    assert metadata.base_pair_ids_in_req == (0,)
    assert metadata.base_pair_block_ids == (11,)
    assert manager.base_metadata_unsafe_base_pairs_detected == 1

    pair0.representation = state_mod.ElasticBlockRepresentation.NATIVE_FULL
    pair0.pair_gpu_block_id2 = 12
    table._refresh_request_entry("req-chunked")
    assert (
        manager.is_native_full_pair_demotable(
            pair0.pair_id, historical_computed_frontier=31
        )
        is False
    )
    assert (
        manager.is_native_full_pair_demotable(
            pair0.pair_id, historical_computed_frontier=32
        )
        is True
    )
    assert (
        manager.is_native_full_pair_demotable(
            pair1.pair_id, historical_computed_frontier=48
        )
        is False
    )


def test_metadata_block_size_comes_from_single_type_manager_not_coordinator_attr():
    _, state_mod, _, _ = _load_state_modules()
    kv_manager_mod, KVCacheBlock = _load_kv_cache_manager_module()

    table = state_mod.LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate((31, 32, 41, 42)):
        table.register_native_block(
            request_id="req-noprefix",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )

    pair0 = table.get_pair_by_request_pair_id_in_req("req-noprefix", 0)
    pair1 = table.get_pair_by_request_pair_id_in_req("req-noprefix", 1)
    assert pair0 is not None and pair1 is not None
    pair0.representation = state_mod.ElasticBlockRepresentation.BASE
    pair0.pair_gpu_block_id2 = None
    pair1.representation = state_mod.ElasticBlockRepresentation.BASE
    pair1.pair_gpu_block_id2 = None
    table._refresh_request_entry("req-noprefix")

    class FakeNoPrefixCoordinator:
        def __init__(self):
            self.single_type_managers = (SimpleNamespace(block_size=16),)

    manager = object.__new__(kv_manager_mod.KVCacheManager)
    manager.logical_block_state_table = table
    manager.coordinator = FakeNoPrefixCoordinator()
    manager._logical_block_canonical_group_index = 0
    manager._closed_loop_debug_enabled = True
    manager.base_metadata_unsafe_base_pairs_detected = 0

    metadata = manager.get_elastic_attention_request_metadata(
        "req-noprefix", historical_computed_frontier=32
    )
    assert metadata is not None
    assert metadata.base_pair_ids_in_req == (0,)
    assert metadata.base_pair_block_ids == (31,)
    assert manager.base_metadata_unsafe_base_pairs_detected == 1


def test_scheduler_returns_none_for_active_elastic_full_pair():
    _, state_mod, _, _ = _load_state_modules()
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

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler.kv_cache_manager = FakeManager()
    scheduler._elastic_backend_enabled = True
    scheduler._base_ready_requests_detected = 0

    readiness = scheduler._resolve_request_readiness(
        SimpleNamespace(request_id="req-sched"),
    )
    assert readiness is None
    assert table.get_request_readiness("req-sched") == state_mod.ElasticRequestReadiness.UNAVAILABLE
    assert pair.representation == state_mod.ElasticBlockRepresentation.ELASTIC_FULL
    assert scheduler._base_ready_requests_detected == 0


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

    readiness = scheduler._resolve_request_readiness(
        SimpleNamespace(request_id="req-new"),
    )
    assert readiness == state_mod.ElasticRequestReadiness.EXACT_READY
    assert scheduler._base_ready_requests_detected == 0


def test_gpu_prepare_main_path_is_disabled():
    scheduler_mod = _load_scheduler_module()

    scheduler = object.__new__(scheduler_mod.Scheduler)
    elastic_transition_tasks: list[object] = []

    scheduler._emit_gpu_prepare_intents({"req-a"}, elastic_transition_tasks)
    assert elastic_transition_tasks == []


def _make_shortage_request(request_id: str, computed: int, new_tokens: int):
    return SimpleNamespace(
        request_id=request_id,
        num_output_placeholders=0,
        num_computed_tokens=computed,
        num_prompt_tokens=computed,
        max_tokens=4096,
        num_tokens_with_spec=computed + new_tokens,
        has_encoder_inputs=False,
    )


def _make_shortage_scheduler(
    scheduler_mod,
    requests,
    *,
    free_blocks: int,
    block_demands: dict[str, int],
    token_budget: int,
    block_size: int,
    lookahead: int = 0,
    num_kv_groups: int = 1,
):
    class FakeManager:
        def __init__(self):
            self.free_blocks = free_blocks
            self.calls: list[tuple[str, int, int]] = []

        def get_num_free_blocks(self):
            return self.free_blocks

        def estimate_num_blocks_to_allocate_for_running_request(
            self, request, *, num_new_tokens: int, num_lookahead_tokens: int
        ) -> int:
            self.calls.append(
                (request.request_id, num_new_tokens, num_lookahead_tokens)
            )
            return block_demands[request.request_id]

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler._closed_loop_debug_enabled = False
    scheduler._hotpath_timing_debug = False
    scheduler.max_num_scheduled_tokens = token_budget
    scheduler.max_num_running_reqs = max(len(requests), 1)
    scheduler.block_size = block_size
    scheduler.running = list(requests)
    scheduler.use_pp = False
    scheduler.max_model_len = 8192
    scheduler.scheduler_config = SimpleNamespace(long_prefill_token_threshold=0)
    scheduler.need_mamba_block_aligned_split = False
    scheduler.num_lookahead_tokens = lookahead
    scheduler.dcp_world_size = 1
    scheduler.pcp_world_size = 1
    scheduler.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=scheduler_mod.FullAttentionSpec(block_size=block_size)
            )
            for _ in range(num_kv_groups)
        ]
    )
    scheduler.kv_cache_manager = FakeManager()
    scheduler._shortage_estimator_steps = 0
    scheduler._shortage_estimator_predicted_pressure_steps = 0
    scheduler._shortage_estimator_positive_shortage_blocks_sum = 0
    scheduler._shortage_estimator_total_time_ms = 0.0
    return scheduler


@pytest.mark.parametrize(
    ("free_blocks", "expected_shortage", "expected_calls"),
    ((2, 1, 2), (3, 0, 0), (4, 0, 0)),
)
def test_running_shortage_estimator_safe_guard_rounding_boundaries(
    free_blocks: int, expected_shortage: int, expected_calls: int
):
    scheduler_mod = _load_scheduler_module()
    requests = [
        _make_shortage_request("req-a", computed=16, new_tokens=17),
        _make_shortage_request("req-b", computed=16, new_tokens=15),
    ]
    scheduler = _make_shortage_scheduler(
        scheduler_mod,
        requests,
        free_blocks=free_blocks,
        block_demands={"req-a": 2, "req-b": 1},
        token_budget=32,
        block_size=16,
    )

    # The old bound was max(2, ceil(32 / 16)) == 2 and incorrectly skipped
    # the scan at free_blocks=2. Independent request rounding makes 3 the
    # smallest safe aggregate upper bound for this state.
    assert scheduler._get_shortage_estimator_safe_upper_bound() == 3
    assert scheduler._run_running_block_shortage_estimator() == expected_shortage
    assert len(scheduler.kv_cache_manager.calls) == expected_calls


@pytest.mark.parametrize(
    ("free_blocks", "expected_shortage", "expected_calls"),
    ((3, 1, 2), (4, 0, 0), (5, 0, 0)),
)
def test_running_shortage_estimator_safe_guard_lookahead_boundaries(
    free_blocks: int, expected_shortage: int, expected_calls: int
):
    scheduler_mod = _load_scheduler_module()
    requests = [
        _make_shortage_request("req-a", computed=16, new_tokens=1),
        _make_shortage_request("req-b", computed=16, new_tokens=1),
    ]
    scheduler = _make_shortage_scheduler(
        scheduler_mod,
        requests,
        free_blocks=free_blocks,
        block_demands={"req-a": 2, "req-b": 2},
        token_budget=2,
        block_size=16,
        lookahead=16,
    )

    assert scheduler._get_shortage_estimator_safe_upper_bound() == 4
    assert scheduler._run_running_block_shortage_estimator() == expected_shortage
    assert len(scheduler.kv_cache_manager.calls) == expected_calls


def test_running_shortage_estimator_safe_guard_falls_back_for_multiple_groups():
    scheduler_mod = _load_scheduler_module()
    request = _make_shortage_request("req-a", computed=16, new_tokens=1)
    scheduler = _make_shortage_scheduler(
        scheduler_mod,
        [request],
        free_blocks=100,
        block_demands={"req-a": 1},
        token_budget=1,
        block_size=16,
        num_kv_groups=2,
    )

    assert scheduler._get_shortage_estimator_safe_upper_bound() is None
    assert scheduler._run_running_block_shortage_estimator() == 0
    assert scheduler.kv_cache_manager.calls == [("req-a", 1, 0)]


def test_running_shortage_estimator_safe_guard_falls_back_for_non_full_group():
    scheduler_mod = _load_scheduler_module()
    request = _make_shortage_request("req-a", computed=16, new_tokens=1)
    scheduler = _make_shortage_scheduler(
        scheduler_mod,
        [request],
        free_blocks=100,
        block_demands={"req-a": 1},
        token_budget=1,
        block_size=16,
    )
    scheduler.kv_cache_config.kv_cache_groups[0].kv_cache_spec = SimpleNamespace(
        block_size=16
    )

    assert scheduler._get_shortage_estimator_safe_upper_bound() is None
    assert scheduler._run_running_block_shortage_estimator() == 0
    assert scheduler.kv_cache_manager.calls == [("req-a", 1, 0)]


def test_running_shortage_estimator_safe_guard_debug_counts_hits_and_scans():
    scheduler_mod = _load_scheduler_module()
    request = _make_shortage_request("req-a", computed=16, new_tokens=1)
    scheduler = _make_shortage_scheduler(
        scheduler_mod,
        [request],
        free_blocks=1,
        block_demands={"req-a": 1},
        token_budget=1,
        block_size=16,
    )
    scheduler._hotpath_timing_debug = True
    scheduler._hotpath_timing_stats = {}

    assert scheduler._run_running_block_shortage_estimator() == 0
    scheduler.kv_cache_manager.free_blocks = 0
    assert scheduler._run_running_block_shortage_estimator() == 1
    assert scheduler._hotpath_timing_stats == {
        "shortage_estimator_fast_guard_hits": 1,
        "shortage_estimator_full_scans": 1,
    }


def test_running_shortage_estimator_safe_guard_common_anchor_bound():
    scheduler_mod = _load_scheduler_module()
    requests = [
        _make_shortage_request(f"req-{i}", computed=16, new_tokens=1)
        for i in range(40)
    ]
    scheduler = _make_shortage_scheduler(
        scheduler_mod,
        requests,
        free_blocks=0,
        block_demands={request.request_id: 1 for request in requests},
        token_budget=2048,
        block_size=16,
    )

    assert scheduler._get_shortage_estimator_safe_upper_bound() == 165


def test_running_shortage_estimator_safe_guard_exhaustive_small_states():
    from itertools import product

    scheduler_mod = _load_scheduler_module()
    for block_size in (2, 3, 4):
        for num_requests in (1, 2, 3):
            for token_budget in range(num_requests, 7):
                for lookahead in range(4):
                    for new_tokens in product(
                        range(1, token_budget + 1), repeat=num_requests
                    ):
                        if sum(new_tokens) > token_budget:
                            continue
                        for offsets in product(range(block_size), repeat=num_requests):
                            requests = []
                            block_demands = {}
                            for i, (offset, num_new_tokens) in enumerate(
                                zip(offsets, new_tokens)
                            ):
                                computed = block_size + offset
                                request = _make_shortage_request(
                                    f"req-{i}", computed, num_new_tokens
                                )
                                requests.append(request)
                                allocated = (computed + block_size - 1) // block_size
                                required = (
                                    computed
                                    + num_new_tokens
                                    + lookahead
                                    + block_size
                                    - 1
                                ) // block_size
                                block_demands[request.request_id] = max(
                                    required - allocated, 0
                                )

                            scheduler = _make_shortage_scheduler(
                                scheduler_mod,
                                requests,
                                free_blocks=0,
                                block_demands=block_demands,
                                token_budget=token_budget,
                                block_size=block_size,
                                lookahead=lookahead,
                            )
                            bound = (
                                scheduler._get_shortage_estimator_safe_upper_bound()
                            )
                            assert bound is not None
                            required_blocks = (
                                scheduler._run_running_block_shortage_estimator()
                            )
                            assert required_blocks <= bound

                            scheduler.kv_cache_manager.free_blocks = bound
                            scheduler.kv_cache_manager.calls.clear()
                            assert scheduler._run_running_block_shortage_estimator() == 0
                            assert scheduler.kv_cache_manager.calls == []


def test_running_shortage_estimator_tracks_run_summary_counters_without_side_effects():
    scheduler_mod = _load_scheduler_module()

    req_a = SimpleNamespace(
        request_id="req-a",
        num_output_placeholders=0,
        num_computed_tokens=16,
        num_prompt_tokens=16,
        max_tokens=64,
        num_tokens_with_spec=32,
        has_encoder_inputs=False,
    )
    req_b = SimpleNamespace(
        request_id="req-b",
        num_output_placeholders=0,
        num_computed_tokens=8,
        num_prompt_tokens=8,
        max_tokens=64,
        num_tokens_with_spec=24,
        has_encoder_inputs=False,
    )

    class FakeManager:
        def __init__(self):
            self.calls: list[tuple[str, int, int]] = []
            self.free_blocks = 1

        def get_num_free_blocks(self):
            return self.free_blocks

        def estimate_num_blocks_to_allocate_for_running_request(
            self, request, *, num_new_tokens: int, num_lookahead_tokens: int
        ) -> int:
            self.calls.append(
                (request.request_id, num_new_tokens, num_lookahead_tokens)
            )
            return {"req-a": 2, "req-b": 1}[request.request_id]

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler._closed_loop_debug_enabled = True
    scheduler.max_num_scheduled_tokens = 24
    scheduler.max_num_running_reqs = 2
    scheduler.block_size = 16
    scheduler.running = [req_a, req_b]
    scheduler.waiting = [SimpleNamespace(request_id="waiting-req")]
    scheduler.use_pp = False
    scheduler.max_model_len = 512
    scheduler.scheduler_config = SimpleNamespace(long_prefill_token_threshold=0)
    scheduler.need_mamba_block_aligned_split = False
    scheduler.num_lookahead_tokens = 0
    scheduler.kv_cache_manager = FakeManager()
    scheduler._shortage_estimator_steps = 0
    scheduler._shortage_estimator_predicted_pressure_steps = 0
    scheduler._shortage_estimator_positive_shortage_blocks_sum = 0
    scheduler._shortage_estimator_total_time_ms = 0.0
    scheduler._run_summary_shortage_estimator_predicted_pressure_steps = 0
    scheduler._run_summary_shortage_estimator_positive_shortage_blocks_sum = 0
    scheduler._run_summary_shortage_estimator_total_time_ms = 0.0

    free_blocks_before = scheduler.kv_cache_manager.get_num_free_blocks()
    running_len_before = len(scheduler.running)
    waiting_len_before = len(scheduler.waiting)

    shortage = scheduler._run_running_block_shortage_estimator()

    assert shortage == 2
    assert scheduler.kv_cache_manager.calls == [
        ("req-a", 16, 0),
        ("req-b", 8, 0),
    ]
    assert req_a.num_computed_tokens == 16
    assert req_b.num_computed_tokens == 8
    assert scheduler.kv_cache_manager.get_num_free_blocks() == free_blocks_before
    assert scheduler.running == [req_a, req_b]
    assert len(scheduler.running) == running_len_before
    assert len(scheduler.waiting) == waiting_len_before
    assert scheduler._shortage_estimator_steps == 1
    assert scheduler._shortage_estimator_predicted_pressure_steps == 1
    assert scheduler._shortage_estimator_total_time_ms >= 0.0
    assert scheduler._shortage_estimator_positive_shortage_blocks_sum == 2
    assert scheduler._run_summary_shortage_estimator_predicted_pressure_steps == 1
    assert scheduler._run_summary_shortage_estimator_positive_shortage_blocks_sum == 2
    assert scheduler._run_summary_shortage_estimator_total_time_ms >= 0.0


def test_hotpath_native_full_demotion_helper_controls_flow():
    scheduler_mod = _load_scheduler_module()
    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler._closed_loop_debug_enabled = True
    _init_hotpath_demotion_debug_fields(scheduler)
    profile = sys.modules[
        "vllm.v1.runtime_overhead_profile"
    ].RuntimeOverheadProfile()
    profile.arm()
    scheduler._runtime_overhead_profile = profile

    callback_calls: list[tuple[list[int], list[int]]] = []

    class FakeManager:
        def __init__(self):
            self.collected: list[tuple[list[str], int, dict[str, int] | None]] = []
            self.committed: list[list[int]] = []
            for key, value in _make_hotpath_stale_counter_namespace().items():
                setattr(self, key, value)

        def collect_hotpath_demotion_candidate_pairs(
            self,
            request_ids_in_victim_order,
            *,
            target_pairs,
            request_historical_frontiers=None,
        ):
            self.collected.append(
                (
                    list(request_ids_in_victim_order),
                    target_pairs,
                    dict(request_historical_frontiers)
                    if request_historical_frontiers is not None
                    else None,
                )
            )
            return (
                SimpleNamespace(
                    pair_id=11,
                    pair_gpu_block_id1=101,
                    pair_gpu_block_id2=102,
                ),
                SimpleNamespace(
                    pair_id=12,
                    pair_gpu_block_id1=103,
                    pair_gpu_block_id2=104,
                ),
            )

        def filter_hotpath_demotion_candidates(
            self, candidates, *, request_historical_frontiers=None
        ):
            return tuple(candidates)

        def commit_hotpath_native_full_pairs_to_base(
            self, candidates, *, request_historical_frontiers=None
        ):
            self.committed.append([candidate.pair_id for candidate in candidates])
            return len(candidates), len(candidates)

    scheduler.kv_cache_manager = FakeManager()
    scheduler._get_prepare_scan_order_requests = lambda: [
        SimpleNamespace(request_id="req-tail"),
        SimpleNamespace(request_id="req-head"),
    ]
    scheduler._hotpath_native_full_demoter = (
        lambda block_ids_a, block_ids_b: callback_calls.append(
            (list(block_ids_a), list(block_ids_b))
        )
        or {
            "kernel1_time_ms": 1.5,
            "kernel2_time_ms": 2.5,
        }
    )

    assert scheduler._maybe_run_hotpath_native_full_demotion(0) == (False, 0)
    assert callback_calls == []

    assert (
        scheduler._maybe_run_hotpath_native_full_demotion(
            5,
            request_historical_frontiers={"req-tail": 32, "req-head": 64},
        )
        == (True, 2)
    )
    assert callback_calls == [([101, 103], [102, 104])]
    assert scheduler.kv_cache_manager.collected == [
        (["req-tail", "req-head"], 16, {"req-tail": 32, "req-head": 64})
    ]
    assert scheduler.kv_cache_manager.committed == [[11, 12]]
    assert scheduler._hotpath_demotion_attempt_steps == 1
    assert scheduler._hotpath_demotion_demoted_pairs_sum == 2
    assert scheduler._hotpath_demotion_freed_blocks_sum == 2
    assert scheduler._hotpath_demotion_failed_steps == 0
    assert profile.demotion_transition_invocations == 1
    assert profile.successful_demotion_batches == 1
    assert profile.demoted_pairs == 2
    assert profile.demotion_transition_time_ns > 0


def test_hotpath_native_full_demotion_helper_zero_candidates_and_waiting_skip_gate():
    scheduler_mod = _load_scheduler_module()
    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler._closed_loop_debug_enabled = True
    _init_hotpath_demotion_debug_fields(scheduler)
    profile = sys.modules[
        "vllm.v1.runtime_overhead_profile"
    ].RuntimeOverheadProfile()
    profile.arm()
    scheduler._runtime_overhead_profile = profile
    scheduler.kv_cache_manager = SimpleNamespace(
        collect_hotpath_demotion_candidate_pairs=lambda request_ids_in_victim_order, *, target_pairs, request_historical_frontiers=None: (),
        filter_hotpath_demotion_candidates=lambda candidates, *, request_historical_frontiers=None: (),
        **_make_hotpath_stale_counter_namespace(),
    )
    scheduler._get_prepare_scan_order_requests = lambda: [
        SimpleNamespace(request_id="req-tail")
    ]
    scheduler._hotpath_native_full_demoter = lambda block_ids_a, block_ids_b: {
        "kernel1_time_ms": 0.0,
        "kernel2_time_ms": 0.0,
    }

    assert scheduler._maybe_run_hotpath_native_full_demotion(3) == (True, 0)
    assert scheduler._hotpath_demotion_attempt_steps == 1
    assert scheduler._hotpath_demotion_demoted_pairs_sum == 0
    assert scheduler._hotpath_demotion_failed_steps == 0
    assert profile.demotion_planning_calls == 1
    assert profile.demotion_transition_invocations == 0
    assert profile.successful_demotion_batches == 0
    assert profile.demoted_pairs == 0

    scheduler_source = (
        ROOT / "vllm/v1/core/sched/scheduler.py"
    ).read_text()
    assert "HOTPATH_DEMOTION_MIN_BATCH_PAIRS = 16" in scheduler_source
    assert "if not preempted_reqs and not skip_waiting_admission:" in scheduler_source


def test_hotpath_native_full_demotion_helper_gracefully_handles_layout_failure():
    scheduler_mod = _load_scheduler_module()
    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler._closed_loop_debug_enabled = True
    _init_hotpath_demotion_debug_fields(scheduler)
    profile = sys.modules[
        "vllm.v1.runtime_overhead_profile"
    ].RuntimeOverheadProfile()
    profile.arm()
    scheduler._runtime_overhead_profile = profile

    committed: list[list[int]] = []

    class FakeManager:
        def __init__(self):
            for key, value in _make_hotpath_stale_counter_namespace().items():
                setattr(self, key, value)

        def collect_hotpath_demotion_candidate_pairs(
            self,
            request_ids_in_victim_order,
            *,
            target_pairs,
            request_historical_frontiers=None,
        ):
            return (
                SimpleNamespace(
                    pair_id=21,
                    pair_gpu_block_id1=201,
                    pair_gpu_block_id2=202,
                ),
            )

        def filter_hotpath_demotion_candidates(
            self, candidates, *, request_historical_frontiers=None
        ):
            return tuple(candidates)

        def commit_hotpath_native_full_pairs_to_base(
            self, candidates, *, request_historical_frontiers=None
        ):
            committed.append([candidate.pair_id for candidate in candidates])
            return 1, 1

    scheduler.kv_cache_manager = FakeManager()
    scheduler._get_prepare_scan_order_requests = lambda: [
        SimpleNamespace(request_id="req-only")
    ]
    scheduler._hotpath_native_full_demoter = lambda block_ids_a, block_ids_b: {
        "success": False,
        "kernel1_time_ms": 0.0,
        "kernel2_time_ms": 0.0,
    }

    assert scheduler._maybe_run_hotpath_native_full_demotion(2) == (True, 0)
    assert committed == []
    assert scheduler._hotpath_demotion_failed_steps == 1
    assert scheduler._hotpath_demotion_demoted_pairs_sum == 0
    assert profile.demotion_transition_invocations == 1
    assert profile.successful_demotion_batches == 0
    assert profile.demoted_pairs == 0


def test_hotpath_native_full_demotion_prefilters_stale_candidates_and_keeps_valid_ones():
    scheduler_mod = _load_scheduler_module()
    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler._closed_loop_debug_enabled = True
    _init_hotpath_demotion_debug_fields(scheduler)

    callback_calls: list[tuple[list[int], list[int]]] = []
    committed: list[list[int]] = []

    stale_candidate = SimpleNamespace(
        request_id="req-stale",
        pair_id=31,
        pair_gpu_block_id1=301,
        pair_gpu_block_id2=302,
    )
    valid_candidate = SimpleNamespace(
        request_id="req-valid",
        pair_id=41,
        pair_gpu_block_id1=401,
        pair_gpu_block_id2=402,
    )

    class FakeManager:
        def __init__(self):
            for key, value in _make_hotpath_stale_counter_namespace().items():
                setattr(self, key, value)

        def collect_hotpath_demotion_candidate_pairs(
            self,
            request_ids_in_victim_order,
            *,
            target_pairs,
            request_historical_frontiers=None,
        ):
            return (stale_candidate, valid_candidate)

        def filter_hotpath_demotion_candidates(
            self, candidates, *, request_historical_frontiers=None
        ):
            return (valid_candidate,)

        def commit_hotpath_native_full_pairs_to_base(
            self, candidates, *, request_historical_frontiers=None
        ):
            committed.append([candidate.pair_id for candidate in candidates])
            return 1, 1

    scheduler.kv_cache_manager = FakeManager()
    scheduler._get_prepare_scan_order_requests = lambda: [
        SimpleNamespace(request_id="req-stale"),
        SimpleNamespace(request_id="req-valid"),
    ]
    scheduler._hotpath_native_full_demoter = (
        lambda block_ids_a, block_ids_b: callback_calls.append(
            (list(block_ids_a), list(block_ids_b))
        )
        or {"kernel1_time_ms": 1.0, "kernel2_time_ms": 1.0}
    )

    assert (
        scheduler._maybe_run_hotpath_native_full_demotion(
            2,
            request_historical_frontiers={"req-stale": 32, "req-valid": 32},
        )
        == (True, 1)
    )
    assert callback_calls == [([401], [402])]
    assert committed == [[41]]
    assert scheduler._hotpath_demotion_demoted_pairs_sum == 1
    assert scheduler._hotpath_demotion_failed_steps == 0


def test_hotpath_native_full_demotion_all_stale_skips_worker_and_records_reason():
    scheduler_mod = _load_scheduler_module()
    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler._closed_loop_debug_enabled = True
    _init_hotpath_demotion_debug_fields(scheduler)

    callback_calls: list[tuple[list[int], list[int]]] = []

    class FakeManager:
        def __init__(self):
            for key, value in _make_hotpath_stale_counter_namespace().items():
                setattr(self, key, value)

        def collect_hotpath_demotion_candidate_pairs(
            self,
            request_ids_in_victim_order,
            *,
            target_pairs,
            request_historical_frontiers=None,
        ):
            return (
                SimpleNamespace(
                    request_id="req-stale",
                    pair_id=51,
                    pair_gpu_block_id1=501,
                    pair_gpu_block_id2=502,
                ),
            )

        def filter_hotpath_demotion_candidates(
            self, candidates, *, request_historical_frontiers=None
        ):
            return ()

    scheduler.kv_cache_manager = FakeManager()
    scheduler._get_prepare_scan_order_requests = lambda: [
        SimpleNamespace(request_id="req-stale")
    ]
    scheduler._hotpath_native_full_demoter = (
        lambda block_ids_a, block_ids_b: callback_calls.append(
            (list(block_ids_a), list(block_ids_b))
        )
        or {"kernel1_time_ms": 1.0, "kernel2_time_ms": 1.0}
    )

    assert (
        scheduler._maybe_run_hotpath_native_full_demotion(
            2,
            request_historical_frontiers={"req-stale": 16},
        )
        == (True, 0)
    )
    assert callback_calls == []
    assert scheduler._hotpath_demotion_demoted_pairs_sum == 0
    assert scheduler._hotpath_demotion_failed_steps == 0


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
    assert pair.restore_target_gpu_block_id1 == 9001
    assert pair.restore_target_gpu_block_id2 == 9002
    assert table.get_request_readiness("req-cow") == (
        state_mod.ElasticRequestReadiness.BASE_READY
    )


def test_scheduler_backend_guard_and_source_hooks():
    _, state_mod, _, _ = _load_state_modules()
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

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler.kv_cache_manager = FakeManager()
    scheduler._elastic_backend_enabled = False
    scheduler._base_ready_requests_detected = 0
    with pytest.raises(RuntimeError, match="ELASTIC_TRITON_ATTN"):
        scheduler._resolve_request_readiness(
            SimpleNamespace(request_id="req-guard"),
        )

    scheduler_source = (
        ROOT / "vllm/v1/core/sched/scheduler.py"
    ).read_text()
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
        _init_hotpath_demotion_debug_fields(scheduler)
        scheduler.kv_cache_manager = SimpleNamespace(
            base_metadata_unsafe_base_pairs_detected=0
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
    scheduler._hotpath_demotion_attempt_steps = 41
    scheduler._hotpath_demotion_demoted_pairs_sum = 45
    scheduler._hotpath_demotion_failed_steps = 50
    _init_run_summary_fields(scheduler)
    scheduler.async_kv_reload_declined_total = 2
    scheduler.async_kv_reload_deferred_total = 5
    scheduler._run_summary_scheduler_steps = 7
    scheduler._run_summary_shortage_estimator_predicted_pressure_steps = 13
    scheduler._run_summary_shortage_estimator_positive_shortage_blocks_sum = 40
    scheduler._run_summary_shortage_estimator_total_time_ms = 14.5
    scheduler._run_summary_hotpath_demotion_freed_blocks_sum = 46
    scheduler._run_summary_exact_ready_steps = 3
    scheduler._run_summary_base_ready_steps = 4
    scheduler._run_summary_post_schedule_free_gpu_blocks_sum = 36
    scheduler._run_summary_post_schedule_free_gpu_blocks_steps = 3
    scheduler._run_summary_post_schedule_free_gpu_blocks_max = 16
    scheduler._run_summary_pressure_post_schedule_free_gpu_blocks_sum = 8
    scheduler._run_summary_pressure_post_schedule_free_gpu_blocks_steps = 2
    scheduler._run_summary_pressure_post_schedule_free_gpu_blocks_min = 0
    scheduler._run_summary_pressure_post_schedule_free_gpu_blocks_max = 8
    scheduler.kv_cache_manager = SimpleNamespace(
        base_metadata_unsafe_base_pairs_detected=62,
    )

    summary = scheduler._format_closed_loop_debug_summary(
        scheduled_requests_this_step=13,
        step_exact_ready_requests=14,
        step_base_ready_requests=15,
    )
    fields = _parse_summary_fields(summary)
    assert summary.startswith("[ElasticKV][ClosedLoopDebug] ")
    assert fields == {
        "scheduler_steps": "7",
        "num_waiting": "2",
        "num_running": "1",
        "scheduled_requests_this_step": "13",
        "exact_ready_requests": "14",
        "base_ready_requests": "15",
        "hotpath_demotion_attempt_steps": "41",
        "hotpath_demotion_demoted_pairs_sum": "45",
        "hotpath_demotion_failed_steps": "50",
        "base_metadata_unsafe_base_pairs_detected": "62",
    }

    run_summary = scheduler._format_run_summary()
    assert run_summary == (
        "[ElasticKV][RunSummary] scheduler_steps=7 "
        "shortage_estimator_predicted_pressure_steps=13 "
        "shortage_estimator_positive_shortage_blocks_sum=40 "
        "shortage_estimator_total_time_ms=14.500 "
        "hotpath_demotion_freed_blocks_sum=46 "
        "hotpath_demotion_demoted_pairs_min=0 "
        "hotpath_demotion_demoted_pairs_max=0 "
        "restore_pairs_submitted_sum=0 "
        "restore_pairs_completed_sum=0 "
        "restore_pairs_failed_sum=0 "
        "restore_pairs_missing_backing_sum=0 "
        "async_kv_reload_declined_total=2 "
        "async_kv_reload_deferred_total=5 "
        "exact_ready_steps=3 "
        "base_ready_steps=4 "
        "post_schedule_free_gpu_blocks_sum=36 "
        "post_schedule_free_gpu_blocks_avg=12.000 "
        "post_schedule_free_gpu_blocks_max=16 "
        "pressure_post_schedule_free_gpu_blocks_steps=2 "
        "pressure_post_schedule_free_gpu_blocks_avg=4.000 "
        "pressure_post_schedule_free_gpu_blocks_min=0 "
        "pressure_post_schedule_free_gpu_blocks_max=8"
    )


def test_run_summary_logs_once_on_busy_to_idle_and_resets(monkeypatch):
    monkeypatch.setenv("ELASTICKV_CLOSED_LOOP_DEBUG", "1")
    scheduler_mod = _load_scheduler_module()

    assert scheduler_mod._elastic_closed_loop_debug_enabled_from_env() is True

    logged: list[str] = []

    class FakeLogger:
        def info(self, msg, *args):
            logged.append(msg % args if args else msg)

    scheduler_logger = scheduler_mod.logger
    scheduler_mod.logger = FakeLogger()
    try:
        scheduler = object.__new__(scheduler_mod.Scheduler)
        scheduler._closed_loop_debug_enabled = True
        scheduler.running = []
        scheduler.waiting = []
        _init_run_summary_fields(scheduler)

        scheduler._observe_run_summary_queue_state()
        assert logged == []

        scheduler.waiting = [object()]
        scheduler._mark_run_summary_busy()
        scheduler._record_run_summary_scheduler_step()
        scheduler._run_summary_shortage_estimator_predicted_pressure_steps = 3
        scheduler._run_summary_shortage_estimator_positive_shortage_blocks_sum = 4
        scheduler._run_summary_shortage_estimator_total_time_ms = 5.5
        scheduler._run_summary_hotpath_demotion_freed_blocks_sum = 6
        scheduler._record_run_summary_step_readiness(
            scheduled_requests_this_step=1,
            step_base_ready_requests=0,
        )
        scheduler._record_run_summary_post_schedule_free_gpu_blocks(
            11,
            is_pressure_step=False,
        )
        scheduler._record_run_summary_post_schedule_free_gpu_blocks(
            0,
            is_pressure_step=True,
        )
        scheduler._record_run_summary_post_schedule_free_gpu_blocks(
            7,
            is_pressure_step=True,
        )
        scheduler._record_run_summary_step_readiness(
            scheduled_requests_this_step=0,
            step_base_ready_requests=0,
        )

        scheduler._observe_run_summary_queue_state()
        assert logged == []

        scheduler.waiting = []
        scheduler._observe_run_summary_queue_state()

        assert len(logged) == 1
        summary = logged[0]
        assert summary.startswith("[ElasticKV][RunSummary] ")
        fields = _parse_summary_fields(summary)
        assert set(fields) == {
            "scheduler_steps",
            "shortage_estimator_predicted_pressure_steps",
            "shortage_estimator_positive_shortage_blocks_sum",
            "shortage_estimator_total_time_ms",
            "hotpath_demotion_freed_blocks_sum",
            "hotpath_demotion_demoted_pairs_min",
            "hotpath_demotion_demoted_pairs_max",
            "restore_pairs_submitted_sum",
            "restore_pairs_completed_sum",
            "restore_pairs_failed_sum",
            "restore_pairs_missing_backing_sum",
            "async_kv_reload_declined_total",
            "async_kv_reload_deferred_total",
            "exact_ready_steps",
            "base_ready_steps",
            "post_schedule_free_gpu_blocks_sum",
            "post_schedule_free_gpu_blocks_avg",
            "post_schedule_free_gpu_blocks_max",
            "pressure_post_schedule_free_gpu_blocks_steps",
            "pressure_post_schedule_free_gpu_blocks_avg",
            "pressure_post_schedule_free_gpu_blocks_min",
            "pressure_post_schedule_free_gpu_blocks_max",
        }
        assert fields["scheduler_steps"] == "1"
        assert fields["shortage_estimator_predicted_pressure_steps"] == "3"
        assert fields["shortage_estimator_positive_shortage_blocks_sum"] == "4"
        assert fields["shortage_estimator_total_time_ms"] == "5.500"
        assert fields["hotpath_demotion_freed_blocks_sum"] == "6"
        assert fields["hotpath_demotion_demoted_pairs_min"] == "0"
        assert fields["hotpath_demotion_demoted_pairs_max"] == "0"
        assert fields["restore_pairs_submitted_sum"] == "0"
        assert fields["restore_pairs_completed_sum"] == "0"
        assert fields["restore_pairs_failed_sum"] == "0"
        assert fields["exact_ready_steps"] == "1"
        assert fields["base_ready_steps"] == "0"
        assert fields["post_schedule_free_gpu_blocks_sum"] == "18"
        assert fields["post_schedule_free_gpu_blocks_avg"] == "6.000"
        assert fields["post_schedule_free_gpu_blocks_max"] == "11"
        assert fields["pressure_post_schedule_free_gpu_blocks_steps"] == "2"
        assert fields["pressure_post_schedule_free_gpu_blocks_avg"] == "3.500"
        assert fields["pressure_post_schedule_free_gpu_blocks_min"] == "0"
        assert fields["pressure_post_schedule_free_gpu_blocks_max"] == "7"
        assert scheduler._run_summary_scheduler_steps == 0
        assert scheduler._run_summary_shortage_estimator_predicted_pressure_steps == 0
        assert (
            scheduler._run_summary_shortage_estimator_positive_shortage_blocks_sum
            == 0
        )
        assert scheduler._run_summary_shortage_estimator_total_time_ms == 0.0
        assert scheduler._run_summary_hotpath_demotion_freed_blocks_sum == 0
        assert scheduler._run_summary_hotpath_demotion_demoted_pairs_min == 0
        assert scheduler._run_summary_hotpath_demotion_demoted_pairs_max == 0
        assert scheduler._run_summary_restore_pairs_submitted_sum == 0
        assert scheduler._run_summary_restore_pairs_completed_sum == 0
        assert scheduler._run_summary_restore_pairs_failed_sum == 0
        assert scheduler._run_summary_exact_ready_steps == 0
        assert scheduler._run_summary_base_ready_steps == 0
        assert scheduler._run_summary_post_schedule_free_gpu_blocks_sum == 0
        assert scheduler._run_summary_post_schedule_free_gpu_blocks_steps == 0
        assert scheduler._run_summary_post_schedule_free_gpu_blocks_max == 0
        assert scheduler._run_summary_pressure_post_schedule_free_gpu_blocks_sum == 0
        assert scheduler._run_summary_pressure_post_schedule_free_gpu_blocks_steps == 0
        assert scheduler._run_summary_pressure_post_schedule_free_gpu_blocks_min == 0
        assert scheduler._run_summary_pressure_post_schedule_free_gpu_blocks_max == 0

        scheduler._observe_run_summary_queue_state()
        assert len(logged) == 1
    finally:
        scheduler_mod.logger = scheduler_logger


def test_base_exec_summaries_drain_when_enabled(monkeypatch):
    monkeypatch.delenv("ELASTICKV_CLOSED_LOOP_DEBUG", raising=False)
    monkeypatch.setenv("BASE_EXEC_DEBUG", "1")
    scheduler_mod = _load_scheduler_module()
    elastic_metadata_mod = _load_module(
        "vllm.v1.attention.elastic_metadata_base_exec_summary_test",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    elastic_metadata_mod.reset_base_exec_debug_state_for_test()
    elastic_metadata_mod.reset_base_interval_coverage_state_for_test()
    elastic_metadata_mod.reset_prefix_tail_exec_state_for_test()
    elastic_metadata_mod.record_base_exec_debug_step(
        active_rows=10,
        base_row_stats=[
            elastic_metadata_mod.compute_base_exec_debug_row_pattern_stats(
                num_logical_blocks=8,
                base_pair_ids_in_req=(0, 1),
            )
        ],
    )
    elastic_metadata_mod.record_prefix_tail_exec_step(
        single_tail_candidate_rows=1,
        single_tail_path_rows=1,
        single_tail_fallback_rows=0,
        single_tail_split_not_aligned_rows=0,
        multi_tail_rows_fallback=0,
        all_base_rows_fallback=0,
        single_tail_path_row_stats=[
            elastic_metadata_mod.PrefixTailExecRowStats(
                num_visible_pairs=4,
                num_base_pairs=3,
                num_full_pairs=1,
            )
        ],
    )
    interval_row = elastic_metadata_mod.compute_base_interval_coverage_row_stats(
        visible_base_pair_ids=(1, 2),
        num_visible_pairs=4,
        query_tokens=1,
        sequence_length=128,
    )
    assert interval_row is not None
    elastic_metadata_mod.record_base_interval_coverage_batch(
        [interval_row],
        single_interval_2d_attention_work_proxy=interval_row.attention_work_proxy,
        single_interval_3d_attention_work_proxy=0,
    )

    logged: list[str] = []

    class FakeLogger:
        def info(self, msg, *args):
            logged.append(msg % args if args else msg)

    scheduler_logger = scheduler_mod.logger
    scheduler_mod.logger = FakeLogger()
    try:
        scheduler = object.__new__(scheduler_mod.Scheduler)
        scheduler._closed_loop_debug_enabled = False
        scheduler.running = []
        scheduler.waiting = []
        _init_run_summary_fields(scheduler)
        scheduler._run_summary_scheduler_steps = 1
        scheduler._run_summary_seen_activity = True
        scheduler._run_summary_prev_busy = True

        scheduler._observe_run_summary_queue_state()

        assert len(logged) == 3
        assert logged[0].startswith("[ElasticKV][BaseExecSummary] ")
        assert logged[1].startswith(
            "[ElasticKV][BaseIntervalCoverageSummary] "
        )
        assert logged[2].startswith("[ElasticKV][PrefixTailExecSummary] ")
    finally:
        scheduler_mod.logger = scheduler_logger


def test_run_summary_emits_independent_lines_for_consecutive_runs(monkeypatch):
    monkeypatch.setenv("ELASTICKV_CLOSED_LOOP_DEBUG", "1")
    scheduler_mod = _load_scheduler_module()

    logged: list[str] = []

    class FakeLogger:
        def info(self, msg, *args):
            logged.append(msg % args if args else msg)

    scheduler_logger = scheduler_mod.logger
    scheduler_mod.logger = FakeLogger()
    try:
        scheduler = object.__new__(scheduler_mod.Scheduler)
        scheduler._closed_loop_debug_enabled = True
        scheduler.running = []
        scheduler.waiting = []
        _init_run_summary_fields(scheduler)

        scheduler.waiting = [object()]
        scheduler._mark_run_summary_busy()
        scheduler._record_run_summary_scheduler_step()
        scheduler._record_run_summary_scheduler_step()
        scheduler._record_run_summary_step_readiness(
            scheduled_requests_this_step=1,
            step_base_ready_requests=1,
        )
        scheduler._record_run_summary_post_schedule_free_gpu_blocks(
            9,
            is_pressure_step=False,
        )
        scheduler._record_run_summary_post_schedule_free_gpu_blocks(
            5,
            is_pressure_step=True,
        )
        scheduler.waiting = []
        scheduler._observe_run_summary_queue_state()

        scheduler.running = [object()]
        scheduler._mark_run_summary_busy()
        scheduler._record_run_summary_scheduler_step()
        scheduler._run_summary_hotpath_demotion_freed_blocks_sum = 9
        scheduler._record_run_summary_step_readiness(
            scheduled_requests_this_step=1,
            step_base_ready_requests=0,
        )
        scheduler._record_run_summary_post_schedule_free_gpu_blocks(
            0,
            is_pressure_step=True,
        )
        scheduler.running = []
        scheduler._observe_run_summary_queue_state()

        assert len(logged) == 2
        first_fields = _parse_summary_fields(logged[0])
        second_fields = _parse_summary_fields(logged[1])
        assert first_fields["scheduler_steps"] == "2"
        assert first_fields["base_ready_steps"] == "1"
        assert first_fields["exact_ready_steps"] == "0"
        assert first_fields["post_schedule_free_gpu_blocks_sum"] == "14"
        assert first_fields["post_schedule_free_gpu_blocks_avg"] == "7.000"
        assert first_fields["post_schedule_free_gpu_blocks_max"] == "9"
        assert first_fields["pressure_post_schedule_free_gpu_blocks_steps"] == "1"
        assert first_fields["pressure_post_schedule_free_gpu_blocks_avg"] == "5.000"
        assert first_fields["pressure_post_schedule_free_gpu_blocks_min"] == "5"
        assert first_fields["pressure_post_schedule_free_gpu_blocks_max"] == "5"
        assert second_fields["scheduler_steps"] == "1"
        assert second_fields["base_ready_steps"] == "0"
        assert second_fields["exact_ready_steps"] == "1"
        assert second_fields["hotpath_demotion_freed_blocks_sum"] == "9"
        assert second_fields["post_schedule_free_gpu_blocks_sum"] == "0"
        assert second_fields["post_schedule_free_gpu_blocks_avg"] == "0.000"
        assert second_fields["post_schedule_free_gpu_blocks_max"] == "0"
        assert second_fields["pressure_post_schedule_free_gpu_blocks_steps"] == "1"
        assert second_fields["pressure_post_schedule_free_gpu_blocks_avg"] == "0.000"
        assert second_fields["pressure_post_schedule_free_gpu_blocks_min"] == "0"
        assert second_fields["pressure_post_schedule_free_gpu_blocks_max"] == "0"
    finally:
        scheduler_mod.logger = scheduler_logger


def test_run_summary_does_not_log_without_activity(monkeypatch):
    monkeypatch.setenv("ELASTICKV_CLOSED_LOOP_DEBUG", "1")
    scheduler_mod = _load_scheduler_module()

    logged: list[str] = []

    class FakeLogger:
        def info(self, msg, *args):
            logged.append(msg % args if args else msg)

    scheduler_logger = scheduler_mod.logger
    scheduler_mod.logger = FakeLogger()
    try:
        scheduler = object.__new__(scheduler_mod.Scheduler)
        scheduler._closed_loop_debug_enabled = True
        scheduler.running = []
        scheduler.waiting = []
        _init_run_summary_fields(scheduler)

        scheduler._observe_run_summary_queue_state()
        scheduler._observe_run_summary_queue_state()

        assert logged == []
    finally:
        scheduler_mod.logger = scheduler_logger


def test_run_summary_disabled_with_debug_env_off(monkeypatch):
    monkeypatch.setenv("ELASTICKV_CLOSED_LOOP_DEBUG", "0")
    scheduler_mod = _load_scheduler_module()

    assert scheduler_mod._elastic_closed_loop_debug_enabled_from_env() is False

    logged: list[str] = []

    class FakeLogger:
        def info(self, msg, *args):
            logged.append(msg % args if args else msg)

    scheduler_logger = scheduler_mod.logger
    scheduler_mod.logger = FakeLogger()
    try:
        scheduler = object.__new__(scheduler_mod.Scheduler)
        scheduler._closed_loop_debug_enabled = False
        scheduler.running = []
        scheduler.waiting = [object()]
        _init_run_summary_fields(scheduler)

        scheduler._mark_run_summary_busy()
        scheduler._record_run_summary_scheduler_step()
        scheduler._record_run_summary_step_readiness(
            scheduled_requests_this_step=1,
            step_base_ready_requests=1,
        )
        scheduler.waiting = []
        scheduler._observe_run_summary_queue_state()

        assert logged == []
    finally:
        scheduler_mod.logger = scheduler_logger


def test_hotpath_timing_summary_logs_and_resets(monkeypatch):
    monkeypatch.setenv("ELASTICKV_HOTPATH_TIMING_DEBUG", "1")
    scheduler_mod = _load_scheduler_module()

    logged: list[str] = []
    reset_markers: list[str] = []

    class FakeLogger:
        def info(self, msg, *args):
            logged.append(msg % args if args else msg)

    scheduler_logger = scheduler_mod.logger
    scheduler_mod.logger = FakeLogger()
    try:
        scheduler = object.__new__(scheduler_mod.Scheduler)
        scheduler._closed_loop_debug_enabled = False
        scheduler._hotpath_timing_debug = True
        scheduler._hotpath_timing_stats = {
            "scheduler_schedule_total_time_ms": 1.5,
            "scheduler_schedule_calls": 1,
            "scheduler_update_from_output_total_time_ms": 2.5,
            "scheduler_update_from_output_calls": 1,
            "running_schedule_total_time_ms": 3.5,
            "running_schedule_calls": 1,
        }
        scheduler._shortage_estimator_steps = 2
        scheduler._shortage_estimator_total_time_ms = 4.5
        scheduler.running = []
        scheduler.waiting = []
        scheduler.kv_cache_manager = SimpleNamespace(
            get_hotpath_timing_fields=lambda: {
                "kv_allocate_slots_total_time_ms": 5.5,
                "kv_allocate_slots_calls": 2,
                "remove_skipped_blocks_total_time_ms": 6.5,
                "remove_skipped_blocks_calls": 2,
            },
            reset_hotpath_timing_counters=lambda: reset_markers.append("kv"),
        )
        scheduler.connector = SimpleNamespace(
            get_hotpath_timing_fields=lambda: {
                "ordinary_load_lookup_total_time_ms": 7.5,
                "ordinary_load_lookup_calls": 1,
                "connector_meta_build_total_time_ms": 8.5,
                "connector_meta_build_calls": 1,
                "backup_store_plan_total_time_ms": 9.5,
                "backup_store_plan_calls": 1,
            },
            reset_hotpath_timing_counters=lambda: reset_markers.append(
                "connector"
            ),
        )
        _init_run_summary_fields(scheduler)
        scheduler._run_summary_prev_busy = True
        scheduler._run_summary_seen_activity = True

        scheduler._observe_run_summary_queue_state()

        assert len(logged) == 1
        summary = logged[0]
        assert summary.startswith("[ElasticKV][HotPathTimingScheduler] ")
        fields = _parse_summary_fields(summary)
        assert fields["scheduler_schedule_total_time_ms"] == "1.500"
        assert fields["scheduler_schedule_calls"] == "1"
        assert fields["scheduler_update_from_output_total_time_ms"] == "2.500"
        assert fields["shortage_estimator_total_time_ms"] == "4.500"
        assert fields["shortage_estimator_calls"] == "2"
        assert fields["kv_allocate_slots_total_time_ms"] == "5.500"
        assert fields["remove_skipped_blocks_total_time_ms"] == "6.500"
        assert fields["ordinary_load_lookup_total_time_ms"] == "7.500"
        assert fields["connector_meta_build_total_time_ms"] == "8.500"
        assert fields["backup_store_plan_total_time_ms"] == "9.500"
        assert scheduler._hotpath_timing_stats == {}
        assert reset_markers == ["kv", "connector"]
    finally:
        scheduler_mod.logger = scheduler_logger


def test_hotpath_timing_summary_disabled_when_env_off(monkeypatch):
    monkeypatch.setenv("ELASTICKV_HOTPATH_TIMING_DEBUG", "0")
    scheduler_mod = _load_scheduler_module()

    logged: list[str] = []

    class FakeLogger:
        def info(self, msg, *args):
            logged.append(msg % args if args else msg)

    scheduler_logger = scheduler_mod.logger
    scheduler_mod.logger = FakeLogger()
    try:
        scheduler = object.__new__(scheduler_mod.Scheduler)
        scheduler._closed_loop_debug_enabled = False
        scheduler._hotpath_timing_debug = False
        scheduler._hotpath_timing_stats = None
        scheduler.running = []
        scheduler.waiting = []
        scheduler.kv_cache_manager = SimpleNamespace()
        scheduler.connector = None
        _init_run_summary_fields(scheduler)
        scheduler._run_summary_prev_busy = True
        scheduler._run_summary_seen_activity = True

        scheduler._observe_run_summary_queue_state()

        assert logged == []
    finally:
        scheduler_mod.logger = scheduler_logger


def test_kv_manager_hotpath_timing_debug_off_does_not_call_perf_counter(monkeypatch):
    kv_manager_mod, _ = _load_kv_cache_manager_module()

    def fail_perf_counter():
        raise AssertionError("perf_counter should not be called")

    monkeypatch.setattr(kv_manager_mod.time, "perf_counter", fail_perf_counter)

    manager = object.__new__(kv_manager_mod.KVCacheManager)
    manager._hotpath_timing_debug = False
    manager._hotpath_timing_stats = None
    manager.enable_caching = False
    manager.coordinator = SimpleNamespace(
        remove_skipped_blocks=lambda request_id, total_tokens: None
    )

    manager.remove_skipped_blocks("req-1", 16)


def test_gpu_model_runner_hotpath_timing_only_wraps_attention_metadata():
    source = (ROOT / "vllm/v1/worker/gpu_model_runner.py").read_text()
    assert "build_attention_metadata_total_time_ms" in source
    assert "[ElasticKV][HotPathTimingWorker]" in source

    sample_start = source.index("def sample_tokens(")
    sample_section = source[sample_start:]
    assert "_record_hotpath_time(" not in sample_section
    assert "HotPathTimingWorker" not in sample_section


def test_backup_store_debug_not_replaced_and_both_envs_can_enable(monkeypatch):
    monkeypatch.setenv("ELASTICKV_CLOSED_LOOP_DEBUG", "1")
    monkeypatch.setenv("BACKUP_STORE_DEBUG", "1")
    scheduler_mod = _load_scheduler_module()
    kv_manager_mod, _ = _load_kv_cache_manager_module()

    assert scheduler_mod._elastic_closed_loop_debug_enabled_from_env() is True
    assert kv_manager_mod._elastic_backup_debug_enabled_from_env() is True
    assert kv_manager_mod._elastic_backup_debug_interval_sec_from_env() == 20.0

    manager = object.__new__(kv_manager_mod.KVCacheManager)
    manager._cpu_full_backup_mismatch_events_total = 0
    backup_summary = manager._format_backup_debug_summary()
    assert "[ElasticKV][BackupStoreDebug]" in backup_summary
    assert "[ElasticKV][BackupStoreDebug][control]" not in backup_summary
    backup_fields = _parse_summary_fields(backup_summary)
    assert backup_fields == {
        "cpu_full_backup_mismatch_events": "0",
    }
    assert "[ElasticKV][ClosedLoopDebug]" not in backup_summary

    scheduler = object.__new__(scheduler_mod.Scheduler)
    scheduler._scheduler_steps = 1
    scheduler.waiting = []
    scheduler.running = []
    _init_hotpath_demotion_debug_fields(scheduler)
    scheduler.kv_cache_manager = SimpleNamespace(
        base_metadata_unsafe_base_pairs_detected=0,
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
    manager._elastic_transition_failed_event_count = 0
    manager._backup_debug_enabled = False
    manager._elastic_cpu_backup_warning_counts = {}

    manager.apply_elastic_transition_events(
        [
            transition_mod.ElasticTransitionCompletedEvent(
                request_id="req-transition",
                pair_id=pair0.pair_id,
                task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
                success=True,
                pair_gpu_block_id1=301,
                pair_gpu_block_id2=302,
            ),
            transition_mod.ElasticTransitionCompletedEvent(
                request_id="req-transition",
                pair_id=pair1.pair_id,
                task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
                success=False,
                error_message="boom",
                pair_gpu_block_id1=303,
                pair_gpu_block_id2=304,
            ),
            transition_mod.ElasticTransitionCompletedEvent(
                request_id="req-missing",
                pair_id=999999,
                task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
                success=True,
                pair_gpu_block_id1=1,
                pair_gpu_block_id2=2,
            ),
        ]
    )

    assert manager._elastic_transition_failed_event_count == 1
    assert pair0.representation == state_mod.ElasticBlockRepresentation.ELASTIC_FULL
    assert table.get_request_readiness("req-transition") == (
        state_mod.ElasticRequestReadiness.UNAVAILABLE
    )


def test_demotion_protection_config_defaults_baseline_and_validation(monkeypatch):
    kv_manager_mod, _ = _load_kv_cache_manager_module()

    monkeypatch.delenv("ELASTICKV_SINK_PROTECT_PAIRS", raising=False)
    monkeypatch.delenv("ELASTICKV_RECENT_PROTECT_PAIRS", raising=False)
    assert kv_manager_mod._elastic_non_negative_int_from_env(
        "ELASTICKV_SINK_PROTECT_PAIRS",
        kv_manager_mod.DEFAULT_SINK_PROTECT_PAIRS,
    ) == 1
    assert kv_manager_mod._elastic_non_negative_int_from_env(
        "ELASTICKV_RECENT_PROTECT_PAIRS",
        kv_manager_mod.DEFAULT_RECENT_PROTECT_PAIRS,
    ) == 4

    monkeypatch.setenv("ELASTICKV_SINK_PROTECT_PAIRS", "0")
    monkeypatch.setenv("ELASTICKV_RECENT_PROTECT_PAIRS", "0")
    assert kv_manager_mod._elastic_non_negative_int_from_env(
        "ELASTICKV_SINK_PROTECT_PAIRS",
        kv_manager_mod.DEFAULT_SINK_PROTECT_PAIRS,
    ) == 0
    assert kv_manager_mod._elastic_non_negative_int_from_env(
        "ELASTICKV_RECENT_PROTECT_PAIRS",
        kv_manager_mod.DEFAULT_RECENT_PROTECT_PAIRS,
    ) == 0

    monkeypatch.setenv("ELASTICKV_RECENT_PROTECT_PAIRS", "-1")
    with pytest.raises(ValueError, match="non-negative integer"):
        kv_manager_mod._elastic_non_negative_int_from_env(
            "ELASTICKV_RECENT_PROTECT_PAIRS",
            kv_manager_mod.DEFAULT_RECENT_PROTECT_PAIRS,
        )


def test_demotion_protection_normal_boundary_order_and_zero_baseline():
    harness = _make_demotion_protection_harness(num_complete_pairs=20)
    frontier = 20 * 2 * 16

    candidates = harness.manager.collect_hotpath_demotion_candidate_pairs(
        [harness.request_id],
        target_pairs=100,
        request_historical_frontiers={harness.request_id: frontier},
    )
    assert [candidate.pair_id_in_req for candidate in candidates] == list(
        range(1, 16)
    )

    baseline = _make_demotion_protection_harness(
        num_complete_pairs=20,
        sink_protect_pairs=0,
        recent_protect_pairs=0,
    )
    baseline_candidates = (
        baseline.manager.collect_hotpath_demotion_candidate_pairs(
            [baseline.request_id],
            target_pairs=100,
            request_historical_frontiers={baseline.request_id: frontier},
        )
    )
    assert [candidate.pair_id_in_req for candidate in baseline_candidates] == list(
        range(20)
    )


@pytest.mark.parametrize("num_complete_pairs", [1, 3, 5])
def test_demotion_protection_short_request_and_overlap(num_complete_pairs: int):
    harness = _make_demotion_protection_harness(
        num_complete_pairs=num_complete_pairs
    )
    frontier = num_complete_pairs * 2 * 16

    candidates = harness.manager.collect_hotpath_demotion_candidate_pairs(
        [harness.request_id],
        target_pairs=100,
        request_historical_frontiers={harness.request_id: frontier},
    )
    assert candidates == ()


def test_demotion_recent_protection_ages_out_with_frozen_frontier():
    harness = _make_demotion_protection_harness(num_complete_pairs=10)
    pair4 = harness.table.get_pair_by_request_pair_id_in_req(harness.request_id, 4)
    assert pair4 is not None

    assert not harness.manager.is_native_full_pair_demotable(
        pair4.pair_id,
        historical_computed_frontier=9 * 2 * 16 - 1,
    )
    assert harness.manager.is_native_full_pair_demotable(
        pair4.pair_id,
        historical_computed_frontier=9 * 2 * 16,
    )
    assert pair4.keep_full is False


def test_demotion_protection_preserves_existing_eligibility_and_continue():
    harness = _make_demotion_protection_harness(num_complete_pairs=12)
    shared_pair = harness.table.get_pair_by_request_pair_id_in_req(
        harness.request_id, 2
    )
    no_backing_pair = harness.table.get_pair_by_request_pair_id_in_req(
        harness.request_id, 3
    )
    keep_full_pair = harness.table.get_pair_by_request_pair_id_in_req(
        harness.request_id, 4
    )
    assert shared_pair is not None
    assert no_backing_pair is not None
    assert keep_full_pair is not None
    harness.request_blocks[shared_pair.pair_id_in_req * 2].ref_cnt = 2
    harness.table._clear_pair_cpu_backing(no_backing_pair)
    keep_full_pair.keep_full = True

    candidates = harness.manager.collect_hotpath_demotion_candidate_pairs(
        [harness.request_id],
        target_pairs=100,
        request_historical_frontiers={harness.request_id: 12 * 2 * 16},
    )
    assert [candidate.pair_id_in_req for candidate in candidates] == [1, 5, 6, 7]


def test_demotion_protection_revalidation_rejects_protected_candidates():
    harness = _make_demotion_protection_harness(num_complete_pairs=20)
    frontier = 20 * 2 * 16
    sink_candidate = _candidate_for_pair(harness, 0)
    middle_candidate = _candidate_for_pair(harness, 1)
    recent_candidate = _candidate_for_pair(harness, 16)
    frontiers = {harness.request_id: frontier}

    assert (
        harness.manager.classify_hotpath_demotion_candidate_staleness(
            sink_candidate,
            historical_computed_frontier=frontier,
        )
        == "fidelity_protected"
    )
    assert (
        harness.manager.classify_hotpath_demotion_candidate_staleness(
            recent_candidate,
            historical_computed_frontier=frontier,
        )
        == "fidelity_protected"
    )
    assert harness.manager.filter_hotpath_demotion_candidates(
        (sink_candidate, middle_candidate, recent_candidate),
        request_historical_frontiers=frontiers,
    ) == (middle_candidate,)

    with pytest.raises(RuntimeError, match="reason=fidelity_protected"):
        harness.manager.commit_hotpath_native_full_pairs_to_base(
            (sink_candidate,),
            request_historical_frontiers=frontiers,
        )
    sink_pair = harness.table.get_pair_by_id(sink_candidate.pair_id)
    assert sink_pair is not None
    assert (
        sink_pair.representation
        == harness.kv_manager_mod.ElasticBlockRepresentation.NATIVE_FULL
    )
    assert sink_pair.pair_gpu_block_id2 == sink_candidate.pair_gpu_block_id2
    assert harness.manager.block_pool.freed_block_ids == []


def test_demotion_protection_keeps_existing_incomplete_tail_behavior():
    harness = _make_demotion_protection_harness(
        num_complete_pairs=6,
        sink_protect_pairs=0,
        recent_protect_pairs=0,
        include_incomplete_tail=True,
    )
    candidates = harness.manager.collect_hotpath_demotion_candidate_pairs(
        [harness.request_id],
        target_pairs=100,
        request_historical_frontiers={harness.request_id: 7 * 2 * 16},
    )
    assert [candidate.pair_id_in_req for candidate in candidates] == list(range(6))
    incomplete_tail = harness.table.get_pair_by_request_pair_id_in_req(
        harness.request_id, 6
    )
    assert incomplete_tail is not None
    assert not harness.table._pair_is_complete(incomplete_tail.pair_id)
