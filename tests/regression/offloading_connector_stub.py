# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import dataclasses
import enum
import importlib.util
import pathlib
import sys
import types
from types import SimpleNamespace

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

        def debug(self, *args, **kwargs):
            return None

    logger_mod.init_logger = lambda name: _Logger()
    sys.modules["vllm.logger"] = logger_mod


def _install_offloading_connector_stubs():
    for name in (
        "vllm",
        "vllm.attention",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.core",
        "vllm.v1.core.sched",
        "vllm.v1.kv_offload",
        "vllm.v1.kv_offload.worker",
    ):
        _ensure_package(name)

    _install_logger_stub()
    _load_module(
        "vllm.v1.runtime_overhead_profile",
        ROOT / "vllm/v1/runtime_overhead_profile.py",
    )

    attention_layer_mod = types.ModuleType("vllm.attention.layer")
    attention_layer_mod.Attention = object
    sys.modules["vllm.attention.layer"] = attention_layer_mod

    config_mod = types.ModuleType("vllm.config")
    config_mod.VllmConfig = object
    config_mod.get_layers_from_vllm_config = lambda *args, **kwargs: {}
    sys.modules["vllm.config"] = config_mod

    kv_events_mod = types.ModuleType("vllm.distributed.kv_events")
    kv_events_mod.BlockRemoved = object
    kv_events_mod.BlockStored = object
    kv_events_mod.KVCacheEvent = object
    sys.modules["vllm.distributed.kv_events"] = kv_events_mod

    utils_mod = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.utils")
    utils_mod.yield_req_data = lambda scheduler_output: iter(
        scheduler_output.yield_req_data
    )
    sys.modules["vllm.distributed.kv_transfer.kv_connector.utils"] = utils_mod

    kv_v1_mod = sys.modules["vllm.distributed.kv_transfer.kv_connector.v1"]

    class KVConnectorBase_V1:
        def __init__(self, *args, **kwargs):
            self._connector_metadata = None

    class KVConnectorRole(enum.Enum):
        SCHEDULER = "scheduler"
        WORKER = "worker"

    kv_v1_mod.KVConnectorBase_V1 = KVConnectorBase_V1
    kv_v1_mod.KVConnectorRole = KVConnectorRole

    kv_v1_base_mod = types.ModuleType(
        "vllm.distributed.kv_transfer.kv_connector.v1.base"
    )
    kv_v1_base_mod.KVConnectorMetadata = object
    sys.modules[
        "vllm.distributed.kv_transfer.kv_connector.v1.base"
    ] = kv_v1_base_mod

    forward_context_mod = types.ModuleType("vllm.forward_context")
    forward_context_mod.ForwardContext = object
    sys.modules["vllm.forward_context"] = forward_context_mod

    backend_mod = types.ModuleType("vllm.v1.attention.backend")
    backend_mod.AttentionBackend = object
    backend_mod.AttentionMetadata = object
    sys.modules["vllm.v1.attention.backend"] = backend_mod

    kv_cache_manager_mod = types.ModuleType("vllm.v1.core.kv_cache_manager")
    kv_cache_manager_mod.KVCacheBlocks = object
    sys.modules["vllm.v1.core.kv_cache_manager"] = kv_cache_manager_mod

    kv_cache_utils_mod = types.ModuleType("vllm.v1.core.kv_cache_utils")
    kv_cache_utils_mod.BlockHash = str
    sys.modules["vllm.v1.core.kv_cache_utils"] = kv_cache_utils_mod

    sched_output_mod = types.ModuleType("vllm.v1.core.sched.output")
    sched_output_mod.ElasticKVRestoreTaskIntent = object
    sched_output_mod.SchedulerOutput = object
    sys.modules["vllm.v1.core.sched.output"] = sched_output_mod

    kv_interface_mod = types.ModuleType("vllm.v1.kv_cache_interface")
    kv_interface_mod.KVCacheConfig = object
    sys.modules["vllm.v1.kv_cache_interface"] = kv_interface_mod

    abstract_mod = types.ModuleType("vllm.v1.kv_offload.abstract")

    @dataclasses.dataclass
    class PrepareStoreOutput:
        block_hashes_to_store: list[str]
        store_spec: object
        block_hashes_evicted: list[str]

    class OffloadingManager:
        pass

    abstract_mod.OffloadingManager = OffloadingManager
    abstract_mod.PrepareStoreOutput = PrepareStoreOutput
    sys.modules["vllm.v1.kv_offload.abstract"] = abstract_mod

    cpu_backing_mod = types.ModuleType("vllm.v1.kv_offload.elastic_cpu_backing")

    @dataclasses.dataclass
    class ElasticKVBackupCompletedEvent:
        request_id: str
        logical_block_id_in_req: int
        native_block_id: int
        cpu_block_id: int
        cpu_block_sub_index: int
        logical_content_hash: str | None = None
        offloaded_block_hash: str | None = None
        source: str = "backup"
        operation_id: int | None = None

    @dataclasses.dataclass
    class ElasticKVBackupTarget:
        request_id: str
        logical_block_id_in_req: int
        native_block_id: int
        cpu_block_id: int
        cpu_block_sub_index: int
        logical_content_hash: str | None = None
        offloaded_block_hash: str | None = None
        operation_id: int | None = None

    @dataclasses.dataclass
    class ElasticKVReloadTarget:
        request_id: str
        logical_block_id_in_req: int
        native_block_id: int
        cpu_block_id: int
        cpu_block_sub_index: int
        logical_content_hash: str
        offloaded_block_hash: str
        operation_id: int | None = None

    @dataclasses.dataclass
    class ElasticKVCPUBackingInvalidatedEvent:
        offloaded_block_hash: str

    cpu_backing_mod.ELASTIC_BACKING_SOURCE_RELOAD = "reload"
    cpu_backing_mod.ElasticKVBackupCompletedEvent = ElasticKVBackupCompletedEvent
    cpu_backing_mod.ElasticKVBackupTarget = ElasticKVBackupTarget
    cpu_backing_mod.ElasticKVReloadTarget = ElasticKVReloadTarget
    cpu_backing_mod.ElasticKVCPUBackingInvalidatedEvent = (
        ElasticKVCPUBackingInvalidatedEvent
    )
    sys.modules["vllm.v1.kv_offload.elastic_cpu_backing"] = cpu_backing_mod

    restore_mod = types.ModuleType("vllm.v1.kv_offload.elastic_restore")

    @dataclasses.dataclass
    class ElasticKVRestoreCompletedEvent:
        request_id: str
        pair_id: int
        target_gpu_block_id1: int
        target_gpu_block_id2: int
        success: bool
        error_message: str | None = None
        operation_id: int | None = None

    @dataclasses.dataclass
    class ElasticKVRestoreTarget:
        request_id: str
        pair_id: int
        pair_id_in_req: int
        pair_cpu_block_id1: int
        pair_cpu_block_sub_index1: int
        pair_cpu_block_id2: int
        pair_cpu_block_sub_index2: int
        target_gpu_block_id1: int
        target_gpu_block_id2: int
        operation_id: int | None = None

    restore_mod.ELASTIC_RESTORE_MISSING_BACKING = "restore_missing_cpu_backing"
    restore_mod.ElasticKVRestoreCompletedEvent = ElasticKVRestoreCompletedEvent
    restore_mod.ElasticKVRestoreTarget = ElasticKVRestoreTarget
    sys.modules["vllm.v1.kv_offload.elastic_restore"] = restore_mod

    factory_mod = types.ModuleType("vllm.v1.kv_offload.factory")
    factory_mod.OffloadingSpecFactory = SimpleNamespace(create_spec=lambda *a, **k: None)
    sys.modules["vllm.v1.kv_offload.factory"] = factory_mod

    mediums_mod = types.ModuleType("vllm.v1.kv_offload.mediums")

    @dataclasses.dataclass
    class CPUBlockSubIndicesLoadStoreSpec:
        block_ids: list[int]
        block_sub_indices: list[int]

        @staticmethod
        def medium() -> str:
            return "cpu-subidx"

    @dataclasses.dataclass
    class CPULoadStoreSpec:
        block_ids: list[int]

        @staticmethod
        def medium() -> str:
            return "cpu"

    @dataclasses.dataclass
    class GPULoadStoreSpec:
        block_ids: list[int]

        @staticmethod
        def medium() -> str:
            return "gpu"

    mediums_mod.CPUBlockSubIndicesLoadStoreSpec = CPUBlockSubIndicesLoadStoreSpec
    mediums_mod.CPULoadStoreSpec = CPULoadStoreSpec
    mediums_mod.GPULoadStoreSpec = GPULoadStoreSpec
    sys.modules["vllm.v1.kv_offload.mediums"] = mediums_mod

    spec_mod = types.ModuleType("vllm.v1.kv_offload.spec")
    spec_mod.OffloadingSpec = object
    sys.modules["vllm.v1.kv_offload.spec"] = spec_mod

    worker_mod = types.ModuleType("vllm.v1.kv_offload.worker.worker")

    class OffloadingWorker:
        def __init__(self):
            self.submissions: list[tuple[int, object]] = []

        def register_handler(self, *args, **kwargs):
            return None

        def transfer_async(self, job_id: int, spec):
            self.submissions.append((job_id, spec))
            return True

        def get_finished(self):
            return []

        def wait(self, job_ids):
            return None

    worker_mod.OffloadingWorker = OffloadingWorker
    worker_mod.TransferSpec = tuple
    sys.modules["vllm.v1.kv_offload.worker.worker"] = worker_mod

    outputs_mod = types.ModuleType("vllm.v1.outputs")
    outputs_mod.KVConnectorOutput = object
    sys.modules["vllm.v1.outputs"] = outputs_mod

    request_mod = types.ModuleType("vllm.v1.request")
    request_mod.Request = object
    sys.modules["vllm.v1.request"] = request_mod

    return _load_module(
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector_test",
        ROOT / "vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py",
    )


class _FakeManager:
    def __init__(self, prepare_store_output):
        self.prepare_store_output = prepare_store_output
        self.touch_calls: list[list[str]] = []
        self.prepare_store_calls: list[list[str]] = []
        self.completed_store_calls: list[tuple[set[str], bool]] = []

    def touch(self, block_hashes):
        self.touch_calls.append(list(block_hashes))

    def prepare_store(self, block_hashes):
        block_hashes = list(block_hashes)
        self.prepare_store_calls.append(block_hashes)
        return self.prepare_store_output

    def complete_store(self, block_hashes, success: bool = True):
        self.completed_store_calls.append((set(block_hashes), success))

    def take_events(self):
        return ()


def _make_spec(
    manager,
    *,
    gpu_block_size: int = 1,
    offloaded_block_size: int = 1,
    world_size: int = 1,
    tensor_parallel_size: int | None = None,
):
    return SimpleNamespace(
        gpu_block_size=gpu_block_size,
        offloaded_block_size=offloaded_block_size,
        get_manager=lambda: manager,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(
                world_size=world_size,
                tensor_parallel_size=(
                    world_size
                    if tensor_parallel_size is None
                    else tensor_parallel_size
                ),
            ),
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
    )


def test_get_reqs_to_store_touches_only_new_block_hashes():
    module = _install_offloading_connector_stubs()
    prepare_store_output_cls = sys.modules[
        "vllm.v1.kv_offload.abstract"
    ].PrepareStoreOutput
    store_spec = module.GPULoadStoreSpec([700])
    manager = _FakeManager(
        prepare_store_output_cls(
            block_hashes_to_store=["h3"],
            store_spec=store_spec,
            block_hashes_evicted=[],
        )
    )
    scheduler = module.OffloadingConnectorScheduler(_make_spec(manager))
    req = SimpleNamespace(
        request_id="req-1",
        num_computed_tokens=3,
        block_hashes=["h0", "h1", "h2", "h3"],
    )
    scheduler._requests["req-1"] = req
    scheduler._request_block_ids["req-1"] = [100, 101, 102]
    scheduler._next_stored_block_idx["req-1"] = 3

    scheduler_output = SimpleNamespace(
        yield_req_data=[("req-1", [[103]], False)],
        num_scheduled_tokens={"req-1": 1},
    )

    reqs_to_store, backup_targets, invalidations = scheduler._get_reqs_to_store(
        scheduler_output
    )

    assert manager.prepare_store_calls == [["h3"]]
    assert manager.touch_calls == [["h3"]]
    assert reqs_to_store["req-1"][0].block_ids == [103]
    assert reqs_to_store["req-1"][1].block_ids == [700]
    assert [target.native_block_id for target in backup_targets["req-1"]] == [103]
    assert backup_targets["req-1"][0].operation_id is None
    assert invalidations == []


def test_distributed_backup_and_reload_operations_use_scheduler_ids():
    module = _install_offloading_connector_stubs()
    prepare_store_output_cls = sys.modules[
        "vllm.v1.kv_offload.abstract"
    ].PrepareStoreOutput
    manager = _FakeManager(
        prepare_store_output_cls(
            block_hashes_to_store=["h0"],
            store_spec=module.CPULoadStoreSpec([700]),
            block_hashes_evicted=[],
        )
    )
    scheduler = module.OffloadingConnectorScheduler(
        _make_spec(manager, world_size=4)
    )
    request = SimpleNamespace(
        request_id="req-store",
        num_computed_tokens=0,
        block_hashes=["h0"],
    )
    scheduler._requests[request.request_id] = request
    scheduler._request_block_ids[request.request_id] = []

    _, backup_targets, _ = scheduler._get_reqs_to_store(
        SimpleNamespace(
            yield_req_data=[("req-store", [[100]], False)],
            num_scheduled_tokens={"req-store": 1},
        )
    )
    backup_target = backup_targets["req-store"][0]
    assert backup_target.operation_id == 0

    worker = module.OffloadingConnectorWorker(
        _make_spec(manager=None, world_size=4)
    )
    worker._complete_elastic_backup_job(
        module.OffloadingJob(
            req_id="req-store",
            store=True,
            elastic_backup_targets=(backup_target,),
        )
    )
    assert worker.get_elastic_backup_events()[0].operation_id == 0

    class _LoadManager(_FakeManager):
        def prepare_load(self, block_hashes):
            return module.CPULoadStoreSpec([701])

    reload_scheduler = module.OffloadingConnectorScheduler(
        _make_spec(
            _LoadManager(None),
            gpu_block_size=1,
            offloaded_block_size=2,
            world_size=4,
        )
    )
    reload_targets = reload_scheduler.update_state_after_alloc(
        SimpleNamespace(
            request_id="req-reload",
            num_tokens=2,
            num_computed_tokens=0,
            block_hashes=["l0", "l1"],
        ),
        SimpleNamespace(
            get_block_ids=lambda: ([501, 502],),
            blocks=(
                [SimpleNamespace(block_hash=None), SimpleNamespace(block_hash=None)],
            ),
        ),
        num_external_tokens=2,
    )
    assert [target.operation_id for target in reload_targets] == [0, 1]


def test_distributed_operation_ids_are_replica_local():
    module = _install_offloading_connector_stubs()
    manager_a = object()
    manager_b = object()
    replica_a = module.OffloadingConnectorScheduler(
        _make_spec(manager=manager_a, world_size=4)
    )
    replica_b = module.OffloadingConnectorScheduler(
        _make_spec(manager=manager_b, world_size=4)
    )

    assert replica_a.manager is manager_a
    assert replica_b.manager is manager_b
    assert replica_a.manager is not replica_b.manager
    assert replica_a._new_elastic_operation_id() == 0
    assert replica_b._new_elastic_operation_id() == 0
    assert replica_a._new_elastic_operation_id() == 1
    assert replica_b._new_elastic_operation_id() == 1


def test_tp1_does_not_use_dp_expanded_count_for_distributed_operations():
    module = _install_offloading_connector_stubs()
    scheduler = module.OffloadingConnectorScheduler(
        _make_spec(manager=object(), world_size=2, tensor_parallel_size=1)
    )

    assert scheduler._elastic_distributed_completion is False
    assert scheduler._new_elastic_operation_id() is None


class _RestoreLifetimeManager(_FakeManager):
    def __init__(self):
        super().__init__(None)
        self.cpu_ids_by_hash = {"store-hash": 700}
        self.prepare_load_calls: list[tuple[str, ...]] = []
        self.complete_load_calls: list[tuple[str, ...]] = []
        self.lifetime_calls: list[tuple[str, tuple[str, ...]]] = []

    def complete_store(self, block_hashes, success: bool = True):
        block_hashes = tuple(block_hashes)
        self.lifetime_calls.append(("complete_store", block_hashes))
        super().complete_store(block_hashes, success)

    def prepare_load(self, block_hashes):
        block_hashes = tuple(block_hashes)
        self.prepare_load_calls.append(block_hashes)
        self.lifetime_calls.append(("prepare_load", block_hashes))
        mediums = sys.modules["vllm.v1.kv_offload.mediums"]
        return mediums.CPULoadStoreSpec(
            [self.cpu_ids_by_hash[block_hash] for block_hash in block_hashes]
        )

    def prepare_load_if_present(self, block_hashes):
        block_hashes = tuple(block_hashes)
        if any(
            block_hash not in self.cpu_ids_by_hash for block_hash in block_hashes
        ):
            self.lifetime_calls.append(("prepare_load_missing", block_hashes))
            return None
        return self.prepare_load(block_hashes)

    def complete_load(self, block_hashes):
        block_hashes = tuple(block_hashes)
        self.complete_load_calls.append(block_hashes)
        self.lifetime_calls.append(("complete_load", block_hashes))


def _restore_task(operation_id: int | None):
    return SimpleNamespace(
        request_id="req-restore",
        pair_id=7,
        pair_id_in_req=3,
        pair_cpu_block_id1=700,
        pair_cpu_block_sub_index1=0,
        pair_cpu_block_id2=700,
        pair_cpu_block_sub_index2=1,
        pair_cpu_store_hash1="store-hash",
        pair_cpu_store_hash2="store-hash",
        target_gpu_block_id1=101,
        target_gpu_block_id2=102,
        operation_id=operation_id,
    )


def _build_restore_metadata(scheduler, task):
    return scheduler.build_connector_meta(
        SimpleNamespace(
            yield_req_data=[],
            num_scheduled_tokens={},
            elastic_restore_tasks=[task],
            preempted_req_ids=set(),
        )
    )


def _connector_output(*, restore_events=None):
    return SimpleNamespace(
        finished_sending=None,
        finished_recving=None,
        elastic_restore_completed_events=restore_events or [],
    )


def test_restore_source_lifetime_is_pinned_until_exact_terminal_operation():
    module = _install_offloading_connector_stubs()
    manager = _RestoreLifetimeManager()
    scheduler = module.OffloadingConnectorScheduler(
        _make_spec(manager, world_size=4)
    )
    scheduler._reqs_being_stored["req-restore"].add("store-hash")

    metadata = _build_restore_metadata(scheduler, _restore_task(100))
    key100 = ("req-restore", 7, 100)
    assert metadata.elastic_restore_tasks[0].operation_id == 100
    assert manager.completed_store_calls == [({"store-hash"}, True)]
    assert manager.prepare_load_calls == [("store-hash",)]
    assert manager.lifetime_calls[:2] == [
        ("complete_store", ("store-hash",)),
        ("prepare_load", ("store-hash",)),
    ]
    # Retain the empty request entry so native request-level finished_sending
    # still owns its existing delayed-free handshake.
    assert "req-restore" in scheduler._reqs_being_stored
    assert scheduler._reqs_being_stored["req-restore"] == set()
    assert scheduler._elastic_restore_load_hashes[key100] == ("store-hash",)
    assert manager.complete_load_calls == []

    # No logical event (including the TP quorum waiting interval) leaves the
    # source pinned. A stale operation cannot release it either.
    scheduler.update_connector_output(_connector_output())
    scheduler.update_connector_output(
        _connector_output(
            restore_events=[
                module.ElasticKVRestoreCompletedEvent(
                    request_id="req-restore",
                    pair_id=7,
                    target_gpu_block_id1=91,
                    target_gpu_block_id2=92,
                    success=False,
                    operation_id=99,
                )
            ]
        )
    )
    assert scheduler._elastic_restore_load_hashes[key100] == ("store-hash",)
    assert manager.complete_load_calls == []

    success = module.ElasticKVRestoreCompletedEvent(
        request_id="req-restore",
        pair_id=7,
        target_gpu_block_id1=101,
        target_gpu_block_id2=102,
        success=True,
        operation_id=100,
    )
    scheduler.update_connector_output(
        _connector_output(restore_events=[success])
    )
    assert key100 not in scheduler._elastic_restore_load_hashes
    assert manager.complete_load_calls == [("store-hash",)]

    # A duplicate terminal event is idempotent at the ownership layer.
    scheduler.update_connector_output(
        _connector_output(restore_events=[success])
    )
    assert manager.complete_load_calls == [("store-hash",)]

    _build_restore_metadata(scheduler, _restore_task(101))
    key101 = ("req-restore", 7, 101)
    failure = module.ElasticKVRestoreCompletedEvent(
        request_id="req-restore",
        pair_id=7,
        target_gpu_block_id1=101,
        target_gpu_block_id2=102,
        success=False,
        error_message="rank failed",
        operation_id=101,
    )
    scheduler.update_connector_output(
        _connector_output(restore_events=[failure])
    )
    assert key101 not in scheduler._elastic_restore_load_hashes
    assert manager.complete_load_calls == [
        ("store-hash",),
        ("store-hash",),
    ]

    # Retry has a distinct pin. A late completion from operation 101 cannot
    # release operation 102's source ownership.
    _build_restore_metadata(scheduler, _restore_task(102))
    key102 = ("req-restore", 7, 102)
    scheduler.update_connector_output(
        _connector_output(restore_events=[failure])
    )
    assert scheduler._elastic_restore_load_hashes[key102] == ("store-hash",)
    assert len(manager.complete_load_calls) == 2
    operation102 = dataclasses.replace(failure, operation_id=102)
    scheduler.update_connector_output(
        _connector_output(restore_events=[operation102])
    )
    assert scheduler._elastic_restore_load_hashes == {}
    assert len(manager.complete_load_calls) == 3


def test_tp1_restore_source_lifetime_uses_native_pin_without_quorum():
    module = _install_offloading_connector_stubs()
    manager = _RestoreLifetimeManager()
    scheduler = module.OffloadingConnectorScheduler(_make_spec(manager))

    metadata = _build_restore_metadata(scheduler, _restore_task(None))
    assert metadata.elastic_restore_tasks[0].operation_id is None
    assert scheduler._elastic_restore_load_hashes[
        ("req-restore", 7, None)
    ] == ("store-hash",)

    scheduler.update_connector_output(
        _connector_output(
            restore_events=[
                module.ElasticKVRestoreCompletedEvent(
                    request_id="req-restore",
                    pair_id=7,
                    target_gpu_block_id1=101,
                    target_gpu_block_id2=102,
                    success=True,
                    operation_id=None,
                )
            ]
        )
    )
    assert scheduler._elastic_restore_load_hashes == {}
    assert manager.complete_load_calls == [("store-hash",)]


def test_get_reqs_to_store_still_touches_new_hashes_when_store_is_deduped():
    module = _install_offloading_connector_stubs()
    prepare_store_output_cls = sys.modules[
        "vllm.v1.kv_offload.abstract"
    ].PrepareStoreOutput
    store_spec = module.GPULoadStoreSpec([])
    manager = _FakeManager(
        prepare_store_output_cls(
            block_hashes_to_store=[],
            store_spec=store_spec,
            block_hashes_evicted=[],
        )
    )
    scheduler = module.OffloadingConnectorScheduler(_make_spec(manager))
    req = SimpleNamespace(
        request_id="req-1",
        num_computed_tokens=3,
        block_hashes=["h0", "h1", "h2", "h3"],
    )
    scheduler._requests["req-1"] = req
    scheduler._request_block_ids["req-1"] = [100, 101, 102]
    scheduler._next_stored_block_idx["req-1"] = 3

    scheduler_output = SimpleNamespace(
        yield_req_data=[("req-1", [[103]], False)],
        num_scheduled_tokens={"req-1": 1},
    )

    reqs_to_store, backup_targets, invalidations = scheduler._get_reqs_to_store(
        scheduler_output
    )

    assert manager.prepare_store_calls == [["h3"]]
    assert manager.touch_calls == [["h3"]]
    assert reqs_to_store == {}
    assert backup_targets == {}
    assert invalidations == []


def test_native_reload_carries_provenance_and_does_not_schedule_fresh_store():
    module = _install_offloading_connector_stubs()

    class _LoadManager(_FakeManager):
        def __init__(self):
            super().__init__(None)
            self.prepare_load_calls: list[list[str]] = []

        def prepare_load(self, block_hashes):
            block_hashes = list(block_hashes)
            self.prepare_load_calls.append(block_hashes)
            return module.CPULoadStoreSpec([700])

    manager = _LoadManager()
    scheduler = module.OffloadingConnectorScheduler(
        _make_spec(manager, gpu_block_size=1, offloaded_block_size=2)
    )
    request = SimpleNamespace(
        request_id="req-reload",
        num_tokens=2,
        num_computed_tokens=0,
        block_hashes=["logical-0", "logical-1"],
    )
    blocks = SimpleNamespace(
        get_block_ids=lambda: ([501, 502],),
        blocks=([SimpleNamespace(block_hash=None), SimpleNamespace(block_hash=None)],),
    )

    reload_targets = scheduler.update_state_after_alloc(
        request, blocks, num_external_tokens=2
    )

    assert manager.prepare_load_calls == [["logical-1"]]
    assert [
        (
            target.logical_block_id_in_req,
            target.native_block_id,
            target.cpu_block_id,
            target.logical_content_hash,
            target.offloaded_block_hash,
        )
        for target in reload_targets
    ] == [
        (0, 501, 700, "logical-0", "logical-1"),
        (1, 502, 700, "logical-1", "logical-1"),
    ]
    assert all(target.operation_id is None for target in reload_targets)

    metadata = scheduler.build_connector_meta(
        SimpleNamespace(
            yield_req_data=[("req-reload", [[501, 502]], False)],
            num_scheduled_tokens={"req-reload": 0},
            elastic_restore_tasks=[],
            preempted_req_ids=set(),
        )
    )
    assert manager.prepare_store_calls == []
    assert metadata.reqs_to_store == {}
    assert metadata.elastic_reload_targets["req-reload"] == list(reload_targets)

    worker = module.OffloadingConnectorWorker(_make_spec(manager=None))
    worker.start_kv_transfers(metadata)
    load_job_id, _ = worker.worker.submissions[0]
    worker.worker.get_finished = lambda: [(load_job_id, True)]
    assert worker.get_finished(set()) == (set(), {"req-reload"})
    events = worker.get_elastic_backup_events()
    assert [event.source for event in events] == ["reload", "reload"]
    assert [event.native_block_id for event in events] == [501, 502]


def test_native_cpu_store_eviction_emits_backing_invalidation():
    module = _install_offloading_connector_stubs()
    prepare_store_output_cls = sys.modules[
        "vllm.v1.kv_offload.abstract"
    ].PrepareStoreOutput
    manager = _FakeManager(
        prepare_store_output_cls(
            block_hashes_to_store=["new-store-hash"],
            store_spec=module.CPULoadStoreSpec([700]),
            block_hashes_evicted=["evicted-store-hash"],
        )
    )
    scheduler = module.OffloadingConnectorScheduler(_make_spec(manager))
    request = SimpleNamespace(
        request_id="req-evict",
        num_computed_tokens=0,
        block_hashes=["new-store-hash"],
    )
    scheduler._requests[request.request_id] = request
    scheduler._request_block_ids[request.request_id] = []

    metadata = scheduler.build_connector_meta(
        SimpleNamespace(
            yield_req_data=[("req-evict", [[100]], False)],
            num_scheduled_tokens={"req-evict": 1},
            elastic_restore_tasks=[],
            preempted_req_ids=set(),
        )
    )

    assert metadata.elastic_backing_invalidations == [
        module.ElasticKVCPUBackingInvalidatedEvent("evicted-store-hash")
    ]
    worker = module.OffloadingConnectorWorker(_make_spec(manager=None))
    worker.start_kv_transfers(metadata)
    assert worker.get_elastic_backup_events() == (
        metadata.elastic_backing_invalidations
    )


def test_hotpath_timing_fields_track_lookup_and_plan(monkeypatch):
    monkeypatch.setenv("ELASTICKV_HOTPATH_TIMING_DEBUG", "1")
    module = _install_offloading_connector_stubs()
    prepare_store_output_cls = sys.modules[
        "vllm.v1.kv_offload.abstract"
    ].PrepareStoreOutput
    store_spec = module.GPULoadStoreSpec([700])
    manager = _FakeManager(
        prepare_store_output_cls(
            block_hashes_to_store=["h3"],
            store_spec=store_spec,
            block_hashes_evicted=[],
        )
    )
    manager.lookup = lambda block_hashes: 1
    scheduler = module.OffloadingConnectorScheduler(_make_spec(manager))

    request = SimpleNamespace(
        request_id="req-load",
        num_tokens=4,
        num_preemptions=1,
        block_hashes=["h0", "h1", "h2", "h3"],
    )
    ext_tokens, load_async = scheduler.get_num_new_matched_tokens(request, 0)
    assert (ext_tokens, load_async) == (1, True)

    req = SimpleNamespace(
        request_id="req-store",
        num_computed_tokens=3,
        block_hashes=["h0", "h1", "h2", "h3"],
    )
    scheduler._requests["req-store"] = req
    scheduler._request_block_ids["req-store"] = [100, 101, 102]
    scheduler._next_stored_block_idx["req-store"] = 3
    scheduler_output = SimpleNamespace(
        yield_req_data=[("req-store", [[103]], False)],
        num_scheduled_tokens={"req-store": 1},
        elastic_restore_tasks=[],
        preempted_req_ids=set(),
    )
    scheduler.build_connector_meta(scheduler_output)

    fields = scheduler.get_hotpath_timing_fields()
    assert fields["ordinary_load_lookup_calls"] == 1
    assert fields["backup_store_plan_calls"] == 1
    assert fields["connector_meta_build_calls"] == 1


@dataclasses.dataclass
class _FakeMediumSpec:
    label: str

    @staticmethod
    def medium() -> str:
        return "fake"


def test_start_kv_transfers_prioritizes_restore_before_deferred_store(
    monkeypatch,
):
    monkeypatch.setenv("BACKUP_RESTORE_DEBUG", "1")
    module = _install_offloading_connector_stubs()
    worker = module.OffloadingConnectorWorker(_make_spec(manager=None))

    restore_target = module.ElasticKVRestoreTarget(
        request_id="req-restore",
        pair_id=7,
        pair_id_in_req=3,
        pair_cpu_block_id1=11,
        pair_cpu_block_sub_index1=0,
        pair_cpu_block_id2=12,
        pair_cpu_block_sub_index2=1,
        target_gpu_block_id1=101,
        target_gpu_block_id2=102,
    )
    load_spec = (_FakeMediumSpec("cpu-load"), _FakeMediumSpec("gpu-load"))
    deferred_store_spec = (_FakeMediumSpec("gpu-store"), _FakeMediumSpec("cpu-store"))
    worker.prepare_store_kv(
        module.OffloadingConnectorMetadata(
            reqs_to_load={},
            reqs_to_store={"req-store": deferred_store_spec},
            elastic_backup_targets={},
            elastic_restore_tasks=[],
        )
    )

    metadata = module.OffloadingConnectorMetadata(
        reqs_to_load={"req-load": load_spec},
        reqs_to_store={},
        elastic_backup_targets={},
        elastic_restore_tasks=[restore_target],
    )

    worker.start_kv_transfers(metadata)

    submitted = worker.worker.submissions
    assert len(submitted) == 3
    restore_job_id, restore_spec = submitted[0]
    load_job_id, load_job_spec = submitted[1]
    store_job_id, store_job_spec = submitted[2]

    assert worker._jobs[restore_job_id].elastic_restore_targets == (restore_target,)
    assert restore_spec[0].block_ids == [11, 12]
    assert restore_spec[0].block_sub_indices == [0, 1]
    assert restore_spec[1].block_ids == [101, 102]
    assert worker._jobs[load_job_id].req_id == "req-load"
    assert load_job_spec == load_spec
    assert worker._jobs[store_job_id].req_id == "req-store"
    assert store_job_spec == deferred_store_spec
    assert worker._unsubmitted_store_jobs == []
    assert worker.get_transfer_debug_snapshot() == {
        "deferred_store_submitted_before_restore_count": 0,
        "restore_prioritized_steps": 1,
        "deferred_store_limited_steps": 0,
        "elastic_restore_tasks_total": 1,
        "elastic_restore_jobs_submitted": 1,
        "elastic_restore_blocks_submitted": 2,
        "elastic_restore_avg_blocks_per_job": 2.0,
        "elastic_restore_max_blocks_per_job": 2,
        "elastic_restore_completion_events_total": 0,
        "elastic_restore_batched_jobs_completed": 0,
        "elastic_restore_batched_jobs_failed": 0,
    }


def test_start_kv_transfers_batches_multiple_restore_pairs_into_one_job(
    monkeypatch,
):
    monkeypatch.setenv("BACKUP_RESTORE_DEBUG", "1")
    module = _install_offloading_connector_stubs()
    worker = module.OffloadingConnectorWorker(_make_spec(manager=None))

    restore_targets = [
        module.ElasticKVRestoreTarget(
            request_id="req-a",
            pair_id=1,
            pair_id_in_req=0,
            pair_cpu_block_id1=10,
            pair_cpu_block_sub_index1=0,
            pair_cpu_block_id2=11,
            pair_cpu_block_sub_index2=1,
            target_gpu_block_id1=100,
            target_gpu_block_id2=101,
        ),
        module.ElasticKVRestoreTarget(
            request_id="req-b",
            pair_id=2,
            pair_id_in_req=1,
            pair_cpu_block_id1=20,
            pair_cpu_block_sub_index1=0,
            pair_cpu_block_id2=21,
            pair_cpu_block_sub_index2=1,
            target_gpu_block_id1=200,
            target_gpu_block_id2=201,
        ),
    ]

    worker.start_kv_transfers(
        module.OffloadingConnectorMetadata(
            reqs_to_load={},
            reqs_to_store={},
            elastic_backup_targets={},
            elastic_restore_tasks=restore_targets,
        )
    )

    submitted = worker.worker.submissions
    assert len(submitted) == 1
    restore_job_id, restore_spec = submitted[0]
    assert worker._jobs[restore_job_id].elastic_restore_targets == tuple(
        restore_targets
    )
    assert restore_spec[0].block_ids == [10, 11, 20, 21]
    assert restore_spec[0].block_sub_indices == [0, 1, 0, 1]
    assert restore_spec[1].block_ids == [100, 101, 200, 201]
    assert worker.get_transfer_debug_snapshot() == {
        "deferred_store_submitted_before_restore_count": 0,
        "restore_prioritized_steps": 0,
        "deferred_store_limited_steps": 0,
        "elastic_restore_tasks_total": 2,
        "elastic_restore_jobs_submitted": 1,
        "elastic_restore_blocks_submitted": 4,
        "elastic_restore_avg_blocks_per_job": 4.0,
        "elastic_restore_max_blocks_per_job": 4,
        "elastic_restore_completion_events_total": 0,
        "elastic_restore_batched_jobs_completed": 0,
        "elastic_restore_batched_jobs_failed": 0,
    }


def test_start_kv_transfers_chunks_large_restore_batches(monkeypatch):
    monkeypatch.setenv("BACKUP_RESTORE_DEBUG", "1")
    module = _install_offloading_connector_stubs()
    worker = module.OffloadingConnectorWorker(_make_spec(manager=None))
    worker.MAX_RESTORE_BLOCKS_PER_JOB = 4

    restore_targets = [
        module.ElasticKVRestoreTarget(
            request_id=f"req-{idx}",
            pair_id=idx,
            pair_id_in_req=idx,
            pair_cpu_block_id1=idx * 10,
            pair_cpu_block_sub_index1=0,
            pair_cpu_block_id2=idx * 10 + 1,
            pair_cpu_block_sub_index2=1,
            target_gpu_block_id1=idx * 100,
            target_gpu_block_id2=idx * 100 + 1,
        )
        for idx in range(3)
    ]

    worker.start_kv_transfers(
        module.OffloadingConnectorMetadata(
            reqs_to_load={},
            reqs_to_store={},
            elastic_backup_targets={},
            elastic_restore_tasks=restore_targets,
        )
    )

    submitted = worker.worker.submissions
    assert len(submitted) == 2
    assert submitted[0][1][0].block_ids == [0, 1, 10, 11]
    assert submitted[0][1][1].block_ids == [0, 1, 100, 101]
    assert submitted[1][1][0].block_ids == [20, 21]
    assert submitted[1][1][1].block_ids == [200, 201]
    assert worker.get_transfer_debug_snapshot() == {
        "deferred_store_submitted_before_restore_count": 0,
        "restore_prioritized_steps": 0,
        "deferred_store_limited_steps": 0,
        "elastic_restore_tasks_total": 3,
        "elastic_restore_jobs_submitted": 2,
        "elastic_restore_blocks_submitted": 6,
        "elastic_restore_avg_blocks_per_job": 3.0,
        "elastic_restore_max_blocks_per_job": 4,
        "elastic_restore_completion_events_total": 0,
        "elastic_restore_batched_jobs_completed": 0,
        "elastic_restore_batched_jobs_failed": 0,
    }


def test_get_finished_fanouts_batched_restore_completion_events(monkeypatch):
    monkeypatch.setenv("BACKUP_RESTORE_DEBUG", "1")
    module = _install_offloading_connector_stubs()
    worker = module.OffloadingConnectorWorker(_make_spec(manager=None))

    restore_targets = [
        module.ElasticKVRestoreTarget(
            request_id="req-a",
            pair_id=1,
            pair_id_in_req=0,
            pair_cpu_block_id1=10,
            pair_cpu_block_sub_index1=0,
            pair_cpu_block_id2=11,
            pair_cpu_block_sub_index2=1,
            target_gpu_block_id1=100,
            target_gpu_block_id2=101,
        ),
        module.ElasticKVRestoreTarget(
            request_id="req-b",
            pair_id=2,
            pair_id_in_req=1,
            pair_cpu_block_id1=20,
            pair_cpu_block_sub_index1=0,
            pair_cpu_block_id2=21,
            pair_cpu_block_sub_index2=1,
            target_gpu_block_id1=200,
            target_gpu_block_id2=201,
        ),
    ]

    worker.start_kv_transfers(
        module.OffloadingConnectorMetadata(
            reqs_to_load={},
            reqs_to_store={},
            elastic_backup_targets={},
            elastic_restore_tasks=restore_targets,
        )
    )

    restore_job_id, _ = worker.worker.submissions[0]
    worker.worker.get_finished = lambda: [(restore_job_id, True)]

    finished_sending, finished_recving = worker.get_finished(set())
    events = worker.get_elastic_restore_events()

    assert finished_sending == set()
    assert finished_recving == set()
    assert [
        (event.request_id, event.pair_id, event.success, event.error_message)
        for event in events
    ] == [
        ("req-a", 1, True, None),
        ("req-b", 2, True, None),
    ]
    assert worker.get_transfer_debug_snapshot() == {
        "deferred_store_submitted_before_restore_count": 0,
        "restore_prioritized_steps": 0,
        "deferred_store_limited_steps": 0,
        "elastic_restore_tasks_total": 2,
        "elastic_restore_jobs_submitted": 1,
        "elastic_restore_blocks_submitted": 4,
        "elastic_restore_avg_blocks_per_job": 4.0,
        "elastic_restore_max_blocks_per_job": 4,
        "elastic_restore_completion_events_total": 2,
        "elastic_restore_batched_jobs_completed": 1,
        "elastic_restore_batched_jobs_failed": 0,
    }


def test_restore_debug_counters_are_disabled_by_default(monkeypatch):
    monkeypatch.delenv("BACKUP_RESTORE_DEBUG", raising=False)
    module = _install_offloading_connector_stubs()
    worker = module.OffloadingConnectorWorker(_make_spec(manager=None))

    restore_target = module.ElasticKVRestoreTarget(
        request_id="req-a",
        pair_id=1,
        pair_id_in_req=0,
        pair_cpu_block_id1=10,
        pair_cpu_block_sub_index1=0,
        pair_cpu_block_id2=11,
        pair_cpu_block_sub_index2=1,
        target_gpu_block_id1=100,
        target_gpu_block_id2=101,
        operation_id=300,
    )

    worker.start_kv_transfers(
        module.OffloadingConnectorMetadata(
            reqs_to_load={},
            reqs_to_store={},
            elastic_backup_targets={},
            elastic_restore_tasks=[restore_target],
        )
    )
    restore_job_id, _ = worker.worker.submissions[0]
    worker.worker.get_finished = lambda: [(restore_job_id, True)]
    worker.get_finished(set())

    assert worker.backup_restore_debug_enabled() is False
    assert worker.get_transfer_debug_snapshot() is None
    assert worker._elastic_restore_tasks_total == 0
    assert worker._elastic_restore_jobs_submitted == 0
    assert worker._elastic_restore_blocks_submitted == 0
    assert worker._elastic_restore_max_blocks_per_job == 0
    assert worker._elastic_restore_completion_events_total == 0
    assert worker._elastic_restore_batched_jobs_completed == 0
    assert worker._elastic_restore_batched_jobs_failed == 0


def test_runtime_profile_counts_only_successful_async_restore_issue(monkeypatch):
    monkeypatch.delenv("ELASTICKV_RUNTIME_OVERHEAD_PROFILE", raising=False)
    module = _install_offloading_connector_stubs()
    profile_cls = sys.modules[
        "vllm.v1.runtime_overhead_profile"
    ].RuntimeOverheadProfile

    restore_target = module.ElasticKVRestoreTarget(
        request_id="req-a",
        pair_id=1,
        pair_id_in_req=0,
        pair_cpu_block_id1=10,
        pair_cpu_block_sub_index1=0,
        pair_cpu_block_id2=11,
        pair_cpu_block_sub_index2=1,
        target_gpu_block_id1=100,
        target_gpu_block_id2=101,
        operation_id=300,
    )
    metadata = module.OffloadingConnectorMetadata(
        reqs_to_load={},
        reqs_to_store={},
        elastic_backup_targets={},
        elastic_restore_tasks=[restore_target],
    )

    success_profile = profile_cls()
    success_profile.arm()
    success_worker = module.OffloadingConnectorWorker(_make_spec(manager=None))
    success_worker._runtime_overhead_profile = success_profile
    # Constructing the scheduler intent/worker metadata is not an async issue.
    assert success_profile.successful_promotion_issue_count == 0
    assert success_profile.promoted_pairs == 0
    success_worker.start_kv_transfers(metadata)
    assert success_profile.async_issue_calls == 1
    assert success_profile.async_issue_time_ns > 0
    assert success_profile.successful_promotion_issue_count == 1
    assert success_profile.promoted_pairs == 1

    failure_profile = profile_cls()
    failure_profile.arm()
    failure_worker = module.OffloadingConnectorWorker(_make_spec(manager=None))
    failure_worker._runtime_overhead_profile = failure_profile
    failure_worker.worker.transfer_async = lambda job_id, spec: False
    failure_worker.start_kv_transfers(metadata)
    assert failure_profile.async_issue_calls == 1
    assert failure_profile.async_issue_time_ns > 0
    assert failure_profile.successful_promotion_issue_count == 0
    assert failure_profile.promoted_pairs == 0


def test_restore_debug_counters_track_submit_failures_when_enabled(monkeypatch):
    monkeypatch.setenv("BACKUP_RESTORE_DEBUG", "1")
    module = _install_offloading_connector_stubs()
    worker = module.OffloadingConnectorWorker(_make_spec(manager=None))
    worker.worker.transfer_async = lambda job_id, spec: False

    restore_target = module.ElasticKVRestoreTarget(
        request_id="req-a",
        pair_id=1,
        pair_id_in_req=0,
        pair_cpu_block_id1=10,
        pair_cpu_block_sub_index1=0,
        pair_cpu_block_id2=11,
        pair_cpu_block_sub_index2=1,
        target_gpu_block_id1=100,
        target_gpu_block_id2=101,
        operation_id=300,
    )

    worker.start_kv_transfers(
        module.OffloadingConnectorMetadata(
            reqs_to_load={},
            reqs_to_store={},
            elastic_backup_targets={},
            elastic_restore_tasks=[restore_target],
        )
    )

    assert worker.get_elastic_restore_events() == [
        module.ElasticKVRestoreCompletedEvent(
            request_id="req-a",
            pair_id=1,
            target_gpu_block_id1=100,
            target_gpu_block_id2=101,
            success=False,
            error_message="restore_transfer_submit_failed",
            operation_id=300,
        )
    ]
    assert worker.get_transfer_debug_snapshot() == {
        "deferred_store_submitted_before_restore_count": 0,
        "restore_prioritized_steps": 0,
        "deferred_store_limited_steps": 0,
        "elastic_restore_tasks_total": 1,
        "elastic_restore_jobs_submitted": 0,
        "elastic_restore_blocks_submitted": 0,
        "elastic_restore_avg_blocks_per_job": 0.0,
        "elastic_restore_max_blocks_per_job": 0,
        "elastic_restore_completion_events_total": 1,
        "elastic_restore_batched_jobs_completed": 0,
        "elastic_restore_batched_jobs_failed": 1,
    }
