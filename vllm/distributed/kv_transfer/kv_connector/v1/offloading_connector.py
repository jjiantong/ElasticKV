# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import islice
from typing import Any

import torch

from vllm.attention.layer import Attention
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.distributed.kv_events import BlockRemoved, BlockStored, KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.utils import yield_req_data
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.forward_context import ForwardContext
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionBackend, AttentionMetadata
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.output import ElasticKVRestoreTaskIntent, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_offload.abstract import OffloadingManager
from vllm.v1.kv_offload.elastic_cpu_backing import (
    ELASTIC_BACKING_SOURCE_RELOAD,
    ElasticKVBackupCompletedEvent,
    ElasticKVBackupTarget,
    ElasticKVCPUBackingInvalidatedEvent,
    ElasticKVReloadTarget,
)
from vllm.v1.kv_offload.elastic_restore import (
    ELASTIC_RESTORE_MISSING_BACKING,
    ElasticKVRestoreCompletedEvent,
    ElasticKVRestoreTarget,
)
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.mediums import (
    CPUBlockSubIndicesLoadStoreSpec,
    CPULoadStoreSpec,
    GPULoadStoreSpec,
)
from vllm.v1.kv_offload.spec import OffloadingSpec
from vllm.v1.kv_offload.worker.worker import OffloadingWorker, TransferSpec
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request
from vllm.v1.runtime_overhead_profile import get_runtime_overhead_profile

ReqId = str

logger = init_logger(__name__)


def _backup_restore_debug_enabled_from_env() -> bool:
    return os.environ.get("BACKUP_RESTORE_DEBUG", "") in {
        "1",
        "true",
        "True",
        "TRUE",
        "yes",
        "on",
    }


@dataclass
class OffloadingConnectorMetadata(KVConnectorMetadata):
    reqs_to_load: dict[ReqId, TransferSpec]
    reqs_to_store: dict[ReqId, TransferSpec]
    elastic_backup_targets: dict[ReqId, list[ElasticKVBackupTarget]]
    elastic_restore_tasks: list[ElasticKVRestoreTarget]
    elastic_reload_targets: dict[ReqId, list[ElasticKVReloadTarget]] = field(
        default_factory=dict
    )
    elastic_backing_invalidations: list[
        ElasticKVCPUBackingInvalidatedEvent
    ] = field(default_factory=list)
    # Restore intents whose CPU FULL backing was evicted before the source could be
    # acquired. No H2D is submitted for them; the worker turns each into the standard
    # failure completion event so the scheduler releases the COW targets and the pair
    # stays in valid BASE.
    elastic_restore_missing_backing: list[ElasticKVRestoreTarget] = field(
        default_factory=list
    )


@dataclass
class OffloadingJob:
    req_id: ReqId
    store: bool
    elastic_backup_targets: tuple[ElasticKVBackupTarget, ...] = ()
    elastic_restore_target: ElasticKVRestoreTarget | None = None
    elastic_restore_targets: tuple[ElasticKVRestoreTarget, ...] = ()
    elastic_reload_targets: tuple[ElasticKVReloadTarget, ...] = ()


class OffloadingConnector(KVConnectorBase_V1):
    @property
    def prefer_cross_layer_blocks(self) -> bool:
        return True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig | None = None,
    ):
        super().__init__(vllm_config, role, kv_cache_config)

        spec = OffloadingSpecFactory.create_spec(vllm_config, kv_cache_config)

        self.connector_scheduler: OffloadingConnectorScheduler | None = None
        self.connector_worker: OffloadingConnectorWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = OffloadingConnectorScheduler(spec)
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = OffloadingConnectorWorker(spec)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def register_cross_layers_kv_cache(
        self, kv_cache: torch.Tensor, attn_backend: type[AttentionBackend]
    ):
        assert self.connector_worker is not None
        self.connector_worker.register_cross_layers_kv_cache(kv_cache, attn_backend)

    def handle_preemptions(self, preempted_req_ids: set[str]):
        assert self.connector_worker is not None
        self.connector_worker.handle_preemptions(preempted_req_ids)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, OffloadingConnectorMetadata)
        self.connector_worker.start_kv_transfers(self._connector_metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs,
    ) -> None:
        pass

    def wait_for_save(self):
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, OffloadingConnectorMetadata)
        self.connector_worker.prepare_store_kv(self._connector_metadata)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        assert self.connector_worker is not None
        return self.connector_worker.get_finished(finished_req_ids)

    def get_elastic_backup_events(
        self,
    ) -> list[ElasticKVBackupCompletedEvent | ElasticKVCPUBackingInvalidatedEvent]:
        assert self.connector_worker is not None
        return self.connector_worker.get_elastic_backup_events()

    def get_elastic_restore_events(self) -> list[ElasticKVRestoreCompletedEvent]:
        assert self.connector_worker is not None
        return self.connector_worker.get_elastic_restore_events()

    def backup_restore_debug_enabled(self) -> bool:
        assert self.connector_worker is not None
        return self.connector_worker.backup_restore_debug_enabled()

    def get_transfer_debug_snapshot(self) -> dict[str, int | float] | None:
        assert self.connector_worker is not None
        return self.connector_worker.get_transfer_debug_snapshot()

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> tuple[ElasticKVReloadTarget, ...]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def update_connector_output(self, connector_output: KVConnectorOutput):
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    def take_events(self) -> Iterable[KVCacheEvent]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.take_events()

    def get_hotpath_timing_fields(self) -> dict[str, int | float]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_hotpath_timing_fields()

    def reset_hotpath_timing_counters(self) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.reset_hotpath_timing_counters()


class OffloadingConnectorScheduler:
    """Implementation of Scheduler side methods"""

    def __init__(self, spec: OffloadingSpec):
        self.gpu_block_size = spec.gpu_block_size
        self.offloaded_block_size = spec.offloaded_block_size
        self.block_size_factor = self.offloaded_block_size // self.gpu_block_size
        self.manager: OffloadingManager = spec.get_manager()

        self._requests: dict[ReqId, Request] = {}
        # list of GPU block IDs per request
        self._request_block_ids: dict[ReqId, list[int]] = {}
        # requests to load for the current scheduler step
        self._reqs_to_load: dict[ReqId, TransferSpec] = {}
        self._elastic_reload_targets: dict[
            ReqId, list[ElasticKVReloadTarget]
        ] = {}
        # request blocks are stored in order
        # index of next block (of size offloaded_block_size) to offload
        self._next_stored_block_idx: dict[ReqId, int] = {}
        # if GPU prefix caching is enabled,
        # track loaded blocks to avoid redundant loads
        self._blocks_being_loaded: set[BlockHash] | None = (
            set() if spec.vllm_config.cache_config.enable_prefix_caching else None
        )

        # request ID -> set(block hashes being stored/load)
        self._reqs_being_stored = defaultdict[ReqId, set[BlockHash]](set)
        self._reqs_being_loaded = defaultdict[ReqId, set[BlockHash]](set)
        self._elastic_restore_load_hashes: dict[
            tuple[ReqId, int, int | None], tuple[BlockHash, ...]
        ] = {}
        self._hotpath_timing_debug = (
            os.environ.get("ELASTICKV_HOTPATH_TIMING_DEBUG", "") == "1"
        )
        self._hotpath_timing_stats = {} if self._hotpath_timing_debug else None
        self._runtime_overhead_profile = get_runtime_overhead_profile()
        self._elastic_backup_enabled = True
        # Dense internal DP owns one scheduler connector per replica. Only TP
        # workers participate in a logical Elastic backup/reload operation.
        self._elastic_distributed_completion = (
            spec.vllm_config.parallel_config.tensor_parallel_size > 1
        )
        self._next_elastic_operation_id = 0

    def _new_elastic_operation_id(self) -> int | None:
        if not self._elastic_distributed_completion:
            return None
        operation_id = self._next_elastic_operation_id
        self._next_elastic_operation_id += 1
        return operation_id

    def _record_hotpath_time(self, name: str, elapsed_sec: float) -> None:
        stats = getattr(self, "_hotpath_timing_stats", None)
        if stats is None:
            return
        total_key = f"{name}_total_time_ms"
        calls_key = f"{name}_calls"
        stats[total_key] = stats.get(total_key, 0.0) + elapsed_sec * 1000.0
        stats[calls_key] = stats.get(calls_key, 0) + 1

    def get_hotpath_timing_fields(self) -> dict[str, int | float]:
        stats = getattr(self, "_hotpath_timing_stats", None)
        if stats is None:
            return {}
        return dict(stats)

    def reset_hotpath_timing_counters(self) -> None:
        stats = getattr(self, "_hotpath_timing_stats", None)
        if stats is not None:
            stats.clear()

    def _get_block_hashes(
        self,
        req: Request,
        start_idx: int = 0,
        end_idx: int | None = None,
    ) -> Iterable[BlockHash]:
        return islice(
            req.block_hashes,
            self.block_size_factor * start_idx + self.block_size_factor - 1,
            self.block_size_factor * end_idx if end_idx else None,
            self.block_size_factor,
        )

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """
        Get number of new tokens that can be loaded beyond the
        num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            A tuple with the following elements:
                - The number of tokens that can be loaded beyond what is
                  already computed.
                  If None, it means that the connector needs more time to
                  determine the number of matched tokens, and the scheduler
                  should query for this request again later.
                - `True` if tokens will be loaded asynchronously
                  (between scheduler steps).
        """
        lookup_t0 = None
        if self._hotpath_timing_debug and getattr(request, "num_preemptions", 0) > 0:
            lookup_t0 = time.perf_counter()

        num_blocks = request.num_tokens // self.offloaded_block_size

        assert len(request.block_hashes) // self.block_size_factor == num_blocks
        block_hashes = self._get_block_hashes(request)

        self.manager.touch(block_hashes)

        full_block_tokens = self.offloaded_block_size * num_blocks
        if full_block_tokens - num_computed_tokens < self.offloaded_block_size:
            # we can load less than a block, skip
            if lookup_t0 is not None:
                self._record_hotpath_time(
                    "ordinary_load_lookup", time.perf_counter() - lookup_t0
                )
            return 0, False

        start_block_idx = num_computed_tokens // self.offloaded_block_size
        hits = self.manager.lookup(
            self._get_block_hashes(request, start_idx=start_block_idx)
        )
        if hits is None:
            # indicates a lookup that should be tried later
            if lookup_t0 is not None:
                self._record_hotpath_time(
                    "ordinary_load_lookup", time.perf_counter() - lookup_t0
                )
            return None, False
        if hits == 0:
            if lookup_t0 is not None:
                self._record_hotpath_time(
                    "ordinary_load_lookup", time.perf_counter() - lookup_t0
                )
            return 0, False

        num_hit_tokens = (
            self.offloaded_block_size * (start_block_idx + hits) - num_computed_tokens
        )
        logger.debug(
            "Request %s hit %s offloaded tokens after %s GPU hit tokens",
            request.request_id,
            num_hit_tokens,
            num_computed_tokens,
        )
        if num_hit_tokens < self.offloaded_block_size:
            if lookup_t0 is not None:
                self._record_hotpath_time(
                    "ordinary_load_lookup", time.perf_counter() - lookup_t0
                )
            return 0, False

        if self._blocks_being_loaded:
            block_hashes = self._get_block_hashes(
                request, start_idx=start_block_idx, end_idx=start_block_idx + hits
            )

            if any(
                block_hash in self._blocks_being_loaded for block_hash in block_hashes
            ):
                # hit blocks are being loaded, delay request
                logger.debug(
                    "Delaying request %s since some of its blocks are already"
                    " being loaded",
                    request.request_id,
                )
                if lookup_t0 is not None:
                    self._record_hotpath_time(
                        "ordinary_load_lookup",
                        time.perf_counter() - lookup_t0,
                    )
                return None, False

        if lookup_t0 is not None:
            self._record_hotpath_time(
                "ordinary_load_lookup", time.perf_counter() - lookup_t0
            )
        return num_hit_tokens, True

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> tuple[ElasticKVReloadTarget, ...]:
        self._requests[request.request_id] = request
        # the block ids are updated in _get_reqs_to_store
        self._request_block_ids[request.request_id] = []

        if num_external_tokens == 0:
            return ()

        block_groups = blocks.get_block_ids()
        block_ids = block_groups[0]

        num_computed_gpu_blocks = sum(
            block.block_hash is not None for block in blocks.blocks[0]
        )
        num_computed_tokens = num_computed_gpu_blocks * self.gpu_block_size
        full_block_tokens = num_computed_tokens + num_external_tokens
        assert full_block_tokens % self.offloaded_block_size == 0

        num_pending_gpu_blocks = len(block_ids) - num_computed_gpu_blocks
        assert num_external_tokens == num_pending_gpu_blocks * self.gpu_block_size

        start_block_idx = num_computed_tokens // self.offloaded_block_size
        num_blocks = full_block_tokens // self.offloaded_block_size

        assert len(request.block_hashes) // self.block_size_factor >= num_blocks
        block_hashes = list(
            self._get_block_hashes(
                request, start_idx=start_block_idx, end_idx=num_blocks
            )
        )

        src_spec = self.manager.prepare_load(block_hashes)
        pending_gpu_block_ids = block_ids[num_computed_gpu_blocks:]
        dst_spec = GPULoadStoreSpec(pending_gpu_block_ids)

        reload_targets: list[ElasticKVReloadTarget] = []
        if self._elastic_backup_enabled:
            if not isinstance(src_spec, CPULoadStoreSpec):
                raise TypeError(
                    "ElasticKV native reload provenance requires a CPU load spec"
                )
            cpu_block_ids = [int(block_id) for block_id in src_spec.block_ids]
            if len(cpu_block_ids) != len(block_hashes):
                raise ValueError(
                    "Native CPU load spec does not match its stable block hashes"
                )
            expected_gpu_blocks = len(block_hashes) * self.block_size_factor
            if len(pending_gpu_block_ids) != expected_gpu_blocks:
                raise ValueError(
                    "Native CPU reload target count does not match GPU blocks"
                )
            for offloaded_offset, (offloaded_hash, cpu_block_id) in enumerate(
                zip(block_hashes, cpu_block_ids)
            ):
                logical_block_base = (
                    start_block_idx + offloaded_offset
                ) * self.block_size_factor
                gpu_block_base = offloaded_offset * self.block_size_factor
                for sub_index in range(self.block_size_factor):
                    logical_block_id = logical_block_base + sub_index
                    reload_targets.append(
                        ElasticKVReloadTarget(
                            request_id=request.request_id,
                            logical_block_id_in_req=logical_block_id,
                            native_block_id=int(
                                pending_gpu_block_ids[gpu_block_base + sub_index]
                            ),
                            cpu_block_id=int(cpu_block_id),
                            cpu_block_sub_index=sub_index,
                            logical_content_hash=request.block_hashes[
                                logical_block_id
                            ],
                            offloaded_block_hash=offloaded_hash,
                            operation_id=self._new_elastic_operation_id(),
                        )
                    )

        self._elastic_reload_targets[request.request_id] = reload_targets

        block_hashes = self._get_block_hashes(
            request, start_idx=start_block_idx, end_idx=num_blocks
        )

        self._reqs_to_load[request.request_id] = (src_spec, dst_spec)
        req_blocks_being_loaded = self._reqs_being_loaded[request.request_id]
        req_blocks_being_loaded.update(block_hashes)
        self._next_stored_block_idx[request.request_id] = num_blocks

        if self._blocks_being_loaded is not None:
            self._blocks_being_loaded.update(req_blocks_being_loaded)
        return tuple(reload_targets)

    def _get_reqs_to_store(self, scheduler_output: SchedulerOutput):
        store_t0 = time.perf_counter() if self._hotpath_timing_debug else None
        reqs_to_store: dict[ReqId, TransferSpec] = {}
        elastic_backup_targets: dict[ReqId, list[ElasticKVBackupTarget]] = {}
        elastic_backing_invalidations: list[
            ElasticKVCPUBackingInvalidatedEvent
        ] = []
        # iterate over both new and cached requests
        for req_id, new_block_id_groups, preempted in yield_req_data(scheduler_output):
            if preempted:
                self._request_block_ids[req_id] = []

            if new_block_id_groups:
                new_block_ids = new_block_id_groups[0]
                self._request_block_ids[req_id] += new_block_ids

            block_ids = self._request_block_ids[req_id]

            req = self._requests[req_id]
            new_tokens = scheduler_output.num_scheduled_tokens[req_id]
            total_tokens = req.num_computed_tokens + new_tokens
            num_blocks = total_tokens // self.offloaded_block_size
            start_block_idx = self._next_stored_block_idx.get(req_id, 0)
            num_new_blocks = num_blocks - start_block_idx

            if num_new_blocks <= 0:
                continue

            # NOTE: In async scheduling, placeholders may temporarily make
            # len(req.block_hashes) < num_blocks * self.block_size_factor.

            new_block_hashes = list(
                self._get_block_hashes(
                    req, start_idx=start_block_idx, end_idx=num_blocks
                )
            )
            store_output = self.manager.prepare_store(new_block_hashes)
            if store_output is None:
                logger.warning(
                    "Request %s: cannot store %s blocks", req_id, num_new_blocks
                )
                continue

            elastic_backing_invalidations.extend(
                ElasticKVCPUBackingInvalidatedEvent(
                    offloaded_block_hash=block_hash
                )
                for block_hash in store_output.block_hashes_evicted
            )

            self._next_stored_block_idx[req_id] = num_blocks
            if new_block_hashes:
                self.manager.touch(new_block_hashes)

            if not store_output.block_hashes_to_store:
                continue
            block_hashes_to_store = set(store_output.block_hashes_to_store)
            dst_spec = store_output.store_spec
            src_block_ids: list[int] = []
            req_backup_targets: list[ElasticKVBackupTarget] = []
            for idx, blk_hash in enumerate(new_block_hashes):
                if blk_hash not in block_hashes_to_store:
                    continue
                offloaded_block_idx = start_block_idx + idx
                gpu_block_idx = offloaded_block_idx * self.block_size_factor
                cpu_block_id = dst_spec.block_ids[len(req_backup_targets) // self.block_size_factor]
                for i in range(self.block_size_factor):
                    src_block_ids.append(block_ids[gpu_block_idx + i])
                    req_backup_targets.append(
                        ElasticKVBackupTarget(
                            request_id=req_id,
                            logical_block_id_in_req=gpu_block_idx + i,
                            native_block_id=block_ids[gpu_block_idx + i],
                            cpu_block_id=int(cpu_block_id),
                            cpu_block_sub_index=i,
                            logical_content_hash=req.block_hashes[
                                gpu_block_idx + i
                            ],
                            offloaded_block_hash=blk_hash,
                            operation_id=self._new_elastic_operation_id(),
                        )
                    )
            src_spec = GPULoadStoreSpec(src_block_ids)

            reqs_to_store[req_id] = (src_spec, dst_spec)
            elastic_backup_targets[req_id] = req_backup_targets
            self._reqs_being_stored[req_id] |= block_hashes_to_store

            logger.debug(
                "Request %s offloading %s blocks starting from block #%d",
                req_id,
                len(block_hashes_to_store),
                start_block_idx,
            )
        if store_t0 is not None:
            self._record_hotpath_time(
                "backup_store_plan", time.perf_counter() - store_t0
            )
        return (
            reqs_to_store,
            elastic_backup_targets,
            elastic_backing_invalidations,
        )

    @staticmethod
    def _restore_target_from_intent(
        task: ElasticKVRestoreTaskIntent,
    ) -> ElasticKVRestoreTarget:
        return ElasticKVRestoreTarget(
            request_id=task.request_id,
            pair_id=task.pair_id,
            pair_id_in_req=task.pair_id_in_req,
            pair_cpu_block_id1=task.pair_cpu_block_id1,
            pair_cpu_block_sub_index1=task.pair_cpu_block_sub_index1,
            pair_cpu_block_id2=task.pair_cpu_block_id2,
            pair_cpu_block_sub_index2=task.pair_cpu_block_sub_index2,
            target_gpu_block_id1=task.target_gpu_block_id1,
            target_gpu_block_id2=task.target_gpu_block_id2,
            operation_id=task.operation_id,
        )

    @staticmethod
    def _elastic_restore_operation_key(
        request_id: ReqId, pair_id: int, operation_id: int | None
    ) -> tuple[ReqId, int, int | None]:
        return request_id, pair_id, operation_id

    def _prepare_elastic_restore_sources(
        self, tasks: list[ElasticKVRestoreTaskIntent]
    ) -> tuple[
        list[ElasticKVRestoreTarget],
        list[ElasticKVRestoreTarget],
        list[BlockHash],
    ]:
        """Acquire the CPU sources for the scheduler's restore intents.

        Returns (restore_targets, missing_backing_targets, missing_backing_hashes).
        A missing backing is a recoverable lifecycle condition: the native allocator
        may evict a demoted pair's CPU FULL copy at any time, and the invalidation
        feedback reaches the scheduler only after a round trip through the worker,
        so an intent can legitimately name a hash that is already gone.
        """
        restore_targets: list[ElasticKVRestoreTarget] = []
        missing_backing_targets: list[ElasticKVRestoreTarget] = []
        missing_backing_hashes: list[BlockHash] = []
        prepared_keys: list[tuple[ReqId, int, int | None]] = []
        try:
            for task in tasks:
                key = self._elastic_restore_operation_key(
                    task.request_id, task.pair_id, task.operation_id
                )
                if key in self._elastic_restore_load_hashes:
                    raise RuntimeError(
                        "Duplicate Elastic restore operation submitted: "
                        f"request_id={task.request_id} pair_id={task.pair_id} "
                        f"operation_id={task.operation_id}"
                    )

                hash_and_cpu_ids = (
                    (task.pair_cpu_store_hash1, task.pair_cpu_block_id1),
                    (task.pair_cpu_store_hash2, task.pair_cpu_block_id2),
                )
                if any(store_hash is None for store_hash, _ in hash_and_cpu_ids):
                    raise RuntimeError(
                        "Elastic restore source is missing native CPU store hash: "
                        f"request_id={task.request_id} pair_id={task.pair_id}"
                    )

                cpu_id_by_hash: dict[BlockHash, int] = {}
                for store_hash, cpu_block_id in hash_and_cpu_ids:
                    assert store_hash is not None
                    prior_cpu_block_id = cpu_id_by_hash.setdefault(
                        store_hash, cpu_block_id
                    )
                    if prior_cpu_block_id != cpu_block_id:
                        raise RuntimeError(
                            "Elastic restore source hash maps to multiple CPU "
                            f"blocks: request_id={task.request_id} "
                            f"pair_id={task.pair_id}"
                        )
                store_hashes = tuple(cpu_id_by_hash)

                # A running request's completed Elastic D2H may still hold the
                # native prepare_store reference. Make those pages loadable,
                # then immediately acquire a native load reference. This leaves
                # no allocator operation between publication and pinning.
                pending_store_hashes = self._reqs_being_stored.get(task.request_id)
                if pending_store_hashes:
                    completed_store_hashes = [
                        store_hash
                        for store_hash in store_hashes
                        if store_hash in pending_store_hashes
                    ]
                    if completed_store_hashes:
                        self.manager.complete_store(completed_store_hashes)
                        pending_store_hashes.difference_update(
                            completed_store_hashes
                        )

                load_spec = self.manager.prepare_load_if_present(store_hashes)
                if load_spec is not None and isinstance(load_spec, CPULoadStoreSpec):
                    # The hash can also have been evicted and re-stored into a
                    # different CPU block since the pair was demoted. The recorded
                    # binding is then stale in exactly the same way, so release the
                    # reference we just took and treat it as a missing backing
                    # instead of raising.
                    if [int(block_id) for block_id in load_spec.block_ids] != [
                        cpu_id_by_hash[store_hash] for store_hash in store_hashes
                    ]:
                        self.manager.complete_load(store_hashes)
                        load_spec = None
                if load_spec is None:
                    # Evicted between demotion and restore. Nothing was pinned;
                    # drop the intent, invalidate the stale binding, and let the
                    # worker emit the normal failure completion event.
                    missing_backing_targets.append(
                        self._restore_target_from_intent(task)
                    )
                    missing_backing_hashes.extend(store_hashes)
                    continue
                try:
                    if not isinstance(load_spec, CPULoadStoreSpec):
                        raise TypeError(
                            "Elastic restore source protection requires a CPU "
                            "load spec"
                        )
                    expected_cpu_block_ids = [
                        cpu_id_by_hash[store_hash] for store_hash in store_hashes
                    ]
                    actual_cpu_block_ids = [
                        int(block_id) for block_id in load_spec.block_ids
                    ]
                    if actual_cpu_block_ids != expected_cpu_block_ids:
                        raise RuntimeError(
                            "Elastic restore source CPU blocks do not match "
                            f"native ownership: request_id={task.request_id} "
                            f"pair_id={task.pair_id}"
                        )
                except Exception:
                    self.manager.complete_load(store_hashes)
                    raise

                self._elastic_restore_load_hashes[key] = store_hashes
                prepared_keys.append(key)
                restore_targets.append(
                    ElasticKVRestoreTarget(
                        request_id=task.request_id,
                        pair_id=task.pair_id,
                        pair_id_in_req=task.pair_id_in_req,
                        pair_cpu_block_id1=task.pair_cpu_block_id1,
                        pair_cpu_block_sub_index1=task.pair_cpu_block_sub_index1,
                        pair_cpu_block_id2=task.pair_cpu_block_id2,
                        pair_cpu_block_sub_index2=task.pair_cpu_block_sub_index2,
                        target_gpu_block_id1=task.target_gpu_block_id1,
                        target_gpu_block_id2=task.target_gpu_block_id2,
                        operation_id=task.operation_id,
                    )
                )
        except Exception:
            for key in reversed(prepared_keys):
                self.manager.complete_load(self._elastic_restore_load_hashes.pop(key))
            raise
        return restore_targets, missing_backing_targets, missing_backing_hashes

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        meta_t0 = time.perf_counter() if self._hotpath_timing_debug else None
        runtime_profile = getattr(self, "_runtime_overhead_profile", None)
        restore_source_prep_t0_ns: int | None = None
        if runtime_profile is not None and runtime_profile.armed:
            runtime_profile.restore_source_prep_calls += 1
            restore_source_prep_t0_ns = time.monotonic_ns()
        (
            elastic_restore_targets,
            elastic_restore_missing_backing,
            elastic_missing_backing_hashes,
        ) = self._prepare_elastic_restore_sources(
            scheduler_output.elastic_restore_tasks
        )
        if restore_source_prep_t0_ns is not None:
            restore_source_prep_elapsed_ns = (
                time.monotonic_ns() - restore_source_prep_t0_ns
            )
            runtime_profile.restore_source_prep_time_ns += (
                restore_source_prep_elapsed_ns
            )
        (
            reqs_to_store,
            elastic_backup_targets,
            elastic_backing_invalidations,
        ) = self._get_reqs_to_store(scheduler_output)
        meta = OffloadingConnectorMetadata(
            reqs_to_load=self._reqs_to_load,
            reqs_to_store=reqs_to_store,
            elastic_backup_targets=elastic_backup_targets,
            elastic_restore_tasks=elastic_restore_targets,
            elastic_reload_targets=self._elastic_reload_targets,
            elastic_backing_invalidations=elastic_backing_invalidations,
            elastic_restore_missing_backing=elastic_restore_missing_backing,
        )
        if elastic_missing_backing_hashes:
            # Same channel the allocator's own evictions use, so the scheduler drops
            # the stale pair->CPU binding instead of re-emitting the same intent.
            meta.elastic_backing_invalidations.extend(
                ElasticKVCPUBackingInvalidatedEvent(offloaded_block_hash=block_hash)
                for block_hash in dict.fromkeys(elastic_missing_backing_hashes)
            )
        self._reqs_to_load = {}
        self._elastic_reload_targets = {}

        # NOTE (orozery): we should move this logic to update_connector_output
        # once KVConnectorOutput allows us to report completed transfers
        for req_id in scheduler_output.preempted_req_ids or ():
            block_hashes = self._reqs_being_stored.get(req_id)
            if block_hashes:
                self.manager.complete_store(block_hashes)
                block_hashes.clear()

        if meta_t0 is not None:
            self._record_hotpath_time(
                "connector_meta_build", time.perf_counter() - meta_t0
            )
        return meta

    def update_connector_output(self, connector_output: KVConnectorOutput):
        """
        Update KVConnector state from worker-side connectors output.

        Args:
            connector_output (KVConnectorOutput): the worker-side
                connectors output.
        """
        for req_id in connector_output.finished_sending or []:
            block_hashes = self._reqs_being_stored.pop(req_id, None)
            if block_hashes:
                self.manager.complete_store(block_hashes)

        for req_id in connector_output.finished_recving or []:
            block_hashes = self._reqs_being_loaded.pop(req_id, None)
            if block_hashes:
                if self._blocks_being_loaded:
                    self._blocks_being_loaded.difference_update(block_hashes)
                self.manager.complete_load(block_hashes)

        for event in connector_output.elastic_restore_completed_events:
            key = self._elastic_restore_operation_key(
                event.request_id, event.pair_id, event.operation_id
            )
            store_hashes = self._elastic_restore_load_hashes.pop(key, None)
            if store_hashes is not None:
                self.manager.complete_load(store_hashes)

    def request_finished(
        self,
        request: Request,
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Called when a request has finished, before its blocks are freed.

        Returns:
            True if the request is being saved/sent asynchronously and blocks
            should not be freed until the request_id is returned from
            get_finished().
            Optional KVTransferParams to be included in the request outputs
            returned by the engine.
        """
        req_id = request.request_id
        self._requests.pop(req_id, None)
        self._request_block_ids.pop(req_id, None)
        self._next_stored_block_idx.pop(req_id, None)

        request_being_stored = req_id in self._reqs_being_stored
        return request_being_stored, None

    def take_events(self) -> Iterable[KVCacheEvent]:
        """Take the KV cache events from the connector.

        Returns:
            A list of KV cache events.
        """
        for event in self.manager.take_events():
            if event.removed:
                yield BlockRemoved(block_hashes=event.block_hashes, medium=event.medium)
            else:
                yield BlockStored(
                    block_hashes=event.block_hashes,
                    parent_block_hash=None,
                    token_ids=[],
                    lora_id=None,
                    block_size=event.block_size,
                    medium=event.medium,
                    lora_name=None,
                )


class OffloadingConnectorWorker:
    """Implementation of Worker side methods"""

    MAX_RESTORE_BLOCKS_PER_JOB = 1024

    def __init__(self, spec: OffloadingSpec):
        self.spec = spec
        self.worker = OffloadingWorker()
        self._backup_restore_debug_enabled = _backup_restore_debug_enabled_from_env()
        self._runtime_overhead_profile = get_runtime_overhead_profile()
        self._elastic_backup_enabled = True

        self._job_counter = 0

        self._jobs: dict[int, OffloadingJob] = {}
        # req_id -> active job IDs
        self._load_job: dict[ReqId, int] = {}
        # req_id -> set(active job IDs)
        self._store_jobs = defaultdict[ReqId, set[int]](set)
        # list of store jobs pending submission (job_id, transfer_spec)
        self._unsubmitted_store_jobs: list[tuple[int, TransferSpec]] = []
        self._completed_elastic_backup_events: list[
            ElasticKVBackupCompletedEvent | ElasticKVCPUBackingInvalidatedEvent
        ] = []
        self._completed_elastic_restore_events: list[ElasticKVRestoreCompletedEvent] = []

        self._finished_reqs_waiting_for_store: set[ReqId] = set()
        self._deferred_store_submitted_before_restore_count = 0
        self._restore_prioritized_steps = 0
        self._deferred_store_limited_steps = 0
        self._elastic_restore_tasks_total = 0
        self._elastic_restore_jobs_submitted = 0
        self._elastic_restore_blocks_submitted = 0
        self._elastic_restore_max_blocks_per_job = 0
        self._elastic_restore_completion_events_total = 0
        self._elastic_restore_batched_jobs_completed = 0
        self._elastic_restore_batched_jobs_failed = 0

    def backup_restore_debug_enabled(self) -> bool:
        return self._backup_restore_debug_enabled

    def get_transfer_debug_snapshot(self) -> dict[str, int | float] | None:
        if not self._backup_restore_debug_enabled:
            return None
        avg_blocks_per_job = (
            self._elastic_restore_blocks_submitted
            / self._elastic_restore_jobs_submitted
            if self._elastic_restore_jobs_submitted > 0
            else 0.0
        )
        return {
            "deferred_store_submitted_before_restore_count": (
                self._deferred_store_submitted_before_restore_count
            ),
            "restore_prioritized_steps": self._restore_prioritized_steps,
            "deferred_store_limited_steps": self._deferred_store_limited_steps,
            "elastic_restore_tasks_total": self._elastic_restore_tasks_total,
            "elastic_restore_jobs_submitted": self._elastic_restore_jobs_submitted,
            "elastic_restore_blocks_submitted": self._elastic_restore_blocks_submitted,
            "elastic_restore_avg_blocks_per_job": avg_blocks_per_job,
            "elastic_restore_max_blocks_per_job": (
                self._elastic_restore_max_blocks_per_job
            ),
            "elastic_restore_completion_events_total": (
                self._elastic_restore_completion_events_total
            ),
            "elastic_restore_batched_jobs_completed": (
                self._elastic_restore_batched_jobs_completed
            ),
            "elastic_restore_batched_jobs_failed": (
                self._elastic_restore_batched_jobs_failed
            ),
        }

    def _generate_job_id(self) -> int:
        job_id = self._job_counter
        self._job_counter = job_id + 1
        return job_id

    def _register_handlers(
        self,
        kv_caches: dict[str, torch.Tensor],
        attn_backends: dict[str, type[AttentionBackend]],
    ):
        for src_cls, dst_cls, handler in self.spec.get_handlers(
            kv_caches, attn_backends
        ):
            self.worker.register_handler(src_cls, dst_cls, handler)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        layer_names = list(kv_caches.keys())
        layers = get_layers_from_vllm_config(
            self.spec.vllm_config, Attention, layer_names
        )
        attn_backends = {
            layer_name: layers[layer_name].get_attn_backend()
            for layer_name in layer_names
        }
        self._register_handlers(kv_caches, attn_backends)

    def register_cross_layers_kv_cache(
        self, kv_cache: torch.Tensor, attn_backend: type[AttentionBackend]
    ):
        cross_layer_name = "ALL_LAYERS"
        kv_caches = {cross_layer_name: kv_cache}
        attn_backends = {cross_layer_name: attn_backend}
        self._register_handlers(kv_caches, attn_backends)

    def handle_preemptions(self, preempted_req_ids: set[str]):
        for job_id, transfer_spec in self._unsubmitted_store_jobs:
            success = self.worker.transfer_async(job_id, transfer_spec)
            assert success
        self._unsubmitted_store_jobs.clear()

        for req_id in preempted_req_ids:
            job_ids = self._store_jobs.get(req_id)
            if job_ids:
                self.worker.wait(job_ids)

    def _iter_restore_target_chunks(
        self, restore_targets: list[ElasticKVRestoreTarget]
    ) -> Iterable[tuple[ElasticKVRestoreTarget, ...]]:
        if not restore_targets:
            return
        max_blocks_per_job = max(2, self.MAX_RESTORE_BLOCKS_PER_JOB)
        max_targets_per_job = max(1, max_blocks_per_job // 2)
        for start_idx in range(0, len(restore_targets), max_targets_per_job):
            yield tuple(restore_targets[start_idx : start_idx + max_targets_per_job])

    def _emit_restore_completion_events(
        self,
        restore_targets: tuple[ElasticKVRestoreTarget, ...],
        *,
        success: bool,
        error_message: str | None = None,
    ) -> None:
        self._completed_elastic_restore_events.extend(
            ElasticKVRestoreCompletedEvent(
                request_id=target.request_id,
                pair_id=target.pair_id,
                target_gpu_block_id1=target.target_gpu_block_id1,
                target_gpu_block_id2=target.target_gpu_block_id2,
                success=success,
                error_message=error_message,
                operation_id=target.operation_id,
            )
            for target in restore_targets
        )
        if self._backup_restore_debug_enabled:
            self._elastic_restore_completion_events_total += len(restore_targets)

    def _submit_restore_target_batch(
        self, restore_targets: tuple[ElasticKVRestoreTarget, ...]
    ) -> None:
        if not restore_targets:
            return

        cpu_block_ids: list[int] = []
        cpu_block_sub_indices: list[int] = []
        target_gpu_block_ids: list[int] = []
        for restore_target in restore_targets:
            cpu_block_ids.extend(
                [
                    restore_target.pair_cpu_block_id1,
                    restore_target.pair_cpu_block_id2,
                ]
            )
            cpu_block_sub_indices.extend(
                [
                    restore_target.pair_cpu_block_sub_index1,
                    restore_target.pair_cpu_block_sub_index2,
                ]
            )
            target_gpu_block_ids.extend(
                [
                    restore_target.target_gpu_block_id1,
                    restore_target.target_gpu_block_id2,
                ]
            )

        src_spec = CPUBlockSubIndicesLoadStoreSpec(
            cpu_block_ids,
            cpu_block_sub_indices,
        )
        dst_spec = GPULoadStoreSpec(target_gpu_block_ids)
        job_id = self._generate_job_id()
        job = OffloadingJob(
            req_id=restore_targets[0].request_id,
            store=False,
            elastic_restore_targets=restore_targets,
        )
        runtime_profile = getattr(self, "_runtime_overhead_profile", None)
        async_issue_t0_ns: int | None = None
        if runtime_profile is not None and runtime_profile.armed:
            runtime_profile.async_issue_calls += 1
            async_issue_t0_ns = time.monotonic_ns()
        success = self.worker.transfer_async(job_id, (src_spec, dst_spec))
        if async_issue_t0_ns is not None:
            async_issue_elapsed_ns = time.monotonic_ns() - async_issue_t0_ns
            runtime_profile.async_issue_time_ns += async_issue_elapsed_ns
        if not success:
            if self._backup_restore_debug_enabled:
                self._elastic_restore_batched_jobs_failed += 1
            self._emit_restore_completion_events(
                restore_targets,
                success=False,
                error_message="restore_transfer_submit_failed",
            )
            return

        self._jobs[job_id] = job
        if runtime_profile is not None and runtime_profile.armed:
            runtime_profile.successful_promotion_issue_count += 1
            runtime_profile.promoted_pairs += len(restore_targets)
        if self._backup_restore_debug_enabled:
            block_count = len(target_gpu_block_ids)
            self._elastic_restore_jobs_submitted += 1
            self._elastic_restore_blocks_submitted += block_count
            self._elastic_restore_max_blocks_per_job = max(
                self._elastic_restore_max_blocks_per_job,
                block_count,
            )

    def start_kv_transfers(self, metadata: OffloadingConnectorMetadata):
        if self._elastic_backup_enabled:
            self._completed_elastic_backup_events.extend(
                metadata.elastic_backing_invalidations
            )
        has_pending_deferred_store = bool(self._unsubmitted_store_jobs)
        has_restore_tasks = bool(metadata.elastic_restore_tasks)
        if (
            self._backup_restore_debug_enabled
            and has_pending_deferred_store
            and has_restore_tasks
        ):
            self._restore_prioritized_steps += 1

        if metadata.elastic_restore_missing_backing:
            self._emit_restore_completion_events(
                tuple(metadata.elastic_restore_missing_backing),
                success=False,
                error_message=ELASTIC_RESTORE_MISSING_BACKING,
            )
        restore_targets = list(metadata.elastic_restore_tasks)
        if self._backup_restore_debug_enabled:
            self._elastic_restore_tasks_total += len(restore_targets)
        for restore_target_chunk in self._iter_restore_target_chunks(restore_targets):
            self._submit_restore_target_batch(restore_target_chunk)

        for req_id, transfer_spec in metadata.reqs_to_load.items():
            job_id = self._generate_job_id()
            self._jobs[job_id] = OffloadingJob(
                req_id=req_id,
                store=False,
                elastic_reload_targets=tuple(
                    metadata.elastic_reload_targets.get(req_id, ())
                ),
            )
            assert req_id not in self._load_job
            self._load_job[req_id] = job_id
            success = self.worker.transfer_async(job_id, transfer_spec)
            assert success

        for job_id, transfer_spec in self._unsubmitted_store_jobs:
            success = self.worker.transfer_async(job_id, transfer_spec)
            assert success
        self._unsubmitted_store_jobs.clear()

    def prepare_store_kv(self, metadata: OffloadingConnectorMetadata):
        for req_id, transfer_spec in metadata.reqs_to_store.items():
            job_id = self._generate_job_id()
            self._jobs[job_id] = OffloadingJob(
                req_id=req_id,
                store=True,
                elastic_backup_targets=tuple(
                    metadata.elastic_backup_targets.get(req_id, ())
                ),
            )
            self._store_jobs[req_id].add(job_id)
            # NOTE(orozery): defer the store to the beginning of the next engine step,
            # so that offloading starts AFTER transfers related to token sampling,
            # thereby avoiding delays to token generation due to offloading.
            self._unsubmitted_store_jobs.append((job_id, transfer_spec))

    def _complete_elastic_backup_job(self, job: OffloadingJob) -> None:
        if not self._elastic_backup_enabled:
            return
        self._completed_elastic_backup_events.extend(
            ElasticKVBackupCompletedEvent(
                request_id=target.request_id,
                logical_block_id_in_req=target.logical_block_id_in_req,
                native_block_id=target.native_block_id,
                cpu_block_id=target.cpu_block_id,
                cpu_block_sub_index=target.cpu_block_sub_index,
                logical_content_hash=target.logical_content_hash,
                offloaded_block_hash=target.offloaded_block_hash,
                operation_id=target.operation_id,
            )
            for target in job.elastic_backup_targets
        )

    def _complete_elastic_reload_job(self, job: OffloadingJob) -> None:
        if not self._elastic_backup_enabled:
            return
        self._completed_elastic_backup_events.extend(
            ElasticKVBackupCompletedEvent(
                request_id=target.request_id,
                logical_block_id_in_req=target.logical_block_id_in_req,
                native_block_id=target.native_block_id,
                cpu_block_id=target.cpu_block_id,
                cpu_block_sub_index=target.cpu_block_sub_index,
                logical_content_hash=target.logical_content_hash,
                offloaded_block_hash=target.offloaded_block_hash,
                source=ELASTIC_BACKING_SOURCE_RELOAD,
                operation_id=target.operation_id,
            )
            for target in job.elastic_reload_targets
        )

    def _complete_elastic_restore_job(
        self, job: OffloadingJob, *, success: bool, error_message: str | None = None
    ) -> None:
        restore_targets = job.elastic_restore_targets
        if not restore_targets and job.elastic_restore_target is not None:
            restore_targets = (job.elastic_restore_target,)
        if not restore_targets:
            return
        self._emit_restore_completion_events(
            restore_targets,
            success=success,
            error_message=error_message,
        )

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """
        Notifies worker-side connector ids of requests that have
        finished generating tokens.
        Returns a list of request IDs that finished loading or storing.

        Returns:
            ids of requests that have finished asynchronous transfer
            tuple of (sending/saving ids, recving/loading ids).
        """
        finished_sending = set()
        finished_recving = set()
        for job_id, success in self.worker.get_finished():
            job = self._jobs.pop(job_id)
            req_id = job.req_id
            if job.store:
                assert success
                self._complete_elastic_backup_job(job)
                req_jobs = self._store_jobs[req_id]
                req_jobs.remove(job_id)
                if req_jobs:
                    continue

                if req_id in self._finished_reqs_waiting_for_store:
                    self._finished_reqs_waiting_for_store.remove(req_id)
                    finished_sending.add(req_id)
                    del self._store_jobs[req_id]
            elif job.elastic_restore_target is not None or job.elastic_restore_targets:
                if self._backup_restore_debug_enabled:
                    if success:
                        self._elastic_restore_batched_jobs_completed += 1
                    else:
                        self._elastic_restore_batched_jobs_failed += 1
                self._complete_elastic_restore_job(
                    job,
                    success=success,
                    error_message=None if success else "restore_transfer_failed",
                )
            else:
                assert success
                self._complete_elastic_reload_job(job)
                req_job = self._load_job[req_id]
                assert job_id == req_job
                del self._load_job[req_id]
                finished_recving.add(req_id)

        for req_id in finished_req_ids:
            pending_req_jobs = self._store_jobs.get(req_id)
            if pending_req_jobs:
                self._finished_reqs_waiting_for_store.add(req_id)
            elif pending_req_jobs is not None:
                finished_sending.add(req_id)
                del self._store_jobs[req_id]

        return finished_sending, finished_recving

    def get_elastic_backup_events(
        self,
    ) -> list[ElasticKVBackupCompletedEvent | ElasticKVCPUBackingInvalidatedEvent]:
        events = self._completed_elastic_backup_events
        self._completed_elastic_backup_events = []
        return events

    def get_elastic_restore_events(self) -> list[ElasticKVRestoreCompletedEvent]:
        events = self._completed_elastic_restore_events
        self._completed_elastic_restore_events = []
        return events
