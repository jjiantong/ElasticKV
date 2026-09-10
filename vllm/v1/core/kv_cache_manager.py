# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, overload

from vllm.distributed.kv_events import KVCacheEvent
from vllm.logger import init_logger
from vllm.v1.attention.elastic_metadata import ElasticAttentionRequestMetadata
from vllm.v1.core.elastic_block_state import (
    ElasticBlockRepresentation,
    ElasticRequestReadiness,
    LogicalBlockStateTable,
)
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.output import (
    ElasticKVRestoreTaskIntent,
)
from vllm.v1.kv_cache_interface import CrossAttentionSpec, KVCacheConfig
from vllm.v1.kv_offload.elastic_cpu_backing import (
    ElasticKVBackupCompletedEvent,
    ElasticKVCPUBackingInvalidatedEvent,
    ElasticKVReloadTarget,
)
from vllm.v1.kv_offload.elastic_restore import (
    ELASTIC_RESTORE_MISSING_BACKING,
    ElasticKVBlockTableRemap,
    ElasticKVRestoreCompletedEvent,
)
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.request import Request

logger = init_logger(__name__)


DEFAULT_SINK_PROTECT_PAIRS = 1
DEFAULT_RECENT_PROTECT_PAIRS = 4


def _elastic_non_negative_int_from_env(name: str, default: int) -> int:
    raw_value = os.environ.get(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a non-negative integer") from exc
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _is_pair_fidelity_protected(
    *,
    pair_id_in_req: int,
    historical_computed_frontier: int,
    block_size: int,
    sink_protect_pairs: int,
    recent_protect_pairs: int,
) -> bool:
    historical_complete_pairs = max(0, historical_computed_frontier) // (
        2 * block_size
    )
    return (
        pair_id_in_req < sink_protect_pairs
        or pair_id_in_req >= historical_complete_pairs - recent_protect_pairs
    )


def _elastic_backup_debug_enabled_from_env() -> bool:
    return os.environ.get("BACKUP_STORE_DEBUG", "") in {
        "1",
        "true",
        "True",
        "TRUE",
        "yes",
        "on",
    }


def _elastic_backup_debug_interval_sec_from_env() -> float:
    raw_value = os.environ.get("BACKUP_STORE_DEBUG_INTERVAL_SEC", "20")
    try:
        return max(1.0, float(raw_value))
    except ValueError:
        return 60.0


def _elastic_backup_restore_debug_enabled_from_env() -> bool:
    return os.environ.get("BACKUP_RESTORE_DEBUG", "") in {
        "1",
        "true",
        "True",
        "TRUE",
        "yes",
        "on",
    }


def _elastic_closed_loop_debug_enabled_from_env() -> bool:
    return os.environ.get("ELASTICKV_CLOSED_LOOP_DEBUG", "") in {
        "1",
        "true",
        "True",
        "TRUE",
        "yes",
        "on",
    }


@dataclass
class KVCacheBlocks:
    """
    The allocation result of KVCacheManager, work as the interface between
    Scheduler and KVCacheManager, to hide KVCacheManager's internal data
    structure from the Scheduler.
    """

    blocks: tuple[Sequence[KVCacheBlock], ...]
    """
    `blocks[i][j]` refers to the i-th kv_cache_group
    and the j-th block of tokens.We don't use block of
    tokens as the outer dimension because it assumes all
    kv_cache_groups have the same number of blocks, which is true for now but
    will be broken if we want to give different block_size to different
    kv_cache_groups in the future.

    Each single type KVCacheBlocks could be represented as:
    - list[KVCacheBlock] for more than one KVCacheBlock
    - an empty tuple for requests without KVCacheBlock
      (a precomputed KVCacheBlocks is in KVCacheManager to avoid GC overhead)
    """

    def __add__(self, other: "KVCacheBlocks") -> "KVCacheBlocks":
        """Adds two KVCacheBlocks instances."""
        return KVCacheBlocks(
            tuple(
                list(itertools.chain(blk1, blk2))
                for blk1, blk2 in zip(self.blocks, other.blocks)
            )
        )

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
    ) -> tuple[list[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
    ) -> tuple[list[int], ...] | None: ...

    def get_block_ids(
        self,
        allow_none: bool = False,
    ) -> tuple[list[int], ...] | None:
        """
        Converts the KVCacheBlocks instance to block_ids.

        Returns:
            tuple[list[int], ...]: A tuple of lists where:
                - the outer tuple corresponds to KV cache groups
                - each inner list contains the block_ids of the blocks in that
                  group
        """
        if allow_none and all(len(group) == 0 for group in self.blocks):
            return None
        return tuple([blk.block_id for blk in group] for group in self.blocks)

    def get_unhashed_block_ids(self) -> list[int]:
        """Get block_ids of unhashed blocks from KVCacheBlocks instance."""
        assert len(self.blocks) == 1, "Only one group is supported"
        return [block.block_id for block in self.blocks[0] if block.block_hash is None]

    def new_empty(self) -> "KVCacheBlocks":
        """
        Creates a new KVCacheBlocks instance with no blocks.
        """
        return KVCacheBlocks(tuple(() for _ in range(len(self.blocks))))


@dataclass(frozen=True)
class HotpathNativeFullDemotionCandidate:
    request_id: str
    pair_id: int
    pair_id_in_req: int
    pair_gpu_block_id1: int
    pair_gpu_block_id2: int


@dataclass(frozen=True)
class NativeRegisterSummaryUpdate:
    native_full_pair_delta: int = 0
    needs_full_refresh: bool = False


class KVCacheManager:
    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        hash_block_size: int,
        enable_caching: bool = True,
        use_eagle: bool = False,
        log_stats: bool = False,
        enable_kv_cache_events: bool = False,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
        metrics_collector: KVCacheMetricsCollector | None = None,
        workload_telemetry_enabled: bool = False,
    ) -> None:
        self.max_model_len = max_model_len

        self.enable_caching = enable_caching
        self.use_eagle = use_eagle
        self.log_stats = log_stats
        self.metrics_collector = metrics_collector
        self._workload_telemetry_enabled = workload_telemetry_enabled
        # FIXME: make prefix cache stats conditional on log_stats. We still need
        # this comment because when the log stats is enabled there are still
        # potential configs we could expose in the future.
        self.prefix_cache_stats = PrefixCacheStats() if log_stats else None

        self.coordinator = get_kv_cache_coordinator(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            use_eagle=self.use_eagle,
            enable_caching=self.enable_caching,
            enable_kv_cache_events=enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.metrics_collector,
        )
        self.num_kv_cache_groups = len(kv_cache_config.kv_cache_groups)
        self.block_pool = self.coordinator.block_pool
        self.kv_cache_config = kv_cache_config
        self.logical_block_state_table = LogicalBlockStateTable(
            workload_telemetry_enabled=workload_telemetry_enabled
        )
        self._elastic_cpu_backup_warning_counts: dict[str, int] = {}
        self._elastic_transition_failed_event_count = 0
        self._backup_debug_enabled = _elastic_backup_debug_enabled_from_env()
        self._backup_debug_interval_sec = _elastic_backup_debug_interval_sec_from_env()
        self._restore_debug_enabled = _elastic_backup_restore_debug_enabled_from_env()
        self._restore_debug_interval_sec = 20.0
        self._closed_loop_debug_enabled = (
            _elastic_closed_loop_debug_enabled_from_env()
        )
        self._hotpath_timing_debug = (
            os.environ.get("ELASTICKV_HOTPATH_TIMING_DEBUG", "") == "1"
        )
        self.sink_protect_pairs = _elastic_non_negative_int_from_env(
            "ELASTICKV_SINK_PROTECT_PAIRS", DEFAULT_SINK_PROTECT_PAIRS
        )
        self.recent_protect_pairs = _elastic_non_negative_int_from_env(
            "ELASTICKV_RECENT_PROTECT_PAIRS", DEFAULT_RECENT_PROTECT_PAIRS
        )
        self._hotpath_timing_stats = {} if self._hotpath_timing_debug else None
        self._last_backup_debug_log_at: float | None = None
        self._last_restore_debug_log_at: float | None = None
        self._cpu_full_backup_mismatch_events_total = 0
        self._pending_restore_targets: dict[
            tuple[str, int], tuple[int | None, KVCacheBlock, KVCacheBlock]
        ] = {}
        self._pending_restore_old_blocks: dict[
            ElasticKVBlockTableRemap, KVCacheBlock
        ] = {}
        self.free_demotion_successes = 0
        self.free_demoted_pairs = 0
        self.free_demoted_blocks = 0
        self.allocate_slots_failures_total = 0
        self.restore_candidates_checked = 0
        self.restore_intents_emitted = 0
        self.restore_load_tasks_submitted = 0
        self.restore_load_tasks_completed = 0
        self.restore_load_tasks_failed = 0
        self.restore_success_pairs = 0
        self.restore_failed_pairs = 0
        self.restore_cow_swaps = 0
        self.restore_old_base_blocks_freed = 0
        self.restore_skipped_cpu_not_native_full = 0
        self.restore_skipped_no_gpu_blocks = 0
        self.restore_pairs_visited = 0
        self.restore_candidate_requests_visited = 0
        self.restore_early_stop_budget_hit = 0
        self.restore_skipped_cap_limit = 0
        self.restore_skipped_inflight = 0
        self.restore_skipped_invalid_or_finished = 0
        self.restore_events_completed = 0
        self.restore_events_applied_success = 0
        self.restore_events_dropped_invalid = 0
        # Event-only SUBSET of restore_failed_pairs ("of which"), not a disjoint bucket:
        # restores never submitted because the pair's CPU FULL backing had
        # been evicted. Needed because restore_failed_pairs conflates the
        # finished-request rewrite with dropped-invalid events and cannot single this
        # condition out (scripts/evaluation/mi355x/STEP2_RESTORE_AUDIT_REPORT_zh.md).
        self.restore_missing_backing = 0
        self.base_metadata_unsafe_base_pairs_detected = 0
        self._logical_block_canonical_group_index = next(
            (
                i
                for i, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups)
                if not isinstance(kv_cache_group.kv_cache_spec, CrossAttentionSpec)
            ),
            None,
        )
        self._canonical_block_size = self._resolve_canonical_block_size()
        self.sync_existing_logical_blocks_calls = 0
        self.sync_scanned_blocks = 0

        # Pre-constructed KVCacheBlocks with no blocks, callers should use this
        # via create_kv_cache_blocks instead of creating new ones to avoid GC
        # overhead.
        #
        # We use nested tuples to ensure the empty KVCacheBlocks is immutable.
        self.empty_kv_cache_blocks = KVCacheBlocks(
            tuple(() for _ in range(self.num_kv_cache_groups))
        )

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

    def _resolve_canonical_block_size(self) -> int:
        canonical_group_index = self._logical_block_canonical_group_index
        if canonical_group_index is None:
            raise RuntimeError("ElasticKV requires a canonical KV cache group")

        single_type_managers = getattr(self.coordinator, "single_type_managers", None)
        if (
            single_type_managers is not None
            and canonical_group_index < len(single_type_managers)
        ):
            block_size = getattr(
                single_type_managers[canonical_group_index], "block_size", None
            )
            if block_size is not None:
                return int(block_size)

        kv_cache_group = self.kv_cache_config.kv_cache_groups[canonical_group_index]
        return int(kv_cache_group.kv_cache_spec.block_size)

    def _get_canonical_block_size(self) -> int:
        block_size = getattr(self, "_canonical_block_size", None)
        if block_size is None:
            block_size = self._resolve_canonical_block_size()
            self._canonical_block_size = block_size
        return int(block_size)

    def _safe_ratio(self, numerator: int, denominator: int) -> float:
        if denominator <= 0:
            return 0.0
        return numerator / denominator

    def _ensure_restore_debug_fields_initialized(self) -> None:
        if hasattr(self, "restore_pairs_visited"):
            return
        self._restore_debug_enabled = False
        self._restore_debug_interval_sec = 20.0
        self._last_restore_debug_log_at = None
        self.restore_pairs_visited = 0
        self.restore_candidate_requests_visited = 0
        self.restore_early_stop_budget_hit = 0
        self.restore_skipped_cap_limit = 0
        self.restore_skipped_inflight = 0
        self.restore_skipped_invalid_or_finished = 0
        self.restore_events_completed = 0
        self.restore_events_applied_success = 0
        self.restore_events_dropped_invalid = 0
        self.restore_missing_backing = 0
        if not hasattr(self, "restore_intents_emitted"):
            self.restore_intents_emitted = 0
        if not hasattr(self, "restore_skipped_cpu_not_native_full"):
            self.restore_skipped_cpu_not_native_full = 0
        if not hasattr(self, "restore_skipped_no_gpu_blocks"):
            self.restore_skipped_no_gpu_blocks = 0
        if not hasattr(self, "restore_old_base_blocks_freed"):
            self.restore_old_base_blocks_freed = 0
        if not hasattr(self, "_restore_worker_debug_snapshot"):
            self._restore_worker_debug_snapshot = {
                "elastic_restore_tasks_total": 0,
                "elastic_restore_jobs_submitted": 0,
                "elastic_restore_blocks_submitted": 0,
                "elastic_restore_avg_blocks_per_job": 0.0,
                "elastic_restore_max_blocks_per_job": 0,
                "elastic_restore_completion_events_total": 0,
                "elastic_restore_batched_jobs_completed": 0,
                "elastic_restore_batched_jobs_failed": 0,
            }

    def observe_restore_worker_debug_snapshot(
        self,
        snapshot: Mapping[str, int | float] | None,
    ) -> None:
        if not self._restore_debug_enabled or snapshot is None:
            return
        self._ensure_restore_debug_fields_initialized()
        self._restore_worker_debug_snapshot = {
            "elastic_restore_tasks_total": int(
                snapshot.get("elastic_restore_tasks_total", 0)
            ),
            "elastic_restore_jobs_submitted": int(
                snapshot.get("elastic_restore_jobs_submitted", 0)
            ),
            "elastic_restore_blocks_submitted": int(
                snapshot.get("elastic_restore_blocks_submitted", 0)
            ),
            "elastic_restore_avg_blocks_per_job": float(
                snapshot.get("elastic_restore_avg_blocks_per_job", 0.0)
            ),
            "elastic_restore_max_blocks_per_job": int(
                snapshot.get("elastic_restore_max_blocks_per_job", 0)
            ),
            "elastic_restore_completion_events_total": int(
                snapshot.get("elastic_restore_completion_events_total", 0)
            ),
            "elastic_restore_batched_jobs_completed": int(
                snapshot.get("elastic_restore_batched_jobs_completed", 0)
            ),
            "elastic_restore_batched_jobs_failed": int(
                snapshot.get("elastic_restore_batched_jobs_failed", 0)
            ),
        }

    def _format_restore_debug_summary(self) -> str:
        self._ensure_restore_debug_fields_initialized()
        restore_worker_snapshot = self._restore_worker_debug_snapshot
        return (
            "[ElasticKV][BackupRestoreDebug] "
            f"restore_pairs_visited={self.restore_pairs_visited} "
            f"restore_candidate_requests_visited={self.restore_candidate_requests_visited} "
            f"restore_intents_emitted={self.restore_intents_emitted} "
            f"restore_early_stop_budget_hit={self.restore_early_stop_budget_hit} "
            f"restore_skipped_no_free_blocks={self.restore_skipped_no_gpu_blocks} "
            f"restore_skipped_cap_limit={self.restore_skipped_cap_limit} "
            f"restore_skipped_inflight={self.restore_skipped_inflight} "
            f"restore_skipped_no_cpu_native_full={self.restore_skipped_cpu_not_native_full} "
            f"restore_skipped_invalid_or_finished={self.restore_skipped_invalid_or_finished} "
            f"restore_events_completed={self.restore_events_completed} "
            f"restore_events_applied_success={self.restore_events_applied_success} "
            f"restore_events_dropped_invalid={self.restore_events_dropped_invalid} "
            f"restore_old_base_blocks_freed={self.restore_old_base_blocks_freed} "
            f"elastic_restore_tasks_total={restore_worker_snapshot['elastic_restore_tasks_total']} "
            f"elastic_restore_jobs_submitted={restore_worker_snapshot['elastic_restore_jobs_submitted']} "
            f"elastic_restore_blocks_submitted={restore_worker_snapshot['elastic_restore_blocks_submitted']} "
            f"elastic_restore_avg_blocks_per_job={restore_worker_snapshot['elastic_restore_avg_blocks_per_job']:.3f} "
            f"elastic_restore_max_blocks_per_job={restore_worker_snapshot['elastic_restore_max_blocks_per_job']} "
            f"elastic_restore_completion_events_total={restore_worker_snapshot['elastic_restore_completion_events_total']} "
            f"elastic_restore_batched_jobs_completed={restore_worker_snapshot['elastic_restore_batched_jobs_completed']} "
            f"elastic_restore_batched_jobs_failed={restore_worker_snapshot['elastic_restore_batched_jobs_failed']}"
        )

    def _maybe_log_restore_debug_summary(self, *, force: bool = False) -> None:
        self._ensure_restore_debug_fields_initialized()
        if not self._restore_debug_enabled:
            return
        now = time.monotonic()
        if (
            not force
            and self._last_restore_debug_log_at is not None
            and (now - self._last_restore_debug_log_at)
            < self._restore_debug_interval_sec
        ):
            return
        self._last_restore_debug_log_at = now
        logger.info("%s", self._format_restore_debug_summary())

    def maybe_log_restore_debug_summary(self) -> None:
        self._maybe_log_restore_debug_summary()

    def _format_backup_debug_summary(self) -> str:
        return (
            "[ElasticKV][BackupStoreDebug] "
            f"cpu_full_backup_mismatch_events={self._cpu_full_backup_mismatch_events_total} "
        )

    def _maybe_log_backup_debug_summary(self, *, force: bool = False) -> None:
        if not self._backup_debug_enabled:
            return
        now = time.monotonic()
        if (
            not force
            and self._last_backup_debug_log_at is not None
            and (now - self._last_backup_debug_log_at) < self._backup_debug_interval_sec
        ):
            return
        self._last_backup_debug_log_at = now
        logger.info("%s", self._format_backup_debug_summary())

    def maybe_log_backup_debug_summary(self) -> None:
        self._maybe_log_backup_debug_summary()

    def _should_log_elastic_cpu_backup_warning(self, key: str) -> bool:
        count = self._elastic_cpu_backup_warning_counts.get(key, 0) + 1
        self._elastic_cpu_backup_warning_counts[key] = count
        return count <= 3 or count % 1000 == 0

    @property
    def usage(self) -> float:
        """Get the KV cache usage.

        Returns:
            The KV cache usage (between 0.0 and 1.0).
        """
        return self.block_pool.get_usage()

    def get_num_free_blocks(self) -> int:
        return self.block_pool.get_num_free_blocks()

    def get_workload_telemetry_resident_pair_counts(
        self,
    ) -> tuple[int, int] | None:
        return (
            self.logical_block_state_table.get_workload_telemetry_resident_pair_counts()
        )

    def make_prefix_cache_stats(self) -> PrefixCacheStats | None:
        """Get (and reset) the prefix cache stats.

        Returns:
            The current prefix caching stats, or None if logging is disabled.
        """
        if not self.log_stats:
            return None
        stats = self.prefix_cache_stats
        self.prefix_cache_stats = PrefixCacheStats()
        return stats

    def _get_canonical_request_blocks(self, request_id: str) -> list[KVCacheBlock]:
        if self._logical_block_canonical_group_index is None:
            return []
        return self.coordinator.get_blocks(request_id)[
            self._logical_block_canonical_group_index
        ]

    def _register_canonical_block_range(
        self,
        request_id: str,
        blocks: Sequence[KVCacheBlock],
        start_block_id_in_req: int,
        content_hashes: Sequence[bytes] | None = None,
    ) -> NativeRegisterSummaryUpdate:
        if self._logical_block_canonical_group_index is None:
            return NativeRegisterSummaryUpdate()

        state_table = self.logical_block_state_table
        native_full_pair_delta = 0
        needs_full_refresh = False
        touched_pair_before_counted: dict[int, bool] = {}
        touched_pair_requires_full_refresh: set[int] = set()

        for offset, block in enumerate(blocks):
            if block.is_null:
                continue
            block_id_in_req = start_block_id_in_req + offset
            content_hash = (
                content_hashes[block_id_in_req]
                if content_hashes is not None
                and block_id_in_req < len(content_hashes)
                else None
            )
            pair_id_in_req = block_id_in_req // 2
            pair_slot = block_id_in_req % 2
            pair = state_table.get_pair_by_request_pair_id_in_req(
                request_id, pair_id_in_req
            )
            if pair is not None:
                pair_id = pair.pair_id
                if pair_id not in touched_pair_before_counted:
                    touched_pair_before_counted[pair_id] = (
                        state_table._pair_is_complete(pair_id)
                        and pair.representation
                        == ElasticBlockRepresentation.NATIVE_FULL
                    )

                existing_gpu_block_id = (
                    pair.pair_gpu_block_id1
                    if pair_slot == 0
                    else pair.pair_gpu_block_id2
                )
                existing_record = state_table.get_by_request_block(
                    request_id=request_id,
                    block_id_in_req=block_id_in_req,
                )
                other_record = state_table.get_by_request_block(
                    request_id=request_id,
                    block_id_in_req=(pair_id_in_req * 2) + (1 - pair_slot),
                )
                if (
                    pair.representation
                    != ElasticBlockRepresentation.NATIVE_FULL
                    or pair.cpu_representation is not None
                    or pair.restore_target_gpu_block_id1 is not None
                    or pair.restore_target_gpu_block_id2 is not None
                    or existing_gpu_block_id is not None
                    or existing_record is not None
                    or other_record is None
                ):
                    touched_pair_requires_full_refresh.add(pair_id)

            if not self.enable_caching:
                try:
                    state_table.register_native_block(
                        request_id=request_id,
                        block_id_in_req=block_id_in_req,
                        native_block_id=block.block_id,
                        content_hash=content_hash,
                        refresh_request_entry=False,
                    )
                except ValueError as exc:
                    raise ValueError(
                        "Failed to register native logical block with prefix "
                        "caching disabled: "
                        f"request_id={request_id}, "
                        f"block_id_in_req={block_id_in_req}, "
                        f"native_block_id={block.block_id}"
                    ) from exc
            else:
                try:
                    state_table.register_native_block(
                        request_id=request_id,
                        block_id_in_req=block_id_in_req,
                        native_block_id=block.block_id,
                        content_hash=content_hash,
                        refresh_request_entry=False,
                    )
                except ValueError:
                    # Prefix-cache hits can legitimately share a native block across
                    # requests. Keep the state table scoped to uniquely-owned native
                    # blocks for now and skip those shared aliases.
                    needs_full_refresh = True
                    logger.debug(
                        "Skipping shared native block registration for request_id=%s "
                        "block_id_in_req=%d native_block_id=%d",
                        request_id,
                        block_id_in_req,
                        block.block_id,
                    )
                    continue

            pair_after = state_table.get_pair_by_request_pair_id_in_req(
                request_id, pair_id_in_req
            )
            if pair_after is None:
                needs_full_refresh = True
                continue
            touched_pair_before_counted.setdefault(pair_after.pair_id, False)

        for pair_id, before_counted in touched_pair_before_counted.items():
            pair = state_table.get_pair_by_id(pair_id)
            if pair is None:
                needs_full_refresh = True
                continue
            after_counted = (
                state_table._pair_is_complete(pair_id)
                and pair.representation == ElasticBlockRepresentation.NATIVE_FULL
            )
            if pair_id in touched_pair_requires_full_refresh:
                needs_full_refresh = True
                continue
            if before_counted:
                if not after_counted:
                    needs_full_refresh = True
                continue
            if after_counted:
                native_full_pair_delta += 1

        return NativeRegisterSummaryUpdate(
            native_full_pair_delta=native_full_pair_delta,
            needs_full_refresh=needs_full_refresh,
        )

    def _sync_existing_logical_blocks(self, request_id: str) -> None:
        """Best-effort resync helper for LogicalBlockStateTable.

        This is an O(number of request blocks / records) helper. Do not call it
        in the serving hot path. It should only be used for debug,
        prefix-caching-on paths, or special recovery flows. The default
        prefix-caching-off ElasticKV serving path should not call it.
        """
        self.sync_existing_logical_blocks_calls += 1
        if self._logical_block_canonical_group_index is None:
            return

        current_blocks = self._get_canonical_request_blocks(request_id)
        self.sync_scanned_blocks += len(current_blocks)
        current_native_block_ids = {
            block_idx: block.block_id
            for block_idx, block in enumerate(current_blocks)
            if not block.is_null
        }

        request_records = self.logical_block_state_table.get_request_records(request_id)
        registered_any = False
        for record in request_records:
            native_block_id = current_native_block_ids.get(record.block_id_in_req)
            if native_block_id is None:
                self.logical_block_state_table.remove_by_request_block(
                    request_id=request_id,
                    block_id_in_req=record.block_id_in_req,
                )
                continue
            if (
                self.logical_block_state_table.get_gpu_block_id_for_block(
                    request_id=request_id,
                    block_id_in_req=record.block_id_in_req,
                )
                != native_block_id
            ):
                self.logical_block_state_table.register_native_block(
                    request_id=request_id,
                    block_id_in_req=record.block_id_in_req,
                    native_block_id=native_block_id,
                    refresh_request_entry=False,
                )
                registered_any = True
        if registered_any:
            self.logical_block_state_table._refresh_request_entry(request_id)

    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int]:
        """Get the computed (cached) blocks for the request.
        Note that the computed blocks must be full.

        Args:
            request: The request to get the computed blocks.

        Returns:
            A tuple containing:
                - A list of blocks that are computed for the request.
                - The number of computed tokens.
        """
        # We skip finding the prefix cache hit when prefix caching is
        # disabled or the request is marked as skipping kv cache read
        # (which happens when the request requires prompt logprobs
        # or calls a pooling model with all pooling).
        if not self.enable_caching or request.skip_reading_prefix_cache:
            return self.empty_kv_cache_blocks, 0

        # NOTE: When all tokens hit the cache, we must recompute the last token
        # to obtain logits. Thus, set max_cache_hit_length to prompt_length - 1.
        # This can trigger recomputation of an entire block, rather than just
        # the single last token, because allocate_slots() requires
        # num_computed_tokens to be block-size aligned. Removing this limitation
        # could slightly improve performance in the future.
        max_cache_hit_length = request.num_tokens - 1
        computed_blocks, num_new_computed_tokens = (
            self.coordinator.find_longest_cache_hit(
                request.block_hashes, max_cache_hit_length
            )
        )

        if self.log_stats:
            assert self.prefix_cache_stats is not None
            self.prefix_cache_stats.record(
                num_tokens=request.num_tokens,
                num_hits=num_new_computed_tokens,
                preempted=request.num_preemptions > 0,
            )

        return self.create_kv_cache_blocks(computed_blocks), num_new_computed_tokens

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
    ) -> KVCacheBlocks | None:
        """Add slots for a request with new tokens to append.

        Args:
            request: The request to allocate slots.
            num_new_tokens: The number of new tokens to be allocated and computed.
            num_new_computed_tokens: The number of new computed tokens just
                hitting the prefix caching, excluding external tokens.
            new_computed_blocks: The cached blocks for the above new computed
                tokens, grouped as a tuple by kv cache groups.
            num_lookahead_tokens: The number of speculative tokens to allocate.
                This is used by spec decode proposers with kv-cache such
                as eagle.
            num_external_computed_tokens: The number of tokens that their
                KV caches are not cached by vLLM but cached by the connector.
            delay_cache_blocks: Whether to skip caching the blocks. This is
                used by P/D when allocating blocks used in a KV transfer
                which will complete in a future step.
            num_encoder_tokens: The number of encoder tokens to allocate for
                cross-attention in encoder-decoder models(e.g., Whisper).
                For decoder-only models, this should be 0.

        Blocks layout:
        ```
        ----------------------------------------------------------------------
        | < comp > | < new_comp > | < ext_comp >  | < new >  | < lookahead > |
        ----------------------------------------------------------------------
                                                  |   < to be computed >     |
        ----------------------------------------------------------------------
                                  |            < to be allocated >           |
        ----------------------------------------------------------------------
                                  | < to be cached (roughly, |
                                  | details below)>          |
        ----------------------------------------------------------------------
        | Prefix-cached tokens from either vLLM   |
        | or connector. Can be safely removed if  |
        | they are outside sliding window.        |
        ----------------------------------------------------------------------
        |   < cached by vLLM >    | not cached by |
                                  | vLLM, but     |
        | ref_cnt  | ref_cnt not  | cached by     |
        | increased| increased yet| connector     |
        ----------------------------------------------------------------------
        ```

        Abbrivations:

        ```
        comp      = request.num_computed_tokens
        new_comp  = num_new_computed_tokens
                  = len(new_computed_blocks) * block_size
        ext_comp  = num_external_computed_tokens, cached by the connector
        new       = num_new_tokens, including unverified draft tokens
        lookahead = num_lookahead_tokens
        ```

        NOTE: for new tokens which include both verified and unverified draft
        tokens, we only cache the verified tokens (by capping the number at
        `request.num_tokens`).

        The allocation has three stages:
        - Free unnecessary blocks in `comp` and check
           if we have sufficient free blocks (return None if not).
        - Handle prefix tokens (`comp + new_comp + ext_comp`):
            - Free unnecessary blocks (e.g. outside sliding window)
            - Allocate new blocks for `ext_comp` tokens inside
              sliding window
        - Allocate new blocks for tokens to be computed (`new + lookahead`)

        Returns:
            A list of new allocated blocks.
        """
        allocate_t0 = (
            time.perf_counter() if self._hotpath_timing_debug else None
        )
        # When loading KV data asynchronously, we may have zero new tokens to
        # compute while still allocating slots for externally computed tokens.
        if num_new_tokens == 0 and num_external_computed_tokens == 0:
            raise ValueError(
                "num_new_tokens must be greater than 0 when there are no "
                "external computed tokens"
            )

        if new_computed_blocks is not None:
            new_computed_block_list = new_computed_blocks.blocks
        else:
            new_computed_block_list = self.empty_kv_cache_blocks.blocks

        # The number of computed tokens is the number of computed tokens plus
        # the new prefix caching hits
        num_local_computed_tokens = (
            request.num_computed_tokens + num_new_computed_tokens
        )
        total_computed_tokens = min(
            num_local_computed_tokens + num_external_computed_tokens,
            self.max_model_len,
        )
        num_tokens_main_model = total_computed_tokens + num_new_tokens
        num_tokens_need_slot = min(
            num_tokens_main_model + num_lookahead_tokens,
            self.max_model_len,
        )

        # Free the blocks that are skipped during the attention computation
        # (e.g., tokens outside the sliding window).
        # We can do this even if we cannot schedule this request due to
        # insufficient free blocks.
        # Should call this function before allocating new blocks to reduce
        # the number of evicted blocks.
        self.remove_skipped_blocks(request.request_id, total_computed_tokens)

        num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens_need_slot,
            new_computed_blocks=new_computed_block_list,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=num_local_computed_tokens
            + num_external_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
        )

        if num_blocks_to_allocate > self.block_pool.get_num_free_blocks():
            # Cannot allocate new blocks
            if allocate_t0 is not None:
                self._record_hotpath_time(
                    "kv_allocate_slots", time.perf_counter() - allocate_t0
                )
            return None

        if (
            new_computed_block_list is not self.empty_kv_cache_blocks.blocks
            or num_external_computed_tokens > 0
        ):
            request_summary_native_full_delta = 0
            request_summary_needs_refresh = False
            canonical_blocks_before_computed = len(
                self._get_canonical_request_blocks(request.request_id)
            )
            # Append the new computed blocks to the request blocks until now to
            # avoid the case where the new blocks cannot be allocated.
            self.coordinator.allocate_new_computed_blocks(
                request_id=request.request_id,
                new_computed_blocks=new_computed_block_list,
                num_local_computed_tokens=num_local_computed_tokens,
                num_external_computed_tokens=num_external_computed_tokens,
            )
            canonical_blocks_after_computed = self._get_canonical_request_blocks(
                request.request_id
            )
            summary_update = self._register_canonical_block_range(
                request_id=request.request_id,
                blocks=canonical_blocks_after_computed[canonical_blocks_before_computed:],
                start_block_id_in_req=canonical_blocks_before_computed,
                content_hashes=request.block_hashes,
            )
            request_summary_native_full_delta += (
                summary_update.native_full_pair_delta
            )
            request_summary_needs_refresh |= summary_update.needs_full_refresh
        else:
            request_summary_native_full_delta = 0
            request_summary_needs_refresh = False

        new_blocks = self.coordinator.allocate_new_blocks(
            request.request_id,
            num_tokens_need_slot,
            num_tokens_main_model,
            num_encoder_tokens,
        )
        canonical_new_blocks = (
            new_blocks[self._logical_block_canonical_group_index]
            if self._logical_block_canonical_group_index is not None
            else []
        )
        if canonical_new_blocks:
            canonical_blocks_after_allocation = self._get_canonical_request_blocks(
                request.request_id
            )
            canonical_start_index = (
                len(canonical_blocks_after_allocation) - len(canonical_new_blocks)
            )
            summary_update = self._register_canonical_block_range(
                request_id=request.request_id,
                blocks=canonical_new_blocks,
                start_block_id_in_req=canonical_start_index,
                content_hashes=request.block_hashes,
            )
            request_summary_native_full_delta += (
                summary_update.native_full_pair_delta
            )
            request_summary_needs_refresh |= summary_update.needs_full_refresh
        if request_summary_needs_refresh:
            self.logical_block_state_table._refresh_request_entry(request.request_id)
        elif request_summary_native_full_delta > 0:
            request_entry = self.logical_block_state_table.get_request_entry(
                request.request_id
            )
            if request_entry is None:
                self.logical_block_state_table._refresh_request_entry(
                    request.request_id
                )
            else:
                request_entry.num_native_full_pairs += request_summary_native_full_delta

        # P/D: delay caching blocks if we have to recv from
        # remote. Update state for locally cached blocks.
        if not self.enable_caching or delay_cache_blocks:
            if allocate_t0 is not None:
                self._record_hotpath_time(
                    "kv_allocate_slots", time.perf_counter() - allocate_t0
                )
            return self.create_kv_cache_blocks(new_blocks)

        # NOTE(woosuk): We want to commit (cache) up to num_local_computed_tokens
        # + num_external_computed_tokens + num_new_tokens, but must exclude
        # "non-committable" tokens (e.g., draft tokens that could be rejected).
        # Therefore, we cap the number at `request.num_tokens`, ensuring only
        # "finalized" tokens are cached.
        num_tokens_to_cache = min(
            total_computed_tokens + num_new_tokens,
            request.num_tokens,
        )
        self.coordinator.cache_blocks(request, num_tokens_to_cache)

        if allocate_t0 is not None:
            self._record_hotpath_time(
                "kv_allocate_slots", time.perf_counter() - allocate_t0
            )
        return self.create_kv_cache_blocks(new_blocks)

    def free(self, request: Request) -> None:
        """Free the blocks allocated for the request.
        We free the blocks in reverse order so that the tail blocks are evicted
        first when caching is enabled.

        Args:
            request: The request to free the blocks.
        """
        self.coordinator.free(request.request_id)
        self.logical_block_state_table.remove_request(request.request_id)

    def get_elastic_attention_request_metadata(
        self,
        request_id: str,
        *,
        historical_computed_frontier: int | None,
    ) -> ElasticAttentionRequestMetadata | None:
        if historical_computed_frontier is None:
            return None
        block_size = self._get_canonical_block_size()
        metadata = self.logical_block_state_table.get_elastic_attention_request_metadata(
            request_id,
            block_size=block_size,
            historical_computed_frontier=historical_computed_frontier,
        )
        if not self._closed_loop_debug_enabled:
            return metadata
        request_entry = self.logical_block_state_table.get_request_entry(request_id)
        if request_entry is None or request_entry.num_base_pairs == 0:
            return metadata

        base_pairs_in_metadata = (
            set(metadata.base_pair_ids_in_req) if metadata is not None else set()
        )
        for pair_id in request_entry.pair_ids:
            pair = self.logical_block_state_table.get_pair_by_id(pair_id)
            if (
                pair is None
                or pair.representation != ElasticBlockRepresentation.BASE
                or not self.logical_block_state_table._pair_is_complete(pair_id)
            ):
                continue
            if pair.pair_id_in_req in base_pairs_in_metadata:
                continue
            if not self.logical_block_state_table._is_pair_within_historical_prefix(
                pair,
                block_size=block_size,
                historical_computed_frontier=historical_computed_frontier,
            ):
                self.base_metadata_unsafe_base_pairs_detected += 1
                logger.warning_once(
                    "Skipping BASE attention metadata outside historical prefix: "
                    "request_id=%s pair_id=%d pair_id_in_req=%d "
                    "historical_computed_frontier=%d",
                    request_id,
                    pair.pair_id,
                    pair.pair_id_in_req,
                    historical_computed_frontier,
                )
        return metadata

    def get_request_readiness(self, request_id: str) -> ElasticRequestReadiness:
        return self.logical_block_state_table.get_request_readiness(request_id)

    def _get_request_block_list(self, request_id: str) -> list[KVCacheBlock]:
        if self._logical_block_canonical_group_index is None:
            raise RuntimeError("ElasticKV requires a canonical KV cache group")
        return self.coordinator.get_blocks(request_id)[self._logical_block_canonical_group_index]

    def estimate_num_blocks_to_allocate_for_running_request(
        self,
        request: Request,
        *,
        num_new_tokens: int,
        num_lookahead_tokens: int = 0,
        num_encoder_tokens: int = 0,
    ) -> int:
        if num_new_tokens <= 0:
            return 0
        total_computed_tokens = min(request.num_computed_tokens, self.max_model_len)
        num_tokens_main_model = min(
            total_computed_tokens + num_new_tokens,
            self.max_model_len,
        )
        num_tokens_need_slot = min(
            num_tokens_main_model + num_lookahead_tokens,
            self.max_model_len,
        )
        return self.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens_need_slot,
            new_computed_blocks=self.empty_kv_cache_blocks.blocks,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=total_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
        )

    def is_native_full_pair_demotable(
        self, pair_id: int, *, historical_computed_frontier: int | None = None
    ) -> bool:
        pair = self.logical_block_state_table.get_pair_by_id(pair_id)
        if (
            pair is None
            or not self.logical_block_state_table._is_pair_native_full_demotable(pair)
        ):
            return False
        block_size = self._get_canonical_block_size()
        if historical_computed_frontier is None:
            return False
        if not self.logical_block_state_table._is_pair_within_historical_prefix(
            pair,
            block_size=block_size,
            historical_computed_frontier=historical_computed_frontier,
        ):
            return False
        if self._is_pair_fidelity_protected(
            pair_id_in_req=pair.pair_id_in_req,
            historical_computed_frontier=historical_computed_frontier,
            block_size=block_size,
        ):
            return False
        request_blocks = self._get_request_block_list(pair.request_id)
        slot_idx_a = pair.pair_id_in_req * 2
        slot_idx_b = slot_idx_a + 1
        if slot_idx_b >= len(request_blocks):
            return False
        block_a = request_blocks[slot_idx_a]
        block_b = request_blocks[slot_idx_b]
        if block_a.is_null or block_b.is_null:
            return False
        if (
            block_a.block_id != pair.pair_gpu_block_id1
            or block_b.block_id != pair.pair_gpu_block_id2
        ):
            return False
        if block_a.ref_cnt != 1 or block_b.ref_cnt != 1:
            return False
        return True

    def _is_pair_fidelity_protected(
        self,
        *,
        pair_id_in_req: int,
        historical_computed_frontier: int,
        block_size: int,
    ) -> bool:
        return _is_pair_fidelity_protected(
            pair_id_in_req=pair_id_in_req,
            historical_computed_frontier=historical_computed_frontier,
            block_size=block_size,
            sink_protect_pairs=getattr(
                self, "sink_protect_pairs", DEFAULT_SINK_PROTECT_PAIRS
            ),
            recent_protect_pairs=getattr(
                self, "recent_protect_pairs", DEFAULT_RECENT_PROTECT_PAIRS
            ),
        )

    def collect_hotpath_demotion_candidate_pairs(
        self,
        request_ids_in_victim_order: Sequence[str],
        *,
        target_pairs: int,
        request_historical_frontiers: Mapping[str, int] | None = None,
    ) -> tuple[HotpathNativeFullDemotionCandidate, ...]:
        if target_pairs <= 0:
            return ()
        block_size = self._get_canonical_block_size()
        candidates: list[HotpathNativeFullDemotionCandidate] = []
        for request_id in request_ids_in_victim_order:
            request_entry = self.logical_block_state_table.get_request_entry(request_id)
            if request_entry is None:
                continue
            if request_entry.num_native_full_pairs == 0:
                continue
            historical_computed_frontier = None
            if request_historical_frontiers is not None:
                historical_computed_frontier = request_historical_frontiers.get(
                    request_id
                )
            if historical_computed_frontier is None:
                continue
            for pair_id in request_entry.pair_ids:
                if len(candidates) >= target_pairs:
                    return tuple(candidates)
                pair = self.logical_block_state_table.get_pair_by_id(pair_id)
                if (
                    pair is not None
                    and self.logical_block_state_table._is_pair_native_full_demotable(pair)
                    and not self.logical_block_state_table._is_pair_within_historical_prefix(
                        pair,
                        block_size=block_size,
                        historical_computed_frontier=historical_computed_frontier,
                    )
                ):
                    continue
                if not self.is_native_full_pair_demotable(
                    pair_id,
                    historical_computed_frontier=historical_computed_frontier,
                ):
                    continue
                assert (
                    pair is not None
                    and pair.pair_gpu_block_id1 is not None
                    and pair.pair_gpu_block_id2 is not None
                )
                candidates.append(
                    HotpathNativeFullDemotionCandidate(
                        request_id=pair.request_id,
                        pair_id=pair_id,
                        pair_id_in_req=pair.pair_id_in_req,
                        pair_gpu_block_id1=pair.pair_gpu_block_id1,
                        pair_gpu_block_id2=pair.pair_gpu_block_id2,
                    )
                )
        return tuple(candidates)

    def classify_hotpath_demotion_candidate_staleness(
        self,
        candidate: HotpathNativeFullDemotionCandidate,
        *,
        historical_computed_frontier: int | None,
    ) -> str | None:
        request_entry = self.logical_block_state_table.get_request_entry(
            candidate.request_id
        )
        if request_entry is None:
            return "missing_request"

        pair = self.logical_block_state_table.get_pair_by_id(candidate.pair_id)
        if pair is None or pair.request_id != candidate.request_id:
            return "pair_not_found"
        if pair.representation != ElasticBlockRepresentation.NATIVE_FULL:
            return "pair_not_native_full"
        if not self.logical_block_state_table._has_pair_cpu_native_full_backing_ready(
            pair
        ):
            return "cpu_backing_not_ready"
        if pair.keep_full:
            return "inflight_or_protected"
        if historical_computed_frontier is None:
            return "not_historical_prefix"

        block_size = self._get_canonical_block_size()
        if not self.logical_block_state_table._is_pair_within_historical_prefix(
            pair,
            block_size=block_size,
            historical_computed_frontier=historical_computed_frontier,
        ):
            return "not_historical_prefix"
        if self._is_pair_fidelity_protected(
            pair_id_in_req=pair.pair_id_in_req,
            historical_computed_frontier=historical_computed_frontier,
            block_size=block_size,
        ):
            return "fidelity_protected"

        request_blocks = self._get_request_block_list(candidate.request_id)
        slot_idx_a = pair.pair_id_in_req * 2
        slot_idx_b = slot_idx_a + 1
        if slot_idx_b >= len(request_blocks):
            return "block_id_mismatch"
        block_a = request_blocks[slot_idx_a]
        block_b = request_blocks[slot_idx_b]
        if block_a.is_null or block_b.is_null:
            return "block_id_mismatch"
        if (
            pair.pair_gpu_block_id1 != candidate.pair_gpu_block_id1
            or pair.pair_gpu_block_id2 != candidate.pair_gpu_block_id2
            or block_a.block_id != candidate.pair_gpu_block_id1
            or block_b.block_id != candidate.pair_gpu_block_id2
        ):
            return "block_id_mismatch"
        if block_a.ref_cnt != 1 or block_b.ref_cnt != 1:
            return "inflight_or_protected"
        return None

    def filter_hotpath_demotion_candidates(
        self,
        candidates: Sequence[HotpathNativeFullDemotionCandidate],
        *,
        request_historical_frontiers: Mapping[str, int] | None = None,
    ) -> tuple[HotpathNativeFullDemotionCandidate, ...]:
        valid_candidates: list[HotpathNativeFullDemotionCandidate] = []
        for candidate in candidates:
            reason = self.classify_hotpath_demotion_candidate_staleness(
                candidate,
                historical_computed_frontier=(
                    None
                    if request_historical_frontiers is None
                    else request_historical_frontiers.get(candidate.request_id)
                ),
            )
            if reason is not None:
                continue
            valid_candidates.append(candidate)
        return tuple(valid_candidates)

    def commit_hotpath_native_full_pairs_to_base(
        self,
        candidates: Sequence[HotpathNativeFullDemotionCandidate],
        *,
        request_historical_frontiers: Mapping[str, int] | None = None,
    ) -> tuple[int, int]:
        demoted_pairs = 0
        freed_blocks = 0
        dirty_request_ids: set[str] = set()
        evict_block_ids: set[int] = set()
        free_blocks_batch = []
        for candidate in candidates:
            reason = self.classify_hotpath_demotion_candidate_staleness(
                candidate,
                historical_computed_frontier=(
                    None
                    if request_historical_frontiers is None
                    else request_historical_frontiers.get(candidate.request_id)
                ),
            )
            if reason is not None:
                raise RuntimeError(
                    "Hotpath demotion candidate became stale after kernel "
                    f"execution: pair_id={candidate.pair_id} reason={reason}"
                )
            pair = self.logical_block_state_table.get_pair_by_id(candidate.pair_id)
            assert pair is not None and pair.pair_gpu_block_id1 is not None
            telemetry_residency_before = (
                self.logical_block_state_table._classify_workload_telemetry_residency(
                    pair
                )
                if self._workload_telemetry_enabled
                else None
            )
            request_blocks = self._get_request_block_list(pair.request_id)
            slot_idx_a = pair.pair_id_in_req * 2
            slot_idx_b = slot_idx_a + 1
            block_a = request_blocks[slot_idx_a]
            block_b = request_blocks[slot_idx_b]
            request_blocks[slot_idx_b] = self.block_pool.null_block
            evict_block_ids.add(block_a.block_id)
            free_blocks_batch.append(block_b)
            self.logical_block_state_table.gpu_block_to_pair_slot.pop(
                block_b.block_id, None
            )
            pair.pair_gpu_block_id2 = None
            pair.representation = ElasticBlockRepresentation.BASE
            if telemetry_residency_before is not None:
                state_table = self.logical_block_state_table
                state_table._commit_workload_telemetry_residency_change(
                    telemetry_residency_before, pair
                )
            dirty_request_ids.add(pair.request_id)
            demoted_pairs += 1
            freed_blocks += 1
        if evict_block_ids:
            self.block_pool.evict_blocks(evict_block_ids)
        if free_blocks_batch:
            self.block_pool.free_blocks(free_blocks_batch)
        for request_id in dirty_request_ids:
            self.logical_block_state_table._refresh_request_entry(request_id)
        return demoted_pairs, freed_blocks

    def build_restore_intent(
        self,
        request_id: str,
        pair_id: int,
        *,
        operation_id: int | None = None,
        refresh_request_entry: bool = True,
    ) -> ElasticKVRestoreTaskIntent | None:
        self._ensure_restore_debug_fields_initialized()
        pair = self.logical_block_state_table.get_pair_by_id(pair_id)
        if pair is None or pair.request_id != request_id:
            self.restore_skipped_invalid_or_finished += 1
            self._maybe_log_restore_debug_summary()
            return None
        self.restore_candidates_checked += 1
        if (
            pair.restore_target_gpu_block_id1 is not None
            or pair.restore_target_gpu_block_id2 is not None
        ):
            self.restore_skipped_inflight += 1
            self._maybe_log_restore_debug_summary()
            return None
        if pair.cpu_representation != ElasticBlockRepresentation.NATIVE_FULL:
            self.restore_skipped_cpu_not_native_full += 1
            self._maybe_log_restore_debug_summary()
            return None
        cpu_sub_index1 = self.logical_block_state_table.get_pair_cpu_block_sub_index(
            pair_id, 0
        )
        cpu_sub_index2 = self.logical_block_state_table.get_pair_cpu_block_sub_index(
            pair_id, 1
        )
        if cpu_sub_index1 is None or cpu_sub_index2 is None:
            self.restore_skipped_invalid_or_finished += 1
            self._maybe_log_restore_debug_summary()
            return None
        if not self.logical_block_state_table._is_pair_restore_ready(pair):
            self.restore_skipped_invalid_or_finished += 1
            self._maybe_log_restore_debug_summary()
            return None
        record1 = self.logical_block_state_table._get_record_for_pair_slot(pair_id, 0)
        record2 = self.logical_block_state_table._get_record_for_pair_slot(pair_id, 1)
        if (
            record1 is None
            or record2 is None
            or record1.cpu_backing_store_hash is None
            or record2.cpu_backing_store_hash is None
        ):
            self.restore_skipped_invalid_or_finished += 1
            self._maybe_log_restore_debug_summary()
            return None
        assert pair.pair_cpu_block_id1 is not None and pair.pair_cpu_block_id2 is not None
        free_blocks = self.block_pool.get_num_free_blocks()
        if free_blocks < 2:
            self.restore_skipped_no_gpu_blocks += 1
            self._maybe_log_restore_debug_summary()
            return None
        try:
            target_block1, target_block2 = self.block_pool.get_new_blocks(2)
        except ValueError:
            self.restore_skipped_no_gpu_blocks += 1
            self._maybe_log_restore_debug_summary()
            return None
        try:
            self.logical_block_state_table.mark_restore_submitted(
                pair_id,
                target_gpu_block_id1=target_block1.block_id,
                target_gpu_block_id2=target_block2.block_id,
                refresh=refresh_request_entry,
            )
        except Exception:
            self.block_pool.free_blocks([target_block2, target_block1])
            raise
        self._pending_restore_targets[(request_id, pair_id)] = (
            operation_id,
            target_block1,
            target_block2,
        )
        self.restore_intents_emitted += 1
        self.restore_load_tasks_submitted += 1
        return ElasticKVRestoreTaskIntent(
            request_id=request_id,
            pair_id=pair_id,
            pair_id_in_req=pair.pair_id_in_req,
            pair_cpu_block_id1=pair.pair_cpu_block_id1,
            pair_cpu_block_sub_index1=cpu_sub_index1,
            pair_cpu_block_id2=pair.pair_cpu_block_id2,
            pair_cpu_block_sub_index2=cpu_sub_index2,
            target_gpu_block_id1=target_block1.block_id,
            target_gpu_block_id2=target_block2.block_id,
            pair_cpu_store_hash1=record1.cpu_backing_store_hash,
            pair_cpu_store_hash2=record2.cpu_backing_store_hash,
            operation_id=operation_id,
        )

    def mark_elastic_cpu_reloads_pending(
        self, targets: Sequence[ElasticKVReloadTarget]
    ) -> None:
        for target in targets:
            try:
                self.logical_block_state_table.mark_cpu_full_reload_pending(
                    request_id=target.request_id,
                    block_id_in_req=target.logical_block_id_in_req,
                    native_block_id=target.native_block_id,
                    cpu_block_id=target.cpu_block_id,
                    cpu_block_sub_index=target.cpu_block_sub_index,
                    logical_content_hash=target.logical_content_hash,
                    offloaded_block_hash=target.offloaded_block_hash,
                )
            except ValueError:
                # The native load still proceeds, but unproven provenance must
                # remain ineligible as an Elastic exact CPU backing.
                continue

    def apply_elastic_cpu_backup_events(
        self,
        events: Sequence[
            ElasticKVBackupCompletedEvent | ElasticKVCPUBackingInvalidatedEvent
        ],
    ) -> None:
        for event in events:
            if isinstance(event, ElasticKVCPUBackingInvalidatedEvent):
                self.logical_block_state_table.invalidate_cpu_backing_by_store_hash(
                    event.offloaded_block_hash
                )
                continue
            try:
                status = self.logical_block_state_table.mark_cpu_full_backup_completed(
                    request_id=event.request_id,
                    block_id_in_req=event.logical_block_id_in_req,
                    native_block_id=event.native_block_id,
                    cpu_block_id=event.cpu_block_id,
                    cpu_block_sub_index=event.cpu_block_sub_index,
                    logical_content_hash=event.logical_content_hash,
                    offloaded_block_hash=event.offloaded_block_hash,
                    source=event.source,
                    refresh=False,
                )
            except ValueError as exc:
                warning_key = (
                    "native_block_mismatch"
                    if "Native block mismatch" in str(exc)
                    else "conflicting_cpu_full_backup"
                )
                self._cpu_full_backup_mismatch_events_total += 1
                if self._should_log_elastic_cpu_backup_warning(warning_key):
                    logger.warning("Ignoring invalid ElasticKV CPU FULL backup event: %s", exc)
                continue
            if status == "missing":
                if self.logical_block_state_table.has_request(event.request_id):
                    if self._should_log_elastic_cpu_backup_warning(
                        "unknown_live_block"
                    ):
                        logger.warning(
                            "ElasticKV CPU FULL backup event for live request has "
                            "missing block: request_id=%s logical_block_id_in_req=%d "
                            "native_block_id=%d",
                            event.request_id,
                            event.logical_block_id_in_req,
                            event.native_block_id,
                )
                continue
            if status == "duplicate_idempotent":
                continue
        self._maybe_log_backup_debug_summary()

    def apply_elastic_transition_events(self, events: Sequence[object]) -> None:
        for event in events:
            try:
                status = self.logical_block_state_table.apply_transition_completion(event)
            except ValueError as exc:
                if self._should_log_elastic_cpu_backup_warning(
                    "invalid_transition_completion"
                ):
                    logger.warning(
                        "Ignoring invalid ElasticTransition completion event: %s", exc
                    )
                continue
            if status == "missing":
                if self._should_log_elastic_cpu_backup_warning(
                    "missing_transition_pair"
                ):
                    logger.warning(
                        "ElasticTransition completion event references unknown pair: "
                        "request_id=%s pair_id=%s task_type=%s",
                        getattr(event, "request_id", "<unknown>"),
                        getattr(event, "pair_id", "<unknown>"),
                        getattr(getattr(event, "task_type", None), "value", getattr(event, "task_type", None)),
                    )
                continue
            if status == "failed":
                self._elastic_transition_failed_event_count += 1
        self._maybe_log_backup_debug_summary()

    def _ensure_restore_remap_fields_initialized(self) -> None:
        # Some focused tests construct the manager without calling __init__.
        if not hasattr(self, "_pending_restore_old_blocks"):
            self._pending_restore_old_blocks = {}

    def acknowledge_elastic_block_table_remaps(
        self, remaps: Sequence[ElasticKVBlockTableRemap]
    ) -> None:
        """Release COW source pages after every worker applied the remap."""
        if not remaps:
            return
        self._ensure_restore_debug_fields_initialized()
        self._ensure_restore_remap_fields_initialized()
        old_blocks = [
            old_block
            for remap in remaps
            if (old_block := self._pending_restore_old_blocks.pop(remap, None))
            is not None
        ]
        if old_blocks:
            self.block_pool.free_blocks(old_blocks)
            self.restore_old_base_blocks_freed += len(old_blocks)

    def apply_elastic_restore_events(
        self, events: Sequence[ElasticKVRestoreCompletedEvent]
    ) -> list[ElasticKVBlockTableRemap]:
        self._ensure_restore_debug_fields_initialized()
        self._ensure_restore_remap_fields_initialized()
        dirty_request_ids: set[str] = set()
        block_table_remaps: list[ElasticKVBlockTableRemap] = []
        for event in events:
            self.restore_events_completed += 1
            key = (event.request_id, event.pair_id)
            pending_targets = self._pending_restore_targets.get(key)
            if pending_targets is None:
                self.restore_events_dropped_invalid += 1
                continue
            operation_id, target_block1, target_block2 = pending_targets
            if event.operation_id != operation_id:
                self.restore_events_dropped_invalid += 1
                continue
            self._pending_restore_targets.pop(key)
            pair = self.logical_block_state_table.get_pair_by_id(event.pair_id)
            if pair is None:
                self.block_pool.free_blocks([target_block2, target_block1])
                self.restore_events_dropped_invalid += 1
                continue
            if event.success:
                try:
                    request_blocks = self._get_request_block_list(event.request_id)
                    slot_idx_a = pair.pair_id_in_req * 2
                    slot_idx_b = slot_idx_a + 1
                    if slot_idx_a >= len(request_blocks):
                        raise IndexError("restore target slot is out of range")
                    old_base_block = request_blocks[slot_idx_a]
                    if slot_idx_b >= len(request_blocks):
                        raise IndexError("restore pair tail slot is out of range")
                    if old_base_block.block_id != pair.pair_gpu_block_id1:
                        raise ValueError(
                            "restore source block does not match logical BASE state"
                        )
                    if not request_blocks[slot_idx_b].is_null:
                        raise ValueError(
                            "restore pair tail slot must contain the null block"
                        )
                    if (
                        target_block1.block_id != event.target_gpu_block_id1
                        or target_block2.block_id != event.target_gpu_block_id2
                    ):
                        raise ValueError(
                            "restore completion block IDs do not match allocated targets"
                        )
                except Exception:
                    self.block_pool.free_blocks([target_block2, target_block1])
                    cleanup_status = self.logical_block_state_table.apply_restore_completion(
                        ElasticKVRestoreCompletedEvent(
                            request_id=event.request_id,
                            pair_id=event.pair_id,
                            target_gpu_block_id1=target_block1.block_id,
                            target_gpu_block_id2=target_block2.block_id,
                            success=False,
                            error_message="restore_apply_invalid_request_or_pair",
                            operation_id=operation_id,
                        ),
                        refresh=False,
                    )
                    if cleanup_status == "applied":
                        dirty_request_ids.add(event.request_id)
                    self.restore_events_dropped_invalid += 1
                    continue
                status = self.logical_block_state_table.apply_restore_completion(
                    event, refresh=False
                )
                if status != "applied":
                    raise RuntimeError(
                        "successful restore completion did not update logical state"
                    )
                request_blocks[slot_idx_a] = target_block1
                request_blocks[slot_idx_b] = target_block2
                canonical_group_index = self._logical_block_canonical_group_index
                assert canonical_group_index is not None
                remap = ElasticKVBlockTableRemap(
                    request_id=event.request_id,
                    pair_id=event.pair_id,
                    pair_id_in_req=pair.pair_id_in_req,
                    kv_cache_group_index=canonical_group_index,
                    target_gpu_block_id1=event.target_gpu_block_id1,
                    target_gpu_block_id2=event.target_gpu_block_id2,
                )
                self._pending_restore_old_blocks[remap] = old_base_block
                block_table_remaps.append(remap)
                self.restore_cow_swaps += 1
            else:
                self.block_pool.free_blocks([target_block2, target_block1])
                status = self.logical_block_state_table.apply_restore_completion(
                    event, refresh=False
                )
            if status == "applied":
                dirty_request_ids.add(event.request_id)
                self.restore_load_tasks_completed += 1
                self.restore_success_pairs += 1
                self.restore_events_applied_success += 1
            elif status == "failed":
                self.restore_load_tasks_failed += 1
                self.restore_failed_pairs += 1
                if event.error_message == ELASTIC_RESTORE_MISSING_BACKING:
                    self.restore_missing_backing += 1
        for request_id in dirty_request_ids:
            self.logical_block_state_table._refresh_request_entry(request_id)
        self._maybe_log_restore_debug_summary()
        return block_table_remaps

    def remove_skipped_blocks(
        self, request_id: str, total_computed_tokens: int
    ) -> None:
        """Remove the blocks that are no longer needed from `blocks` and replace
        the removed blocks with null_block.

        Args:
            request_id: The request ID.
            total_computed_tokens: The total number of computed tokens, including
                local computed tokens and external computed tokens.
        """
        remove_t0 = (
            time.perf_counter() if self._hotpath_timing_debug else None
        )
        self.coordinator.remove_skipped_blocks(request_id, total_computed_tokens)
        if self.enable_caching:
            self._sync_existing_logical_blocks(request_id)
        if remove_t0 is not None:
            self._record_hotpath_time(
                "remove_skipped_blocks", time.perf_counter() - remove_t0
            )

    def evict_blocks(self, block_ids: set[int]) -> None:
        """evict blocks from the prefix cache by their block IDs.

        Args:
            block_ids: Set of block IDs to evict from cache.
        """
        self.block_pool.evict_blocks(block_ids)

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache. This function may be used in RLHF
        flows to invalidate prefix caching after the weights are updated,
        or used for resetting prefix caching status for benchmarking.

        Returns:
            bool: True if the prefix cache is successfully reset,
            False otherwise.
        """
        if not self.block_pool.reset_prefix_cache():
            return False
        if self.log_stats:
            assert self.prefix_cache_stats is not None
            self.prefix_cache_stats.reset = True
        return True

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        """Calculate the number of common prefix blocks for each kv cache group.

        The function selects a running request and iterates through its blocks.
        A block is considered a common prefix block if ALL requests with
        allocated KV cache share it (i.e., ref_cnt equals the number of entries
        in req_to_blocks).

        NOTE(woosuk): The number of requests with allocated KV cache is **greater
        than or equal to** the number of requests scheduled in the current step.
        This is because having allocated KV cache only indicates that:
        1. The request has not yet finished, and
        2. The request holds its blocks unfreed.

        While all scheduled requests must have allocated KV cache, the inverse
        is not necessarily true. There may be requests with allocated KV cache
        that are not scheduled in the current step.

        This can result in an edge case where the number of common prefix blocks
        is 0, even though all scheduled requests share a common prefix. This
        occurs because there may be unscheduled requests that do not share the
        common prefix. Currently, this case cannot be easily detected, so the
        function returns 0 in such cases.

        Args:
            running_request_id: The request ID of any running request, used to
                identify the common prefix blocks.

        Returns:
            list[int]: The number of common prefix blocks for each kv cache
            group.
        """
        return self.coordinator.get_num_common_prefix_blocks(running_request_id)

    def take_events(self) -> list[KVCacheEvent]:
        """Take the KV cache events from the block pool.

        Returns:
            A list of KV cache events.
        """
        return self.block_pool.take_events()

    def get_blocks(self, request_id: str) -> KVCacheBlocks:
        """Get the blocks of a request."""
        return self.create_kv_cache_blocks(self.coordinator.get_blocks(request_id))

    def get_block_ids(self, request_id: str) -> tuple[list[int], ...]:
        """Get the block ids of a request."""
        return self.get_blocks(request_id).get_block_ids()

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """Cache the blocks for the request, if enabled.

        Args:
            request: The request to cache the blocks.
            num_computed_tokens: The number of computed tokens, including tokens
                that are already cached and tokens to be cached.
        """
        if self.enable_caching:
            self.coordinator.cache_blocks(request, num_computed_tokens)

    def create_kv_cache_blocks(
        self, blocks: tuple[list[KVCacheBlock], ...]
    ) -> KVCacheBlocks:
        # Only create new KVCacheBlocks for non-empty blocks
        return KVCacheBlocks(blocks) if any(blocks) else self.empty_kv_cache_blocks
