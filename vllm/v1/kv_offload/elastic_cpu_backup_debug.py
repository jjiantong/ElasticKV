# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field


def elastic_kv_cpu_backup_debug_enabled() -> bool:
    return os.environ.get("ELASTIC_KV_CPU_BACKUP_DEBUG", "0") == "1"


def elastic_kv_cpu_backup_debug_log_every() -> int:
    raw_value = os.environ.get("ELASTIC_KV_CPU_BACKUP_DEBUG_LOG_EVERY", "1000")
    try:
        value = int(raw_value)
    except ValueError:
        return 1000
    return max(1, value)


@dataclass
class ElasticCPUBackupDebugStats:
    log_every: int
    elastic_backup_targets_considered: int = 0
    elastic_backup_targets_scheduled: int = 0
    elastic_backup_reqs_with_targets: int = 0
    elastic_backup_batch_split_groups: int = 0
    elastic_backup_batch_split_blocks: int = 0
    elastic_backup_single_split_fallback_blocks: int = 0
    elastic_backup_events_completed: int = 0
    elastic_backup_split_success_count: int = 0
    elastic_backup_split_failed_count: int = 0
    elastic_backup_skipped_due_to_capacity_count: int = 0
    elastic_backup_split_bytes: int = 0
    elastic_backup_split_time_ns_total: int = 0
    elastic_backup_split_time_ns_max: int = 0
    elastic_backup_schedule_to_worker_complete_ns_total: int = 0
    elastic_backup_schedule_to_worker_complete_ns_max: int = 0
    elastic_backup_schedule_to_worker_complete_count: int = 0
    elastic_backup_events_received: int = 0
    elastic_backup_events_applied_to_live_record: int = 0
    elastic_backup_events_dropped_request_finished: int = 0
    elastic_backup_events_unknown_live_block: int = 0
    elastic_backup_events_native_block_mismatch: int = 0
    elastic_backup_events_duplicate_idempotent: int = 0
    elastic_backup_events_conflicting_duplicate: int = 0
    elastic_backup_schedule_to_scheduler_apply_ns_total: int = 0
    elastic_backup_schedule_to_scheduler_apply_ns_max: int = 0
    elastic_backup_schedule_to_scheduler_apply_count: int = 0
    _next_summary_trigger: int = field(init=False)
    _warning_counts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._next_summary_trigger = self.log_every

    def record_scheduler_targets(
        self,
        *,
        considered: int,
        scheduled: int,
        reqs_with_targets: int,
    ) -> None:
        self.elastic_backup_targets_considered += considered
        self.elastic_backup_targets_scheduled += scheduled
        self.elastic_backup_reqs_with_targets += reqs_with_targets

    def record_worker_split_success(
        self,
        *,
        block_count: int,
        split_bytes: int,
        split_time_ns: int,
        schedule_to_worker_complete_ns_values: Sequence[int | None] | None,
        batch_group_count: int = 0,
        batch_block_count: int = 0,
        single_fallback_block_count: int = 0,
    ) -> None:
        self.elastic_backup_events_completed += block_count
        self.elastic_backup_split_success_count += block_count
        self.elastic_backup_split_bytes += split_bytes
        self.elastic_backup_split_time_ns_total += split_time_ns
        self.elastic_backup_split_time_ns_max = max(
            self.elastic_backup_split_time_ns_max, split_time_ns
        )
        self.elastic_backup_batch_split_groups += batch_group_count
        self.elastic_backup_batch_split_blocks += batch_block_count
        self.elastic_backup_single_split_fallback_blocks += (
            single_fallback_block_count
        )
        if schedule_to_worker_complete_ns_values is None:
            return
        for schedule_to_worker_complete_ns in schedule_to_worker_complete_ns_values:
            if schedule_to_worker_complete_ns is None:
                continue
            self.elastic_backup_schedule_to_worker_complete_count += 1
            self.elastic_backup_schedule_to_worker_complete_ns_total += (
                schedule_to_worker_complete_ns
            )
            self.elastic_backup_schedule_to_worker_complete_ns_max = max(
                self.elastic_backup_schedule_to_worker_complete_ns_max,
                schedule_to_worker_complete_ns,
            )

    def record_worker_split_failed(self) -> None:
        self.elastic_backup_split_failed_count += 1

    def record_worker_capacity_skip(self) -> None:
        self.elastic_backup_skipped_due_to_capacity_count += 1

    def record_events_received(self, count: int) -> None:
        self.elastic_backup_events_received += count

    def record_event_applied(self, schedule_to_scheduler_apply_ns: int | None) -> None:
        self.elastic_backup_events_applied_to_live_record += 1
        if schedule_to_scheduler_apply_ns is not None:
            self.elastic_backup_schedule_to_scheduler_apply_count += 1
            self.elastic_backup_schedule_to_scheduler_apply_ns_total += (
                schedule_to_scheduler_apply_ns
            )
            self.elastic_backup_schedule_to_scheduler_apply_ns_max = max(
                self.elastic_backup_schedule_to_scheduler_apply_ns_max,
                schedule_to_scheduler_apply_ns,
            )

    def record_event_dropped_request_finished(self) -> None:
        self.elastic_backup_events_dropped_request_finished += 1

    def record_event_unknown_live_block(self) -> None:
        self.elastic_backup_events_unknown_live_block += 1

    def record_event_native_block_mismatch(self) -> None:
        self.elastic_backup_events_native_block_mismatch += 1

    def record_event_duplicate_idempotent(self) -> None:
        self.elastic_backup_events_duplicate_idempotent += 1

    def record_event_conflicting_duplicate(self) -> None:
        self.elastic_backup_events_conflicting_duplicate += 1

    def should_log_summary(self, trigger_count: int) -> bool:
        if trigger_count < self._next_summary_trigger:
            return False
        while trigger_count >= self._next_summary_trigger:
            self._next_summary_trigger += self.log_every
        return True

    def should_log_warning(self, key: str) -> bool:
        count = self._warning_counts.get(key, 0) + 1
        self._warning_counts[key] = count
        return count <= 3 or count % self.log_every == 0

    @staticmethod
    def _avg_ns(total_ns: int, count: int) -> float:
        if count == 0:
            return 0.0
        return total_ns / count / 1_000_000.0

    @staticmethod
    def _max_ns(max_ns: int) -> float:
        return max_ns / 1_000_000.0

    def useful_ratio(self) -> float:
        if self.elastic_backup_events_received == 0:
            return 0.0
        return (
            self.elastic_backup_events_applied_to_live_record
            / self.elastic_backup_events_received
        )

    def late_ratio(self) -> float:
        if self.elastic_backup_events_received == 0:
            return 0.0
        return (
            self.elastic_backup_events_dropped_request_finished
            / self.elastic_backup_events_received
        )

    def summary_line(self, component: str) -> str:
        batch_split_avg_group_size = 0.0
        if self.elastic_backup_batch_split_groups > 0:
            batch_split_avg_group_size = (
                self.elastic_backup_batch_split_blocks
                / self.elastic_backup_batch_split_groups
            )
        return (
            f"ElasticKV CPU backup debug [{component}]: "
            f"targets_considered={self.elastic_backup_targets_considered} "
            f"targets_scheduled={self.elastic_backup_targets_scheduled} "
            f"reqs_with_targets={self.elastic_backup_reqs_with_targets} "
            f"batch_split_groups={self.elastic_backup_batch_split_groups} "
            f"batch_split_blocks={self.elastic_backup_batch_split_blocks} "
            f"single_split_fallback_blocks={self.elastic_backup_single_split_fallback_blocks} "
            f"batch_split_avg_group_size={batch_split_avg_group_size:.3f} "
            f"events_completed={self.elastic_backup_events_completed} "
            f"events_received={self.elastic_backup_events_received} "
            f"events_applied_to_live_record={self.elastic_backup_events_applied_to_live_record} "
            f"events_dropped_request_finished={self.elastic_backup_events_dropped_request_finished} "
            f"events_unknown_live_block={self.elastic_backup_events_unknown_live_block} "
            f"events_native_block_mismatch={self.elastic_backup_events_native_block_mismatch} "
            f"events_duplicate_idempotent={self.elastic_backup_events_duplicate_idempotent} "
            f"events_conflicting_duplicate={self.elastic_backup_events_conflicting_duplicate} "
            f"useful_ratio={self.useful_ratio():.4f} "
            f"late_ratio={self.late_ratio():.4f} "
            f"skipped_due_to_capacity={self.elastic_backup_skipped_due_to_capacity_count} "
            f"split_success={self.elastic_backup_split_success_count} "
            f"split_failed={self.elastic_backup_split_failed_count} "
            f"split_bytes={self.elastic_backup_split_bytes} "
            f"split_time_ms_total={self.elastic_backup_split_time_ns_total / 1_000_000.0:.3f} "
            f"split_time_ms_avg={self._avg_ns(self.elastic_backup_split_time_ns_total, self.elastic_backup_split_success_count):.3f} "
            f"split_time_ms_max={self._max_ns(self.elastic_backup_split_time_ns_max):.3f} "
            f"schedule_to_worker_complete_ms_avg={self._avg_ns(self.elastic_backup_schedule_to_worker_complete_ns_total, self.elastic_backup_schedule_to_worker_complete_count):.3f} "
            f"schedule_to_worker_complete_ms_max={self._max_ns(self.elastic_backup_schedule_to_worker_complete_ns_max):.3f} "
            f"schedule_to_scheduler_apply_ms_avg={self._avg_ns(self.elastic_backup_schedule_to_scheduler_apply_ns_total, self.elastic_backup_schedule_to_scheduler_apply_count):.3f} "
            f"schedule_to_scheduler_apply_ms_max={self._max_ns(self.elastic_backup_schedule_to_scheduler_apply_ns_max):.3f}"
        )
