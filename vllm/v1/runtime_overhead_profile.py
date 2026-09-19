# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Minimal aggregate-only profiling for the ElasticKV overhead experiment.

This is deliberately not a general-purpose profiler.  When the environment
flag is disabled, the process-global profile is ``None``.  When enabled, the
profile is armed by the first real scheduler invocation, accumulates integer
counters and monotonic host nanoseconds, and is emitted once by the explicit
EngineCore/Scheduler shutdown path.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

RUNTIME_OVERHEAD_PROFILE_ENV = "ELASTICKV_RUNTIME_OVERHEAD_PROFILE"
RUNTIME_OVERHEAD_PROFILE_PREFIX = "ELASTICKV_RUNTIME_OVERHEAD_PROFILE_SUMMARY"


def _enabled_from_env() -> bool:
    return os.getenv(RUNTIME_OVERHEAD_PROFILE_ENV, "") == "1"


@dataclass(slots=True)
class RuntimeOverheadProfile:
    armed: bool = False
    dumped: bool = False
    metadata_measurement_active: bool = False

    scheduler_steps: int = 0
    worker_execute_calls: int = 0
    nonempty_model_steps: int = 0

    shortage_probe_calls: int = 0
    shortage_probe_time_ns: int = 0
    demotion_planning_calls: int = 0
    demotion_planning_time_ns: int = 0
    promotion_planning_calls: int = 0
    promotion_planning_time_ns: int = 0
    restore_source_prep_calls: int = 0
    restore_source_prep_time_ns: int = 0
    async_issue_calls: int = 0
    async_issue_time_ns: int = 0

    demotion_transition_invocations: int = 0
    demotion_transition_time_ns: int = 0
    successful_demotion_batches: int = 0
    demoted_pairs: int = 0

    scheduler_elastic_metadata_calls: int = 0
    scheduler_elastic_metadata_time_ns: int = 0
    worker_elastic_metadata_calls: int = 0
    worker_elastic_metadata_time_ns: int = 0
    backend_elastic_lowering_calls: int = 0
    backend_elastic_lowering_time_ns: int = 0

    successful_promotion_issue_count: int = 0
    promoted_pairs: int = 0

    base_visible_pairs: int = 0
    total_visible_pairs: int = 0
    native_preemptions: int = 0

    def arm(self) -> None:
        """Start the single benchmark-lifetime window exactly once."""
        if self.armed:
            return
        self._reset_counters()
        self.armed = True

    def _reset_counters(self) -> None:
        self.dumped = False
        self.metadata_measurement_active = False

        self.scheduler_steps = 0
        self.worker_execute_calls = 0
        self.nonempty_model_steps = 0

        self.shortage_probe_calls = 0
        self.shortage_probe_time_ns = 0
        self.demotion_planning_calls = 0
        self.demotion_planning_time_ns = 0
        self.promotion_planning_calls = 0
        self.promotion_planning_time_ns = 0
        self.restore_source_prep_calls = 0
        self.restore_source_prep_time_ns = 0
        self.async_issue_calls = 0
        self.async_issue_time_ns = 0

        self.demotion_transition_invocations = 0
        self.demotion_transition_time_ns = 0
        self.successful_demotion_batches = 0
        self.demoted_pairs = 0

        self.scheduler_elastic_metadata_calls = 0
        self.scheduler_elastic_metadata_time_ns = 0
        self.worker_elastic_metadata_calls = 0
        self.worker_elastic_metadata_time_ns = 0
        self.backend_elastic_lowering_calls = 0
        self.backend_elastic_lowering_time_ns = 0

        self.successful_promotion_issue_count = 0
        self.promoted_pairs = 0

        self.base_visible_pairs = 0
        self.total_visible_pairs = 0
        self.native_preemptions = 0

    def snapshot(
        self,
        *,
        source: str,
        tensor_parallel_size: int,
    ) -> dict[str, Any]:
        return {
            "version": 1,
            "source": source,
            "pid": os.getpid(),
            "tensor_parallel_size": tensor_parallel_size,
            "scheduler_steps": self.scheduler_steps,
            "worker_execute_calls": self.worker_execute_calls,
            "nonempty_model_steps": self.nonempty_model_steps,
            "control": {
                "shortage_probe_calls": self.shortage_probe_calls,
                "shortage_probe_time_ns": self.shortage_probe_time_ns,
                "demotion_planning_calls": self.demotion_planning_calls,
                "demotion_planning_time_ns": self.demotion_planning_time_ns,
                "promotion_planning_calls": self.promotion_planning_calls,
                "promotion_planning_time_ns": self.promotion_planning_time_ns,
                "restore_source_prep_calls": self.restore_source_prep_calls,
                "restore_source_prep_time_ns": self.restore_source_prep_time_ns,
                "async_issue_calls": self.async_issue_calls,
                "async_issue_time_ns": self.async_issue_time_ns,
            },
            "demotion": {
                "transition_invocations": self.demotion_transition_invocations,
                "transition_time_ns": self.demotion_transition_time_ns,
                "successful_batches": self.successful_demotion_batches,
                "demoted_pairs": self.demoted_pairs,
            },
            "metadata": {
                "scheduler_calls": self.scheduler_elastic_metadata_calls,
                "scheduler_time_ns": self.scheduler_elastic_metadata_time_ns,
                "worker_calls": self.worker_elastic_metadata_calls,
                "worker_time_ns": self.worker_elastic_metadata_time_ns,
                "backend_calls": self.backend_elastic_lowering_calls,
                "backend_time_ns": self.backend_elastic_lowering_time_ns,
            },
            "promotion": {
                "successful_issue_count": self.successful_promotion_issue_count,
                "promoted_pairs": self.promoted_pairs,
            },
            "base_visible_pairs": self.base_visible_pairs,
            "total_visible_pairs": self.total_visible_pairs,
            "native_preemptions": self.native_preemptions,
        }

    def claim_summary(
        self,
        *,
        source: str,
        tensor_parallel_size: int,
    ) -> str | None:
        """Build the sole process-local summary, if a workload was armed."""
        if not self.armed or self.dumped:
            return None
        self.dumped = True
        payload = self.snapshot(
            source=source,
            tensor_parallel_size=tensor_parallel_size,
        )
        return f"{RUNTIME_OVERHEAD_PROFILE_PREFIX} " + json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        )


_RUNTIME_OVERHEAD_PROFILE = RuntimeOverheadProfile() if _enabled_from_env() else None


def get_runtime_overhead_profile() -> RuntimeOverheadProfile | None:
    """Return the configured profile, including its pre-workload unarmed state."""
    return _RUNTIME_OVERHEAD_PROFILE


def get_active_runtime_overhead_profile() -> RuntimeOverheadProfile | None:
    """Return the profile only inside the real benchmark-lifetime window."""
    profile = _RUNTIME_OVERHEAD_PROFILE
    if profile is None or not profile.armed:
        return None
    return profile
