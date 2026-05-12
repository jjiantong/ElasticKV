# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from typing import TypeAlias

import torch

logger = logging.getLogger(__name__)

SUPPORTED_16BIT_DTYPES = (torch.float16, torch.bfloat16)
ElasticTransitionTensorGroup: TypeAlias = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


class ElasticTransitionTaskType(str, Enum):
    GPU_NATIVE_TO_ELASTIC = "GPU_NATIVE_TO_ELASTIC"
    GPU_ELASTIC_TO_NATIVE = "GPU_ELASTIC_TO_NATIVE"
    CPU_NATIVE_TO_ELASTIC = "CPU_NATIVE_TO_ELASTIC"


@dataclass
class ElasticTransitionCompletedEvent:
    request_id: str
    pair_id: int
    task_type: ElasticTransitionTaskType
    success: bool
    elapsed_ms: float
    error_message: str | None = None
    pair_gpu_block_id1: int | None = None
    pair_gpu_block_id2: int | None = None
    pair_cpu_block_id1: int | None = None
    pair_cpu_block_id2: int | None = None


@dataclass
class ElasticTransitionMetrics:
    elastic_transition_tasks_submitted: int = 0
    elastic_transition_tasks_completed: int = 0
    elastic_transition_tasks_failed: int = 0
    elastic_transition_gpu_native_to_elastic_tasks: int = 0
    elastic_transition_gpu_elastic_to_native_tasks: int = 0
    elastic_transition_cpu_native_to_elastic_tasks: int = 0
    elastic_transition_gpu_native_to_elastic_bytes: int = 0
    elastic_transition_gpu_elastic_to_native_bytes: int = 0
    elastic_transition_cpu_native_to_elastic_bytes: int = 0
    elastic_transition_gpu_native_to_elastic_ms: float = 0.0
    elastic_transition_gpu_elastic_to_native_ms: float = 0.0
    elastic_transition_cpu_native_to_elastic_ms: float = 0.0
    elastic_transition_pending_restore: int = 0
    elastic_transition_pending_prepare: int = 0
    cpu_native_to_elastic_tasks_submitted: int = 0
    cpu_native_to_elastic_tasks_completed: int = 0
    cpu_native_to_elastic_tasks_failed: int = 0
    cpu_split_intents_received_total: int = 0
    cpu_native_to_elastic_skipped_restore_backlog: int = 0
    cpu_native_to_elastic_skipped_pending_limit: int = 0
    cpu_native_to_elastic_skipped_inflight: int = 0
    cpu_native_to_elastic_skipped_invalid_state: int = 0
    cpu_native_to_elastic_skipped_tensor_view_error: int = 0
    cpu_split_failure_non_contiguous: int = 0
    cpu_split_failure_inference_tensor_update: int = 0
    cpu_split_failure_dtype: int = 0
    cpu_split_failure_shape_mismatch: int = 0
    cpu_split_failure_output_shape: int = 0
    cpu_split_failure_alias_copy: int = 0
    cpu_split_failure_unknown_exception: int = 0


def _elastic_backup_debug_enabled_from_env() -> bool:
    return os.environ.get("ELASTICKV_BACKUP_DEBUG", "") in {
        "1",
        "true",
        "True",
        "TRUE",
        "yes",
        "on",
    }


def _elastic_backup_debug_interval_sec_from_env() -> float:
    raw_value = os.environ.get("ELASTICKV_BACKUP_DEBUG_INTERVAL_SEC", "60")
    try:
        return max(1.0, float(raw_value))
    except ValueError:
        return 60.0


@dataclass
class ElasticTransitionTask:
    task_id: int
    request_id: str
    pair_id: int
    task_type: ElasticTransitionTaskType
    tensor_groups: tuple[ElasticTransitionTensorGroup, ...]
    total_bytes: int
    submitted_at: float = field(default_factory=time.perf_counter)
    pair_gpu_block_id1: int | None = None
    pair_gpu_block_id2: int | None = None
    pair_cpu_block_id1: int | None = None
    pair_cpu_block_id2: int | None = None


@dataclass
class _PendingGPUTask:
    task: ElasticTransitionTask
    stream: torch.cuda.Stream
    start_event: torch.cuda.Event
    end_event: torch.cuda.Event


@dataclass
class _PendingCPUTask:
    task: ElasticTransitionTask
    future: Future[None]


def _require_supported_full_tensor(tensor: torch.Tensor, name: str) -> None:
    if tensor.dtype not in SUPPORTED_16BIT_DTYPES:
        raise TypeError(
            f"{name} must use a raw 16-bit dtype, got {tensor.dtype!s}"
        )
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _require_byte_container(
    tensor: torch.Tensor,
    *,
    name: str,
    expected_num_bytes: int,
    device: torch.device,
) -> None:
    if tensor.dtype != torch.uint8:
        raise TypeError(f"{name} must be a uint8 byte container")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.device != device:
        raise ValueError(
            f"{name} must be on {device}, got {tensor.device}"
        )
    if tensor.numel() != expected_num_bytes:
        raise ValueError(
            f"{name} must expose exactly {expected_num_bytes} bytes, "
            f"got {tensor.numel()}"
        )


def _require_matching_full_tensors(
    tensor_a: torch.Tensor,
    tensor_b: torch.Tensor,
    *,
    name_a: str,
    name_b: str,
) -> int:
    _require_supported_full_tensor(tensor_a, name_a)
    _require_supported_full_tensor(tensor_b, name_b)
    if tensor_a.dtype != tensor_b.dtype:
        raise TypeError(
            f"{name_a} and {name_b} must share dtype, got "
            f"{tensor_a.dtype!s} and {tensor_b.dtype!s}"
        )
    if tensor_a.device != tensor_b.device:
        raise ValueError(
            f"{name_a} and {name_b} must share device, got "
            f"{tensor_a.device} and {tensor_b.device}"
        )
    if tensor_a.numel() != tensor_b.numel():
        raise ValueError(
            f"{name_a} and {name_b} must have the same element count"
        )
    return tensor_a.numel()


def _validate_pack_args(
    full_a: torch.Tensor,
    full_b: torch.Tensor,
    out_base_container: torch.Tensor,
    out_refine_container: torch.Tensor,
) -> int:
    num_elements = _require_matching_full_tensors(
        full_a, full_b, name_a="full_a", name_b="full_b"
    )
    expected_num_bytes = full_a.numel() * full_a.element_size()
    _require_byte_container(
        out_base_container,
        name="out_base_container",
        expected_num_bytes=expected_num_bytes,
        device=full_a.device,
    )
    _require_byte_container(
        out_refine_container,
        name="out_refine_container",
        expected_num_bytes=expected_num_bytes,
        device=full_a.device,
    )
    return num_elements


def _validate_materialize_args(
    base_container: torch.Tensor,
    refine_container: torch.Tensor,
    out_full_a: torch.Tensor,
    out_full_b: torch.Tensor,
    dtype: torch.dtype,
) -> int:
    if dtype not in SUPPORTED_16BIT_DTYPES:
        raise TypeError(f"dtype must be a raw 16-bit dtype, got {dtype!s}")
    num_elements = _require_matching_full_tensors(
        out_full_a, out_full_b, name_a="out_full_a", name_b="out_full_b"
    )
    if out_full_a.dtype != dtype or out_full_b.dtype != dtype:
        raise TypeError(
            "out_full_a / out_full_b dtype must match the requested dtype"
        )
    expected_num_bytes = out_full_a.numel() * out_full_a.element_size()
    _require_byte_container(
        base_container,
        name="base_container",
        expected_num_bytes=expected_num_bytes,
        device=out_full_a.device,
    )
    _require_byte_container(
        refine_container,
        name="refine_container",
        expected_num_bytes=expected_num_bytes,
        device=out_full_a.device,
    )
    return num_elements


def pack_native_pair_to_elastic(
    full_a: torch.Tensor,
    full_b: torch.Tensor,
    out_base_container: torch.Tensor,
    out_refine_container: torch.Tensor,
) -> None:
    """Split a pair of native full 16-bit tensors into paired containers.

    For a single logical block with B bytes of raw 16-bit KV data:
    - FULL_* occupies B bytes.
    - BASE_* is the high 8 bits of every 16-bit element and occupies B / 2 bytes.
    - REFINE_* is the low 8 bits of every 16-bit element and occupies B / 2 bytes.

    For a pair of adjacent logical blocks A/B:
    - BASE container layout is   [BASE_A, BASE_B]
    - REFINE container layout is [REFINE_A, REFINE_B]
    Each container therefore occupies exactly B bytes.
    """

    num_elements = _validate_pack_args(
        full_a, full_b, out_base_container, out_refine_container
    )

    full_a_bytes = full_a.view(torch.uint8).reshape(-1, 2)
    full_b_bytes = full_b.view(torch.uint8).reshape(-1, 2)
    base_bytes = out_base_container.reshape(-1)
    refine_bytes = out_refine_container.reshape(-1)

    # Clone the byte halves before the writes so the operation stays correct
    # even for in-place paired-container transitions where, for example,
    # `full_a` aliases `out_base_container` and `full_b` aliases
    # `out_refine_container`.
    high_a = full_a_bytes[:, 1].clone()
    low_a = full_a_bytes[:, 0].clone()
    high_b = full_b_bytes[:, 1].clone()
    low_b = full_b_bytes[:, 0].clone()

    base_bytes[:num_elements].copy_(high_a)
    base_bytes[num_elements:].copy_(high_b)
    refine_bytes[:num_elements].copy_(low_a)
    refine_bytes[num_elements:].copy_(low_b)


def materialize_elastic_pair_to_native(
    base_container: torch.Tensor,
    refine_container: torch.Tensor,
    out_full_a: torch.Tensor,
    out_full_b: torch.Tensor,
    dtype: torch.dtype,
) -> None:
    num_elements = _validate_materialize_args(
        base_container,
        refine_container,
        out_full_a,
        out_full_b,
        dtype,
    )

    base_bytes = base_container.reshape(-1)
    refine_bytes = refine_container.reshape(-1)
    full_a_bytes = out_full_a.view(torch.uint8).reshape(-1, 2)
    full_b_bytes = out_full_b.view(torch.uint8).reshape(-1, 2)

    # Same alias-safety rule as pack(): clone the source halves before any
    # write so materialization remains correct when the output full tensors
    # reuse the BASE / REFINE container storage in place.
    high_a = base_bytes[:num_elements].clone()
    high_b = base_bytes[num_elements:].clone()
    low_a = refine_bytes[:num_elements].clone()
    low_b = refine_bytes[num_elements:].clone()

    full_a_bytes[:, 0].copy_(low_a)
    full_a_bytes[:, 1].copy_(high_a)
    full_b_bytes[:, 0].copy_(low_b)
    full_b_bytes[:, 1].copy_(high_b)


def cpu_pack_native_pair_to_elastic(
    full_a: torch.Tensor,
    full_b: torch.Tensor,
    out_base_container: torch.Tensor,
    out_refine_container: torch.Tensor,
) -> None:
    if any(
        tensor.device.type != "cpu"
        for tensor in (full_a, full_b, out_base_container, out_refine_container)
    ):
        raise ValueError("cpu_pack_native_pair_to_elastic only accepts CPU tensors")
    pack_native_pair_to_elastic(
        full_a,
        full_b,
        out_base_container,
        out_refine_container,
    )


def build_inplace_cpu_native_to_elastic_group(
    full_a_view: torch.Tensor,
    full_b_view: torch.Tensor,
) -> ElasticTransitionTensorGroup:
    """Build a CPU_NATIVE_TO_ELASTIC tensor group from real CPU backing views.

    The output containers must still reinterpret the original CPU FULL block
    storage in place, but using the same tensors as both source and destination
    can trigger runtime alias issues on some real backing layouts. To keep the
    transition robust in serving, we read from explicit contiguous scratch
    clones and write the BASE / REFINE bytes back into the original block
    storage via uint8 views.
    """
    _require_supported_full_tensor(full_a_view, "full_a_view")
    _require_supported_full_tensor(full_b_view, "full_b_view")
    if full_a_view.device.type != "cpu" or full_b_view.device.type != "cpu":
        raise ValueError("build_inplace_cpu_native_to_elastic_group only accepts CPU tensors")
    return (
        full_a_view.contiguous().clone(),
        full_b_view.contiguous().clone(),
        full_a_view.view(torch.uint8).reshape(-1),
        full_b_view.view(torch.uint8).reshape(-1),
    )


class ElasticTransitionEngine:
    def __init__(
        self,
        device: torch.device | str,
        *,
        max_cpu_workers: int = 1,
    ) -> None:
        self.device = torch.device(device)
        self.metrics = ElasticTransitionMetrics()
        self._cpu_executor = ThreadPoolExecutor(
            max_workers=max_cpu_workers,
            thread_name_prefix="elastic-transition",
        )
        self._next_task_id = 1
        self._pending_prepare_gpu: dict[int, _PendingGPUTask] = {}
        self._pending_restore_gpu: dict[int, _PendingGPUTask] = {}
        self._pending_prepare_cpu: dict[int, _PendingCPUTask] = {}
        self._ready_completions: list[ElasticTransitionCompletedEvent] = []
        self._cpu_split_failure_reason_counts: dict[str, int] = {}
        self.max_pending_cpu_split_tasks = 4
        self.max_cpu_split_submit_per_step = 1
        self._backup_debug_enabled = _elastic_backup_debug_enabled_from_env()
        self._backup_debug_interval_sec = _elastic_backup_debug_interval_sec_from_env()
        self._last_backup_debug_log_at = 0.0

        if self.device.type == "cuda" and torch.cuda.is_available():
            self._prepare_stream = torch.cuda.Stream(device=self.device)
            try:
                self._restore_stream = torch.cuda.Stream(
                    device=self.device,
                    priority=-1,
                )
            except TypeError:
                self._restore_stream = torch.cuda.Stream(device=self.device)
        else:
            self._prepare_stream = None
            self._restore_stream = None

    def _safe_ratio(self, numerator: int, denominator: int) -> float:
        if denominator <= 0:
            return 0.0
        return numerator / denominator

    def format_backup_debug_summary(self) -> str:
        metrics = self.metrics
        submitted = metrics.cpu_native_to_elastic_tasks_submitted
        completed = metrics.cpu_native_to_elastic_tasks_completed
        total_ms = metrics.elastic_transition_cpu_native_to_elastic_ms
        recent_failure_reasons = ", ".join(
            f"{reason}={count}"
            for reason, count in sorted(
                self._cpu_split_failure_reason_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )[:3]
        ) or "none"
        return (
            "[ElasticKV][BackupDebug][worker] "
            f"cpu_split_intents_received={metrics.cpu_split_intents_received_total} "
            f"cpu_split_tasks_submitted={submitted} "
            f"cpu_split_tasks_completed={completed} "
            f"cpu_split_tasks_failed={metrics.cpu_native_to_elastic_tasks_failed} "
            f"skipped_restore_backlog={metrics.cpu_native_to_elastic_skipped_restore_backlog} "
            f"skipped_pending_limit={metrics.cpu_native_to_elastic_skipped_pending_limit} "
            f"skipped_inflight={metrics.cpu_native_to_elastic_skipped_inflight} "
            f"skipped_invalid_state={metrics.cpu_native_to_elastic_skipped_invalid_state} "
            f"skipped_tensor_view_error={metrics.cpu_native_to_elastic_skipped_tensor_view_error} "
            f"failure_non_contiguous={metrics.cpu_split_failure_non_contiguous} "
            f"failure_inference_tensor_update={metrics.cpu_split_failure_inference_tensor_update} "
            f"failure_dtype={metrics.cpu_split_failure_dtype} "
            f"failure_shape_mismatch={metrics.cpu_split_failure_shape_mismatch} "
            f"failure_output_shape={metrics.cpu_split_failure_output_shape} "
            f"failure_alias_copy={metrics.cpu_split_failure_alias_copy} "
            f"failure_unknown_exception={metrics.cpu_split_failure_unknown_exception} "
            f"pending_cpu_split_tasks={self.pending_prepare_count()} "
            f"cpu_split_total_bytes={metrics.elastic_transition_cpu_native_to_elastic_bytes} "
            f"cpu_split_total_ms={total_ms:.3f} "
            f"cpu_split_avg_ms={self._safe_ratio(total_ms, completed):.3f} "
            f"cpu_split_submit_ratio={self._safe_ratio(submitted, metrics.cpu_split_intents_received_total):.3f} "
            f"cpu_split_complete_ratio={self._safe_ratio(completed, submitted):.3f} "
            f"recent_failure_reasons={recent_failure_reasons}"
        )

    def _maybe_log_backup_debug_summary(self, *, force: bool = False) -> None:
        if not self._backup_debug_enabled:
            return
        now = time.monotonic()
        if not force and (now - self._last_backup_debug_log_at) < self._backup_debug_interval_sec:
            return
        self._last_backup_debug_log_at = now
        logger.info("%s", self.format_backup_debug_summary())

    def shutdown(self) -> None:
        self._cpu_executor.shutdown(wait=False, cancel_futures=True)

    def has_restore_backlog(self) -> bool:
        return bool(self._pending_restore_gpu)

    def pending_prepare_count(self) -> int:
        return len(self._pending_prepare_gpu) + len(self._pending_prepare_cpu)

    def pending_restore_count(self) -> int:
        return len(self._pending_restore_gpu)

    def _is_tensor_view_error(self, message: str) -> bool:
        return any(
            token in message
            for token in (
                "raw 16-bit dtype",
                "must be contiguous",
                "must be a uint8 byte container",
                "CPU block index out of range",
                "CPU_NATIVE_TO_ELASTIC requires CPU tensors",
                "must expose exactly",
            )
        )

    def _record_cpu_split_failure_reason(self, error_message: str) -> None:
        metrics = self.metrics
        if "InferenceMode" in error_message or (
            "inference tensor outside InferenceMode" in error_message
        ):
            metrics.cpu_split_failure_inference_tensor_update += 1
        elif "contiguous" in error_message:
            metrics.cpu_split_failure_non_contiguous += 1
        elif (
            "raw 16-bit dtype" in error_message
            or "share dtype" in error_message
            or "dtype must" in error_message
        ):
            metrics.cpu_split_failure_dtype += 1
        elif (
            "same element count" in error_message
            or "shape mismatch" in error_message
            or "view size is not compatible" in error_message
        ):
            metrics.cpu_split_failure_shape_mismatch += 1
        elif (
            "must expose exactly" in error_message
            or "uint8 byte container" in error_message
        ):
            metrics.cpu_split_failure_output_shape += 1
        elif "overlap" in error_message or "alias" in error_message:
            metrics.cpu_split_failure_alias_copy += 1
        else:
            metrics.cpu_split_failure_unknown_exception += 1
        self._cpu_split_failure_reason_counts[error_message] = (
            self._cpu_split_failure_reason_counts.get(error_message, 0) + 1
        )

    def _describe_tensor(self, name: str, tensor: torch.Tensor) -> str:
        return (
            f"{name}(dtype={tensor.dtype},shape={tuple(tensor.shape)},"
            f"numel={tensor.numel()},nbytes={tensor.numel() * tensor.element_size()},"
            f"contiguous={tensor.is_contiguous()},device={tensor.device})"
        )

    def _describe_tensor_group(
        self,
        full_a: torch.Tensor,
        full_b: torch.Tensor,
        out_base: torch.Tensor,
        out_refine: torch.Tensor,
    ) -> str:
        return " ".join(
            (
                self._describe_tensor("full_a", full_a),
                self._describe_tensor("full_b", full_b),
                self._describe_tensor("out_base", out_base),
                self._describe_tensor("out_refine", out_refine),
                f"full_a_out_base_same_storage={full_a.untyped_storage().data_ptr() == out_base.untyped_storage().data_ptr()}",
                f"full_b_out_refine_same_storage={full_b.untyped_storage().data_ptr() == out_refine.untyped_storage().data_ptr()}",
            )
        )

    def submit_cpu_native_to_elastic_intents(
        self,
        intents: list[object] | tuple[object, ...],
        tensor_group_builder,
    ) -> None:
        submitted_this_step = 0
        self.metrics.cpu_split_intents_received_total += len(intents)
        for intent in intents:
            task_type = getattr(intent, "task_type", None)
            if getattr(task_type, "value", task_type) != ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC.value:
                self.metrics.cpu_native_to_elastic_skipped_invalid_state += 1
                self._ready_completions.append(
                    self._make_declined_completion(
                        intent,
                        error_message="skipped_invalid_state",
                    )
                )
                continue
            if self.has_restore_backlog():
                self.metrics.cpu_native_to_elastic_skipped_restore_backlog += 1
                self._ready_completions.append(
                    self._make_declined_completion(
                        intent,
                        error_message="skipped_restore_backlog",
                    )
                )
                continue
            if (
                len(self._pending_prepare_cpu) >= self.max_pending_cpu_split_tasks
                or submitted_this_step >= self.max_cpu_split_submit_per_step
            ):
                self.metrics.cpu_native_to_elastic_skipped_pending_limit += 1
                self._ready_completions.append(
                    self._make_declined_completion(
                        intent,
                        error_message="skipped_pending_limit",
                    )
                )
                continue

            try:
                tensor_groups = tensor_group_builder(intent)
                self.submit_task(
                    request_id=getattr(intent, "request_id"),
                    pair_id=getattr(intent, "pair_id"),
                    task_type=ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC,
                    tensor_groups=tensor_groups,
                    pair_cpu_block_id1=getattr(intent, "pair_cpu_block_id1", None),
                    pair_cpu_block_id2=getattr(intent, "pair_cpu_block_id2", None),
                )
            except Exception as exc:  # noqa: BLE001
                message = str(exc)
                if "in-flight" in message:
                    self.metrics.cpu_native_to_elastic_skipped_inflight += 1
                    error_message = "skipped_inflight"
                elif self._is_tensor_view_error(message):
                    self.metrics.cpu_native_to_elastic_skipped_tensor_view_error += 1
                    error_message = f"skipped_tensor_view_error:{message}"
                else:
                    self.metrics.cpu_native_to_elastic_skipped_invalid_state += 1
                    error_message = f"skipped_invalid_state:{message}"
                self._ready_completions.append(
                    self._make_declined_completion(
                        intent,
                        error_message=error_message,
                    )
                )
                continue
            submitted_this_step += 1
        self._maybe_log_backup_debug_summary()

    def submit_task(
        self,
        *,
        request_id: str,
        pair_id: int,
        task_type: ElasticTransitionTaskType,
        tensor_groups: list[ElasticTransitionTensorGroup]
        | tuple[ElasticTransitionTensorGroup, ...],
        pair_gpu_block_id1: int | None = None,
        pair_gpu_block_id2: int | None = None,
        pair_cpu_block_id1: int | None = None,
        pair_cpu_block_id2: int | None = None,
    ) -> int:
        if not tensor_groups:
            raise ValueError("tensor_groups must not be empty")

        normalized_groups = tuple(tensor_groups)
        total_bytes = self._validate_groups(task_type, normalized_groups)
        task = ElasticTransitionTask(
            task_id=self._next_task_id,
            request_id=request_id,
            pair_id=pair_id,
            task_type=task_type,
            tensor_groups=normalized_groups,
            total_bytes=total_bytes,
            pair_gpu_block_id1=pair_gpu_block_id1,
            pair_gpu_block_id2=pair_gpu_block_id2,
            pair_cpu_block_id1=pair_cpu_block_id1,
            pair_cpu_block_id2=pair_cpu_block_id2,
        )
        self._next_task_id += 1
        self._record_submission(task)

        if task_type == ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC:
            future = self._cpu_executor.submit(
                self._run_cpu_prepare,
                normalized_groups,
            )
            self._pending_prepare_cpu[task.task_id] = _PendingCPUTask(
                task=task,
                future=future,
            )
            self._update_pending_metrics()
            return task.task_id

        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(
                f"{task_type.value} requires a CUDA-capable ElasticTransitionEngine"
            )
        stream = (
            self._restore_stream
            if task_type == ElasticTransitionTaskType.GPU_ELASTIC_TO_NATIVE
            else self._prepare_stream
        )
        assert stream is not None
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            stream.wait_stream(torch.cuda.current_stream(self.device))
            start_event.record(stream)
            if task_type == ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC:
                self._run_gpu_prepare(normalized_groups)
                self._pending_prepare_gpu[task.task_id] = _PendingGPUTask(
                    task=task,
                    stream=stream,
                    start_event=start_event,
                    end_event=end_event,
                )
            elif task_type == ElasticTransitionTaskType.GPU_ELASTIC_TO_NATIVE:
                self._run_gpu_restore(normalized_groups)
                self._pending_restore_gpu[task.task_id] = _PendingGPUTask(
                    task=task,
                    stream=stream,
                    start_event=start_event,
                    end_event=end_event,
                )
            else:
                raise ValueError(f"Unsupported task type: {task_type.value}")
            end_event.record(stream)
        self._update_pending_metrics()
        return task.task_id

    def poll_completions(self) -> list[ElasticTransitionCompletedEvent]:
        completions = self._ready_completions
        self._ready_completions = []

        for pending_dict in (self._pending_prepare_gpu, self._pending_restore_gpu):
            completed_task_ids: list[int] = []
            for task_id, pending in pending_dict.items():
                if not pending.end_event.query():
                    continue
                completed_task_ids.append(task_id)
                elapsed_ms = self._gpu_elapsed_ms(pending)
                completion = self._make_completion(
                    pending.task,
                    success=True,
                    elapsed_ms=elapsed_ms,
                    error_message=None,
                )
                completions.append(completion)
                self._record_completion(pending.task, elapsed_ms)
            for task_id in completed_task_ids:
                pending_dict.pop(task_id, None)

        completed_cpu_task_ids: list[int] = []
        for task_id, pending in self._pending_prepare_cpu.items():
            if not pending.future.done():
                continue
            completed_cpu_task_ids.append(task_id)
            elapsed_ms = (time.perf_counter() - pending.task.submitted_at) * 1000.0
            try:
                pending.future.result()
            except Exception as exc:  # pragma: no cover - exercised in regression
                error_message = str(exc)
                completions.append(
                    self._make_completion(
                        pending.task,
                        success=False,
                        elapsed_ms=elapsed_ms,
                        error_message=error_message,
                    )
                )
                self._record_cpu_split_failure_reason(error_message)
                self._record_failure(pending.task, elapsed_ms)
            else:
                completions.append(
                    self._make_completion(
                        pending.task,
                        success=True,
                        elapsed_ms=elapsed_ms,
                        error_message=None,
                    )
                )
                self._record_completion(pending.task, elapsed_ms)
        for task_id in completed_cpu_task_ids:
            self._pending_prepare_cpu.pop(task_id, None)

        self._update_pending_metrics()
        self._maybe_log_backup_debug_summary()
        return completions

    def _validate_groups(
        self,
        task_type: ElasticTransitionTaskType,
        tensor_groups: tuple[ElasticTransitionTensorGroup, ...],
    ) -> int:
        total_bytes = 0
        for tensor_group in tensor_groups:
            if len(tensor_group) != 4:
                raise ValueError("Each tensor group must contain exactly four tensors")
            tensor0, tensor1, tensor2, tensor3 = tensor_group
            if task_type in (
                ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
                ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC,
            ):
                _validate_pack_args(tensor0, tensor1, tensor2, tensor3)
                if task_type == ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC:
                    if any(t.device.type != "cuda" for t in tensor_group):
                        raise ValueError("GPU_NATIVE_TO_ELASTIC requires CUDA tensors")
                else:
                    if any(t.device.type != "cpu" for t in tensor_group):
                        raise ValueError("CPU_NATIVE_TO_ELASTIC requires CPU tensors")
                total_bytes += tensor0.numel() * tensor0.element_size()
                total_bytes += tensor1.numel() * tensor1.element_size()
            else:
                dtype = tensor2.dtype
                _validate_materialize_args(tensor0, tensor1, tensor2, tensor3, dtype)
                if any(t.device.type != "cuda" for t in tensor_group):
                    raise ValueError("GPU_ELASTIC_TO_NATIVE requires CUDA tensors")
                total_bytes += tensor2.numel() * tensor2.element_size()
                total_bytes += tensor3.numel() * tensor3.element_size()
        return total_bytes

    def _run_gpu_prepare(
        self, tensor_groups: tuple[ElasticTransitionTensorGroup, ...]
    ) -> None:
        for full_a, full_b, out_base, out_refine in tensor_groups:
            pack_native_pair_to_elastic(full_a, full_b, out_base, out_refine)

    def _run_gpu_restore(
        self, tensor_groups: tuple[ElasticTransitionTensorGroup, ...]
    ) -> None:
        for base_container, refine_container, out_full_a, out_full_b in tensor_groups:
            materialize_elastic_pair_to_native(
                base_container,
                refine_container,
                out_full_a,
                out_full_b,
                out_full_a.dtype,
            )

    def _run_cpu_prepare(
        self, tensor_groups: tuple[ElasticTransitionTensorGroup, ...]
    ) -> None:
        with torch.inference_mode():
            for group_idx, (full_a, full_b, out_base, out_refine) in enumerate(
                tensor_groups
            ):
                try:
                    cpu_pack_native_pair_to_elastic(
                        full_a, full_b, out_base, out_refine
                    )
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(
                        "CPU_NATIVE_TO_ELASTIC runtime failure: "
                        f"group_idx={group_idx} "
                        f"{self._describe_tensor_group(full_a, full_b, out_base, out_refine)} "
                        f"error={type(exc).__name__}: {exc}"
                    ) from exc

    def _make_completion(
        self,
        task: ElasticTransitionTask,
        *,
        success: bool,
        elapsed_ms: float,
        error_message: str | None,
    ) -> ElasticTransitionCompletedEvent:
        return ElasticTransitionCompletedEvent(
            request_id=task.request_id,
            pair_id=task.pair_id,
            task_type=task.task_type,
            success=success,
            elapsed_ms=elapsed_ms,
            error_message=error_message,
            pair_gpu_block_id1=task.pair_gpu_block_id1,
            pair_gpu_block_id2=task.pair_gpu_block_id2,
            pair_cpu_block_id1=task.pair_cpu_block_id1,
            pair_cpu_block_id2=task.pair_cpu_block_id2,
        )

    def _make_declined_completion(
        self, intent: object, *, error_message: str
    ) -> ElasticTransitionCompletedEvent:
        return ElasticTransitionCompletedEvent(
            request_id=getattr(intent, "request_id"),
            pair_id=getattr(intent, "pair_id"),
            task_type=ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC,
            success=False,
            elapsed_ms=0.0,
            error_message=error_message,
            pair_cpu_block_id1=getattr(intent, "pair_cpu_block_id1", None),
            pair_cpu_block_id2=getattr(intent, "pair_cpu_block_id2", None),
        )

    def _gpu_elapsed_ms(self, pending: _PendingGPUTask) -> float:
        try:
            return float(pending.start_event.elapsed_time(pending.end_event))
        except RuntimeError:
            return (time.perf_counter() - pending.task.submitted_at) * 1000.0

    def _record_submission(self, task: ElasticTransitionTask) -> None:
        metrics = self.metrics
        metrics.elastic_transition_tasks_submitted += 1
        if task.task_type == ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC:
            metrics.elastic_transition_gpu_native_to_elastic_tasks += 1
            metrics.elastic_transition_gpu_native_to_elastic_bytes += task.total_bytes
        elif task.task_type == ElasticTransitionTaskType.GPU_ELASTIC_TO_NATIVE:
            metrics.elastic_transition_gpu_elastic_to_native_tasks += 1
            metrics.elastic_transition_gpu_elastic_to_native_bytes += task.total_bytes
        elif task.task_type == ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC:
            metrics.elastic_transition_cpu_native_to_elastic_tasks += 1
            metrics.elastic_transition_cpu_native_to_elastic_bytes += task.total_bytes
            metrics.cpu_native_to_elastic_tasks_submitted += 1

    def _record_completion(
        self, task: ElasticTransitionTask, elapsed_ms: float
    ) -> None:
        metrics = self.metrics
        metrics.elastic_transition_tasks_completed += 1
        if task.task_type == ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC:
            metrics.elastic_transition_gpu_native_to_elastic_ms += elapsed_ms
        elif task.task_type == ElasticTransitionTaskType.GPU_ELASTIC_TO_NATIVE:
            metrics.elastic_transition_gpu_elastic_to_native_ms += elapsed_ms
        elif task.task_type == ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC:
            metrics.elastic_transition_cpu_native_to_elastic_ms += elapsed_ms
            metrics.cpu_native_to_elastic_tasks_completed += 1

    def _record_failure(self, task: ElasticTransitionTask, elapsed_ms: float) -> None:
        self.metrics.elastic_transition_tasks_failed += 1
        if task.task_type == ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC:
            self.metrics.cpu_native_to_elastic_tasks_failed += 1
        self._record_completion(task, elapsed_ms)

    def _update_pending_metrics(self) -> None:
        self.metrics.elastic_transition_pending_restore = self.pending_restore_count()
        self.metrics.elastic_transition_pending_prepare = self.pending_prepare_count()
