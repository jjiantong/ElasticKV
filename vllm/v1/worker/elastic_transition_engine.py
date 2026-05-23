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
from vllm.utils.platform_utils import is_pin_memory_available
try:
    from vllm.triton_utils import HAS_TRITON, tl, triton
except ModuleNotFoundError:
    HAS_TRITON = False
    tl = None
    triton = None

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


@dataclass
class ElasticHotpathDemotionMetrics:
    demoted_pairs: int
    kernel1_time_ms: float
    kernel2_time_ms: float
    success: bool = True
    hotpath_demotion_ids_prepare_time_ms: float = 0.0
    hotpath_demotion_layout_analyze_time_ms: float = 0.0
    hotpath_demotion_ids_cpu_build_time_ms: float = 0.0
    hotpath_demotion_ids_gpu_alloc_time_ms: float = 0.0
    hotpath_demotion_ids_h2d_copy_time_ms: float = 0.0
    hotpath_demotion_wait_current_stream_time_ms: float = 0.0
    hotpath_demotion_kernel_launch_and_sync_time_ms: float = 0.0
    hotpath_demotion_post_wait_time_ms: float = 0.0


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


@dataclass(frozen=True)
class _HotpathBlockTensorLayout:
    byte_blocks: torch.Tensor
    tensor_shape: tuple[int, ...]
    tensor_stride: tuple[int, ...]
    block0_shape: tuple[int, ...]
    block0_stride: tuple[int, ...]
    tensor_is_contiguous: bool
    block_inner_contiguous: bool
    storage_offset: int
    block_stride_elems: int
    byte_block_stride: int
    block_numel: int
    block_bytes: int


if HAS_TRITON:

    @triton.jit
    def _hotpath_pack_a_inplace_kernel(
        blocks_ptr,
        block_stride,
        block_ids_ptr,
        num_pairs,
        half_bytes,
        chunk_bytes: tl.constexpr,
    ):
        pair_idx = tl.program_id(0)
        if pair_idx >= num_pairs:
            return
        block_id = tl.load(block_ids_ptr + pair_idx)
        block_base = blocks_ptr + block_id * block_stride
        chunk_start = 0
        while chunk_start < half_bytes:
            offs = chunk_start + tl.arange(0, chunk_bytes)
            mask = offs < half_bytes
            src = tl.load(block_base + offs * 2 + 1, mask=mask, other=0)
            tl.store(block_base + offs, src, mask=mask)
            chunk_start += chunk_bytes


    @triton.jit
    def _hotpath_pack_b_to_a_kernel(
        blocks_ptr,
        block_stride,
        block_ids_a_ptr,
        block_ids_b_ptr,
        num_pairs,
        half_bytes,
        chunk_bytes: tl.constexpr,
    ):
        pair_idx = tl.program_id(0)
        chunk_idx = tl.program_id(1)
        if pair_idx >= num_pairs:
            return
        block_id_a = tl.load(block_ids_a_ptr + pair_idx)
        block_id_b = tl.load(block_ids_b_ptr + pair_idx)
        block_a_base = blocks_ptr + block_id_a * block_stride
        block_b_base = blocks_ptr + block_id_b * block_stride
        chunk_start = chunk_idx * chunk_bytes
        offs = chunk_start + tl.arange(0, chunk_bytes)
        mask = offs < half_bytes
        src = tl.load(block_b_base + offs * 2 + 1, mask=mask, other=0)
        tl.store(block_a_base + half_bytes + offs, src, mask=mask)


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
        self._hotpath_timing_debug = (
            os.getenv("ELASTICKV_HOTPATH_TIMING_DEBUG", "") == "1"
        )
        self._cpu_executor = ThreadPoolExecutor(
            max_workers=max_cpu_workers,
            thread_name_prefix="elastic-transition",
        )
        self._next_task_id = 1
        self._pending_prepare_gpu: dict[int, _PendingGPUTask] = {}
        self._pending_restore_gpu: dict[int, _PendingGPUTask] = {}
        self._pending_prepare_cpu: dict[int, _PendingCPUTask] = {}
        self._ready_completions: list[ElasticTransitionCompletedEvent] = []
        self._hotpath_block_ids_a: torch.Tensor | None = None
        self._hotpath_block_ids_b: torch.Tensor | None = None
        self._hotpath_block_ids_a_cpu: torch.Tensor | None = None
        self._hotpath_block_ids_b_cpu: torch.Tensor | None = None
        self._hotpath_cpu_ids_pin_memory = is_pin_memory_available()
        self._hotpath_layout_warning_emitted = False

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

    def shutdown(self) -> None:
        self._cpu_executor.shutdown(wait=False, cancel_futures=True)

    def has_restore_backlog(self) -> bool:
        return bool(self._pending_restore_gpu)

    def pending_prepare_count(self) -> int:
        return len(self._pending_prepare_gpu) + len(self._pending_prepare_cpu)

    def pending_restore_count(self) -> int:
        return len(self._pending_restore_gpu)

    def _get_hotpath_block_id_buffers(
        self, required_pairs: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Hot-path demotion requires CUDA")
        if (
            self._hotpath_block_ids_a is None
            or self._hotpath_block_ids_b is None
            or self._hotpath_block_ids_a.numel() < required_pairs
            or self._hotpath_block_ids_b.numel() < required_pairs
        ):
            size = max(required_pairs, 64)
            self._hotpath_block_ids_a = torch.empty(
                size, dtype=torch.int32, device=self.device
            )
            self._hotpath_block_ids_b = torch.empty(
                size, dtype=torch.int32, device=self.device
            )
        return self._hotpath_block_ids_a, self._hotpath_block_ids_b

    def _allocate_hotpath_cpu_block_id_buffer(self, size: int) -> torch.Tensor:
        try:
            return torch.empty(
                size,
                dtype=torch.int32,
                device="cpu",
                pin_memory=self._hotpath_cpu_ids_pin_memory,
            )
        except RuntimeError:
            self._hotpath_cpu_ids_pin_memory = False
            return torch.empty(size, dtype=torch.int32, device="cpu")

    def _get_hotpath_block_id_cpu_buffers(
        self, required_pairs: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._hotpath_block_ids_a_cpu is None
            or self._hotpath_block_ids_b_cpu is None
            or self._hotpath_block_ids_a_cpu.numel() < required_pairs
            or self._hotpath_block_ids_b_cpu.numel() < required_pairs
        ):
            size = max(required_pairs, 64)
            self._hotpath_block_ids_a_cpu = self._allocate_hotpath_cpu_block_id_buffer(
                size
            )
            self._hotpath_block_ids_b_cpu = self._allocate_hotpath_cpu_block_id_buffer(
                size
            )
        return self._hotpath_block_ids_a_cpu, self._hotpath_block_ids_b_cpu

    def _make_hotpath_failure_metrics(
        self,
        *,
        failure_reason: str,
        tensor: torch.Tensor | None = None,
        block_stride_elems: int | None = None,
        block_numel: int | None = None,
        block_inner_contiguous: bool | None = None,
    ) -> ElasticHotpathDemotionMetrics:
        metrics = ElasticHotpathDemotionMetrics(
            demoted_pairs=0,
            kernel1_time_ms=0.0,
            kernel2_time_ms=0.0,
            success=False,
        )
        if not self._hotpath_layout_warning_emitted and tensor is not None:
            block0 = tensor[0] if tensor.ndim > 0 else None
            logger.warning(
                "[ElasticKV][HotpathDemotion] failure_reason=%s tensor_shape=%s "
                "tensor_stride=%s tensor_dtype=%s tensor_device=%s "
                "storage_offset=%s tensor_contiguous=%s block0_shape=%s "
                "block0_stride=%s block0_contiguous=%s block_stride_elems=%s "
                "block_numel=%s",
                failure_reason,
                tuple(tensor.shape),
                tuple(tensor.stride()),
                tensor.dtype,
                tensor.device,
                tensor.storage_offset(),
                tensor.is_contiguous(),
                tuple(block0.shape) if block0 is not None else None,
                tuple(block0.stride()) if block0 is not None else None,
                block0.is_contiguous() if block0 is not None else None,
                block_stride_elems,
                block_numel,
            )
            self._hotpath_layout_warning_emitted = True
        return metrics

    def _analyze_hotpath_block_tensor_layout(
        self, tensor: torch.Tensor
    ) -> _HotpathBlockTensorLayout | ElasticHotpathDemotionMetrics:
        if tensor.dtype not in SUPPORTED_16BIT_DTYPES:
            return self._make_hotpath_failure_metrics(
                failure_reason=f"unsupported_dtype:{tensor.dtype}",
                tensor=tensor,
            )
        if tensor.device != self.device:
            return self._make_hotpath_failure_metrics(
                failure_reason=f"device_mismatch:{tensor.device}",
                tensor=tensor,
            )
        if tensor.ndim < 2:
            return self._make_hotpath_failure_metrics(
                failure_reason="unsupported_block_tensor_rank",
                tensor=tensor,
            )

        block0 = tensor[0]
        block_inner_contiguous = block0.is_contiguous()
        block_numel = int(block0.numel())
        block_stride_elems = int(tensor.stride(0))
        if not block_inner_contiguous:
            return self._make_hotpath_failure_metrics(
                failure_reason="unsupported_noncontiguous_inner_block",
                tensor=tensor,
                block_stride_elems=block_stride_elems,
                block_numel=block_numel,
                block_inner_contiguous=block_inner_contiguous,
            )

        flat_blocks = tensor.flatten(1)
        if flat_blocks.untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr():
            return self._make_hotpath_failure_metrics(
                failure_reason="unsupported_flatten_requires_copy",
                tensor=tensor,
                block_stride_elems=block_stride_elems,
                block_numel=block_numel,
                block_inner_contiguous=block_inner_contiguous,
            )
        try:
            byte_blocks = flat_blocks.view(torch.uint8)
        except RuntimeError:
            return self._make_hotpath_failure_metrics(
                failure_reason="unsupported_byte_reinterpret",
                tensor=tensor,
                block_stride_elems=block_stride_elems,
                block_numel=block_numel,
                block_inner_contiguous=block_inner_contiguous,
            )
        block_bytes = int(byte_blocks.shape[1])
        if block_bytes % 2 != 0:
            return self._make_hotpath_failure_metrics(
                failure_reason="unsupported_odd_block_bytes",
                tensor=tensor,
                block_stride_elems=block_stride_elems,
                block_numel=block_numel,
                block_inner_contiguous=block_inner_contiguous,
            )
        return _HotpathBlockTensorLayout(
            byte_blocks=byte_blocks,
            tensor_shape=tuple(tensor.shape),
            tensor_stride=tuple(tensor.stride()),
            block0_shape=tuple(block0.shape),
            block0_stride=tuple(block0.stride()),
            tensor_is_contiguous=tensor.is_contiguous(),
            block_inner_contiguous=block_inner_contiguous,
            storage_offset=tensor.storage_offset(),
            block_stride_elems=block_stride_elems,
            byte_block_stride=int(byte_blocks.stride(0)),
            block_numel=block_numel,
            block_bytes=block_bytes,
        )

    def demote_native_full_pairs_to_base_inplace_sync(
        self,
        *,
        block_tensors: list[torch.Tensor] | tuple[torch.Tensor, ...],
        pair_gpu_block_id1: list[int] | tuple[int, ...],
        pair_gpu_block_id2: list[int] | tuple[int, ...],
        last_kv_use_event: torch.cuda.Event | None = None,
    ) -> ElasticHotpathDemotionMetrics:
        if len(pair_gpu_block_id1) != len(pair_gpu_block_id2):
            raise ValueError("A/B block id lists must have the same length")
        num_pairs = len(pair_gpu_block_id1)
        ids_prepare_time_ms = 0.0
        layout_analyze_time_ms = 0.0
        ids_cpu_build_time_ms = 0.0
        ids_gpu_alloc_time_ms = 0.0
        ids_h2d_copy_time_ms = 0.0
        wait_current_stream_time_ms = 0.0
        kernel_launch_and_sync_time_ms = 0.0
        post_wait_time_ms = 0.0
        if num_pairs == 0:
            return ElasticHotpathDemotionMetrics(
                demoted_pairs=0,
                kernel1_time_ms=0.0,
                kernel2_time_ms=0.0,
            )
        if not block_tensors:
            return self._make_hotpath_failure_metrics(
                failure_reason="no_eligible_tensors"
            )
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return self._make_hotpath_failure_metrics(
                failure_reason="cuda_unavailable"
            )
        if not HAS_TRITON:
            return self._make_hotpath_failure_metrics(
                failure_reason="triton_unavailable"
            )

        if self._hotpath_timing_debug:
            ids_prepare_t0 = time.perf_counter()
            layout_analyze_t0 = time.perf_counter()
        analyzed_layouts: list[_HotpathBlockTensorLayout] = []
        for tensor in block_tensors:
            layout_or_failure = self._analyze_hotpath_block_tensor_layout(tensor)
            if isinstance(layout_or_failure, ElasticHotpathDemotionMetrics):
                return layout_or_failure
            analyzed_layouts.append(layout_or_failure)
        if self._hotpath_timing_debug:
            layout_analyze_time_ms = (time.perf_counter() - layout_analyze_t0) * 1000.0

        if self._hotpath_timing_debug:
            ids_gpu_alloc_t0 = time.perf_counter()
        ids_a_buf, ids_b_buf = self._get_hotpath_block_id_buffers(num_pairs)
        if self._hotpath_timing_debug:
            ids_gpu_alloc_time_ms = (time.perf_counter() - ids_gpu_alloc_t0) * 1000.0

        if self._hotpath_timing_debug:
            ids_cpu_build_t0 = time.perf_counter()
        ids_a_cpu_buf, ids_b_cpu_buf = self._get_hotpath_block_id_cpu_buffers(num_pairs)
        ids_a_cpu_view = ids_a_cpu_buf[:num_pairs]
        ids_b_cpu_view = ids_b_cpu_buf[:num_pairs]
        for idx, block_id in enumerate(pair_gpu_block_id1):
            ids_a_cpu_view[idx] = int(block_id)
        for idx, block_id in enumerate(pair_gpu_block_id2):
            ids_b_cpu_view[idx] = int(block_id)
        if self._hotpath_timing_debug:
            ids_cpu_build_time_ms = (time.perf_counter() - ids_cpu_build_t0) * 1000.0

        ids_a_view = ids_a_buf[:num_pairs]
        ids_b_view = ids_b_buf[:num_pairs]

        stream = self._prepare_stream
        assert stream is not None
        if last_kv_use_event is not None:
            stream.wait_event(last_kv_use_event)
        else:
            if self._hotpath_timing_debug:
                wait_current_stream_t0 = time.perf_counter()
            stream.wait_stream(torch.cuda.current_stream(self.device))
            if self._hotpath_timing_debug:
                wait_current_stream_time_ms = (
                    time.perf_counter() - wait_current_stream_t0
                ) * 1000.0
        total_start = torch.cuda.Event(enable_timing=True)
        total_end = torch.cuda.Event(enable_timing=True)
        kernel1_start = torch.cuda.Event(enable_timing=True)
        kernel1_end = torch.cuda.Event(enable_timing=True)
        kernel2_start = torch.cuda.Event(enable_timing=True)
        kernel2_end = torch.cuda.Event(enable_timing=True)

        if self._hotpath_timing_debug:
            kernel_launch_t0 = time.perf_counter()
        with torch.cuda.stream(stream):
            if self._hotpath_timing_debug:
                ids_h2d_copy_t0 = time.perf_counter()
            ids_a_buf[:num_pairs].copy_(ids_a_cpu_view)
            ids_b_buf[:num_pairs].copy_(ids_b_cpu_view)
            if self._hotpath_timing_debug:
                ids_h2d_copy_time_ms = (time.perf_counter() - ids_h2d_copy_t0) * 1000.0
                ids_prepare_time_ms = (time.perf_counter() - ids_prepare_t0) * 1000.0
            total_start.record(stream)
            kernel1_start.record(stream)
            for layout in analyzed_layouts:
                half_bytes = layout.block_bytes // 2
                grid = (num_pairs,)
                _hotpath_pack_a_inplace_kernel[grid](
                    layout.byte_blocks,
                    layout.byte_block_stride,
                    ids_a_view,
                    num_pairs,
                    half_bytes,
                    chunk_bytes=128,
                    num_warps=4,
                )
            kernel1_end.record(stream)
            kernel2_start.record(stream)
            for layout in analyzed_layouts:
                half_bytes = layout.block_bytes // 2
                num_chunks = triton.cdiv(half_bytes, 128)
                grid = (num_pairs, num_chunks)
                _hotpath_pack_b_to_a_kernel[grid](
                    layout.byte_blocks,
                    layout.byte_block_stride,
                    ids_a_view,
                    ids_b_view,
                    num_pairs,
                    half_bytes,
                    chunk_bytes=128,
                    num_warps=4,
                )
            kernel2_end.record(stream)
            total_end.record(stream)

        try:
            total_end.synchronize()
        except RuntimeError as exc:
            raise RuntimeError(
                "Hot-path native FULL -> BASE demotion CUDA failure after in-place "
                "kernel launch; metadata rollback is unsafe"
            ) from exc
        if self._hotpath_timing_debug:
            kernel_launch_and_sync_time_ms = (
                time.perf_counter() - kernel_launch_t0
            ) * 1000.0

        if self._hotpath_timing_debug:
            post_wait_t0 = time.perf_counter()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        if self._hotpath_timing_debug:
            post_wait_time_ms = (time.perf_counter() - post_wait_t0) * 1000.0
        return ElasticHotpathDemotionMetrics(
            demoted_pairs=num_pairs,
            kernel1_time_ms=float(kernel1_start.elapsed_time(kernel1_end)),
            kernel2_time_ms=float(kernel2_start.elapsed_time(kernel2_end)),
            success=True,
            hotpath_demotion_ids_prepare_time_ms=ids_prepare_time_ms,
            hotpath_demotion_layout_analyze_time_ms=layout_analyze_time_ms,
            hotpath_demotion_ids_cpu_build_time_ms=ids_cpu_build_time_ms,
            hotpath_demotion_ids_gpu_alloc_time_ms=ids_gpu_alloc_time_ms,
            hotpath_demotion_ids_h2d_copy_time_ms=ids_h2d_copy_time_ms,
            hotpath_demotion_wait_current_stream_time_ms=wait_current_stream_time_ms,
            hotpath_demotion_kernel_launch_and_sync_time_ms=kernel_launch_and_sync_time_ms,
            hotpath_demotion_post_wait_time_ms=post_wait_time_ms,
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

    def _record_failure(self, task: ElasticTransitionTask, elapsed_ms: float) -> None:
        self.metrics.elastic_transition_tasks_failed += 1
        self._record_completion(task, elapsed_ms)

    def _update_pending_metrics(self) -> None:
        self.metrics.elastic_transition_pending_restore = self.pending_restore_count()
        self.metrics.elastic_transition_pending_prepare = self.pending_prepare_count()
