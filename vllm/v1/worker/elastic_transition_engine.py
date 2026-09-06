# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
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
    elastic_transition_pending_restore: int = 0
    elastic_transition_pending_prepare: int = 0


@dataclass
class ElasticHotpathDemotionMetrics:
    demoted_pairs: int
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
    pair_gpu_block_id1: int | None = None
    pair_gpu_block_id2: int | None = None
    pair_cpu_block_id1: int | None = None
    pair_cpu_block_id2: int | None = None


@dataclass
class _PendingGPUTask:
    task: ElasticTransitionTask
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


@dataclass(frozen=True)
class ElasticHotpathTransitionGroup:
    """One fused FULL -> BASE physical allocation group.

    ``byte_blocks`` points at layer zero of a blocks-first allocation. Layers
    and K/V components are regular, non-overlapping regions within each
    physical block, so one Triton grid can cover the whole group.
    """

    byte_blocks: torch.Tensor
    num_blocks: int
    num_layers: int
    num_components: int
    block_stride_bytes: int
    layer_stride_bytes: int
    component_stride_bytes: int
    component_elements: int


@dataclass(frozen=True)
class _PreparedHotpathDemotion:
    transaction_id: int | None
    transition_groups: tuple[ElasticHotpathTransitionGroup, ...]
    launch_grids: tuple[tuple[int, int, int], ...]
    ids_a_view: torch.Tensor
    ids_b_view: torch.Tensor
    num_pairs: int
    stream: torch.cuda.Stream
    completion_event: torch.cuda.Event
    ids_prepare_time_ms: float
    layout_analyze_time_ms: float
    ids_cpu_build_time_ms: float
    ids_gpu_alloc_time_ms: float
    ids_h2d_copy_time_ms: float
    wait_current_stream_time_ms: float


@dataclass(frozen=True)
class ElasticTransitionRegistry:
    physical_owners: tuple[torch.Tensor, ...]
    hotpath_groups: tuple[ElasticHotpathTransitionGroup, ...]


def _tensor_view_identity(tensor: torch.Tensor) -> tuple[object, ...]:
    return (
        tensor.device,
        tensor.untyped_storage().data_ptr(),
        tensor.data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
    )


def _validate_hotpath_physical_owner(tensor: torch.Tensor) -> tuple[int, int]:
    if tensor.layout != torch.strided:
        raise ValueError("Elastic transition owners must use strided layout")
    if tensor.dtype not in SUPPORTED_16BIT_DTYPES:
        raise TypeError(
            "Elastic transition owners must use a raw 16-bit dtype, got "
            f"{tensor.dtype!s}"
        )
    if tensor.ndim < 3 or tensor.shape[1] != 2:
        raise ValueError(
            "Elastic transition owners must have [blocks, 2(K/V), ...] "
            f"shape, got {tuple(tensor.shape)}"
        )
    if tensor.shape[0] <= 0:
        raise ValueError("Elastic transition owners must contain physical blocks")

    block = tensor[0]
    component = tensor[0, 0]
    if not block.is_contiguous() or not component.is_contiguous():
        raise ValueError(
            "Elastic transition requires block-inner-contiguous K/V owners; "
            f"shape={tuple(tensor.shape)} stride={tuple(tensor.stride())}"
        )
    component_elements = int(component.numel())
    block_elements = int(block.numel())
    if block_elements != 2 * component_elements:
        raise ValueError("Elastic transition owner has an invalid K/V block size")
    if int(tensor.stride(1)) != component_elements:
        raise ValueError(
            "Elastic transition requires adjacent homogeneous K/V components"
        )
    if int(tensor.stride(0)) < block_elements:
        raise ValueError("Elastic transition owner has overlapping physical blocks")
    try:
        tensor.view(torch.uint8)
    except RuntimeError as exc:
        raise ValueError(
            "Elastic transition owner cannot be reinterpreted as bytes"
        ) from exc
    return block_elements, component_elements


def build_elastic_transition_registry(
    tensor_alias_groups: Iterable[Iterable[torch.Tensor]],
) -> ElasticTransitionRegistry:
    """Build immutable physical-owner metadata outside the demotion hotpath.

    Each input group describes semantic names that allocation/config says are
    exact aliases. Distinct views are retained even when they share backing
    storage. Exact aliases are registered once. Any other same-storage layout
    must form the regular blocks-first layer sequence or initialization fails.
    """

    physical_owners: list[torch.Tensor] = []
    seen_identities: set[tuple[object, ...]] = set()
    for alias_group_idx, aliases_iter in enumerate(tensor_alias_groups):
        aliases = tuple(aliases_iter)
        if not aliases:
            raise ValueError(
                f"Elastic transition alias group {alias_group_idx} is empty"
            )
        identity = _tensor_view_identity(aliases[0])
        for alias in aliases[1:]:
            if _tensor_view_identity(alias) != identity:
                raise ValueError(
                    "Elastic transition shared_by group contains non-exact "
                    f"tensor views at group {alias_group_idx}"
                )
        if identity in seen_identities:
            continue
        seen_identities.add(identity)
        _validate_hotpath_physical_owner(aliases[0])
        physical_owners.append(aliases[0])

    if not physical_owners:
        return ElasticTransitionRegistry(physical_owners=(), hotpath_groups=())

    storage_buckets: dict[tuple[torch.device, int], list[torch.Tensor]] = {}
    for owner in physical_owners:
        storage_key = (owner.device, owner.untyped_storage().data_ptr())
        storage_buckets.setdefault(storage_key, []).append(owner)

    hotpath_groups: list[ElasticHotpathTransitionGroup] = []
    for owners in storage_buckets.values():
        owners.sort(key=lambda tensor: tensor.storage_offset())
        first = owners[0]
        first_shape = tuple(first.shape)
        first_stride = tuple(first.stride())
        block_elements, component_elements = _validate_hotpath_physical_owner(
            first
        )
        for owner in owners[1:]:
            if (
                owner.dtype != first.dtype
                or tuple(owner.shape) != first_shape
                or tuple(owner.stride()) != first_stride
            ):
                raise ValueError(
                    "Elastic transition found incompatible views on one backing "
                    "storage; refusing ambiguous/partial overlap"
                )
            _validate_hotpath_physical_owner(owner)

        first_offset = int(first.storage_offset())
        expected_offsets = [
            first_offset + layer_idx * block_elements
            for layer_idx in range(len(owners))
        ]
        actual_offsets = [int(owner.storage_offset()) for owner in owners]
        if actual_offsets != expected_offsets:
            raise ValueError(
                "Elastic transition found irregular same-storage layer views; "
                "refusing ambiguous/partial overlap"
            )
        block_stride_elements = int(first.stride(0))
        if len(owners) * block_elements != block_stride_elements:
            raise ValueError(
                "Elastic transition physical owners do not exactly cover the "
                "blocks-first layer region"
            )

        element_size = first.element_size()
        required_storage_elements = (
            first_offset
            + (int(first.shape[0]) - 1) * block_stride_elements
            + len(owners) * block_elements
        )
        required_storage_bytes = required_storage_elements * element_size
        if required_storage_bytes > first.untyped_storage().nbytes():
            raise ValueError(
                "Elastic transition physical group exceeds its backing storage"
            )
        hotpath_groups.append(
            ElasticHotpathTransitionGroup(
                byte_blocks=first.view(torch.uint8),
                num_blocks=int(first.shape[0]),
                num_layers=len(owners),
                num_components=2,
                block_stride_bytes=block_stride_elements * element_size,
                layer_stride_bytes=block_elements * element_size,
                component_stride_bytes=component_elements * element_size,
                component_elements=component_elements,
            )
        )

    return ElasticTransitionRegistry(
        physical_owners=tuple(physical_owners),
        hotpath_groups=tuple(hotpath_groups),
    )


if HAS_TRITON:

    # Keep the historical profiler-visible kernel names so pre/post-fix
    # anchors remain directly comparable. The first kernel now stages A.high
    # into disposable B.low; it never writes overlapping bytes in A.
    @triton.jit
    def _hotpath_pack_a_inplace_kernel(
        blocks_ptr,
        block_stride,
        layer_stride,
        component_stride,
        block_ids_a_ptr,
        block_ids_b_ptr,
        num_pairs,
        component_elements,
        num_components: tl.constexpr,
        tile_elements: tl.constexpr,
    ):
        pair_idx = tl.program_id(0)
        unit_idx = tl.program_id(1)
        tile_idx = tl.program_id(2)
        if pair_idx >= num_pairs:
            return
        block_id_a = tl.load(block_ids_a_ptr + pair_idx).to(tl.int64)
        block_id_b = tl.load(block_ids_b_ptr + pair_idx).to(tl.int64)
        layer_idx = (unit_idx // num_components).to(tl.int64)
        component_idx = (unit_idx % num_components).to(tl.int64)
        unit_offset = layer_idx * layer_stride + component_idx * component_stride
        block_a_base = blocks_ptr + block_id_a * block_stride + unit_offset
        block_b_base = blocks_ptr + block_id_b * block_stride + unit_offset
        offs = tile_idx * tile_elements + tl.arange(0, tile_elements)
        mask = offs < component_elements
        saved_a_high = tl.load(
            block_a_base + offs * 2 + 1, mask=mask, other=0
        )
        tl.store(block_b_base + offs * 2, saved_a_high, mask=mask)


    @triton.jit
    def _hotpath_pack_b_to_a_kernel(
        blocks_ptr,
        block_stride,
        layer_stride,
        component_stride,
        block_ids_a_ptr,
        block_ids_b_ptr,
        num_pairs,
        component_elements,
        num_components: tl.constexpr,
        tile_elements: tl.constexpr,
    ):
        pair_idx = tl.program_id(0)
        unit_idx = tl.program_id(1)
        tile_idx = tl.program_id(2)
        if pair_idx >= num_pairs:
            return
        block_id_a = tl.load(block_ids_a_ptr + pair_idx).to(tl.int64)
        block_id_b = tl.load(block_ids_b_ptr + pair_idx).to(tl.int64)
        layer_idx = (unit_idx // num_components).to(tl.int64)
        component_idx = (unit_idx % num_components).to(tl.int64)
        unit_offset = layer_idx * layer_stride + component_idx * component_stride
        block_a_base = blocks_ptr + block_id_a * block_stride + unit_offset
        block_b_base = blocks_ptr + block_id_b * block_stride + unit_offset
        offs = tile_idx * tile_elements + tl.arange(0, tile_elements)
        mask = offs < component_elements
        saved_a_high = tl.load(block_b_base + offs * 2, mask=mask, other=0)
        original_b_high = tl.load(
            block_b_base + offs * 2 + 1, mask=mask, other=0
        )
        tl.store(block_a_base + offs, saved_a_high, mask=mask)
        tl.store(
            block_a_base + component_elements + offs,
            original_b_high,
            mask=mask,
        )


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
        self._hotpath_seen_block_ids: set[int] = set()
        self._hotpath_cpu_ids_pin_memory = is_pin_memory_available()
        self._hotpath_layout_warning_emitted = False
        self._prepared_hotpath_demotion: _PreparedHotpathDemotion | None = None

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
        self._prepared_hotpath_demotion = None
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

    def discard_prepared_hotpath_demotion(self) -> None:
        self._prepared_hotpath_demotion = None

    def _prepare_hotpath_demotion(
        self,
        *,
        transaction_id: int | None,
        transition_groups: (tuple[ElasticHotpathTransitionGroup, ...] | None) = None,
        block_tensors: list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
        pair_gpu_block_id1: list[int] | tuple[int, ...],
        pair_gpu_block_id2: list[int] | tuple[int, ...],
        last_kv_use_event: torch.cuda.Event | None = None,
        synchronize_id_staging: bool,
    ) -> _PreparedHotpathDemotion | ElasticHotpathDemotionMetrics:
        if len(pair_gpu_block_id1) != len(pair_gpu_block_id2):
            raise ValueError("A/B block id lists must have the same length")
        num_pairs = len(pair_gpu_block_id1)
        ids_prepare_time_ms = 0.0
        layout_analyze_time_ms = 0.0
        ids_cpu_build_time_ms = 0.0
        ids_gpu_alloc_time_ms = 0.0
        ids_h2d_copy_time_ms = 0.0
        wait_current_stream_time_ms = 0.0
        if num_pairs == 0:
            return ElasticHotpathDemotionMetrics(
                demoted_pairs=0,
            )
        if transition_groups is not None and block_tensors is not None:
            raise ValueError(
                "Pass either transition_groups or legacy block_tensors, not both"
            )
        if (transition_groups is not None and not transition_groups) or (
            transition_groups is None and not block_tensors
        ):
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
        if transition_groups is None:
            legacy_groups: list[ElasticHotpathTransitionGroup] = []
            assert block_tensors is not None
            for tensor in block_tensors:
                layout_or_failure = self._analyze_hotpath_block_tensor_layout(
                    tensor
                )
                if isinstance(
                    layout_or_failure, ElasticHotpathDemotionMetrics
                ):
                    return layout_or_failure
                legacy_groups.append(
                    ElasticHotpathTransitionGroup(
                        byte_blocks=layout_or_failure.byte_blocks,
                        num_blocks=int(tensor.shape[0]),
                        num_layers=1,
                        num_components=1,
                        block_stride_bytes=(
                            layout_or_failure.byte_block_stride
                        ),
                        layer_stride_bytes=layout_or_failure.block_bytes,
                        component_stride_bytes=layout_or_failure.block_bytes,
                        component_elements=layout_or_failure.block_numel,
                    )
                )
            transition_groups = tuple(legacy_groups)
        if self._hotpath_timing_debug:
            layout_analyze_time_ms = (
                time.perf_counter() - layout_analyze_t0
            ) * 1000.0

        assert transition_groups is not None
        max_block_id = transition_groups[0].num_blocks - 1
        launch_grids: list[tuple[int, int, int]] = []
        for group in transition_groups:
            if group.byte_blocks.device != self.device:
                raise ValueError(
                    "Hot-path transition registry device does not match engine"
                )
            max_block_id = min(max_block_id, group.num_blocks - 1)
            num_units = group.num_layers * group.num_components
            num_tiles = triton.cdiv(group.component_elements, 1024)
            launch_grids.append((num_pairs, num_units, num_tiles))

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
        seen_block_ids = self._hotpath_seen_block_ids
        seen_block_ids.clear()
        for idx, raw_block_id in enumerate(pair_gpu_block_id1):
            block_id = int(raw_block_id)
            if block_id < 0 or block_id > max_block_id:
                raise ValueError("Hot-path demotion block ID is out of range")
            if block_id in seen_block_ids:
                raise ValueError(
                    "Hot-path demotion requires all A/B block IDs in a batch "
                    "to be distinct"
                )
            seen_block_ids.add(block_id)
            ids_a_cpu_view[idx] = block_id
        for idx, raw_block_id in enumerate(pair_gpu_block_id2):
            block_id = int(raw_block_id)
            if block_id < 0 or block_id > max_block_id:
                raise ValueError("Hot-path demotion block ID is out of range")
            if block_id in seen_block_ids:
                raise ValueError(
                    "Hot-path demotion requires all A/B block IDs in a batch "
                    "to be distinct"
                )
            seen_block_ids.add(block_id)
            ids_b_cpu_view[idx] = block_id
        if self._hotpath_timing_debug:
            ids_cpu_build_time_ms = (time.perf_counter() - ids_cpu_build_t0) * 1000.0

        ids_a_view = ids_a_buf[:num_pairs]
        ids_b_view = ids_b_buf[:num_pairs]

        # The cached event is recorded immediately after model.forward(), but
        # production async scheduling can enqueue more work on the model stream
        # before this synchronous RPC runs. Launch on that same stream so the
        # transition is ordered after the complete queue, rather than only the
        # prefix covered by ``last_kv_use_event``. The existing completion wait
        # below still gates metadata commit and B release.
        stream = torch.cuda.current_stream(self.device)
        completion_event = torch.cuda.Event(enable_timing=False)

        with torch.cuda.stream(stream):
            if self._hotpath_timing_debug:
                ids_h2d_copy_t0 = time.perf_counter()
            ids_a_buf[:num_pairs].copy_(ids_a_cpu_view)
            ids_b_buf[:num_pairs].copy_(ids_b_cpu_view)
            if self._hotpath_timing_debug:
                ids_h2d_copy_time_ms = (time.perf_counter() - ids_h2d_copy_t0) * 1000.0
            if synchronize_id_staging:
                completion_event.record(stream)

        if synchronize_id_staging:
            wait_t0 = time.perf_counter() if self._hotpath_timing_debug else None
            completion_event.synchronize()
            if wait_t0 is not None:
                wait_current_stream_time_ms = (time.perf_counter() - wait_t0) * 1000.0
            # EXECUTE needs its own terminal event after the preparation event
            # has been consumed above.
            completion_event = torch.cuda.Event(enable_timing=False)
        if self._hotpath_timing_debug:
            ids_prepare_time_ms = (time.perf_counter() - ids_prepare_t0) * 1000.0

        return _PreparedHotpathDemotion(
            transaction_id=transaction_id,
            transition_groups=transition_groups,
            launch_grids=tuple(launch_grids),
            ids_a_view=ids_a_view,
            ids_b_view=ids_b_view,
            num_pairs=num_pairs,
            stream=stream,
            completion_event=completion_event,
            ids_prepare_time_ms=ids_prepare_time_ms,
            layout_analyze_time_ms=layout_analyze_time_ms,
            ids_cpu_build_time_ms=ids_cpu_build_time_ms,
            ids_gpu_alloc_time_ms=ids_gpu_alloc_time_ms,
            ids_h2d_copy_time_ms=ids_h2d_copy_time_ms,
            wait_current_stream_time_ms=wait_current_stream_time_ms,
        )

    def prepare_native_full_pairs_to_base_inplace_sync(
        self,
        *,
        transaction_id: int,
        transition_groups: tuple[ElasticHotpathTransitionGroup, ...],
        pair_gpu_block_id1: list[int] | tuple[int, ...],
        pair_gpu_block_id2: list[int] | tuple[int, ...],
        last_kv_use_event: torch.cuda.Event | None = None,
    ) -> ElasticHotpathDemotionMetrics:
        # One bounded slot is sufficient because EngineCore serializes PREPARE
        # and EXECUTE. A retry replaces any abandoned partial-quorum plan.
        self._prepared_hotpath_demotion = None
        try:
            if transaction_id < 0:
                raise ValueError("demotion transaction_id must be non-negative")
            prepared = self._prepare_hotpath_demotion(
                transaction_id=transaction_id,
                transition_groups=transition_groups,
                pair_gpu_block_id1=pair_gpu_block_id1,
                pair_gpu_block_id2=pair_gpu_block_id2,
                last_kv_use_event=last_kv_use_event,
                synchronize_id_staging=True,
            )
        except Exception as exc:
            logger.warning(
                "[ElasticKV][HotpathDemotion] PREPARE failed without KV mutation: %s",
                exc,
            )
            return self._make_hotpath_failure_metrics(
                failure_reason=f"prepare_failed:{type(exc).__name__}"
            )

        if isinstance(prepared, ElasticHotpathDemotionMetrics):
            if prepared.success:
                return self._make_hotpath_failure_metrics(
                    failure_reason="empty_prepare_batch"
                )
            return prepared

        self._prepared_hotpath_demotion = prepared
        return ElasticHotpathDemotionMetrics(
            demoted_pairs=0,
            success=True,
            hotpath_demotion_ids_prepare_time_ms=prepared.ids_prepare_time_ms,
            hotpath_demotion_layout_analyze_time_ms=(
                prepared.layout_analyze_time_ms
            ),
            hotpath_demotion_ids_cpu_build_time_ms=(
                prepared.ids_cpu_build_time_ms
            ),
            hotpath_demotion_ids_gpu_alloc_time_ms=(
                prepared.ids_gpu_alloc_time_ms
            ),
            hotpath_demotion_ids_h2d_copy_time_ms=(
                prepared.ids_h2d_copy_time_ms
            ),
            hotpath_demotion_wait_current_stream_time_ms=(
                prepared.wait_current_stream_time_ms
            ),
        )

    def _execute_prepared_hotpath_demotion(
        self, prepared: _PreparedHotpathDemotion
    ) -> ElasticHotpathDemotionMetrics:
        kernel_launch_t0 = time.perf_counter() if self._hotpath_timing_debug else None
        try:
            with torch.cuda.stream(prepared.stream):
                for group, grid in zip(
                    prepared.transition_groups, prepared.launch_grids
                ):
                    _hotpath_pack_a_inplace_kernel[grid](
                        group.byte_blocks,
                        group.block_stride_bytes,
                        group.layer_stride_bytes,
                        group.component_stride_bytes,
                        prepared.ids_a_view,
                        prepared.ids_b_view,
                        prepared.num_pairs,
                        group.component_elements,
                        num_components=group.num_components,
                        tile_elements=1024,
                        num_warps=8,
                    )
                for group, grid in zip(
                    prepared.transition_groups, prepared.launch_grids
                ):
                    _hotpath_pack_b_to_a_kernel[grid](
                        group.byte_blocks,
                        group.block_stride_bytes,
                        group.layer_stride_bytes,
                        group.component_stride_bytes,
                        prepared.ids_a_view,
                        prepared.ids_b_view,
                        prepared.num_pairs,
                        group.component_elements,
                        num_components=group.num_components,
                        tile_elements=1024,
                        num_warps=8,
                    )
                prepared.completion_event.record(prepared.stream)
            prepared.completion_event.synchronize()
        except Exception as exc:
            raise RuntimeError(
                "Hot-path native FULL -> BASE demotion EXECUTE failed after "
                "destructive mutation became possible; replica must terminate"
            ) from exc
        if kernel_launch_t0 is not None:
            kernel_launch_and_sync_time_ms = (
                time.perf_counter() - kernel_launch_t0
            ) * 1000.0
        else:
            kernel_launch_and_sync_time_ms = 0.0

        return ElasticHotpathDemotionMetrics(
            demoted_pairs=prepared.num_pairs,
            success=True,
            hotpath_demotion_ids_prepare_time_ms=prepared.ids_prepare_time_ms,
            hotpath_demotion_layout_analyze_time_ms=(
                prepared.layout_analyze_time_ms
            ),
            hotpath_demotion_ids_cpu_build_time_ms=(
                prepared.ids_cpu_build_time_ms
            ),
            hotpath_demotion_ids_gpu_alloc_time_ms=(
                prepared.ids_gpu_alloc_time_ms
            ),
            hotpath_demotion_ids_h2d_copy_time_ms=(
                prepared.ids_h2d_copy_time_ms
            ),
            hotpath_demotion_wait_current_stream_time_ms=(
                prepared.wait_current_stream_time_ms
            ),
            hotpath_demotion_kernel_launch_and_sync_time_ms=kernel_launch_and_sync_time_ms,
        )

    def execute_prepared_native_full_pairs_to_base_inplace_sync(
        self, transaction_id: int
    ) -> ElasticHotpathDemotionMetrics:
        prepared = self._prepared_hotpath_demotion
        if prepared is None:
            raise RuntimeError("No prepared hot-path demotion is available for EXECUTE")
        if prepared.transaction_id != transaction_id:
            raise RuntimeError(
                "Hot-path demotion EXECUTE transaction mismatch: "
                f"prepared={prepared.transaction_id} requested={transaction_id}"
            )

        # Consume before launch. Duplicate EXECUTE cannot repeat a destructive
        # mutation, including when the first EXECUTE raises and terminates the
        # replica as required.
        self._prepared_hotpath_demotion = None
        return self._execute_prepared_hotpath_demotion(prepared)

    def demote_native_full_pairs_to_base_inplace_sync(
        self,
        *,
        transition_groups: (
            tuple[ElasticHotpathTransitionGroup, ...] | None
        ) = None,
        block_tensors: list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
        pair_gpu_block_id1: list[int] | tuple[int, ...],
        pair_gpu_block_id2: list[int] | tuple[int, ...],
        last_kv_use_event: torch.cuda.Event | None = None,
    ) -> ElasticHotpathDemotionMetrics:
        # TP1 retains one combined call and the original single terminal CUDA
        # synchronization. It does not populate the distributed prepared slot.
        prepared = self._prepare_hotpath_demotion(
            transaction_id=None,
            transition_groups=transition_groups,
            block_tensors=block_tensors,
            pair_gpu_block_id1=pair_gpu_block_id1,
            pair_gpu_block_id2=pair_gpu_block_id2,
            last_kv_use_event=last_kv_use_event,
            synchronize_id_staging=False,
        )
        if isinstance(prepared, ElasticHotpathDemotionMetrics):
            return prepared
        return self._execute_prepared_hotpath_demotion(prepared)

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
        end_event = torch.cuda.Event(enable_timing=False)
        with torch.cuda.stream(stream):
            stream.wait_stream(torch.cuda.current_stream(self.device))
            if task_type == ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC:
                self._run_gpu_prepare(normalized_groups)
                self._pending_prepare_gpu[task.task_id] = _PendingGPUTask(
                    task=task,
                    end_event=end_event,
                )
            elif task_type == ElasticTransitionTaskType.GPU_ELASTIC_TO_NATIVE:
                self._run_gpu_restore(normalized_groups)
                self._pending_restore_gpu[task.task_id] = _PendingGPUTask(
                    task=task,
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
                completion = self._make_completion(
                    pending.task,
                    success=True,
                    error_message=None,
                )
                completions.append(completion)
                self._record_completion(pending.task)
            for task_id in completed_task_ids:
                pending_dict.pop(task_id, None)

        completed_cpu_task_ids: list[int] = []
        for task_id, pending in self._pending_prepare_cpu.items():
            if not pending.future.done():
                continue
            completed_cpu_task_ids.append(task_id)
            try:
                pending.future.result()
            except Exception as exc:  # pragma: no cover - exercised in regression
                error_message = str(exc)
                completions.append(
                    self._make_completion(
                        pending.task,
                        success=False,
                        error_message=error_message,
                    )
                )
                self._record_failure(pending.task)
            else:
                completions.append(
                    self._make_completion(
                        pending.task,
                        success=True,
                        error_message=None,
                    )
                )
                self._record_completion(pending.task)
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
        error_message: str | None,
    ) -> ElasticTransitionCompletedEvent:
        return ElasticTransitionCompletedEvent(
            request_id=task.request_id,
            pair_id=task.pair_id,
            task_type=task.task_type,
            success=success,
            error_message=error_message,
            pair_gpu_block_id1=task.pair_gpu_block_id1,
            pair_gpu_block_id2=task.pair_gpu_block_id2,
            pair_cpu_block_id1=task.pair_cpu_block_id1,
            pair_cpu_block_id2=task.pair_cpu_block_id2,
        )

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

    def _record_completion(self, task: ElasticTransitionTask) -> None:
        metrics = self.metrics
        metrics.elastic_transition_tasks_completed += 1

    def _record_failure(self, task: ElasticTransitionTask) -> None:
        self.metrics.elastic_transition_tasks_failed += 1
        self._record_completion(task)

    def _update_pending_metrics(self) -> None:
        self.metrics.elastic_transition_pending_restore = self.pending_restore_count()
        self.metrics.elastic_transition_pending_prepare = self.pending_prepare_count()
