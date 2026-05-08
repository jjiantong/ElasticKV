# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

ELASTIC_NATIVE_FULL_RATIO_NUMERATOR = 3
ELASTIC_TOTAL_RATIO_DENOMINATOR = 4


class ElasticObjectType(str, Enum):
    BASE = "BASE"
    REFINE = "REFINE"


@dataclass
class ElasticObjectHandle:
    object_id: int
    object_type: ElasticObjectType
    size_bytes: int
    offset_bytes: int
    slot_index: int
    allocated: bool = True


@dataclass(frozen=True)
class ElasticObjectAllocatorStats:
    capacity_bytes: int
    used_bytes: int
    free_bytes: int
    object_slot_size_bytes: int
    max_object_slots: int
    allocatable_free_bytes: int
    non_allocatable_tail_bytes: int
    base_object_count: int
    refine_object_count: int
    live_object_count: int


class ElasticObjectAllocator:
    """Minimal fixed-size object allocator for BASE / REFINE objects.

    The current 8+8 stage uses the same byte size for BASE and REFINE,
    so we can keep the allocator simple with a free-list of same-sized slots.
    """

    def __init__(self, capacity_bytes: int, object_slot_size_bytes: int) -> None:
        if capacity_bytes < 0:
            raise ValueError("capacity_bytes must be non-negative")
        if object_slot_size_bytes <= 0:
            raise ValueError("object_slot_size_bytes must be positive")

        self.capacity_bytes = capacity_bytes
        self.object_slot_size_bytes = object_slot_size_bytes
        self.max_object_slots = capacity_bytes // object_slot_size_bytes
        self.non_allocatable_tail_bytes = (
            capacity_bytes - self.max_object_slots * object_slot_size_bytes
        )

        self._next_object_id = 1
        self._next_slot_index = 0
        self._free_slot_indices: list[int] = []
        self._live_objects: dict[int, ElasticObjectHandle] = {}
        self._base_object_count = 0
        self._refine_object_count = 0

        self.check_invariants()

    def _normalize_object_type(
        self, object_type: ElasticObjectType | str
    ) -> ElasticObjectType:
        if isinstance(object_type, ElasticObjectType):
            return object_type
        return ElasticObjectType(object_type)

    def _allocate_slot_index(self) -> int:
        if self._free_slot_indices:
            return self._free_slot_indices.pop()
        if self._next_slot_index >= self.max_object_slots:
            raise MemoryError(
                "Elastic object region is full: "
                f"used_bytes={self.used_bytes} capacity_bytes={self.capacity_bytes}"
            )
        slot_index = self._next_slot_index
        self._next_slot_index += 1
        return slot_index

    @property
    def used_bytes(self) -> int:
        return len(self._live_objects) * self.object_slot_size_bytes

    @property
    def free_bytes(self) -> int:
        return self.capacity_bytes - self.used_bytes

    def allocate_object(
        self, object_type: ElasticObjectType | str
    ) -> ElasticObjectHandle:
        normalized_type = self._normalize_object_type(object_type)
        slot_index = self._allocate_slot_index()
        handle = ElasticObjectHandle(
            object_id=self._next_object_id,
            object_type=normalized_type,
            size_bytes=self.object_slot_size_bytes,
            offset_bytes=slot_index * self.object_slot_size_bytes,
            slot_index=slot_index,
        )
        self._next_object_id += 1
        self._live_objects[handle.object_id] = handle
        if normalized_type == ElasticObjectType.BASE:
            self._base_object_count += 1
        else:
            self._refine_object_count += 1
        self.check_invariants()
        return handle

    def alloc_base_object(self) -> ElasticObjectHandle:
        return self.allocate_object(ElasticObjectType.BASE)

    def alloc_refine_object(self) -> ElasticObjectHandle:
        return self.allocate_object(ElasticObjectType.REFINE)

    def free_object(self, handle: ElasticObjectHandle | int) -> None:
        object_id = handle.object_id if isinstance(handle, ElasticObjectHandle) else handle
        live_handle = self._live_objects.pop(object_id, None)
        if live_handle is None:
            raise KeyError(f"Unknown elastic object id: {object_id}")

        live_handle.allocated = False
        self._free_slot_indices.append(live_handle.slot_index)
        if live_handle.object_type == ElasticObjectType.BASE:
            self._base_object_count -= 1
        else:
            self._refine_object_count -= 1
        self.check_invariants()

    def free_base_object(self, handle: ElasticObjectHandle | int) -> None:
        self.free_object(handle)

    def free_refine_object(self, handle: ElasticObjectHandle | int) -> None:
        self.free_object(handle)

    def stats(self) -> ElasticObjectAllocatorStats:
        return ElasticObjectAllocatorStats(
            capacity_bytes=self.capacity_bytes,
            used_bytes=self.used_bytes,
            free_bytes=self.free_bytes,
            object_slot_size_bytes=self.object_slot_size_bytes,
            max_object_slots=self.max_object_slots,
            allocatable_free_bytes=(
                self.max_object_slots - len(self._live_objects)
            )
            * self.object_slot_size_bytes,
            non_allocatable_tail_bytes=self.non_allocatable_tail_bytes,
            base_object_count=self._base_object_count,
            refine_object_count=self._refine_object_count,
            live_object_count=len(self._live_objects),
        )

    def stats_dict(self) -> dict[str, Any]:
        return asdict(self.stats())

    def check_invariants(self) -> None:
        assert self.used_bytes <= self.capacity_bytes, (
            "Elastic object allocator over-committed capacity: "
            f"used_bytes={self.used_bytes}, capacity_bytes={self.capacity_bytes}"
        )
        assert self._base_object_count >= 0
        assert self._refine_object_count >= 0
        assert self._base_object_count + self._refine_object_count == len(
            self._live_objects
        )
        assert self._next_slot_index <= self.max_object_slots


def split_elastic_kv_budget(total_capacity_bytes: int) -> tuple[int, int]:
    if total_capacity_bytes < 0:
        raise ValueError("total_capacity_bytes must be non-negative")
    native_capacity = (
        total_capacity_bytes
        * ELASTIC_NATIVE_FULL_RATIO_NUMERATOR
        // ELASTIC_TOTAL_RATIO_DENOMINATOR
    )
    elastic_capacity = total_capacity_bytes - native_capacity
    return native_capacity, elastic_capacity


def split_native_num_gpu_blocks(original_num_gpu_blocks: int) -> int:
    if original_num_gpu_blocks < 0:
        raise ValueError("original_num_gpu_blocks must be non-negative")
    native_num_blocks = (
        original_num_gpu_blocks
        * ELASTIC_NATIVE_FULL_RATIO_NUMERATOR
        // ELASTIC_TOTAL_RATIO_DENOMINATOR
    )
    if original_num_gpu_blocks > 0 and native_num_blocks == 0:
        logger.warning(
            "Rounded native num_gpu_blocks up to 1 from original_num_gpu_blocks=%d",
            original_num_gpu_blocks,
        )
        native_num_blocks = 1
    return native_num_blocks


def get_native_block_size_bytes(kv_cache_config: KVCacheConfig) -> int:
    if kv_cache_config.num_blocks <= 0:
        raise ValueError("kv_cache_config.num_blocks must be positive")
    total_native_tensor_bytes = sum(
        kv_cache_tensor.size for kv_cache_tensor in kv_cache_config.kv_cache_tensors
    )
    if total_native_tensor_bytes == 0:
        return 0
    if total_native_tensor_bytes % kv_cache_config.num_blocks != 0:
        raise ValueError(
            "Native KV cache tensor bytes are not divisible by num_blocks: "
            f"bytes={total_native_tensor_bytes}, num_blocks={kv_cache_config.num_blocks}"
        )
    return total_native_tensor_bytes // kv_cache_config.num_blocks


@dataclass(frozen=True)
class ElasticMemoryPoolStats:
    total_capacity_bytes: int
    native_full_region_capacity_bytes: int
    elastic_object_region_capacity_bytes: int
    original_num_gpu_blocks: int
    native_num_gpu_blocks_after_split: int
    native_block_size_bytes: int
    native_full_region_allocated_bytes: int
    native_full_region_slack_bytes: int
    elastic_object_region_used_bytes: int
    elastic_object_region_free_bytes: int
    base_object_count: int
    refine_object_count: int
    elastic_object_slot_size_bytes: int
    elastic_object_max_slots: int


class ElasticMemoryPool:
    """Top-level ElasticKV unified memory pool owner.

    This owns capacity accounting for:
    - native FULL KV region (backed by the existing vLLM tensors)
    - elastic object region (managed by our object allocator only for now)
    """

    def __init__(
        self,
        total_capacity_bytes: int,
        original_num_gpu_blocks: int,
        native_num_gpu_blocks_after_split: int,
        native_block_size_bytes: int,
    ) -> None:
        if native_block_size_bytes <= 0:
            raise ValueError("native_block_size_bytes must be positive")

        native_capacity, elastic_capacity = split_elastic_kv_budget(total_capacity_bytes)
        if native_block_size_bytes % 2 != 0:
            raise ValueError(
                "native_block_size_bytes must be divisible by 2 for BASE/REFINE 8+8"
            )

        self.total_capacity_bytes = total_capacity_bytes
        self.native_full_region_capacity_bytes = native_capacity
        self.elastic_object_region_capacity_bytes = elastic_capacity
        self.original_num_gpu_blocks = original_num_gpu_blocks
        self.native_num_gpu_blocks_after_split = native_num_gpu_blocks_after_split
        self.native_block_size_bytes = native_block_size_bytes
        self.elastic_object_slot_size_bytes = native_block_size_bytes // 2
        self.object_allocator = ElasticObjectAllocator(
            capacity_bytes=self.elastic_object_region_capacity_bytes,
            object_slot_size_bytes=self.elastic_object_slot_size_bytes,
        )

        self.check_invariants()

    @property
    def native_full_region_allocated_bytes(self) -> int:
        return self.native_num_gpu_blocks_after_split * self.native_block_size_bytes

    @property
    def native_full_region_slack_bytes(self) -> int:
        return (
            self.native_full_region_capacity_bytes - self.native_full_region_allocated_bytes
        )

    def allocate_object(
        self, object_type: ElasticObjectType | str
    ) -> ElasticObjectHandle:
        handle = self.object_allocator.allocate_object(object_type)
        self.check_invariants()
        return handle

    def alloc_base_object(self) -> ElasticObjectHandle:
        return self.allocate_object(ElasticObjectType.BASE)

    def alloc_refine_object(self) -> ElasticObjectHandle:
        return self.allocate_object(ElasticObjectType.REFINE)

    def free_object(self, handle: ElasticObjectHandle | int) -> None:
        self.object_allocator.free_object(handle)
        self.check_invariants()

    def free_base_object(self, handle: ElasticObjectHandle | int) -> None:
        self.free_object(handle)

    def free_refine_object(self, handle: ElasticObjectHandle | int) -> None:
        self.free_object(handle)

    def stats(self) -> ElasticMemoryPoolStats:
        allocator_stats = self.object_allocator.stats()
        return ElasticMemoryPoolStats(
            total_capacity_bytes=self.total_capacity_bytes,
            native_full_region_capacity_bytes=self.native_full_region_capacity_bytes,
            elastic_object_region_capacity_bytes=self.elastic_object_region_capacity_bytes,
            original_num_gpu_blocks=self.original_num_gpu_blocks,
            native_num_gpu_blocks_after_split=self.native_num_gpu_blocks_after_split,
            native_block_size_bytes=self.native_block_size_bytes,
            native_full_region_allocated_bytes=self.native_full_region_allocated_bytes,
            native_full_region_slack_bytes=self.native_full_region_slack_bytes,
            elastic_object_region_used_bytes=allocator_stats.used_bytes,
            elastic_object_region_free_bytes=allocator_stats.free_bytes,
            base_object_count=allocator_stats.base_object_count,
            refine_object_count=allocator_stats.refine_object_count,
            elastic_object_slot_size_bytes=allocator_stats.object_slot_size_bytes,
            elastic_object_max_slots=allocator_stats.max_object_slots,
        )

    def stats_dict(self) -> dict[str, Any]:
        return asdict(self.stats())

    def check_invariants(self) -> None:
        assert (
            self.native_full_region_capacity_bytes
            + self.elastic_object_region_capacity_bytes
            == self.total_capacity_bytes
        ), "Elastic memory pool capacities must sum to total capacity"
        assert self.native_full_region_allocated_bytes <= self.native_full_region_capacity_bytes
        self.object_allocator.check_invariants()

    def log_summary(self, rank: int | None = None) -> None:
        stats = self.stats()
        rank_prefix = f" rank={rank}" if rank is not None else ""
        logger.info(
            "ElasticKV memory pool enabled by default%s: "
            "total_kv_budget_bytes=%d, native:elastic ratio=3:1, "
            "original_num_gpu_blocks=%d, native_num_gpu_blocks_after_split=%d, "
            "native_block_size_bytes=%d, native_full_region_capacity_bytes=%d, "
            "native_full_region_allocated_bytes=%d, "
            "elastic_object_region_capacity_bytes=%d, "
            "elastic_object_region_used_bytes=%d, "
            "elastic_object_region_free_bytes=%d, "
            "base_object_count=%d, refine_object_count=%d",
            rank_prefix,
            stats.total_capacity_bytes,
            stats.original_num_gpu_blocks,
            stats.native_num_gpu_blocks_after_split,
            stats.native_block_size_bytes,
            stats.native_full_region_capacity_bytes,
            stats.native_full_region_allocated_bytes,
            stats.elastic_object_region_capacity_bytes,
            stats.elastic_object_region_used_bytes,
            stats.elastic_object_region_free_bytes,
            stats.base_object_count,
            stats.refine_object_count,
        )
