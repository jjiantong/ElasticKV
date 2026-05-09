# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import torch


class ElasticCPUObjectType(str, Enum):
    BASE = "BASE"
    REFINE = "REFINE"


@dataclass(frozen=True)
class ElasticKVBackupTarget:
    request_id: str
    logical_block_id_in_req: int
    native_block_id: int
    cpu_block_id: int
    cpu_block_sub_index: int = 0
    scheduled_time_ns: int | None = None


@dataclass(frozen=True)
class ElasticKVBackupCompletedEvent:
    request_id: str
    logical_block_id_in_req: int
    native_block_id: int
    base_object_id: int
    refine_object_id: int
    scheduled_time_ns: int | None = None
    completed_time_ns: int | None = None


@dataclass
class ElasticCPUObject:
    object_id: int
    object_type: ElasticCPUObjectType
    size_bytes: int
    data: torch.Tensor
    request_id: str | None = None
    logical_block_id_in_req: int | None = None
    source_cpu_block_id: int | None = None
    source_native_block_id: int | None = None


@dataclass(frozen=True)
class ElasticCPUBackingStats:
    total_objects: int
    base_object_count: int
    refine_object_count: int
    capacity_bytes: int | None
    used_bytes: int
    free_bytes: int | None
    skipped_due_to_capacity_count: int


def _ensure_raw_byte_tensor(raw_bytes: torch.Tensor) -> torch.Tensor:
    if raw_bytes.device.type != "cpu":
        raise ValueError("Expected CPU tensor for ElasticKV CPU split")
    if raw_bytes.dtype != torch.uint8:
        raise ValueError("Expected torch.uint8 raw byte tensor for CPU split")
    if raw_bytes.ndim != 1:
        raise ValueError("Expected 1-D raw byte tensor for CPU split")
    if raw_bytes.numel() % 2 != 0:
        raise ValueError("Expected even number of bytes for 8+8 split")
    return raw_bytes


def split_full_block_bytes_to_base_refine(
    raw_bytes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split little-endian 16-bit raw bytes into BASE/REFINE byte planes."""
    raw_bytes = _ensure_raw_byte_tensor(raw_bytes)
    # On little-endian hosts, the high-order byte of each 16-bit element is at
    # odd positions and the low-order byte is at even positions.
    return raw_bytes[1::2].clone(), raw_bytes[0::2].clone()


def reconstruct_full_block_bytes_from_base_refine(
    base_bytes: torch.Tensor,
    refine_bytes: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct original little-endian raw bytes from BASE/REFINE planes."""
    if base_bytes.device.type != "cpu" or refine_bytes.device.type != "cpu":
        raise ValueError("Expected CPU tensors for ElasticKV CPU reconstruction")
    if base_bytes.dtype != torch.uint8 or refine_bytes.dtype != torch.uint8:
        raise ValueError("Expected torch.uint8 tensors for ElasticKV CPU reconstruction")
    if base_bytes.ndim != 1 or refine_bytes.ndim != 1:
        raise ValueError("Expected 1-D tensors for ElasticKV CPU reconstruction")
    if base_bytes.numel() != refine_bytes.numel():
        raise ValueError("BASE and REFINE byte planes must have equal length")

    raw_bytes = torch.empty(
        base_bytes.numel() + refine_bytes.numel(),
        dtype=torch.uint8,
        device="cpu",
    )
    raw_bytes[0::2] = refine_bytes
    raw_bytes[1::2] = base_bytes
    return raw_bytes


class ElasticCPUBackingManager:
    def __init__(
        self,
        native_block_size_bytes: int,
        object_id_namespace: int = 0,
        total_capacity_bytes: int | None = None,
    ) -> None:
        if native_block_size_bytes <= 0:
            raise ValueError("native_block_size_bytes must be positive")
        if native_block_size_bytes % 2 != 0:
            raise ValueError("native_block_size_bytes must be even for 8+8 split")

        self.native_block_size_bytes = native_block_size_bytes
        self.object_size_bytes = native_block_size_bytes // 2
        self.object_id_namespace = object_id_namespace
        self.total_capacity_bytes = total_capacity_bytes

        self._next_local_object_id = 1
        self._objects: dict[int, ElasticCPUObject] = {}
        self._used_bytes = 0
        self.skipped_due_to_capacity_count = 0

    def _new_object_id(self) -> int:
        object_id = (self.object_id_namespace << 48) | self._next_local_object_id
        self._next_local_object_id += 1
        return object_id

    def _ensure_capacity_for_full_block(self) -> None:
        self._ensure_capacity_for_full_blocks(1)

    def _ensure_capacity_for_full_blocks(self, block_count: int) -> None:
        if block_count < 0:
            raise ValueError("block_count must be non-negative")
        if self.total_capacity_bytes is not None:
            required_bytes = self.native_block_size_bytes * block_count
            if self._used_bytes + required_bytes > self.total_capacity_bytes:
                self.skipped_due_to_capacity_count += 1
                raise MemoryError("Elastic CPU backing capacity exceeded")

    def _allocate_empty_object(
        self,
        object_type: ElasticCPUObjectType,
        request_id: str | None,
        logical_block_id_in_req: int | None,
        source_cpu_block_id: int | None,
        source_native_block_id: int | None,
    ) -> ElasticCPUObject:
        object_id = self._new_object_id()
        obj = ElasticCPUObject(
            object_id=object_id,
            object_type=object_type,
            size_bytes=self.object_size_bytes,
            data=torch.empty(self.object_size_bytes, dtype=torch.uint8, device="cpu"),
            request_id=request_id,
            logical_block_id_in_req=logical_block_id_in_req,
            source_cpu_block_id=source_cpu_block_id,
            source_native_block_id=source_native_block_id,
        )
        self._objects[object_id] = obj
        self._used_bytes += obj.size_bytes
        return obj

    def _store_object(
        self,
        object_type: ElasticCPUObjectType,
        data: torch.Tensor,
        request_id: str | None,
        logical_block_id_in_req: int | None,
        source_cpu_block_id: int | None,
        source_native_block_id: int | None,
    ) -> int:
        if data.device.type != "cpu" or data.dtype != torch.uint8 or data.ndim != 1:
            raise ValueError("Elastic CPU objects must be stored as 1-D CPU uint8 tensors")
        if data.numel() != self.object_size_bytes:
            raise ValueError(
                "Elastic CPU object size mismatch: "
                f"expected={self.object_size_bytes}, actual={data.numel()}"
            )
        if self.total_capacity_bytes is not None:
            if self._used_bytes + data.numel() > self.total_capacity_bytes:
                raise MemoryError("Elastic CPU backing capacity exceeded")

        object_id = self._new_object_id()
        self._objects[object_id] = ElasticCPUObject(
            object_id=object_id,
            object_type=object_type,
            size_bytes=data.numel(),
            data=data.clone(),
            request_id=request_id,
            logical_block_id_in_req=logical_block_id_in_req,
            source_cpu_block_id=source_cpu_block_id,
            source_native_block_id=source_native_block_id,
        )
        self._used_bytes += data.numel()
        return object_id

    def store_split_block_from_raw_byte_view(
        self,
        raw_bytes: torch.Tensor,
        request_id: str,
        logical_block_id_in_req: int,
        source_cpu_block_id: int,
        source_native_block_id: int,
    ) -> tuple[int, int]:
        raw_bytes = _ensure_raw_byte_tensor(raw_bytes)
        if raw_bytes.numel() != self.native_block_size_bytes:
            raise ValueError(
                "Elastic CPU full block size mismatch: "
                f"expected={self.native_block_size_bytes}, actual={raw_bytes.numel()}"
            )

        self._ensure_capacity_for_full_block()
        base_obj: ElasticCPUObject | None = None
        refine_obj: ElasticCPUObject | None = None
        try:
            base_obj = self._allocate_empty_object(
                ElasticCPUObjectType.BASE,
                request_id,
                logical_block_id_in_req,
                source_cpu_block_id,
                source_native_block_id,
            )
            refine_obj = self._allocate_empty_object(
                ElasticCPUObjectType.REFINE,
                request_id,
                logical_block_id_in_req,
                source_cpu_block_id,
                source_native_block_id,
            )
            # BASE stores the high-order byte plane, REFINE stores the low-order
            # byte plane for each little-endian 16-bit element.
            base_obj.data.copy_(raw_bytes[1::2])
            refine_obj.data.copy_(raw_bytes[0::2])
            return base_obj.object_id, refine_obj.object_id
        except Exception:
            if base_obj is not None:
                self.free_object(base_obj.object_id)
            if refine_obj is not None:
                self.free_object(refine_obj.object_id)
            raise

    def store_split_block_batch_from_raw_byte_view(
        self,
        raw_bytes: torch.Tensor,
        request_ids: Sequence[str],
        logical_block_ids_in_req: Sequence[int],
        source_cpu_block_ids: Sequence[int],
        source_native_block_ids: Sequence[int],
    ) -> list[tuple[int, int]]:
        if raw_bytes.device.type != "cpu" or raw_bytes.dtype != torch.uint8:
            raise ValueError(
                "Expected 2-D CPU uint8 raw byte tensor for ElasticKV batch CPU split"
            )
        if raw_bytes.ndim != 2:
            raise ValueError(
                "Expected 2-D raw byte tensor for ElasticKV batch CPU split"
            )
        if raw_bytes.shape[1] != self.native_block_size_bytes:
            raise ValueError(
                "Elastic CPU full block batch size mismatch: "
                f"expected={self.native_block_size_bytes}, actual={raw_bytes.shape[1]}"
            )

        block_count = raw_bytes.shape[0]
        if not (
            len(request_ids)
            == len(logical_block_ids_in_req)
            == len(source_cpu_block_ids)
            == len(source_native_block_ids)
            == block_count
        ):
            raise ValueError("Batch metadata length mismatch for ElasticKV CPU split")

        self._ensure_capacity_for_full_blocks(block_count)
        base_objs: list[ElasticCPUObject] = []
        refine_objs: list[ElasticCPUObject] = []
        try:
            base_batch = raw_bytes[:, 1::2]
            refine_batch = raw_bytes[:, 0::2]
            for i in range(block_count):
                base_obj = self._allocate_empty_object(
                    ElasticCPUObjectType.BASE,
                    request_ids[i],
                    logical_block_ids_in_req[i],
                    source_cpu_block_ids[i],
                    source_native_block_ids[i],
                )
                refine_obj = self._allocate_empty_object(
                    ElasticCPUObjectType.REFINE,
                    request_ids[i],
                    logical_block_ids_in_req[i],
                    source_cpu_block_ids[i],
                    source_native_block_ids[i],
                )
                base_obj.data.copy_(base_batch[i])
                refine_obj.data.copy_(refine_batch[i])
                base_objs.append(base_obj)
                refine_objs.append(refine_obj)
            return [
                (base_obj.object_id, refine_obj.object_id)
                for base_obj, refine_obj in zip(base_objs, refine_objs)
            ]
        except Exception:
            for obj in base_objs:
                self.free_object(obj.object_id)
            for obj in refine_objs:
                self.free_object(obj.object_id)
            raise

    def store_split_block(
        self,
        raw_bytes: torch.Tensor,
        request_id: str,
        logical_block_id_in_req: int,
        source_cpu_block_id: int,
        source_native_block_id: int,
    ) -> tuple[int, int]:
        raw_bytes = _ensure_raw_byte_tensor(raw_bytes)
        if raw_bytes.numel() != self.native_block_size_bytes:
            raise ValueError(
                "Elastic CPU full block size mismatch: "
                f"expected={self.native_block_size_bytes}, actual={raw_bytes.numel()}"
            )
        self._ensure_capacity_for_full_block()

        base_bytes, refine_bytes = split_full_block_bytes_to_base_refine(raw_bytes)
        base_object_id = self._store_object(
            ElasticCPUObjectType.BASE,
            base_bytes,
            request_id,
            logical_block_id_in_req,
            source_cpu_block_id,
            source_native_block_id,
        )
        refine_object_id = self._store_object(
            ElasticCPUObjectType.REFINE,
            refine_bytes,
            request_id,
            logical_block_id_in_req,
            source_cpu_block_id,
            source_native_block_id,
        )
        return base_object_id, refine_object_id

    def get_object(self, object_id: int) -> ElasticCPUObject | None:
        return self._objects.get(object_id)

    def free_object(self, object_id: int) -> None:
        obj = self._objects.pop(object_id, None)
        if obj is None:
            return
        self._used_bytes -= obj.size_bytes

    def stats(self) -> ElasticCPUBackingStats:
        base_object_count = 0
        refine_object_count = 0
        for obj in self._objects.values():
            if obj.object_type == ElasticCPUObjectType.BASE:
                base_object_count += 1
            else:
                refine_object_count += 1
        free_bytes = None
        if self.total_capacity_bytes is not None:
            free_bytes = self.total_capacity_bytes - self._used_bytes
        return ElasticCPUBackingStats(
            total_objects=len(self._objects),
            base_object_count=base_object_count,
            refine_object_count=refine_object_count,
            capacity_bytes=self.total_capacity_bytes,
            used_bytes=self._used_bytes,
            free_bytes=free_bytes,
            skipped_due_to_capacity_count=self.skipped_due_to_capacity_count,
        )
