# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class ElasticKVRestoreCompletedEvent:
    request_id: str
    pair_id: int
    target_gpu_block_id1: int
    target_gpu_block_id2: int
    success: bool
    error_message: str | None = None
    operation_id: int | None = None


@dataclass(frozen=True)
class ElasticKVBlockTableRemap:
    """Sparse scheduler-to-worker mapping update committed by a COW restore."""

    request_id: str
    pair_id: int
    pair_id_in_req: int
    kv_cache_group_index: int
    target_gpu_block_id1: int
    target_gpu_block_id2: int
