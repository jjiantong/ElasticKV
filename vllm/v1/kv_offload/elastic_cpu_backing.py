# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import dataclass


ELASTIC_BACKING_SOURCE_BACKUP = "backup"
ELASTIC_BACKING_SOURCE_RELOAD = "reload"


@dataclass(frozen=True)
class ElasticKVBackupTarget:
    request_id: str
    logical_block_id_in_req: int
    native_block_id: int
    cpu_block_id: int
    cpu_block_sub_index: int = 0
    logical_content_hash: bytes | None = None
    offloaded_block_hash: bytes | None = None
    operation_id: int | None = None


@dataclass(frozen=True)
class ElasticKVReloadTarget:
    """Provenance for an existing native CPU block loaded back to GPU."""

    request_id: str
    logical_block_id_in_req: int
    native_block_id: int
    cpu_block_id: int
    cpu_block_sub_index: int
    logical_content_hash: bytes
    offloaded_block_hash: bytes
    operation_id: int | None = None


@dataclass(frozen=True)
class ElasticKVBackupCompletedEvent:
    """CPU FULL backup readiness event.

    For ``source=backup``, the native FULL KV block completed the existing
    vLLM D2H offloading pipeline. For ``source=reload``, the same native CPU
    block completed an H2D reload and can be rebound to the current GPU
    residency. Neither case implies BASE/REFINE sidecar materialization.
    """

    request_id: str
    logical_block_id_in_req: int
    native_block_id: int
    cpu_block_id: int | None = None
    cpu_block_sub_index: int | None = None
    logical_content_hash: bytes | None = None
    offloaded_block_hash: bytes | None = None
    source: str = ELASTIC_BACKING_SOURCE_BACKUP
    operation_id: int | None = None


@dataclass(frozen=True)
class ElasticKVCPUBackingInvalidatedEvent:
    """Native CPU-store ownership for a stable content hash was evicted."""

    offloaded_block_hash: bytes
