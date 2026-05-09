# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ElasticKVBackupTarget:
    request_id: str
    logical_block_id_in_req: int
    native_block_id: int
    cpu_block_id: int
    cpu_block_sub_index: int = 0


@dataclass(frozen=True)
class ElasticKVBackupCompletedEvent:
    """CPU FULL backup readiness event.

    This event means the native FULL KV block has completed the existing vLLM
    CPU offloading pipeline and is now resident in CPU FULL backing. It does
    not imply any BASE/REFINE sidecar materialization.
    """

    request_id: str
    logical_block_id_in_req: int
    native_block_id: int
    cpu_block_id: int | None = None
    cpu_block_sub_index: int | None = None
