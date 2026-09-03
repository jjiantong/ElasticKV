# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_NAME = "elastic_block_state_cpu_backing_rebind_test"
SPEC = importlib.util.spec_from_file_location(
    MODULE_NAME, REPO_ROOT / "vllm/v1/core/elastic_block_state.py"
)
assert SPEC is not None and SPEC.loader is not None
STATE_MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[MODULE_NAME] = STATE_MODULE
SPEC.loader.exec_module(STATE_MODULE)

ElasticBlockRepresentation = STATE_MODULE.ElasticBlockRepresentation
LogicalBlockStateTable = STATE_MODULE.LogicalBlockStateTable
ELASTIC_BACKING_SOURCE_RELOAD = "reload"


REQUEST_ID = "req-rebind"
LOGICAL_HASHES = (b"logical-0", b"logical-1")
STORE_HASH = b"native-offloaded-group"
CPU_BLOCK_ID = 700


def _register_pair(
    table: LogicalBlockStateTable, gpu_block_ids: tuple[int, int]
) -> None:
    for block_id_in_req, (gpu_block_id, content_hash) in enumerate(
        zip(gpu_block_ids, LOGICAL_HASHES)
    ):
        table.register_native_block(
            REQUEST_ID,
            block_id_in_req,
            gpu_block_id,
            content_hash=content_hash,
        )


def _complete_backups(
    table: LogicalBlockStateTable, gpu_block_ids: tuple[int, int]
) -> None:
    for block_id_in_req, (gpu_block_id, content_hash) in enumerate(
        zip(gpu_block_ids, LOGICAL_HASHES)
    ):
        assert (
            table.mark_cpu_full_backup_completed(
                REQUEST_ID,
                block_id_in_req,
                gpu_block_id,
                CPU_BLOCK_ID,
                block_id_in_req,
                logical_content_hash=content_hash,
                offloaded_block_hash=STORE_HASH,
            )
            == "applied"
        )


def _mark_reloads_pending(
    table: LogicalBlockStateTable, gpu_block_ids: tuple[int, int]
) -> None:
    for block_id_in_req, (gpu_block_id, content_hash) in enumerate(
        zip(gpu_block_ids, LOGICAL_HASHES)
    ):
        assert (
            table.mark_cpu_full_reload_pending(
                REQUEST_ID,
                block_id_in_req,
                gpu_block_id,
                CPU_BLOCK_ID,
                block_id_in_req,
                content_hash,
                STORE_HASH,
            )
            == "applied"
        )


def _complete_reloads(
    table: LogicalBlockStateTable, gpu_block_ids: tuple[int, int]
) -> None:
    for block_id_in_req, (gpu_block_id, content_hash) in enumerate(
        zip(gpu_block_ids, LOGICAL_HASHES)
    ):
        assert (
            table.mark_cpu_full_backup_completed(
                REQUEST_ID,
                block_id_in_req,
                gpu_block_id,
                CPU_BLOCK_ID,
                block_id_in_req,
                logical_content_hash=content_hash,
                offloaded_block_hash=STORE_HASH,
                source=ELASTIC_BACKING_SOURCE_RELOAD,
            )
            == "applied"
        )


def test_backup_preempt_native_reload_rebind_restores_pair_eligibility() -> None:
    table = LogicalBlockStateTable()
    old_gpu_blocks = (101, 102)
    new_gpu_blocks = (201, 202)
    _register_pair(table, old_gpu_blocks)
    _complete_backups(table, old_gpu_blocks)
    old_pair = table.get_pair_by_request_pair_id_in_req(REQUEST_ID, 0)
    assert old_pair is not None
    assert table._is_pair_native_full_demotable(old_pair)

    # Native preemption frees request-local GPU state, but the native CPU
    # manager continues to own STORE_HASH.
    table.remove_request(REQUEST_ID)
    _register_pair(table, new_gpu_blocks)
    _mark_reloads_pending(table, new_gpu_blocks)
    new_pair = table.get_pair_by_request_pair_id_in_req(REQUEST_ID, 0)
    assert new_pair is not None
    assert new_pair.cpu_representation is None
    assert not table._is_pair_native_full_demotable(new_pair)

    _complete_reloads(table, new_gpu_blocks)
    assert new_pair.cpu_representation == ElasticBlockRepresentation.NATIVE_FULL
    assert table._is_pair_native_full_demotable(new_pair)
    table.check_invariants()


def test_delayed_old_backup_cannot_overwrite_reload_rebind() -> None:
    table = LogicalBlockStateTable()
    new_gpu_blocks = (201, 202)
    _register_pair(table, new_gpu_blocks)
    _mark_reloads_pending(table, new_gpu_blocks)
    _complete_reloads(table, new_gpu_blocks)
    pair = table.get_pair_by_request_pair_id_in_req(REQUEST_ID, 0)
    assert pair is not None
    before = (pair.pair_cpu_block_id1, pair.pair_cpu_block_id2)

    with pytest.raises(ValueError, match="Native block mismatch"):
        table.mark_cpu_full_backup_completed(
            REQUEST_ID,
            0,
            101,
            999,
            0,
            logical_content_hash=LOGICAL_HASHES[0],
            offloaded_block_hash=b"old-store",
        )

    assert (pair.pair_cpu_block_id1, pair.pair_cpu_block_id2) == before
    assert table._is_pair_native_full_demotable(pair)


def test_pending_reload_rejects_old_backup_even_if_gpu_block_id_is_reused() -> None:
    table = LogicalBlockStateTable()
    reused_gpu_blocks = (101, 102)
    _register_pair(table, reused_gpu_blocks)
    _mark_reloads_pending(table, reused_gpu_blocks)

    with pytest.raises(ValueError, match="pending native reload"):
        table.mark_cpu_full_backup_completed(
            REQUEST_ID,
            0,
            reused_gpu_blocks[0],
            999,
            0,
            logical_content_hash=LOGICAL_HASHES[0],
            offloaded_block_hash=b"old-store",
        )

    _complete_reloads(table, reused_gpu_blocks)
    pair = table.get_pair_by_request_pair_id_in_req(REQUEST_ID, 0)
    assert pair is not None
    assert table._is_pair_native_full_demotable(pair)


def test_content_mutation_invalidates_rebound_cpu_copy() -> None:
    table = LogicalBlockStateTable()
    gpu_blocks = (201, 202)
    _register_pair(table, gpu_blocks)
    _mark_reloads_pending(table, gpu_blocks)
    _complete_reloads(table, gpu_blocks)
    pair = table.get_pair_by_request_pair_id_in_req(REQUEST_ID, 0)
    assert pair is not None

    table.register_native_block(
        REQUEST_ID,
        0,
        gpu_blocks[0],
        content_hash=b"logical-0-mutated",
    )

    assert pair.pair_cpu_block_id1 is None
    assert pair.cpu_representation is None
    assert not table._is_pair_native_full_demotable(pair)
    table.check_invariants()


def test_native_cpu_eviction_invalidates_all_subblocks() -> None:
    table = LogicalBlockStateTable()
    gpu_blocks = (201, 202)
    _register_pair(table, gpu_blocks)
    _mark_reloads_pending(table, gpu_blocks)
    _complete_reloads(table, gpu_blocks)
    pair = table.get_pair_by_request_pair_id_in_req(REQUEST_ID, 0)
    assert pair is not None

    assert table.invalidate_cpu_backing_by_store_hash(STORE_HASH) == 2

    assert pair.pair_cpu_block_id1 is None
    assert pair.pair_cpu_block_id2 is None
    assert pair.cpu_representation is None
    assert not table._is_pair_native_full_demotable(pair)
    table.check_invariants()


def test_native_cpu_eviction_cancels_pending_reload_before_cpu_id_reuse() -> None:
    table = LogicalBlockStateTable()
    gpu_blocks = (201, 202)
    _register_pair(table, gpu_blocks)
    _mark_reloads_pending(table, gpu_blocks)

    assert table.invalidate_cpu_backing_by_store_hash(STORE_HASH) == 0
    with pytest.raises(ValueError, match="pending provenance"):
        table.mark_cpu_full_backup_completed(
            REQUEST_ID,
            0,
            gpu_blocks[0],
            CPU_BLOCK_ID,
            0,
            logical_content_hash=LOGICAL_HASHES[0],
            offloaded_block_hash=STORE_HASH,
            source=ELASTIC_BACKING_SOURCE_RELOAD,
        )

    pair = table.get_pair_by_request_pair_id_in_req(REQUEST_ID, 0)
    assert pair is not None
    assert pair.cpu_representation is None
    assert not table._is_pair_native_full_demotable(pair)
    table.check_invariants()


def test_pair_requires_both_reloaded_sides_before_demotion() -> None:
    table = LogicalBlockStateTable()
    gpu_blocks = (201, 202)
    _register_pair(table, gpu_blocks)
    _mark_reloads_pending(table, gpu_blocks)
    pair = table.get_pair_by_request_pair_id_in_req(REQUEST_ID, 0)
    assert pair is not None

    assert (
        table.mark_cpu_full_backup_completed(
            REQUEST_ID,
            0,
            gpu_blocks[0],
            CPU_BLOCK_ID,
            0,
            logical_content_hash=LOGICAL_HASHES[0],
            offloaded_block_hash=STORE_HASH,
            source=ELASTIC_BACKING_SOURCE_RELOAD,
        )
        == "applied"
    )
    assert pair.cpu_representation is None
    assert not table._is_pair_native_full_demotable(pair)

    assert (
        table.mark_cpu_full_backup_completed(
            REQUEST_ID,
            1,
            gpu_blocks[1],
            CPU_BLOCK_ID,
            1,
            logical_content_hash=LOGICAL_HASHES[1],
            offloaded_block_hash=STORE_HASH,
            source=ELASTIC_BACKING_SOURCE_RELOAD,
        )
        == "applied"
    )
    assert table._is_pair_native_full_demotable(pair)
