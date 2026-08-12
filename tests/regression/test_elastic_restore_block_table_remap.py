# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Regression coverage for BASE -> FULL worker block-table remapping."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from vllm.v1.core.elastic_block_state import (
    ElasticBlockRepresentation,
    LogicalBlockStateTable,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.elastic_restore import ElasticKVRestoreCompletedEvent
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.worker.block_table import MultiGroupBlockTable
from vllm.v1.worker.gpu_model_runner import GPUModelRunner


@dataclass
class _RestoreRemapHarness:
    manager: KVCacheManager
    runner: GPUModelRunner
    request_blocks: list[KVCacheBlock]
    old_block_ids: tuple[int, int]
    new_block_ids: tuple[int, int]
    freed_before_worker_remap: tuple[int, ...]


class _FakeBlockPool:
    def __init__(self) -> None:
        self.null_block = KVCacheBlock(-1, is_null=True)
        self.freed_block_ids: list[int] = []
        self._next_block_id = 20

    def free_blocks(self, blocks) -> None:
        self.freed_block_ids.extend(block.block_id for block in blocks)

    def get_num_free_blocks(self) -> int:
        return 8

    def get_new_blocks(self, count: int) -> list[KVCacheBlock]:
        blocks = [KVCacheBlock(self._next_block_id + i) for i in range(count)]
        self._next_block_id += count
        return blocks


def _run_restore_through_worker_remap() -> _RestoreRemapHarness:
    request_id = "req-bug3"
    old_block_ids = (11, 12)
    table = LogicalBlockStateTable()
    for block_id_in_req, gpu_block_id in enumerate(old_block_ids):
        table.register_native_block(
            request_id=request_id,
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )
        assert (
            table.mark_cpu_full_backup_completed(
                request_id=request_id,
                block_id_in_req=block_id_in_req,
                native_block_id=gpu_block_id,
                cpu_block_id=300 + block_id_in_req,
                cpu_block_sub_index=block_id_in_req,
            )
            == "applied"
        )

    pair = table.get_pair_by_request_pair_id_in_req(request_id, 0)
    assert pair is not None
    pair.representation = ElasticBlockRepresentation.BASE
    pair.pair_gpu_block_id2 = None
    table.gpu_block_to_pair_slot.pop(old_block_ids[1], None)
    table._refresh_request_entry(request_id)

    request_blocks = [
        KVCacheBlock(old_block_ids[0]),
        KVCacheBlock(old_block_ids[1]),
    ]
    block_pool = _FakeBlockPool()
    request_blocks[1] = block_pool.null_block

    class _FakeCoordinator:
        def get_blocks(self, queried_request_id: str):
            assert queried_request_id == request_id
            return (request_blocks,)

    manager = object.__new__(KVCacheManager)
    manager.logical_block_state_table = table
    manager.block_pool = block_pool
    manager.coordinator = _FakeCoordinator()
    manager._logical_block_canonical_group_index = 0
    manager._pending_restore_targets = {}
    manager.restore_candidates_checked = 0
    manager.restore_intents_emitted = 0
    manager.restore_load_tasks_submitted = 0
    manager.restore_load_tasks_completed = 0
    manager.restore_load_tasks_failed = 0
    manager.restore_success_pairs = 0
    manager.restore_failed_pairs = 0
    manager.restore_cow_swaps = 0
    manager.restore_old_base_blocks_freed = 0
    manager.restore_skipped_cpu_not_native_full = 0
    manager.restore_skipped_no_gpu_blocks = 0

    restore_intent = manager.build_restore_intent(request_id, pair.pair_id)
    assert restore_intent is not None
    new_block_ids = (
        restore_intent.target_gpu_block_id1,
        restore_intent.target_gpu_block_id2,
    )

    persistent_block_table = MultiGroupBlockTable(
        max_num_reqs=1,
        max_model_len=64,
        max_num_batched_tokens=4,
        pin_memory=False,
        device=torch.device("cpu"),
        block_sizes=[16],
        kernel_block_sizes=[16],
        max_num_blocks=[4],
    )
    persistent_block_table.add_row(([old_block_ids[0], old_block_ids[1]],), 0)

    runner = object.__new__(GPUModelRunner)
    runner.requests = {
        request_id: SimpleNamespace(block_ids=([old_block_ids[0], old_block_ids[1]],))
    }
    runner.input_batch = SimpleNamespace(
        req_id_to_index={request_id: 0},
        block_table=persistent_block_table,
    )

    scheduler = object.__new__(Scheduler)
    scheduler.kv_cache_manager = manager
    scheduler.connector = None
    scheduler._pending_elastic_block_table_remaps = []
    scheduler._run_summary_restore_pairs_completed_sum = 0
    scheduler._run_summary_restore_pairs_failed_sum = 0
    scheduler._update_from_kv_xfer_finished(
        KVConnectorOutput(
            elastic_restore_completed_events=[
                ElasticKVRestoreCompletedEvent(
                    request_id=request_id,
                    pair_id=pair.pair_id,
                    target_gpu_block_id1=new_block_ids[0],
                    target_gpu_block_id2=new_block_ids[1],
                    success=True,
                )
            ]
        )
    )
    freed_before_worker_remap = tuple(block_pool.freed_block_ids)
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.elastic_block_table_remaps = (
        scheduler._take_pending_elastic_block_table_remaps()
    )

    runner._apply_elastic_block_table_remaps(scheduler_output)
    manager.acknowledge_elastic_block_table_remaps(
        scheduler_output.elastic_block_table_remaps
    )

    return _RestoreRemapHarness(
        manager=manager,
        runner=runner,
        request_blocks=request_blocks,
        old_block_ids=old_block_ids,
        new_block_ids=new_block_ids,
        freed_before_worker_remap=freed_before_worker_remap,
    )


def test_restore_cow_propagates_sparse_remap_before_releasing_old_page() -> None:
    harness = _run_restore_through_worker_remap()
    worker_row = harness.runner.input_batch.block_table[0].get_numpy_array()[0, :2]

    assert harness.request_blocks[0].block_id == harness.new_block_ids[0]
    assert harness.request_blocks[1].block_id == harness.new_block_ids[1]
    assert worker_row.tolist() == list(harness.new_block_ids)
    assert harness.old_block_ids[0] not in harness.freed_before_worker_remap
    assert harness.manager.block_pool.freed_block_ids == [harness.old_block_ids[0]]


def test_restore_consumer_uses_new_pages_after_old_ids_are_reused() -> None:
    harness = _run_restore_through_worker_remap()

    page_values = torch.full((32,), -999, dtype=torch.int64)
    page_values[harness.new_block_ids[0]] = 101
    page_values[harness.new_block_ids[1]] = 202
    # Deterministically model allocator reuse after the remap acknowledgement.
    page_values[harness.old_block_ids[0]] = -101
    page_values[harness.old_block_ids[1]] = -202

    worker_row = harness.runner.input_batch.block_table[0].get_numpy_array()[0, :2]
    consumed = page_values[torch.from_numpy(worker_row.copy()).long()]
    assert consumed.tolist() == [101, 202]
