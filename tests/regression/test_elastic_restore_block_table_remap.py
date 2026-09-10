# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Regression coverage for BASE -> FULL worker block-table remapping."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from vllm.v1.core.elastic_block_state import (
    ElasticBlockRepresentation,
    LogicalBlockStateTable,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.elastic_restore import (
    ELASTIC_RESTORE_MISSING_BACKING,
    ElasticKVRestoreCompletedEvent,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.worker.block_table import MultiGroupBlockTable
from vllm.v1.worker.gpu_input_batch import CachedRequestState
from vllm.v1.worker.gpu_model_runner import GPUModelRunner


@dataclass
class _RestoreRemapHarness:
    manager: KVCacheManager
    runner: GPUModelRunner
    request_blocks: list[KVCacheBlock]
    old_block_ids: tuple[int, int]
    new_block_ids: tuple[int, int]
    freed_before_worker_remap: tuple[int, ...]


@dataclass
class _RestoreSetup:
    manager: KVCacheManager
    scheduler: Scheduler
    runner: GPUModelRunner
    scheduler_request: _FakeSchedulerRequest
    request_blocks: list[KVCacheBlock]
    request_id: str
    pair_id: int
    old_block_ids: tuple[int, int]
    new_block_ids: tuple[int, int]


@dataclass
class _FakeSchedulerRequest:
    request_id: str
    finished: bool = False

    def is_finished(self) -> bool:
        return self.finished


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


class _FakeCoordinator:
    def __init__(
        self,
        request_id: str,
        request_blocks: list[KVCacheBlock],
        block_pool: _FakeBlockPool,
    ) -> None:
        self.request_id = request_id
        self.request_blocks = request_blocks
        self.block_pool = block_pool

    def get_blocks(self, queried_request_id: str):
        assert queried_request_id == self.request_id
        return (self.request_blocks,)

    def free(self, queried_request_id: str) -> None:
        assert queried_request_id == self.request_id
        allocated_blocks = [
            block for block in self.request_blocks if not block.is_null
        ]
        self.block_pool.free_blocks(allocated_blocks)
        self.request_blocks.clear()


class _FakeWorkerInputBatch:
    def __init__(
        self,
        request_id: str,
        block_ids: tuple[list[int], ...],
    ) -> None:
        self.req_id_to_index = {request_id: 0}
        self.block_table = MultiGroupBlockTable(
            max_num_reqs=1,
            max_model_len=64,
            max_num_batched_tokens=4,
            pin_memory=False,
            device=torch.device("cpu"),
            block_sizes=[16],
            kernel_block_sizes=[16],
            max_num_blocks=[4],
        )
        self.block_table.add_row(block_ids, 0)

    def remove_request(self, request_id: str) -> int | None:
        return self.req_id_to_index.pop(request_id, None)

    def add_request(self, request: CachedRequestState) -> int:
        assert not self.req_id_to_index
        self.req_id_to_index[request.req_id] = 0
        self.block_table.add_row(request.block_ids, 0)
        return 0

    def update_req_spec_token_ids(self, *args) -> None:
        pass

    def condense(self) -> None:
        pass

    def refresh_metadata(self) -> None:
        pass


def _prepare_restore(operation_id: int | None = None) -> _RestoreSetup:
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
                offloaded_block_hash=f"store-{block_id_in_req}".encode(),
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

    manager = object.__new__(KVCacheManager)
    manager.logical_block_state_table = table
    manager.block_pool = block_pool
    manager.coordinator = _FakeCoordinator(
        request_id, request_blocks, block_pool
    )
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
    manager.restore_events_completed = 0
    manager.restore_events_applied_success = 0
    manager.restore_events_dropped_invalid = 0
    manager.restore_missing_backing = 0

    restore_intent = manager.build_restore_intent(
        request_id, pair.pair_id, operation_id=operation_id
    )
    assert restore_intent is not None
    new_block_ids = (
        restore_intent.target_gpu_block_id1,
        restore_intent.target_gpu_block_id2,
    )

    runner = object.__new__(GPUModelRunner)
    runner.requests = {
        request_id: CachedRequestState(
            req_id=request_id,
            prompt_token_ids=[1],
            mm_features=[],
            sampling_params=None,
            generator=None,
            block_ids=([old_block_ids[0], old_block_ids[1]],),
            num_computed_tokens=0,
            output_token_ids=[],
        )
    }
    runner.input_batch = _FakeWorkerInputBatch(
        request_id, ([old_block_ids[0], old_block_ids[1]],)
    )

    scheduler_request = _FakeSchedulerRequest(request_id)
    scheduler = object.__new__(Scheduler)
    scheduler.kv_cache_manager = manager
    scheduler.connector = None
    scheduler.requests = {request_id: scheduler_request}
    scheduler._pending_elastic_block_table_remaps = []
    scheduler._run_summary_restore_pairs_completed_sum = 0
    scheduler._run_summary_restore_pairs_failed_sum = 0
    scheduler._run_summary_restore_pairs_missing_backing_sum = 0

    return _RestoreSetup(
        manager=manager,
        scheduler=scheduler,
        runner=runner,
        scheduler_request=scheduler_request,
        request_blocks=request_blocks,
        request_id=request_id,
        pair_id=pair.pair_id,
        old_block_ids=old_block_ids,
        new_block_ids=new_block_ids,
    )


def _run_restore_through_worker_remap() -> _RestoreRemapHarness:
    setup = _prepare_restore()
    setup.scheduler._update_from_kv_xfer_finished(
        KVConnectorOutput(
            elastic_restore_completed_events=[
                ElasticKVRestoreCompletedEvent(
                    request_id=setup.request_id,
                    pair_id=setup.pair_id,
                    target_gpu_block_id1=setup.new_block_ids[0],
                    target_gpu_block_id2=setup.new_block_ids[1],
                    success=True,
                )
            ]
        )
    )
    freed_before_worker_remap = tuple(setup.manager.block_pool.freed_block_ids)
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.elastic_block_table_remaps = (
        setup.scheduler._take_pending_elastic_block_table_remaps()
    )

    setup.runner._apply_elastic_block_table_remaps(scheduler_output)
    setup.manager.acknowledge_elastic_block_table_remaps(
        scheduler_output.elastic_block_table_remaps
    )

    return _RestoreRemapHarness(
        manager=setup.manager,
        runner=setup.runner,
        request_blocks=setup.request_blocks,
        old_block_ids=setup.old_block_ids,
        new_block_ids=setup.new_block_ids,
        freed_before_worker_remap=freed_before_worker_remap,
    )


def test_missing_cpu_backing_failure_releases_targets_and_counts_once() -> None:
    """The scheduler-side landing of a restore cancelled because its CPU backing was gone.

    The connector never submits H2D for such an intent; it reports the standard failure
    completion event instead, and that event must free both COW target blocks, clear the
    in-flight restore state so the pair can be restored again later, and be attributable
    through the event-only restore_missing_backing counter.
    """
    setup = _prepare_restore()
    pair = setup.manager.logical_block_state_table.pairs_by_id[setup.pair_id]
    assert pair.restore_target_gpu_block_id1 == setup.new_block_ids[0]
    freed_before = list(setup.manager.block_pool.freed_block_ids)

    setup.scheduler._update_from_kv_xfer_finished(
        KVConnectorOutput(
            elastic_restore_completed_events=[
                ElasticKVRestoreCompletedEvent(
                    request_id=setup.request_id,
                    pair_id=setup.pair_id,
                    target_gpu_block_id1=setup.new_block_ids[0],
                    target_gpu_block_id2=setup.new_block_ids[1],
                    success=False,
                    error_message=ELASTIC_RESTORE_MISSING_BACKING,
                )
            ]
        )
    )

    # both COW targets returned to the pool, nothing else freed
    assert sorted(
        set(setup.manager.block_pool.freed_block_ids) - set(freed_before)
    ) == sorted(setup.new_block_ids)
    # the pair is BASE and restorable again, not stuck "in flight"
    assert pair.representation == ElasticBlockRepresentation.BASE
    assert pair.restore_target_gpu_block_id1 is None
    assert pair.restore_target_gpu_block_id2 is None
    assert (setup.request_id, setup.pair_id) not in setup.manager._pending_restore_targets
    # counted once, as a subset of the generic failure counter
    assert setup.manager.restore_missing_backing == 1
    assert setup.manager.restore_failed_pairs == 1
    assert setup.manager.restore_load_tasks_failed == 1
    assert setup.manager.restore_success_pairs == 0
    assert setup.scheduler._run_summary_restore_pairs_missing_backing_sum == 1
    assert setup.scheduler._run_summary_restore_pairs_failed_sum == 1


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


def _configure_runner_for_state_updates(
    runner: GPUModelRunner, monkeypatch
) -> None:
    monkeypatch.setattr(
        "vllm.v1.worker.gpu_model_runner.get_pp_group",
        lambda: type("_PPGroup", (), {"is_last_rank": True})(),
    )
    runner.num_prompt_logprobs = {}
    runner.encoder_cache = {}
    runner.use_async_scheduling = False
    runner._get_valid_sampled_token_count = lambda: []
    runner._may_reorder_batch = lambda scheduler_output: None


def test_finished_delayed_free_cancels_late_restore_before_worker_remap(
    monkeypatch,
) -> None:
    """A late restore cannot target worker state removed by finished_req_ids."""
    setup = _prepare_restore()
    _configure_runner_for_state_updates(setup.runner, monkeypatch)

    # This is the real worker teardown path. The scheduler-side request and KV
    # remain alive only because OffloadingConnector delayed their final free.
    finished_output = SchedulerOutput.make_empty()
    finished_output.finished_req_ids = {setup.request_id}
    setup.runner._update_states(finished_output)
    assert setup.request_id not in setup.runner.requests
    assert setup.request_id not in setup.runner.input_batch.req_id_to_index
    setup.scheduler_request.finished = True

    setup.scheduler._update_from_kv_xfer_finished(
        KVConnectorOutput(
            elastic_restore_completed_events=[
                ElasticKVRestoreCompletedEvent(
                    request_id=setup.request_id,
                    pair_id=setup.pair_id,
                    target_gpu_block_id1=setup.new_block_ids[0],
                    target_gpu_block_id2=setup.new_block_ids[1],
                    success=True,
                )
            ]
        )
    )

    remap_output = SchedulerOutput.make_empty()
    remap_output.elastic_block_table_remaps = (
        setup.scheduler._take_pending_elastic_block_table_remaps()
    )
    # Before the lifecycle fix this call deterministically raised:
    # "ElasticKV block-table remap references missing worker state".
    setup.runner._apply_elastic_block_table_remaps(remap_output)

    assert remap_output.elastic_block_table_remaps == ()
    assert [block.block_id for block in setup.request_blocks] == [
        setup.old_block_ids[0],
        -1,
    ]
    assert setup.manager.block_pool.freed_block_ids == [
        setup.new_block_ids[1],
        setup.new_block_ids[0],
    ]
    assert setup.manager._pending_restore_targets == {}
    assert setup.manager._pending_restore_old_blocks == {}
    assert setup.manager.restore_cow_swaps == 0
    assert setup.manager.restore_failed_pairs == 1
    assert setup.manager.restore_old_base_blocks_freed == 0

    class _FinishedStoreConnector:
        def update_connector_output(self, connector_output) -> None:
            pass

    setup.scheduler.connector = _FinishedStoreConnector()
    setup.scheduler._update_from_kv_xfer_finished(
        KVConnectorOutput(finished_sending={setup.request_id})
    )

    assert setup.request_id not in setup.scheduler.requests
    assert setup.manager.logical_block_state_table.get_request_entry(
        setup.request_id
    ) is None
    assert setup.manager.block_pool.freed_block_ids == [
        setup.new_block_ids[1],
        setup.new_block_ids[0],
        setup.old_block_ids[0],
    ]
    assert len(set(setup.manager.block_pool.freed_block_ids)) == 3
    assert setup.manager.restore_old_base_blocks_freed == 0


def test_preempted_worker_state_resumes_from_scheduler_canonical_mapping(
    monkeypatch,
) -> None:
    """Native preemption drops the row; resume replaces cached block IDs."""
    setup = _prepare_restore()
    _configure_runner_for_state_updates(setup.runner, monkeypatch)

    # Commit a restore and leave its remap in flight, then take the native
    # scheduler preemption path: the current NEW mapping is freed and removed.
    remap = setup.manager.apply_elastic_restore_events(
        [
            ElasticKVRestoreCompletedEvent(
                request_id=setup.request_id,
                pair_id=setup.pair_id,
                target_gpu_block_id1=setup.new_block_ids[0],
                target_gpu_block_id2=setup.new_block_ids[1],
                success=True,
            )
        ]
    )[0]
    setup.manager.free(setup.scheduler_request)

    preempt_output = SchedulerOutput.make_empty()
    preempt_output.preempted_req_ids = {setup.request_id}
    setup.runner._update_states(preempt_output)
    assert setup.request_id in setup.runner.requests
    assert setup.request_id not in setup.runner.input_batch.req_id_to_index

    # The in-flight remap may still update CachedRequestState, but there is no
    # persistent row and therefore no execution path to the old page.
    remap_output = SchedulerOutput.make_empty()
    remap_output.elastic_block_table_remaps = (remap,)
    setup.runner._apply_elastic_block_table_remaps(remap_output)
    assert setup.runner.requests[setup.request_id].block_ids == (
        list(setup.new_block_ids),
    )
    setup.manager.acknowledge_elastic_block_table_remaps((remap,))
    assert setup.manager.block_pool.freed_block_ids == [
        setup.new_block_ids[0],
        setup.new_block_ids[1],
        setup.old_block_ids[0],
    ]
    assert len(set(setup.manager.block_pool.freed_block_ids)) == 3

    # Native preemption frees the prior scheduler mapping. On resume, vLLM's
    # native CachedRequestData path replaces the entire cached mapping with the
    # scheduler's newly allocated canonical IDs.
    resumed_block_ids = ([31, 32],)
    resume_output = SchedulerOutput.make_empty()
    resume_output.scheduled_cached_reqs = CachedRequestData(
        req_ids=[setup.request_id],
        resumed_req_ids={setup.request_id},
        new_token_ids=[],
        all_token_ids={setup.request_id: [1]},
        new_block_ids=[resumed_block_ids],
        num_computed_tokens=[0],
        num_output_tokens=[0],
    )
    resume_output.num_scheduled_tokens = {setup.request_id: 1}
    resume_output.total_num_scheduled_tokens = 1
    setup.runner._update_states(resume_output)

    assert setup.runner.requests[setup.request_id].block_ids == resumed_block_ids
    worker_row = setup.runner.input_batch.block_table[0].get_numpy_array()[0, :2]
    assert worker_row.tolist() == resumed_block_ids[0]


def test_stale_restore_generation_cannot_pop_or_free_retry_targets() -> None:
    setup = _prepare_restore(operation_id=100)
    first_target_ids = setup.new_block_ids

    setup.manager.apply_elastic_restore_events(
        [
            ElasticKVRestoreCompletedEvent(
                request_id=setup.request_id,
                pair_id=setup.pair_id,
                target_gpu_block_id1=first_target_ids[0],
                target_gpu_block_id2=first_target_ids[1],
                success=False,
                operation_id=100,
            )
        ]
    )
    assert setup.manager.block_pool.freed_block_ids == [
        first_target_ids[1],
        first_target_ids[0],
    ]

    retry = setup.manager.build_restore_intent(
        setup.request_id, setup.pair_id, operation_id=101
    )
    assert retry is not None
    retry_key = (setup.request_id, setup.pair_id)
    retry_pending = setup.manager._pending_restore_targets[retry_key]
    freed_before_stale_event = list(setup.manager.block_pool.freed_block_ids)

    setup.manager.apply_elastic_restore_events(
        [
            ElasticKVRestoreCompletedEvent(
                request_id=setup.request_id,
                pair_id=setup.pair_id,
                target_gpu_block_id1=first_target_ids[0],
                target_gpu_block_id2=first_target_ids[1],
                success=True,
                operation_id=100,
            )
        ]
    )

    assert setup.manager._pending_restore_targets[retry_key] == retry_pending
    assert setup.manager.block_pool.freed_block_ids == freed_before_stale_event
    pair = setup.manager.logical_block_state_table.get_pair_by_id(setup.pair_id)
    assert pair is not None
    assert pair.representation == ElasticBlockRepresentation.BASE
    assert pair.restore_target_gpu_block_id1 == retry.target_gpu_block_id1
    assert pair.restore_target_gpu_block_id2 == retry.target_gpu_block_id2
