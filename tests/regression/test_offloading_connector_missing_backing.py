# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Connector-level behaviour when a restore's CPU FULL backing is already evicted.

tests/regression/offloading_connector_stub.py builds the real OffloadingConnector
against stubbed vllm modules, but pytest does not collect *_stub.py, so the cases that
prove this fix live here and reuse that module's fixtures.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "offloading_connector_stub_fixtures",
    Path(__file__).resolve().parent / "offloading_connector_stub.py",
)
assert _SPEC is not None and _SPEC.loader is not None
STUB = importlib.util.module_from_spec(_SPEC)
sys.modules["offloading_connector_stub_fixtures"] = STUB
_SPEC.loader.exec_module(STUB)

_install = STUB._install_offloading_connector_stubs
_make_spec = STUB._make_spec
_RestoreLifetimeManager = STUB._RestoreLifetimeManager
_restore_task = STUB._restore_task
MISSING = "restore_missing_cpu_backing"


def _build_metadata(scheduler, tasks):
    return scheduler.build_connector_meta(
        SimpleNamespace(
            yield_req_data=[],
            num_scheduled_tokens={},
            elastic_restore_tasks=list(tasks),
            preempted_req_ids=set(),
        )
    )


def test_restore_with_evicted_cpu_backing_is_skipped_instead_of_fatal():
    """The Step 3 crash: the pair's CPU FULL copy is gone when the restore is prepared."""
    module = _install()
    manager = _RestoreLifetimeManager()
    scheduler = module.OffloadingConnectorScheduler(_make_spec(manager))
    task = _restore_task(operation_id=100)
    manager.cpu_ids_by_hash.pop("store-hash")  # evicted between demotion and restore

    metadata = _build_metadata(scheduler, [task])

    assert metadata.elastic_restore_tasks == []
    assert len(metadata.elastic_restore_missing_backing) == 1
    missing = metadata.elastic_restore_missing_backing[0]
    assert (missing.request_id, missing.pair_id, missing.operation_id) == (
        task.request_id,
        task.pair_id,
        100,
    )
    assert missing.target_gpu_block_id1 == task.target_gpu_block_id1
    assert missing.target_gpu_block_id2 == task.target_gpu_block_id2
    assert [
        event.offloaded_block_hash
        for event in metadata.elastic_backing_invalidations
    ] == ["store-hash"]
    assert manager.prepare_load_calls == []
    assert manager.complete_load_calls == []
    assert scheduler._elastic_restore_load_hashes == {}


def test_missing_backing_emits_failure_event_without_submitting_h2d():
    module = _install()
    manager = _RestoreLifetimeManager()
    scheduler = module.OffloadingConnectorScheduler(_make_spec(manager))
    task = _restore_task(operation_id=100)
    manager.cpu_ids_by_hash.pop("store-hash")
    metadata = _build_metadata(scheduler, [task])

    worker = module.OffloadingConnectorWorker(_make_spec(manager=None))
    worker.start_kv_transfers(metadata)

    events = list(worker.get_elastic_restore_events())
    assert len(events) == 1
    event = events[0]
    assert event.success is False
    assert event.error_message == MISSING
    assert (event.request_id, event.pair_id, event.operation_id) == (
        task.request_id,
        task.pair_id,
        100,
    )
    assert event.target_gpu_block_id1 == task.target_gpu_block_id1
    assert worker.worker.submissions == [], "no H2D may be submitted"


def test_restore_with_one_missing_hash_of_a_pair_pins_nothing():
    """A pair has two store hashes; a partial hit must not pin the surviving one."""
    module = _install()
    manager = _RestoreLifetimeManager()
    manager.cpu_ids_by_hash = {"store-hash": 700, "store-hash-2": 701}
    scheduler = module.OffloadingConnectorScheduler(_make_spec(manager))
    task = _restore_task(operation_id=100)
    task.pair_cpu_store_hash2 = "store-hash-2"
    task.pair_cpu_block_id2 = 701
    manager.cpu_ids_by_hash.pop("store-hash-2")

    metadata = _build_metadata(scheduler, [task])

    assert metadata.elastic_restore_tasks == []
    assert len(metadata.elastic_restore_missing_backing) == 1
    assert manager.prepare_load_calls == []
    assert manager.complete_load_calls == []
    assert sorted(
        event.offloaded_block_hash
        for event in metadata.elastic_backing_invalidations
    ) == ["store-hash", "store-hash-2"]


def test_mixed_batch_keeps_the_healthy_restore_and_drops_only_the_missing_one():
    """One good intent and one whose backing vanished, prepared in the same step."""
    module = _install()
    manager = _RestoreLifetimeManager()
    manager.cpu_ids_by_hash = {"store-hash": 700, "gone-hash": 701}
    scheduler = module.OffloadingConnectorScheduler(_make_spec(manager))

    healthy = _restore_task(operation_id=100)
    missing = copy.deepcopy(_restore_task(operation_id=101))
    missing.request_id = "req-restore-missing"
    missing.pair_id = 8
    missing.pair_cpu_store_hash1 = "gone-hash"
    missing.pair_cpu_store_hash2 = "gone-hash"
    missing.pair_cpu_block_id1 = 701
    missing.pair_cpu_block_id2 = 701
    manager.cpu_ids_by_hash.pop("gone-hash")

    metadata = _build_metadata(scheduler, [healthy, missing])

    assert [target.pair_id for target in metadata.elastic_restore_tasks] == [7]
    assert [
        target.pair_id for target in metadata.elastic_restore_missing_backing
    ] == [8]
    # the healthy pair is pinned exactly once and the missing one never touched it
    assert manager.prepare_load_calls == [("store-hash",)]
    assert manager.complete_load_calls == []
    assert scheduler._elastic_restore_load_hashes == {
        ("req-restore", 7, 100): ("store-hash",)
    }
    assert [
        event.offloaded_block_hash
        for event in metadata.elastic_backing_invalidations
    ] == ["gone-hash"]

    worker = module.OffloadingConnectorWorker(_make_spec(manager=None))
    worker.start_kv_transfers(metadata)
    events = list(worker.get_elastic_restore_events())
    assert [(event.pair_id, event.success) for event in events] == [(8, False)]
    assert len(worker.worker.submissions) == 1, "only the healthy pair reaches H2D"
