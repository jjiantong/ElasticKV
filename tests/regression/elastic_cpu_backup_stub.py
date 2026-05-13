# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[2]

    elastic_mod = _load_module(
        "elastic_cpu_backing_stub",
        repo_root / "vllm/v1/kv_offload/elastic_cpu_backing.py",
    )
    block_mod = _load_module(
        "elastic_block_state_stub",
        repo_root / "vllm/v1/core/elastic_block_state.py",
    )

    event = elastic_mod.ElasticKVBackupCompletedEvent(
        request_id="req-1",
        logical_block_id_in_req=0,
        native_block_id=101,
        cpu_block_id=700,
        cpu_block_sub_index=0,
    )
    assert event.cpu_block_id == 700
    assert event.cpu_block_sub_index == 0
    assert not hasattr(event, "base_object_id")
    assert not hasattr(event, "refine_object_id")

    table = block_mod.LogicalBlockStateTable()
    gpu_block_ids = [101, 102, 201, 202, 301]
    for block_id_in_req, gpu_block_id in enumerate(gpu_block_ids):
        table.register_native_block(
            request_id="req-1",
            block_id_in_req=block_id_in_req,
            native_block_id=gpu_block_id,
        )

    pair0 = table.get_pair_by_request_pair_id_in_req("req-1", 0)
    pair1 = table.get_pair_by_request_pair_id_in_req("req-1", 1)
    pair2 = table.get_pair_by_request_pair_id_in_req("req-1", 2)
    assert pair0 is not None and pair1 is not None and pair2 is not None

    record0 = table.get_by_request_block("req-1", 0)
    record1 = table.get_by_request_block("req-1", 1)
    record4 = table.get_by_request_block("req-1", 4)
    assert record0 is not None and record1 is not None and record4 is not None
    assert record0.block_id_in_req == 0
    assert record0.pair_slot == 0
    assert record0.is_complete is True
    assert record1.block_id_in_req == 1
    assert record1.pair_slot == 1
    assert record1.is_complete is True
    assert record4.block_id_in_req == 4
    assert record4.pair_slot == 0
    assert record4.is_complete is False

    assert table.get_gpu_block_id_for_block("req-1", 0) == 101
    assert table.get_gpu_block_id_for_block("req-1", 1) == 102

    assert (
        table.mark_cpu_full_backup_completed(
            request_id=event.request_id,
            block_id_in_req=event.logical_block_id_in_req,
            native_block_id=event.native_block_id,
            cpu_block_id=event.cpu_block_id,
            cpu_block_sub_index=event.cpu_block_sub_index,
        )
        == "applied"
    )
    assert pair0.pair_cpu_block_id1 == 700
    assert pair0.pair_cpu_block_id2 is None
    assert pair0.cpu_representation is None
    assert table._get_pair_cpu_block_sub_index(pair0.pair_id, 0) == 0

    assert (
        table.mark_cpu_full_backup_completed(
            request_id="req-1",
            block_id_in_req=1,
            native_block_id=102,
            cpu_block_id=701,
            cpu_block_sub_index=0,
        )
        == "applied"
    )
    assert pair0.pair_cpu_block_id1 == 700
    assert pair0.pair_cpu_block_id2 == 701
    assert pair0.cpu_representation == block_mod.ElasticBlockRepresentation.NATIVE_FULL
    assert table._get_pair_cpu_block_sub_index(pair0.pair_id, 1) == 0
    assert not hasattr(table, "cpu_native_to_elastic_candidate_pair_ids")

    snapshot = table.get_backup_debug_snapshot()
    assert snapshot["cpu_full_backup_blocks_recorded_total"] == 2
    assert snapshot["cpu_native_full_pairs_total"] == 1
    assert "cpu_native_to_elastic_candidates_added" not in snapshot
    assert "cpu_elastic_full_pairs_total" not in snapshot

    duplicate_status = table.mark_cpu_full_backup_completed(
        request_id="req-1",
        block_id_in_req=1,
        native_block_id=102,
        cpu_block_id=701,
        cpu_block_sub_index=0,
    )
    assert duplicate_status == "duplicate_idempotent"

    try:
        table.mark_cpu_full_backup_completed(
            request_id="req-1",
            block_id_in_req=0,
            native_block_id=999,
            cpu_block_id=700,
            cpu_block_sub_index=0,
        )
        raise AssertionError("Expected native block mismatch")
    except ValueError as exc:
        assert "Native block mismatch" in str(exc)

    for field_name in (
        "base_on_cpu",
        "refine_on_cpu",
        "cpu_full_on_cpu",
        "in_flight",
        "representation",
        "native_block_id",
    ):
        assert not hasattr(record0, field_name)

    stats = table.stats()
    assert stats.num_block_records == 5
    assert stats.num_pair_records == 3
    assert stats.num_request_records == 1
    assert stats.num_complete_pairs == 2
    assert stats.num_incomplete_pairs == 1
    assert stats.num_native_full_pairs == 2
    assert stats.num_elastic_full_pairs == 0
    assert stats.num_base_pairs == 0
    assert stats.num_absent_pairs == 0
    assert stats.num_gpu_block_mappings == 5
    assert stats.num_demotable_pairs == 0
    table.check_invariants()

    manager_source = (repo_root / "vllm/v1/core/kv_cache_manager.py").read_text()
    scheduler_source = (repo_root / "vllm/v1/core/sched/scheduler.py").read_text()
    worker_v1_source = (repo_root / "vllm/v1/worker/gpu_model_runner.py").read_text()
    worker_v2_source = (repo_root / "vllm/v1/worker/gpu/model_runner.py").read_text()
    cpu_worker_source = (repo_root / "vllm/v1/kv_offload/worker/cpu_gpu.py").read_text()
    cpu_source = (repo_root / "vllm/v1/kv_offload/cpu.py").read_text()
    connector_source = (
        repo_root / "vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py"
    ).read_text()

    assert "refresh_request_entry=False" in manager_source
    assert "emit_cpu_native_to_elastic_intents" not in manager_source
    assert "emit_cpu_native_to_elastic_intents" not in scheduler_source
    assert "_submit_elastic_transition_tasks" not in worker_v1_source
    assert "_submit_elastic_transition_tasks" not in worker_v2_source
    assert "build_cpu_native_to_elastic_tensor_groups" not in cpu_worker_source
    assert "build_cpu_native_to_elastic_tensor_groups" not in cpu_source
    assert "build_cpu_native_to_elastic_tensor_groups" not in connector_source
    assert "BACKUP_STORE_DEBUG" in manager_source
    assert "ELASTICKV_BACKUP_DEBUG" not in manager_source

    print("elastic_cpu_backup_stub_ok")


if __name__ == "__main__":
    main()
