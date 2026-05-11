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

    assert block_mod.ElasticBlockRepresentation.NATIVE_FULL.value == "NATIVE_FULL"
    assert block_mod.ElasticBlockRepresentation.ELASTIC_FULL.value == "ELASTIC_FULL"
    assert block_mod.ElasticBlockRepresentation.BASE.value == "BASE"
    assert block_mod.ElasticBlockRepresentation.ABSENT.value == "ABSENT"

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

    request_entry = table.get_request_entry("req-1")
    assert request_entry is not None
    assert len(request_entry.pair_ids) == 3
    assert request_entry.num_native_full_pairs == 2
    assert request_entry.num_elastic_full_pairs == 0
    assert request_entry.num_base_pairs == 0
    assert request_entry.num_absent_pairs == 0
    assert request_entry.num_inflight_pairs == 0
    assert request_entry.demotable_pair_ids == set()

    pair0 = table.get_pair_by_request_pair_id_in_req("req-1", 0)
    pair1 = table.get_pair_by_request_pair_id_in_req("req-1", 1)
    pair2 = table.get_pair_by_request_pair_id_in_req("req-1", 2)
    assert pair0 is not None
    assert pair1 is not None
    assert pair2 is not None

    assert pair0.request_id == "req-1"
    assert pair0.pair_id_in_req == 0
    assert pair0.representation == block_mod.ElasticBlockRepresentation.NATIVE_FULL
    assert pair0.pair_gpu_block_id1 == 101
    assert pair0.pair_gpu_block_id2 == 102
    assert pair0.cpu_representation is None
    assert pair0.pair_cpu_block_id1 is None
    assert pair0.pair_cpu_block_id2 is None

    assert pair1.request_id == "req-1"
    assert pair1.pair_id_in_req == 1
    assert pair1.pair_gpu_block_id1 == 201
    assert pair1.pair_gpu_block_id2 == 202

    assert pair2.request_id == "req-1"
    assert pair2.pair_id_in_req == 2
    assert pair2.pair_gpu_block_id1 == 301
    assert pair2.pair_gpu_block_id2 is None
    assert pair2.cpu_representation is None

    record0 = table.get_by_request_block("req-1", 0)
    record1 = table.get_by_request_block("req-1", 1)
    record2 = table.get_by_request_block("req-1", 2)
    record3 = table.get_by_request_block("req-1", 3)
    record4 = table.get_by_request_block("req-1", 4)
    assert record0 is not None
    assert record1 is not None
    assert record2 is not None
    assert record3 is not None
    assert record4 is not None

    assert record0.block_id_in_req == 0
    assert record0.pair_id == pair0.pair_id
    assert record0.pair_slot == 0
    assert record0.is_complete is True
    assert record1.block_id_in_req == 1
    assert record1.pair_id == pair0.pair_id
    assert record1.pair_slot == 1
    assert record1.is_complete is True
    assert record2.block_id_in_req == 2
    assert record2.pair_id == pair1.pair_id
    assert record2.pair_slot == 0
    assert record3.block_id_in_req == 3
    assert record3.pair_id == pair1.pair_id
    assert record3.pair_slot == 1
    assert record4.block_id_in_req == 4
    assert record4.pair_id == pair2.pair_id
    assert record4.pair_slot == 0
    assert record4.is_complete is False

    assert table.get_gpu_block_id_for_block("req-1", 0) == 101
    assert table.get_gpu_block_id_for_block("req-1", 1) == 102
    assert table.get_gpu_block_id_for_block("req-1", 2) == 201
    assert table.get_gpu_block_id_for_block("req-1", 3) == 202
    assert table.get_by_native_block_id(101) == record0
    assert table.get_by_native_block_id(102) == record1

    status = table.mark_cpu_full_backup_completed(
        request_id=event.request_id,
        block_id_in_req=event.logical_block_id_in_req,
        native_block_id=event.native_block_id,
        cpu_block_id=event.cpu_block_id,
        cpu_block_sub_index=event.cpu_block_sub_index,
    )
    assert status == "applied"
    assert pair0.pair_cpu_block_id1 == 700
    assert pair0.pair_cpu_block_id2 is None
    assert pair0.cpu_representation is None

    status = table.mark_cpu_full_backup_completed(
        request_id="req-1",
        block_id_in_req=1,
        native_block_id=102,
        cpu_block_id=701,
        cpu_block_sub_index=0,
    )
    assert status == "applied"
    assert pair0.pair_cpu_block_id1 == 700
    assert pair0.pair_cpu_block_id2 == 701
    assert pair0.cpu_representation == block_mod.ElasticBlockRepresentation.NATIVE_FULL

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

    try:
        table.mark_cpu_full_backup_completed(
            request_id="req-1",
            block_id_in_req=1,
            native_block_id=102,
            cpu_block_id=999,
            cpu_block_sub_index=0,
        )
        raise AssertionError("Expected conflicting CPU FULL backup event")
    except ValueError as exc:
        assert "Conflicting CPU FULL backup completion event" in str(exc)

    assert not hasattr(record0, "base_on_cpu")
    assert not hasattr(record0, "refine_on_cpu")
    assert not hasattr(record0, "cpu_full_on_cpu")
    assert not hasattr(record0, "in_flight")
    assert not hasattr(record0, "representation")
    assert not hasattr(record0, "native_block_id")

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

    table.remove_request("req-1")
    assert table.get_request_entry("req-1") is None
    assert (
        table.mark_cpu_full_backup_completed(
            request_id="req-1",
            block_id_in_req=0,
            native_block_id=101,
            cpu_block_id=700,
            cpu_block_sub_index=0,
        )
        == "missing"
    )

    cpu_source = (repo_root / "vllm/v1/kv_offload/cpu.py").read_text()
    assert "self.total_cpu_bytes_to_use // kv_bytes_per_offloaded_block" in cpu_source
    assert "native_cpu_bytes_to_use" not in cpu_source
    assert "elastic_reserved_cpu_bytes_to_use" not in cpu_source
    assert "budget split" not in cpu_source

    manager_source = (repo_root / "vllm/v1/core/kv_cache_manager.py").read_text()
    assert "refresh_request_entry=False" in manager_source

    worker_source = (repo_root / "vllm/v1/kv_offload/worker/cpu_gpu.py").read_text()
    assert "split_full_block_bytes_to_base_refine" not in worker_source
    assert "store_split_block" not in worker_source
    assert "backup_blocks_to_elastic_cpu" not in worker_source
    assert "backup_block_to_elastic_cpu" not in worker_source
    assert "perf_counter_ns" not in worker_source
    assert "ElasticCPUBackingManager" not in worker_source

    connector_source = (
        repo_root
        / "vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py"
    ).read_text()
    assert "ELASTIC_KV_CPU_BACKUP_DEBUG" not in connector_source
    assert "elastic_cpu_backup_debug_enabled" not in connector_source
    assert "scheduled_time_ns" not in connector_source
    assert "completed_time_ns" not in connector_source

    debug_file = repo_root / "vllm/v1/kv_offload/elastic_cpu_backup_debug.py"
    assert not debug_file.exists()

    print("elastic_cpu_backup_stub_ok")


if __name__ == "__main__":
    main()
