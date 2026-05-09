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
        cpu_block_id=7,
        cpu_block_sub_index=1,
    )
    assert event.cpu_block_id == 7
    assert event.cpu_block_sub_index == 1
    assert not hasattr(event, "base_object_id")
    assert not hasattr(event, "refine_object_id")

    table = block_mod.LogicalBlockStateTable()
    table.register_native_block("req-1", 0, 101)
    status = table.mark_cpu_full_backup_completed(
        request_id=event.request_id,
        logical_block_id_in_req=event.logical_block_id_in_req,
        native_block_id=event.native_block_id,
        cpu_block_id=event.cpu_block_id,
        cpu_block_sub_index=event.cpu_block_sub_index,
    )
    assert status == "applied"
    record = table.get_by_request_block("req-1", 0)
    assert record is not None
    assert record.cpu_full_on_cpu is True
    assert record.cpu_full_block_id == 7
    assert record.cpu_full_block_sub_index == 1
    assert record.cpu_full_native_block_id == 101
    assert record.representation == block_mod.ElasticBlockRepresentation.NATIVE_FULL
    assert record.base_on_cpu is False
    assert record.refine_on_cpu is False
    assert record.base_object_id is None
    assert record.refine_object_id is None

    duplicate_status = table.mark_cpu_full_backup_completed(
        request_id="req-1",
        logical_block_id_in_req=0,
        native_block_id=101,
        cpu_block_id=7,
        cpu_block_sub_index=1,
    )
    assert duplicate_status == "duplicate_idempotent"

    try:
        table.mark_cpu_full_backup_completed(
            request_id="req-1",
            logical_block_id_in_req=0,
            native_block_id=999,
            cpu_block_id=7,
            cpu_block_sub_index=1,
        )
        raise AssertionError("Expected native block mismatch")
    except ValueError as exc:
        assert "Native block mismatch" in str(exc)

    try:
        table.mark_cpu_full_backup_completed(
            request_id="req-1",
            logical_block_id_in_req=0,
            native_block_id=101,
            cpu_block_id=8,
            cpu_block_sub_index=0,
        )
        raise AssertionError("Expected conflicting CPU FULL backup event")
    except ValueError as exc:
        assert "Conflicting CPU FULL backup completion event" in str(exc)

    table.remove_request("req-1")
    assert (
        table.mark_cpu_full_backup_completed(
            request_id="req-1",
            logical_block_id_in_req=0,
            native_block_id=101,
            cpu_block_id=7,
            cpu_block_sub_index=1,
        )
        == "missing"
    )

    cpu_source = (repo_root / "vllm/v1/kv_offload/cpu.py").read_text()
    assert "self.native_cpu_bytes_to_use = (self.total_cpu_bytes_to_use * 3) // 4" in cpu_source
    assert "self.elastic_reserved_cpu_bytes_to_use = (" in cpu_source
    assert "self.native_cpu_bytes_to_use = self.total_cpu_bytes_to_use // 2" not in cpu_source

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
