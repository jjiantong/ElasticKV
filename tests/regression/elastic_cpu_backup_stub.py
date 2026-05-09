# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import importlib.util
import pathlib
import sys
import types

import torch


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
    sys.modules.setdefault("vllm", types.ModuleType("vllm"))
    sys.modules["vllm"]._custom_ops = types.SimpleNamespace()
    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda _name: types.SimpleNamespace(
        info=lambda *args, **kwargs: None,
        debug=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
    )
    sys.modules["vllm.logger"] = logger_mod

    platform_utils_mod = types.ModuleType("vllm.utils.platform_utils")
    platform_utils_mod.is_pin_memory_available = lambda: False
    sys.modules["vllm.utils.platform_utils"] = platform_utils_mod

    backend_mod = types.ModuleType("vllm.v1.attention.backend")
    backend_mod.AttentionBackend = object
    sys.modules.setdefault("vllm.v1", types.ModuleType("vllm.v1"))
    sys.modules.setdefault("vllm.v1.attention", types.ModuleType("vllm.v1.attention"))
    sys.modules["vllm.v1.attention.backend"] = backend_mod

    mediums_mod = types.ModuleType("vllm.v1.kv_offload.mediums")
    mediums_mod.BlockIDsLoadStoreSpec = object
    sys.modules.setdefault(
        "vllm.v1.kv_offload", types.ModuleType("vllm.v1.kv_offload")
    )
    sys.modules["vllm.v1.kv_offload.mediums"] = mediums_mod

    worker_mod = types.ModuleType("vllm.v1.kv_offload.worker.worker")
    worker_mod.OffloadingHandler = object
    worker_mod.TransferResult = tuple
    worker_mod.TransferSpec = tuple
    sys.modules.setdefault(
        "vllm.v1.kv_offload.worker", types.ModuleType("vllm.v1.kv_offload.worker")
    )
    sys.modules["vllm.v1.kv_offload.worker.worker"] = worker_mod
    sys.modules["vllm.v1.kv_offload.elastic_cpu_backing"] = elastic_mod

    cpu_gpu_mod = _load_module(
        "cpu_gpu_stub",
        repo_root / "vllm/v1/kv_offload/worker/cpu_gpu.py",
    )

    # Known byte-order test: BASE must be high-order byte, REFINE low-order.
    bf16_tensor = torch.tensor([1.0, -2.5, 3.75], dtype=torch.bfloat16)
    bf16_raw = cpu_gpu_mod.tensor_to_raw_byte_tensor(bf16_tensor)
    assert bf16_raw.dtype == torch.uint8
    assert bf16_raw.numel() == bf16_tensor.numel() * bf16_tensor.element_size()

    fp16_tensor = torch.tensor([1.0, -2.5, 3.75], dtype=torch.float16)
    fp16_raw = cpu_gpu_mod.tensor_to_raw_byte_tensor(fp16_tensor)
    assert fp16_raw.dtype == torch.uint8
    assert fp16_raw.numel() == fp16_tensor.numel() * fp16_tensor.element_size()

    value = torch.tensor([0x1234], dtype=torch.uint16)
    raw_value = cpu_gpu_mod.tensor_to_raw_byte_tensor(value)
    base, refine = elastic_mod.split_full_block_bytes_to_base_refine(raw_value)
    assert base.tolist() == [0x12], base.tolist()
    assert refine.tolist() == [0x34], refine.tolist()
    reconstructed = elastic_mod.reconstruct_full_block_bytes_from_base_refine(
        base, refine
    )
    assert torch.equal(raw_value, reconstructed)

    bf16_base, bf16_refine = elastic_mod.split_full_block_bytes_to_base_refine(
        bf16_raw
    )
    bf16_reconstructed = elastic_mod.reconstruct_full_block_bytes_from_base_refine(
        bf16_base, bf16_refine
    )
    assert torch.equal(bf16_raw, bf16_reconstructed)

    fp16_base, fp16_refine = elastic_mod.split_full_block_bytes_to_base_refine(
        fp16_raw
    )
    fp16_reconstructed = elastic_mod.reconstruct_full_block_bytes_from_base_refine(
        fp16_base, fp16_refine
    )
    assert torch.equal(fp16_raw, fp16_reconstructed)

    # Direct split hot path: use a single CPU staging tensor and avoid the
    # read_full_block_bytes helper.
    direct_handler = cpu_gpu_mod.CpuGpuOffloadingHandlers.__new__(
        cpu_gpu_mod.CpuGpuOffloadingHandlers
    )
    direct_handler.gpu_block_size = 1
    direct_handler.cpu_block_size = 1
    direct_handler.cpu_block_size_factor = 1
    direct_handler.gpu_block_size_factor = 1
    direct_handler._cpu_tensors = [
        torch.tensor(
            [[0x1234, 0x5678], [0x9ABC, 0xDEF0]],
            dtype=torch.uint16,
        )
    ]
    direct_handler.elastic_cpu_backing_manager = elastic_mod.ElasticCPUBackingManager(
        native_block_size_bytes=4
    )
    direct_handler.read_full_block_bytes = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("direct split hot path should not call read_full_block_bytes")
    )

    direct_event = direct_handler.backup_block_to_elastic_cpu(
        request_id="req-direct",
        logical_block_id_in_req=0,
        native_block_id=17,
        cpu_block_id=0,
        cpu_block_sub_index=0,
    )
    direct_base = direct_handler.elastic_cpu_backing_manager.get_object(
        direct_event.base_object_id
    )
    direct_refine = direct_handler.elastic_cpu_backing_manager.get_object(
        direct_event.refine_object_id
    )
    assert direct_base is not None and direct_refine is not None
    assert direct_base.data.tolist() == [0x12, 0x56]
    assert direct_refine.data.tolist() == [0x34, 0x78]
    direct_reconstructed = elastic_mod.reconstruct_full_block_bytes_from_base_refine(
        direct_base.data, direct_refine.data
    )
    assert torch.equal(
        direct_reconstructed,
        cpu_gpu_mod.tensor_to_raw_byte_tensor(direct_handler._cpu_tensors[0][0:1]),
    )

    # Batch direct split should match per-block direct split for consecutive blocks.
    batch_handler = cpu_gpu_mod.CpuGpuOffloadingHandlers.__new__(
        cpu_gpu_mod.CpuGpuOffloadingHandlers
    )
    batch_handler.gpu_block_size = 1
    batch_handler.cpu_block_size = 1
    batch_handler.cpu_block_size_factor = 1
    batch_handler.gpu_block_size_factor = 1
    batch_handler._cpu_tensors = [direct_handler._cpu_tensors[0].clone()]
    batch_handler.elastic_cpu_backing_manager = elastic_mod.ElasticCPUBackingManager(
        native_block_size_bytes=4
    )
    targets = [
        elastic_mod.ElasticKVBackupTarget(
            request_id="req-batch",
            logical_block_id_in_req=0,
            native_block_id=100,
            cpu_block_id=0,
            cpu_block_sub_index=0,
        ),
        elastic_mod.ElasticKVBackupTarget(
            request_id="req-batch",
            logical_block_id_in_req=1,
            native_block_id=101,
            cpu_block_id=1,
            cpu_block_sub_index=0,
        ),
    ]
    batch_result = batch_handler.backup_blocks_to_elastic_cpu(targets)
    assert batch_result.batch_groups == 1
    assert batch_result.batch_blocks == 2
    assert batch_result.single_split_fallback_blocks == 0
    assert batch_result.capacity_skipped_blocks == 0
    assert len(batch_result.events) == 2

    single_handler = cpu_gpu_mod.CpuGpuOffloadingHandlers.__new__(
        cpu_gpu_mod.CpuGpuOffloadingHandlers
    )
    single_handler.gpu_block_size = 1
    single_handler.cpu_block_size = 1
    single_handler.cpu_block_size_factor = 1
    single_handler.gpu_block_size_factor = 1
    single_handler._cpu_tensors = [direct_handler._cpu_tensors[0].clone()]
    single_handler.elastic_cpu_backing_manager = elastic_mod.ElasticCPUBackingManager(
        native_block_size_bytes=4
    )
    single_events = [
        single_handler.backup_block_to_elastic_cpu(
            request_id=target.request_id,
            logical_block_id_in_req=target.logical_block_id_in_req,
            native_block_id=target.native_block_id,
            cpu_block_id=target.cpu_block_id,
            cpu_block_sub_index=target.cpu_block_sub_index,
        )
        for target in targets
    ]
    for batch_event, single_event in zip(batch_result.events, single_events):
        batch_base = batch_handler.elastic_cpu_backing_manager.get_object(
            batch_event.base_object_id
        )
        batch_refine = batch_handler.elastic_cpu_backing_manager.get_object(
            batch_event.refine_object_id
        )
        single_base = single_handler.elastic_cpu_backing_manager.get_object(
            single_event.base_object_id
        )
        single_refine = single_handler.elastic_cpu_backing_manager.get_object(
            single_event.refine_object_id
        )
        assert batch_base is not None and batch_refine is not None
        assert single_base is not None and single_refine is not None
        assert torch.equal(batch_base.data, single_base.data)
        assert torch.equal(batch_refine.data, single_refine.data)
        batch_reconstructed = elastic_mod.reconstruct_full_block_bytes_from_base_refine(
            batch_base.data, batch_refine.data
        )
        single_reconstructed = elastic_mod.reconstruct_full_block_bytes_from_base_refine(
            single_base.data, single_refine.data
        )
        assert torch.equal(batch_reconstructed, single_reconstructed)

    # Non-consecutive CPU blocks should fallback to single-block direct split.
    fallback_handler = cpu_gpu_mod.CpuGpuOffloadingHandlers.__new__(
        cpu_gpu_mod.CpuGpuOffloadingHandlers
    )
    fallback_handler.gpu_block_size = 1
    fallback_handler.cpu_block_size = 1
    fallback_handler.cpu_block_size_factor = 1
    fallback_handler.gpu_block_size_factor = 1
    fallback_handler._cpu_tensors = [direct_handler._cpu_tensors[0].clone()]
    fallback_handler.elastic_cpu_backing_manager = elastic_mod.ElasticCPUBackingManager(
        native_block_size_bytes=4
    )
    fallback_result = fallback_handler.backup_blocks_to_elastic_cpu(
        [targets[0], targets[0]]
    )
    assert fallback_result.batch_groups == 0
    assert fallback_result.batch_blocks == 0
    assert fallback_result.single_split_fallback_blocks == 2
    assert len(fallback_result.events) == 2

    # Capacity: batch helper should safely skip overflow without affecting
    # already completed earlier blocks.
    capacity_handler = cpu_gpu_mod.CpuGpuOffloadingHandlers.__new__(
        cpu_gpu_mod.CpuGpuOffloadingHandlers
    )
    capacity_handler.gpu_block_size = 1
    capacity_handler.cpu_block_size = 1
    capacity_handler.cpu_block_size_factor = 1
    capacity_handler.gpu_block_size_factor = 1
    capacity_handler._cpu_tensors = [direct_handler._cpu_tensors[0].clone()]
    capacity_handler.elastic_cpu_backing_manager = elastic_mod.ElasticCPUBackingManager(
        native_block_size_bytes=4,
        total_capacity_bytes=4,
    )
    capacity_result = capacity_handler.backup_blocks_to_elastic_cpu(targets)
    assert capacity_result.capacity_skipped_blocks >= 1
    assert len(capacity_result.events) == 1

    # Direct split currently supports exactly one CPU staging tensor.
    multi_tensor_handler = cpu_gpu_mod.CpuGpuOffloadingHandlers.__new__(
        cpu_gpu_mod.CpuGpuOffloadingHandlers
    )
    multi_tensor_handler.gpu_block_size = 1
    multi_tensor_handler.cpu_block_size = 1
    multi_tensor_handler.cpu_block_size_factor = 1
    multi_tensor_handler.gpu_block_size_factor = 1
    multi_tensor_handler._cpu_tensors = [
        torch.zeros((1, 2), dtype=torch.uint16),
        torch.zeros((1, 2), dtype=torch.uint16),
    ]
    multi_tensor_handler.elastic_cpu_backing_manager = (
        elastic_mod.ElasticCPUBackingManager(native_block_size_bytes=4)
    )
    try:
        multi_tensor_handler.backup_block_to_elastic_cpu(
            request_id="req-multi",
            logical_block_id_in_req=0,
            native_block_id=1,
            cpu_block_id=0,
        )
        raise AssertionError("Expected single CPU tensor restriction")
    except RuntimeError as exc:
        assert (
            "ElasticKV batch direct CPU split currently supports exactly one CPU staging tensor."
            in str(exc)
        )

    # Non-contiguous block slices should fail fast rather than silently copying.
    noncontig_handler = cpu_gpu_mod.CpuGpuOffloadingHandlers.__new__(
        cpu_gpu_mod.CpuGpuOffloadingHandlers
    )
    noncontig_handler.gpu_block_size = 2
    noncontig_handler.cpu_block_size = 2
    noncontig_handler.cpu_block_size_factor = 2
    noncontig_handler.gpu_block_size_factor = 2
    noncontig_handler._cpu_tensors = [
        torch.arange(8, dtype=torch.int32).to(torch.uint16).reshape(4, 2).transpose(0, 1)
    ]
    noncontig_handler.elastic_cpu_backing_manager = (
        elastic_mod.ElasticCPUBackingManager(native_block_size_bytes=8)
    )
    try:
        noncontig_handler.backup_block_to_elastic_cpu(
            request_id="req-noncontig",
            logical_block_id_in_req=0,
            native_block_id=2,
            cpu_block_id=0,
        )
        raise AssertionError("Expected non-contiguous block slice failure")
    except RuntimeError as exc:
        assert "requires a contiguous block slice" in str(exc)

    print("elastic_cpu_backup_stub_ok")


if __name__ == "__main__":
    main()
