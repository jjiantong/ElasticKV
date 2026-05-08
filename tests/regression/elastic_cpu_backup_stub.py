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

    print("elastic_cpu_backup_stub_ok")


if __name__ == "__main__":
    main()
