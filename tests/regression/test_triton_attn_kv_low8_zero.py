import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch


def _load_triton_reshape_module():
    module_path = (
        Path(__file__).resolve().parents[2]
        / "vllm"
        / "v1"
        / "attention"
        / "ops"
        / "triton_reshape_and_cache_flash.py"
    )

    current_platform = types.SimpleNamespace(
        fp8_dtype=lambda: torch.float8_e4m3fn,
        is_rocm=lambda: False,
        is_xpu=lambda: False,
    )
    platforms_mod = types.ModuleType("vllm.platforms")
    platforms_mod.current_platform = current_platform

    import triton
    import triton.language as tl

    triton_utils_mod = types.ModuleType("vllm.triton_utils")
    triton_utils_mod.triton = triton
    triton_utils_mod.tl = tl

    sys.modules.setdefault("vllm", types.ModuleType("vllm"))
    sys.modules["vllm.platforms"] = platforms_mod
    sys.modules["vllm.triton_utils"] = triton_utils_mod

    spec = importlib.util.spec_from_file_location(
        "triton_reshape_and_cache_flash_test_module", module_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRITON_RESHAPE_MODULE = _load_triton_reshape_module()
triton_reshape_and_cache_flash = TRITON_RESHAPE_MODULE.triton_reshape_and_cache_flash


def _gather_token_cache(cache: torch.Tensor, slot_mapping: torch.Tensor) -> torch.Tensor:
    gathered = []
    block_size = cache.shape[1]
    for slot in slot_mapping.tolist():
        block_idx = slot // block_size
        block_offset = slot % block_size
        gathered.append(cache[block_idx, block_offset].clone())
    return torch.stack(gathered, dim=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_triton_reshape_and_cache_flash_low8_zero(dtype: torch.dtype) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to run the Triton cache write smoke test.")

    device = torch.device("cuda")
    torch.manual_seed(0)

    num_tokens = 3
    num_heads = 2
    head_size = 16
    block_size = 4
    num_blocks = 2

    key = torch.randn(num_tokens, num_heads, head_size, device=device, dtype=dtype)
    value = torch.randn(num_tokens, num_heads, head_size, device=device, dtype=dtype)
    slot_mapping = torch.tensor([0, 3, 4], device=device, dtype=torch.long)

    key_cache = torch.zeros(
        num_blocks, block_size, num_heads, head_size, device=device, dtype=dtype
    )
    value_cache = torch.zeros_like(key_cache)
    scale = torch.ones(1, device=device, dtype=torch.float32)

    original_key_bits = key.view(torch.uint16).clone()
    original_value_bits = value.view(torch.uint16).clone()

    triton_reshape_and_cache_flash(
        key=key,
        value=value,
        key_cache=key_cache,
        value_cache=value_cache,
        slot_mapping=slot_mapping,
        kv_cache_dtype="auto",
        k_scale=scale,
        v_scale=scale,
    )
    torch.cuda.synchronize()

    stored_key = _gather_token_cache(key_cache, slot_mapping)
    stored_value = _gather_token_cache(value_cache, slot_mapping)
    stored_key_bits = stored_key.detach().cpu().view(torch.uint16).numpy()
    stored_value_bits = stored_value.detach().cpu().view(torch.uint16).numpy()
    original_key_bits = original_key_bits.detach().cpu().numpy()
    original_value_bits = original_value_bits.detach().cpu().numpy()

    assert np.array_equal(stored_key_bits & np.uint16(0x00FF), np.zeros_like(stored_key_bits))
    assert np.array_equal(
        stored_value_bits & np.uint16(0x00FF), np.zeros_like(stored_value_bits)
    )
    assert np.array_equal(
        stored_key_bits & np.uint16(0xFF00),
        original_key_bits & np.uint16(0xFF00),
    )
    assert np.array_equal(
        stored_value_bits & np.uint16(0xFF00),
        original_value_bits & np.uint16(0xFF00),
    )
