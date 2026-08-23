# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import dataclasses
import importlib.util
import pathlib
import sys
import types

import numpy as np
import torch


ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _ensure_package(name: str):
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        module.__path__ = []  # type: ignore[attr-defined]
        sys.modules[name] = module
    return module


def _load_backend_and_ubatch_utils():
    _ensure_package("vllm")
    _ensure_package("vllm.config")
    _ensure_package("vllm.v1")
    _ensure_package("vllm.v1.attention")
    _ensure_package("vllm.v1.worker")
    sys.modules["vllm.config"].ParallelConfig = object

    backend_mod = _load_module(
        "vllm.v1.attention.backend",
        ROOT / "vllm/v1/attention/backend.py",
    )
    ubatch_utils_mod = _load_module(
        "vllm.v1.worker.ubatch_utils",
        ROOT / "vllm/v1/worker/ubatch_utils.py",
    )
    return backend_mod, ubatch_utils_mod


def _make_common_metadata(backend_mod):
    return backend_mod.CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2, 3], dtype=torch.int32),
        seq_lens=torch.tensor([8, 6], dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=3,
        max_query_len=2,
        max_seq_len=8,
        block_table_tensor=torch.tensor([[10, 11], [12, 13]], dtype=torch.int32),
        slot_mapping=torch.tensor([100, 101, 102], dtype=torch.int64),
        elastic_block_table_tensor=torch.tensor(
            [[20, 21], [22, 23]], dtype=torch.int32
        ),
        pair_mode_table=torch.tensor([[1], [0]], dtype=torch.int32),
        has_base_seq=torch.tensor([True, False], dtype=torch.bool),
        prefix_tail_seq=torch.tensor([True, False], dtype=torch.bool),
        elastic_base_interval_begin=torch.tensor([1, 0], dtype=torch.int32),
        elastic_base_interval_end=torch.tensor([3, 0], dtype=torch.int32),
        elastic_single_interval_structured_2d=True,
        batch_has_base=True,
    )


def test_common_attention_metadata_schema_removes_base_slot_table():
    backend_mod, _ = _load_backend_and_ubatch_utils()
    field_names = {field.name for field in dataclasses.fields(backend_mod.CommonAttentionMetadata)}
    assert "base_slot_table" not in field_names


def test_common_attention_metadata_unpadded_slices_without_base_slot_table():
    backend_mod, _ = _load_backend_and_ubatch_utils()
    metadata = _make_common_metadata(backend_mod)

    unpadded = metadata.unpadded(num_actual_tokens=2, num_actual_reqs=1)

    assert not hasattr(unpadded, "base_slot_table")
    assert torch.equal(unpadded.query_start_loc, torch.tensor([0, 2], dtype=torch.int32))
    assert torch.equal(unpadded.pair_mode_table, torch.tensor([[1]], dtype=torch.int32))
    assert unpadded.pair_mode_table.dtype == torch.int32
    assert torch.equal(unpadded.has_base_seq, torch.tensor([True], dtype=torch.bool))
    assert torch.equal(unpadded.prefix_tail_seq, torch.tensor([True], dtype=torch.bool))
    assert torch.equal(
        unpadded.elastic_base_interval_begin,
        torch.tensor([1], dtype=torch.int32),
    )
    assert torch.equal(
        unpadded.elastic_base_interval_end,
        torch.tensor([3], dtype=torch.int32),
    )
    assert unpadded.elastic_single_interval_structured_2d is True


def test_ubatch_slice_metadata_without_base_slot_table():
    backend_mod, ubatch_utils_mod = _load_backend_and_ubatch_utils()
    metadata = _make_common_metadata(backend_mod)
    ubatch_slice = ubatch_utils_mod.UBatchSlice(
        request_slice=slice(0, 1),
        token_slice=slice(0, 2),
    )

    sliced = ubatch_utils_mod._make_metadata_with_slice(ubatch_slice, metadata)

    assert not hasattr(sliced, "base_slot_table")
    assert torch.equal(sliced.query_start_loc, torch.tensor([0, 2], dtype=torch.int32))
    assert torch.equal(
        sliced.elastic_block_table_tensor,
        torch.tensor([[20, 21]], dtype=torch.int32),
    )
    assert torch.equal(sliced.pair_mode_table, torch.tensor([[1]], dtype=torch.int32))
    assert sliced.pair_mode_table.dtype == torch.int32
    assert torch.equal(sliced.has_base_seq, torch.tensor([True], dtype=torch.bool))
    assert torch.equal(sliced.prefix_tail_seq, torch.tensor([True], dtype=torch.bool))
    assert torch.equal(
        sliced.elastic_base_interval_begin,
        torch.tensor([1], dtype=torch.int32),
    )
    assert torch.equal(
        sliced.elastic_base_interval_end,
        torch.tensor([3], dtype=torch.int32),
    )
    assert sliced.elastic_single_interval_structured_2d is True


def test_ubatch_attention_shape_matches_split_query_visibility():
    _, ubatch_utils_mod = _load_backend_and_ubatch_utils()
    query_start_locs = np.array([0, 20, 21, 31], dtype=np.int32)

    mixed_slice = ubatch_utils_mod.UBatchSlice(
        request_slice=slice(0, 2),
        token_slice=slice(8, 21),
    )
    assert ubatch_utils_mod.get_ubatch_attention_shape(
        mixed_slice, query_start_locs, fallback_max_query_len=20
    ) == (2, 12)

    decode_slice = ubatch_utils_mod.UBatchSlice(
        request_slice=slice(1, 2),
        token_slice=slice(20, 21),
    )
    assert ubatch_utils_mod.get_ubatch_attention_shape(
        decode_slice, query_start_locs, fallback_max_query_len=20
    ) == (1, 1)
