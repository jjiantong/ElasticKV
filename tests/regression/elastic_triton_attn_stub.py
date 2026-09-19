# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import enum
import importlib.util
import pathlib
import sys
import types

import pytest
import torch
import triton
import triton.language as tl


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


def _install_logger_stub() -> None:
    logger_mod = types.ModuleType("vllm.logger")

    class _Logger:
        def info_once(self, *args, **kwargs):
            return None

        def warning_once(self, *args, **kwargs):
            return None

        def info(self, *args, **kwargs):
            return None

        def debug(self, *args, **kwargs):
            return None

    logger_mod.init_logger = lambda name: _Logger()
    sys.modules["vllm.logger"] = logger_mod


def _install_registry_stubs() -> None:
    _ensure_package("vllm")
    _ensure_package("vllm.utils")
    _install_logger_stub()

    import_utils = types.ModuleType("vllm.utils.import_utils")
    import_utils.resolve_obj_by_qualname = lambda qualname: qualname
    sys.modules["vllm.utils.import_utils"] = import_utils


def _install_backend_stubs() -> None:
    _ensure_package("vllm")
    _ensure_package("vllm.config")
    _ensure_package("vllm.config.cache")
    _ensure_package("vllm.model_executor")
    _ensure_package("vllm.model_executor.layers")
    _ensure_package("vllm.model_executor.layers.quantization")
    _ensure_package("vllm.model_executor.layers.quantization.utils")
    _ensure_package("vllm.platforms")
    _ensure_package("vllm.platforms.interface")
    _ensure_package("vllm.utils")
    _ensure_package("vllm.v1")
    _ensure_package("vllm.v1.attention")
    _ensure_package("vllm.v1.attention.ops")
    _ensure_package("vllm.v1.kv_cache_interface")
    _ensure_package("vllm.v1.metrics")
    _install_logger_stub()
    _load_module(
        "vllm.v1.runtime_overhead_profile",
        ROOT / "vllm/v1/runtime_overhead_profile.py",
    )

    config_mod = sys.modules["vllm.config"]

    class _CUDAGraphMode:
        FULL_AND_PIECEWISE = "full_and_piecewise"
        FULL_DECODE_ONLY = "full_decode_only"
        FULL = "full"

    config_mod.CUDAGraphMode = _CUDAGraphMode
    config_mod.VllmConfig = object

    cache_mod = sys.modules["vllm.config.cache"]
    cache_mod.CacheDType = str

    quant_utils_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.quant_utils"
    )
    quant_utils_mod.QuantKey = object
    quant_utils_mod.kFp8StaticTensorSym = object()
    sys.modules[
        "vllm.model_executor.layers.quantization.utils.quant_utils"
    ] = quant_utils_mod

    current_platform = types.SimpleNamespace(
        fp8_dtype=lambda: torch.float16,
        is_cuda=lambda: False,
    )
    sys.modules["vllm.platforms"].current_platform = current_platform

    interface_mod = sys.modules["vllm.platforms.interface"]

    class DeviceCapability:
        def __init__(self, major: int, minor: int):
            self.major = major
            self.minor = minor

    interface_mod.DeviceCapability = DeviceCapability

    math_utils_mod = types.ModuleType("vllm.utils.math_utils")
    math_utils_mod.next_power_of_2 = lambda value: 1 << (value - 1).bit_length()
    sys.modules["vllm.utils.math_utils"] = math_utils_mod

    backend_mod = types.ModuleType("vllm.v1.attention.backend")

    class AttentionType(str, enum.Enum):
        DECODER = "decoder"
        ENCODER = "encoder"
        ENCODER_ONLY = "encoder_only"
        ENCODER_DECODER = "encoder_decoder"

    class MultipleOf:
        def __init__(self, base: int):
            self.base = base

    class AttentionBackend:
        pass

    class AttentionImpl:
        pass

    class AttentionCGSupport(enum.Enum):
        ALWAYS = 3

    class AttentionMetadataBuilder:
        def __class_getitem__(cls, item):
            return cls

        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            self.kv_cache_spec = kv_cache_spec
            self.layer_names = layer_names
            self.vllm_config = vllm_config
            self.device = device

    class CommonAttentionMetadata:
        pass

    backend_mod.AttentionBackend = AttentionBackend
    backend_mod.AttentionCGSupport = AttentionCGSupport
    backend_mod.AttentionImpl = AttentionImpl
    backend_mod.AttentionMetadataBuilder = AttentionMetadataBuilder
    backend_mod.AttentionType = AttentionType
    backend_mod.CommonAttentionMetadata = CommonAttentionMetadata
    backend_mod.MultipleOf = MultipleOf
    sys.modules["vllm.v1.attention.backend"] = backend_mod

    prefill_mod = types.ModuleType("vllm.v1.attention.ops.triton_prefill_attention")
    prefill_mod.context_attention_fwd = lambda **kwargs: None
    sys.modules["vllm.v1.attention.ops.triton_prefill_attention"] = prefill_mod

    reshape_mod = types.ModuleType("vllm.v1.attention.ops.triton_reshape_and_cache_flash")
    reshape_mod.triton_reshape_and_cache_flash = lambda *args, **kwargs: None
    sys.modules[
        "vllm.v1.attention.ops.triton_reshape_and_cache_flash"
    ] = reshape_mod

    native_unified_mod = types.ModuleType("vllm.v1.attention.ops.triton_unified_attention")
    native_unified_mod.unified_attention = lambda **kwargs: None
    sys.modules["vllm.v1.attention.ops.triton_unified_attention"] = native_unified_mod

    elastic_unified_mod = types.ModuleType(
        "vllm.v1.attention.ops.elastic_triton_unified_attention"
    )
    elastic_unified_mod.elastic_unified_attention = lambda **kwargs: None
    sys.modules[
        "vllm.v1.attention.ops.elastic_triton_unified_attention"
    ] = elastic_unified_mod

    kv_cache_mod = sys.modules["vllm.v1.kv_cache_interface"]
    kv_cache_mod.AttentionSpec = object

    _load_module(
        "vllm.v1.metrics.benchmark_stats",
        ROOT / "vllm/v1/metrics/benchmark_stats.py",
    )

    _ensure_package("vllm.v1.attention")
    _load_module(
        "vllm.v1.attention.elastic_metadata",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )


def _install_kernel_stubs() -> None:
    _ensure_package("vllm")
    _ensure_package("vllm.platforms")
    _ensure_package("vllm.v1")
    _ensure_package("vllm.v1.attention")
    _install_logger_stub()
    sys.modules["vllm.platforms"].current_platform = types.SimpleNamespace(
        fp8_dtype=lambda: torch.float16
    )
    triton_utils_mod = types.ModuleType("vllm.triton_utils")
    triton_utils_mod.triton = triton
    triton_utils_mod.tl = tl
    sys.modules["vllm.triton_utils"] = triton_utils_mod
    _load_module(
        "vllm.v1.attention.elastic_metadata",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )


def _make_stub_vllm_config():
    compilation_config = types.SimpleNamespace(cudagraph_mode=None)
    return types.SimpleNamespace(compilation_config=compilation_config)


def _make_metadata(
    module,
    *,
    batch_has_base: bool,
    max_query_len: int,
    query_start_loc: torch.Tensor | None = None,
    structured: bool = False,
    general_fallback_available: bool = False,
):
    block_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    pair_mode_table = (
        torch.tensor([[1], [0]], dtype=torch.int32) if batch_has_base else None
    )
    has_base_seq = (
        torch.tensor([True, False], dtype=torch.bool) if batch_has_base else None
    )
    elastic_layout_kind = (
        torch.tensor([1, 0], dtype=torch.int32) if batch_has_base else None
    )
    elastic_base_prefix_pair_count = (
        torch.tensor([1, 0], dtype=torch.int32) if batch_has_base else None
    )
    prefix_tail_seq = (
        torch.tensor([True, False], dtype=torch.bool) if batch_has_base else None
    )
    if query_start_loc is None:
        query_start_loc = torch.tensor([0, 1, 2], dtype=torch.int32)
    general_metadata = not structured or general_fallback_available
    return module.ElasticTritonAttentionMetadata(
        num_actual_tokens=int(query_start_loc[-1].item()),
        max_query_len=max_query_len,
        query_start_loc=query_start_loc,
        max_seq_len=4,
        seq_lens=torch.tensor([4, 4], dtype=torch.int32),
        block_table=block_table,
        slot_mapping=torch.tensor([0, 4], dtype=torch.int64),
        pair_mode_table=pair_mode_table if general_metadata else None,
        has_base_seq=has_base_seq if general_metadata else None,
        elastic_layout_kind=elastic_layout_kind if general_metadata else None,
        elastic_base_prefix_pair_count=(
            elastic_base_prefix_pair_count if general_metadata else None
        ),
        prefix_tail_seq=prefix_tail_seq if general_metadata else None,
        elastic_base_interval_begin=(
            torch.tensor([0, 0], dtype=torch.int32) if structured else None
        ),
        elastic_base_interval_end=(
            torch.tensor([1, 0], dtype=torch.int32) if structured else None
        ),
        elastic_single_interval_structured=structured,
        batch_has_base=batch_has_base,
        seq_threshold_3D=8,
        num_par_softmax_segments=2,
        softmax_segm_output=torch.empty((2, 2, 2, 8), dtype=torch.float32),
        softmax_segm_max=torch.empty((2, 2, 2), dtype=torch.float32),
        softmax_segm_expsum=torch.empty((2, 2, 2), dtype=torch.float32),
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
        scheduler_metadata=None,
        prefix_scheduler_metadata=None,
        mm_prefix_range=None,
    )


def _high_bytes(x: torch.Tensor) -> torch.Tensor:
    bits = x.view(torch.int16).to(torch.int32)
    return ((bits >> 8) & 0xFF).to(torch.uint8)


def _zero_low8_reference(x: torch.Tensor) -> torch.Tensor:
    bits = x.view(torch.int16).to(torch.int32)
    zero_low8 = ((bits >> 8) << 8).to(torch.int16)
    return zero_low8.view(x.dtype)


def _dense_reference(
    q: torch.Tensor,
    original_k: torch.Tensor,
    original_v: torch.Tensor,
    native_block_table: torch.Tensor,
    block_table: torch.Tensor,
    pair_mode_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    scale = q.shape[-1] ** -0.5
    batch = q.shape[0]
    out = torch.empty_like(q)
    for b in range(batch):
        seq_len = int(seq_lens[b].item())
        num_blocks = (seq_len + block_size - 1) // block_size
        k_pages = []
        v_pages = []
        for logical_block in range(num_blocks):
            mode = int(pair_mode_table[b, logical_block >> 1].item())
            if mode == 0:
                physical = int(block_table[b, logical_block].item())
                k_pages.append(original_k[physical])
                v_pages.append(original_v[physical])
            else:
                physical = int(native_block_table[b, logical_block].item())
                k_pages.append(_zero_low8_reference(original_k[physical]))
                v_pages.append(_zero_low8_reference(original_v[physical]))
        k_seq = torch.cat(k_pages, dim=0)[:seq_len]
        v_seq = torch.cat(v_pages, dim=0)[:seq_len]
        scores = torch.einsum("hd,thd->ht", q[b] * scale, k_seq).float()
        probs = torch.softmax(scores, dim=-1).to(q.dtype)
        out[b] = torch.einsum("ht,thd->hd", probs, v_seq)
    return out


def _decode_base_block_from_packed(
    packed_block: torch.Tensor,
    slot: int,
) -> torch.Tensor:
    assert packed_block.dtype in (torch.float16, torch.bfloat16)
    block_shape = packed_block.shape
    page_elems = int(torch.tensor(block_shape).prod().item())
    block_bytes = packed_block.view(torch.uint8).reshape(-1)
    high = block_bytes[slot * page_elems : (slot + 1) * page_elems]
    out_bytes = torch.zeros(
        (page_elems, 2), dtype=torch.uint8, device=packed_block.device
    )
    out_bytes[:, 1].copy_(high)
    return out_bytes.reshape(*block_shape, 2).view(packed_block.dtype).reshape(block_shape)


def _batched_reference(
    q: torch.Tensor,
    packed_k: torch.Tensor,
    packed_v: torch.Tensor,
    block_table: torch.Tensor,
    pair_mode_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    scale = q.shape[-1] ** -0.5
    out = torch.empty_like(q)
    num_reqs = int(seq_lens.shape[0])
    for req_idx in range(num_reqs):
        q_start = int(cu_seqlens_q[req_idx].item())
        q_end = int(cu_seqlens_q[req_idx + 1].item())
        query_len = q_end - q_start
        seq_len = int(seq_lens[req_idx].item())
        context_len = seq_len - query_len
        num_blocks = (seq_len + block_size - 1) // block_size
        k_pages = []
        v_pages = []
        for logical_block in range(num_blocks):
            physical = int(block_table[req_idx, logical_block].item())
            mode = int(pair_mode_table[req_idx, logical_block >> 1].item())
            slot = logical_block & 1
            if mode == 0:
                k_pages.append(packed_k[physical])
                v_pages.append(packed_v[physical])
            else:
                k_pages.append(_decode_base_block_from_packed(packed_k[physical], slot))
                v_pages.append(_decode_base_block_from_packed(packed_v[physical], slot))
        k_seq = torch.cat(k_pages, dim=0)[:seq_len]
        v_seq = torch.cat(v_pages, dim=0)[:seq_len]
        for local_q_idx in range(query_len):
            q_token = q[q_start + local_q_idx]
            visible_k = context_len + local_q_idx + 1
            k_visible = k_seq[:visible_k]
            v_visible = v_seq[:visible_k]
            scores = torch.einsum("hd,thd->ht", q_token * scale, k_visible).float()
            probs = torch.softmax(scores, dim=-1).to(q.dtype)
            out[q_start + local_q_idx] = torch.einsum("ht,thd->hd", probs, v_visible)
    return out


def test_registry_contains_elastic_triton_backend():
    _install_registry_stubs()
    registry_mod = _load_module(
        "vllm.v1.attention.backends.registry_test",
        ROOT / "vllm/v1/attention/backends/registry.py",
    )
    enum_cls = registry_mod.AttentionBackendEnum
    backend = enum_cls["ELASTIC_TRITON_ATTN"]
    assert backend.name == "ELASTIC_TRITON_ATTN"
    assert "elastic_triton_attn.ElasticTritonAttentionBackend" in backend.get_path()
    assert enum_cls["TRITON_ATTN"].name == "TRITON_ATTN"


def test_build_pair_mode_table_for_request():
    mod = _load_module(
        "elastic_metadata_test_runtime",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    metadata = mod.ElasticAttentionRequestMetadata(
        base_pair_ids_in_req=(1,),
        base_pair_block_ids=(17,),
    )
    dense_block_table, pair_mode_table, has_base = (
        mod.build_pair_mode_table_for_request(
            native_block_table_row=[10, 11, 12, 13],
            num_logical_blocks=4,
            elastic_metadata=metadata,
        )
    )
    assert has_base is True
    assert dense_block_table == [10, 11, 17, 17]
    assert pair_mode_table == [0, 1]
    assert [(logical_block_idx & 1) for logical_block_idx in range(6)] == [
        0,
        1,
        0,
        1,
        0,
        1,
    ]


def test_build_pair_mode_table_tail_shape_and_dtype():
    mod = _load_module(
        "elastic_metadata_test_runtime_pairs",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    metadata = mod.ElasticAttentionRequestMetadata(
        base_pair_ids_in_req=(0,),
        base_pair_block_ids=(17,),
    )
    dense_block_table, pair_mode_table, has_base = (
        mod.build_pair_mode_table_for_request(
            native_block_table_row=[10, 11, 12, 13, 14, 15, 16, -1],
            num_logical_blocks=7,
            elastic_metadata=metadata,
        )
    )
    assert has_base is True
    assert dense_block_table == [17, 17, 12, 13, 14, 15, 16]
    assert pair_mode_table == [1, 0, 0, 0]
    assert len(pair_mode_table) == 4


@pytest.mark.parametrize(
    ("base_pair_ids", "expected"),
    [
        ((2, 3, 4, 5), (2, 6)),  # F*B*F*
        ((0, 1, 2, 3), (0, 4)),  # B*F* / ALL_BASE
        ((4,), (4, 5)),  # single interior BASE pair
        ((2, 3, 5, 6), None),  # two BASE islands
        ((-1, 0), None),  # invalid metadata never enters structured addressing
        ((), None),  # FULL-only row
    ],
)
def test_get_single_base_interval(base_pair_ids, expected):
    _ensure_package("vllm")
    _install_logger_stub()
    mod = _load_module(
        f"elastic_metadata_single_interval_{len(base_pair_ids)}_{base_pair_ids[:1]}",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    assert mod.get_single_base_interval(base_pair_ids) == expected


@pytest.mark.parametrize(
    ("gate_2d", "gate_3d"),
    [(None, None), ("0", "1"), ("1", "0"), ("0", "0")],
)
def test_single_interval_fastpath_gates_are_independent(
    monkeypatch, gate_2d, gate_3d
):
    _ensure_package("vllm")
    _install_logger_stub()
    for name, value in (
        ("ELASTICKV_SINGLE_INTERVAL_FASTPATH_2D", gate_2d),
        ("ELASTICKV_SINGLE_INTERVAL_FASTPATH_3D", gate_3d),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    mod = _load_module(
        f"elastic_metadata_single_interval_gates_{gate_2d}_{gate_3d}",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    assert mod.single_interval_fastpath_2d_enabled() is (gate_2d != "0")
    assert mod.single_interval_fastpath_3d_enabled() is (gate_3d != "0")

    source = (ROOT / "vllm/v1/attention/elastic_metadata.py").read_text()
    legacy_gate = "ELASTICKV_SINGLE_INTERVAL_" + "FASTPATH"
    assert f'"{legacy_gate}"' not in source


def test_structured_builder_alignment_and_dispatch_contract():
    _install_backend_stubs()
    module = _load_module(
        "vllm.v1.attention.backends.elastic_triton_attn_structured_builder",
        ROOT / "vllm/v1/attention/backends/elastic_triton_attn.py",
    )
    builder = object.__new__(module.ElasticTritonAttentionMetadataBuilder)
    builder.seq_threshold_3D = 8
    builder.kv_cache_spec = types.SimpleNamespace(sliding_window=None)
    builder.headdim = 128

    builder.block_size = 16
    assert builder.uses_2d_attention(num_seqs=9, max_query_len=1)
    assert builder.uses_2d_attention(num_seqs=1, max_query_len=2)
    assert not builder.uses_2d_attention(num_seqs=8, max_query_len=1)
    assert builder.supports_single_interval_structured(
        num_seqs=9, max_query_len=1
    )
    assert builder.supports_single_interval_structured(
        num_seqs=1, max_query_len=2
    )
    assert builder.supports_single_interval_structured(
        num_seqs=8, max_query_len=1
    )

    builder.block_size = 32
    assert builder.supports_single_interval_structured(
        num_seqs=9, max_query_len=1
    )
    assert not builder.supports_single_interval_structured(
        num_seqs=8, max_query_len=1
    )
    builder.block_size = 64
    assert builder.uses_2d_attention(num_seqs=9, max_query_len=1)
    assert not builder.supports_single_interval_structured(
        num_seqs=9, max_query_len=1
    )


def test_runtime_profile_backend_lowering_excludes_unarmed_startup_calls():
    _install_backend_stubs()
    module = _load_module(
        "vllm.v1.attention.backends.elastic_triton_attn_runtime_profile",
        ROOT / "vllm/v1/attention/backends/elastic_triton_attn.py",
    )
    profile = sys.modules[
        "vllm.v1.runtime_overhead_profile"
    ].RuntimeOverheadProfile()
    builder = object.__new__(module.ElasticTritonAttentionMetadataBuilder)
    builder._runtime_overhead_profile = profile
    builder.device = torch.device("cpu")
    builder.seq_threshold_3D = 8
    builder.num_par_softmax_segments = 2
    builder.softmax_segm_output = torch.empty(1)
    builder.softmax_segm_max = torch.empty(1)
    builder.softmax_segm_expsum = torch.empty(1)

    common = types.SimpleNamespace(
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=1,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([1], dtype=torch.int32),
        block_table_tensor=torch.tensor([[1]], dtype=torch.int32),
        elastic_block_table_tensor=None,
        slot_mapping=torch.tensor([0], dtype=torch.int64),
        pair_mode_table=None,
        has_base_seq=None,
        elastic_layout_kind=None,
        elastic_base_prefix_pair_count=None,
        prefix_tail_seq=None,
        elastic_base_interval_begin=None,
        elastic_base_interval_end=None,
        elastic_single_interval_structured=False,
        batch_has_base=False,
    )

    # Startup/dummy construction before the first real schedule is not counted.
    builder.build(common_prefix_len=0, common_attn_metadata=common)
    assert profile.backend_elastic_lowering_calls == 0

    profile.arm()
    profile.metadata_measurement_active = True
    builder.build(common_prefix_len=0, common_attn_metadata=common)
    profile.metadata_measurement_active = False
    assert profile.backend_elastic_lowering_calls == 1
    assert profile.backend_elastic_lowering_time_ns > 0


def test_build_prefix_tail_exec_metadata_single_full_tail():
    mod = _load_module(
        "elastic_metadata_test_prefix_tail_single",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    row = mod.build_prefix_tail_exec_metadata_for_request(
        num_logical_blocks=20,
        base_pair_ids_in_req=tuple(range(9)),
    )
    assert row is not None
    assert row.num_visible_pairs == 10
    assert row.num_base_pairs == 9
    assert row.num_full_pairs == 1


def test_build_prefix_tail_exec_metadata_multi_full_tail():
    mod = _load_module(
        "elastic_metadata_test_prefix_tail_multi",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    row = mod.build_prefix_tail_exec_metadata_for_request(
        num_logical_blocks=20,
        base_pair_ids_in_req=tuple(range(8)),
    )
    assert row is None


def test_build_prefix_tail_exec_metadata_rejects_non_tail_gap():
    mod = _load_module(
        "elastic_metadata_test_prefix_tail_gap",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    row = mod.build_prefix_tail_exec_metadata_for_request(
        num_logical_blocks=20,
        base_pair_ids_in_req=(0, 1, 2, 3, 5, 6, 7, 8, 9),
    )
    assert row is None


def test_build_prefix_tail_exec_metadata_rejects_all_base_and_zero_base():
    mod = _load_module(
        "elastic_metadata_test_prefix_tail_extremes",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    assert (
        mod.build_prefix_tail_exec_metadata_for_request(
            num_logical_blocks=20,
            base_pair_ids_in_req=tuple(range(10)),
        )
        is None
    )
    assert (
        mod.build_prefix_tail_exec_metadata_for_request(
            num_logical_blocks=20,
            base_pair_ids_in_req=(),
        )
        is None
    )


def test_build_prefix_tail_exec_metadata_filters_out_of_range_pairs():
    mod = _load_module(
        "elastic_metadata_test_prefix_tail_visible_range",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    row = mod.build_prefix_tail_exec_metadata_for_request(
        num_logical_blocks=7,
        base_pair_ids_in_req=(0, 1, 2, 3, 4, 7),
    )
    assert row is None


def test_compute_prefix_tail_exec_candidate_stats_variants():
    mod = _load_module(
        "elastic_metadata_test_prefix_tail_candidate_variants",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    single_tail = mod.compute_prefix_tail_exec_candidate_stats(
        num_logical_blocks=20,
        base_pair_ids_in_req=tuple(range(9)),
    )
    assert single_tail is not None
    assert single_tail.is_single_tail is True
    assert single_tail.is_multi_tail is False
    assert single_tail.is_all_base is False

    multi_tail = mod.compute_prefix_tail_exec_candidate_stats(
        num_logical_blocks=20,
        base_pair_ids_in_req=tuple(range(8)),
    )
    assert multi_tail is not None
    assert multi_tail.is_single_tail is False
    assert multi_tail.is_multi_tail is True
    assert multi_tail.is_all_base is False

    all_base = mod.compute_prefix_tail_exec_candidate_stats(
        num_logical_blocks=20,
        base_pair_ids_in_req=tuple(range(10)),
    )
    assert all_base is not None
    assert all_base.is_single_tail is False
    assert all_base.is_multi_tail is False
    assert all_base.is_all_base is True


def test_build_prefix_tail_exec_metadata_odd_visible_tail():
    mod = _load_module(
        "elastic_metadata_test_prefix_tail_odd_visible_tail",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    row = mod.build_prefix_tail_exec_metadata_for_request(
        num_logical_blocks=19,
        base_pair_ids_in_req=tuple(range(9)),
    )
    assert row is not None
    assert row.num_visible_pairs == 10
    assert row.num_base_pairs == 9
    assert row.num_full_pairs == 1


def _parse_summary_fields(summary: str) -> dict[str, str]:
    parts = summary.split()
    fields: dict[str, str] = {}
    for token in parts[1:]:
        key, value = token.split("=", 1)
        fields[key] = value
    return fields


def test_base_exec_debug_row_stats_visible_pairs_and_out_of_range():
    mod = _load_module(
        "elastic_metadata_test_base_exec_row_stats",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    row = mod.compute_base_exec_debug_row_stats(
        num_logical_blocks=7,
        base_pair_ids_in_req=(0, 2, 7),
    )
    assert row == (4, 2, 0.5)
    assert (
        mod.compute_base_exec_debug_row_stats(
            num_logical_blocks=0,
            base_pair_ids_in_req=(0,),
        )
        is None
    )


def test_base_exec_debug_row_pattern_single_full_pair_tail():
    mod = _load_module(
        "elastic_metadata_test_base_exec_pattern_single_tail",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    row = mod.compute_base_exec_debug_row_pattern_stats(
        num_logical_blocks=20,
        base_pair_ids_in_req=tuple(range(9)),
    )
    assert row is not None
    assert row.num_visible_pairs == 10
    assert row.num_base_pairs == 9
    assert row.num_full_pairs == 1
    assert row.single_full_pair_tail is True
    assert row.single_full_pair_non_tail is False
    assert row.full_pairs_all_tail is True
    assert row.tail_full_run_len == 1


def test_base_exec_debug_row_pattern_single_full_pair_non_tail():
    mod = _load_module(
        "elastic_metadata_test_base_exec_pattern_single_non_tail",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    row = mod.compute_base_exec_debug_row_pattern_stats(
        num_logical_blocks=20,
        base_pair_ids_in_req=(0, 1, 2, 3, 4, 6, 7, 8, 9),
    )
    assert row is not None
    assert row.num_visible_pairs == 10
    assert row.num_base_pairs == 9
    assert row.num_full_pairs == 1
    assert row.single_full_pair_tail is False
    assert row.single_full_pair_non_tail is True
    assert row.full_pairs_all_tail is False
    assert row.tail_full_run_len == 0


def test_base_exec_debug_row_pattern_multi_full_pair_tail():
    mod = _load_module(
        "elastic_metadata_test_base_exec_pattern_multi_tail",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    row = mod.compute_base_exec_debug_row_pattern_stats(
        num_logical_blocks=20,
        base_pair_ids_in_req=tuple(range(8)),
    )
    assert row is not None
    assert row.num_full_pairs == 2
    assert row.full_pairs_all_tail is True
    assert row.tail_full_run_len == 2


def test_base_exec_debug_row_pattern_multi_full_pair_non_tail():
    mod = _load_module(
        "elastic_metadata_test_base_exec_pattern_multi_non_tail",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    row = mod.compute_base_exec_debug_row_pattern_stats(
        num_logical_blocks=20,
        base_pair_ids_in_req=(0, 1, 2, 3, 5, 6, 7, 8),
    )
    assert row is not None
    assert row.num_full_pairs == 2
    assert row.full_pairs_all_tail is False
    assert row.tail_full_run_len == 0


def test_base_exec_debug_row_pattern_zero_full_pairs():
    mod = _load_module(
        "elastic_metadata_test_base_exec_pattern_zero_full",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    row = mod.compute_base_exec_debug_row_pattern_stats(
        num_logical_blocks=20,
        base_pair_ids_in_req=tuple(range(10)),
    )
    assert row is not None
    assert row.num_full_pairs == 0
    assert row.full_pairs_all_tail is False
    assert row.tail_full_run_len == 0


def test_kernel_source_has_no_bare_is_full_block_or_is_base_block_names():
    source = (
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py"
    ).read_text()
    assert "is_full_block" not in source
    assert "is_base_block" not in source


def test_kernel_source_has_no_base_dense_or_full_exception_residual_paths():
    source = (
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py"
    ).read_text()
    assert "base_dense" not in source
    assert "full_exception" not in source
    assert "base_only" not in source
    assert "base_slot_table" not in source
    assert "prefix_tail_seq_ptr" in source
    assert "base_prefix_pair_count_ptr" in source
    assert "layout_kind_ptr" in source


def test_kernel_source_has_no_break_or_continue_in_triton_kernels():
    source = (
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py"
    ).read_text()
    assert "break" not in source
    assert "continue" not in source


def test_single_tail_base_prefix_uses_offs_t_for_block_sized_tiles():
    source = (
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py"
    ).read_text()
    assert source.count("token_in_block = offs_t") >= 2


def test_gpu_model_runner_keeps_pair_mode_metadata_without_base_dense_fields():
    source = (ROOT / "vllm/v1/worker/gpu_model_runner.py").read_text()
    assert "pair_mode_table_cpu" in source
    assert "base_dense_seq" not in source
    assert "full_exception_count" not in source
    assert "full_exception_pair_ids" not in source
    assert "prefix_tail_seq_cpu" in source
    assert "elastic_base_prefix_pair_count_cpu" in source
    assert "elastic_layout_kind_cpu" in source


def test_gpu_model_runner_structured_staging_skips_general_pair_modes():
    source = (ROOT / "vllm/v1/worker/gpu_model_runner.py").read_text()
    structured_branch = source.index(
        "if elastic_single_interval_structured:"
    )
    general_branch = source.index(
        "not elastic_single_interval_structured", structured_branch
    )
    next_section = source.index(
        "if should_record_base_exec_debug and base_reqs:", general_branch
    )
    structured_source = source[structured_branch:general_branch]
    general_source = source[general_branch:next_section]

    assert "elastic_base_interval_begin.copy_to_gpu" in structured_source
    assert "elastic_base_interval_end.copy_to_gpu" in structured_source
    assert "pair_mode_table_cpu = torch.zeros" not in structured_source
    assert "pair_mode_table_cpu = torch.zeros" in general_source
    assert "pair_mode_table_gid_0 = pair_mode_table_cpu.to" in general_source


def test_base_exec_debug_disabled_by_default(monkeypatch):
    monkeypatch.delenv("BASE_EXEC_DEBUG", raising=False)
    _install_registry_stubs()
    mod = _load_module(
        "elastic_metadata_test_base_exec_disabled",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    assert mod.base_exec_debug_enabled() is False
    assert mod.format_base_exec_summary() is None
    assert mod.drain_base_exec_summary() is None
    assert mod.format_base_interval_coverage_summary() is None
    assert mod.drain_base_interval_coverage_summary() is None


@pytest.mark.parametrize(
    ("visible_base_pair_ids", "num_visible_pairs", "topology", "num_runs"),
    [
        ((0, 1, 2, 3), 4, "ALL_BASE", 1),
        ((0, 1, 2, 3), 8, "B_STAR_F_STAR", 1),
        ((4, 5, 6, 7), 8, "F_STAR_B_STAR", 1),
        ((5, 2, 4, 3), 8, "F_STAR_B_STAR_F_STAR", 1),
        ((0, 1, 4, 5), 8, "MULTI_BASE_RUN", 2),
        ((1,), 3, "F_STAR_B_STAR_F_STAR", 1),
    ],
)
def test_base_interval_topology_classification_examples(
    visible_base_pair_ids,
    num_visible_pairs,
    topology,
    num_runs,
):
    _install_registry_stubs()
    mod = _load_module(
        f"elastic_metadata_test_base_interval_{topology}_{num_visible_pairs}",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    row = mod.compute_base_interval_coverage_row_stats(
        visible_base_pair_ids=visible_base_pair_ids,
        num_visible_pairs=num_visible_pairs,
        query_tokens=1,
        sequence_length=num_visible_pairs * 32,
    )
    assert row is not None
    assert row.topology == topology
    assert row.num_base_runs == num_runs
    assert row.num_base_pairs == len(visible_base_pair_ids)


def test_base_interval_zero_base_and_attention_work_proxy():
    _install_registry_stubs()
    mod = _load_module(
        "elastic_metadata_test_base_interval_work",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    assert (
        mod.compute_base_interval_coverage_row_stats(
            visible_base_pair_ids=(),
            num_visible_pairs=4,
            query_tokens=1,
            sequence_length=128,
        )
        is None
    )
    assert (
        mod.compute_causal_suffix_attention_work_proxy(
            query_tokens=1,
            sequence_length=100,
        )
        == 100
    )
    assert (
        mod.compute_causal_suffix_attention_work_proxy(
            query_tokens=4,
            sequence_length=20,
        )
        == 74
    )


def test_base_interval_batch_coverage_and_run_distribution(monkeypatch):
    monkeypatch.setenv("BASE_EXEC_DEBUG", "1")
    _install_registry_stubs()
    mod = _load_module(
        "elastic_metadata_test_base_interval_batch",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    mod.reset_base_interval_coverage_state_for_test()

    full_row = mod.compute_base_interval_coverage_row_stats(
        visible_base_pair_ids=(),
        num_visible_pairs=3,
        query_tokens=1,
        sequence_length=64,
    )
    fbf_row = mod.compute_base_interval_coverage_row_stats(
        visible_base_pair_ids=(1,),
        num_visible_pairs=3,
        query_tokens=1,
        sequence_length=64,
    )
    multi_island_row = mod.compute_base_interval_coverage_row_stats(
        visible_base_pair_ids=(0, 2),
        num_visible_pairs=4,
        query_tokens=2,
        sequence_length=96,
    )
    assert full_row is None
    assert fbf_row is not None
    assert multi_island_row is not None

    # A pure-FULL row is absent from the BASE-row list and does not disqualify
    # an otherwise all-single-interval mixed batch.
    mod.record_base_interval_coverage_batch(
        [fbf_row],
        single_interval_2d_attention_work_proxy=fbf_row.attention_work_proxy,
        single_interval_3d_attention_work_proxy=0,
    )
    mod.record_base_interval_coverage_batch(
        [fbf_row, multi_island_row],
        single_interval_2d_attention_work_proxy=0,
        single_interval_3d_attention_work_proxy=fbf_row.attention_work_proxy,
    )
    mod.record_base_interval_coverage_batch(
        [],
        single_interval_2d_attention_work_proxy=0,
        single_interval_3d_attention_work_proxy=0,
    )

    summary = mod.format_base_interval_coverage_summary()
    assert summary is not None
    assert summary.startswith("[ElasticKV][BaseIntervalCoverageSummary] ")
    fields = _parse_summary_fields(summary)
    assert fields["base_rows"] == "3"
    assert fields["single_interval_rows"] == "2"
    assert fields["fbf_rows"] == "2"
    assert fields["multi_island_rows"] == "1"
    assert fields["single_interval_row_ratio"] == "0.666667"
    assert fields["fbf_row_ratio"] == "0.666667"
    assert fields["base_attention_work_proxy"] == "319"
    assert fields["single_interval_attention_work_proxy"] == "128"
    assert fields["single_interval_2d_attention_work_proxy"] == "64"
    assert fields["single_interval_3d_attention_work_proxy"] == "64"
    assert fields["fbf_attention_work_proxy"] == "128"
    assert fields["multi_island_attention_work_proxy"] == "191"
    assert fields["single_interval_work_ratio"] == "0.401254"
    assert fields["single_interval_2d_work_ratio"] == "0.200627"
    assert fields["single_interval_3d_work_ratio"] == "0.200627"
    assert fields["fbf_work_ratio"] == "0.401254"
    assert fields["single_interval_2d_batches"] == "1"
    assert fields["single_interval_3d_batches"] == "1"
    assert fields["mixed_batches"] == "2"
    assert fields["all_single_interval_mixed_batches"] == "1"
    assert fields["mixed_batches_with_multi_island"] == "1"
    assert fields["all_single_interval_batch_ratio"] == "0.500000"
    assert fields["base_runs_1"] == "2"
    assert fields["base_runs_2"] == "1"
    assert fields["base_runs_3"] == "0"
    assert fields["base_runs_ge4"] == "0"
    assert fields["base_run_count_sum"] == "4"
    assert fields["max_base_runs"] == "2"
    assert fields["fbf_query_token_sum"] == "2"
    assert fields["fbf_visible_pair_sum"] == "6"
    assert fields["fbf_base_pair_sum"] == "2"
    assert fields["multi_island_query_token_sum"] == "2"

    drained = mod.drain_base_interval_coverage_summary()
    assert drained == summary
    reset_fields = _parse_summary_fields(
        mod.format_base_interval_coverage_summary()
    )
    assert reset_fields["base_rows"] == "0"
    assert reset_fields["mixed_batches"] == "0"


def test_base_interval_three_and_four_plus_run_buckets(monkeypatch):
    monkeypatch.setenv("BASE_EXEC_DEBUG", "1")
    _install_registry_stubs()
    mod = _load_module(
        "elastic_metadata_test_base_interval_run_buckets",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    mod.reset_base_interval_coverage_state_for_test()

    three_runs = mod.compute_base_interval_coverage_row_stats(
        visible_base_pair_ids=(0, 2, 4),
        num_visible_pairs=6,
        query_tokens=1,
        sequence_length=192,
    )
    four_runs = mod.compute_base_interval_coverage_row_stats(
        visible_base_pair_ids=(0, 2, 4, 6),
        num_visible_pairs=8,
        query_tokens=1,
        sequence_length=256,
    )
    assert three_runs is not None
    assert four_runs is not None
    mod.record_base_interval_coverage_batch(
        [three_runs, four_runs],
        single_interval_2d_attention_work_proxy=0,
        single_interval_3d_attention_work_proxy=0,
    )

    summary = mod.format_base_interval_coverage_summary()
    assert summary is not None
    fields = _parse_summary_fields(summary)
    assert fields["base_runs_1"] == "0"
    assert fields["base_runs_2"] == "0"
    assert fields["base_runs_3"] == "1"
    assert fields["base_runs_ge4"] == "1"
    assert fields["base_run_count_sum"] == "7"
    assert fields["max_base_runs"] == "4"
    assert fields["multi_island_rows"] == "2"


def test_base_exec_debug_cumulative_summary(monkeypatch):
    monkeypatch.setenv("BASE_EXEC_DEBUG", "1")
    mod = _load_module(
        "elastic_metadata_test_base_exec_cumulative",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    mod.reset_base_exec_debug_state_for_test()

    mod.record_base_exec_debug_step(
        active_rows=10,
        base_row_stats=[
            mod.compute_base_exec_debug_row_pattern_stats(
                num_logical_blocks=8,
                base_pair_ids_in_req=(0, 1),
            )
        ],
    )
    mod.record_base_exec_debug_step(
        active_rows=8,
        base_row_stats=[
            mod.compute_base_exec_debug_row_pattern_stats(
                num_logical_blocks=20,
                base_pair_ids_in_req=(5,),
            ),
            mod.compute_base_exec_debug_row_pattern_stats(
                num_logical_blocks=20,
                base_pair_ids_in_req=(0, 1, 2, 3, 4, 5),
            ),
        ],
    )
    mod.record_base_exec_debug_step(
        active_rows=7,
        base_row_stats=[],
    )

    summary = mod.format_base_exec_summary()
    assert summary is not None
    assert summary.startswith("[ElasticKV][BaseExecSummary] ")
    fields = _parse_summary_fields(summary)
    assert fields == {
        "base_ready_steps": "2",
        "base_ready_exec_rows_total": "3",
        "base_rows": "3",
        "visible_pairs_sum": "24",
        "base_pairs_sum": "9",
        "full_pairs_sum": "15",
        "base_ratio_row_mean": "0.400000",
        "base_ratio_pair_weighted": "0.375000",
        "full_pair_count_mean": "5.000000",
        "base_ratio_min": "0.100000",
        "base_ratio_max": "0.600000",
        "rows_ratio_le_1pct": "0",
        "rows_ratio_le_5pct": "0",
        "rows_ratio_le_10pct": "1",
        "rows_ratio_le_20pct": "1",
        "rows_ratio_ge_50pct": "2",
        "rows_in_base_ready_steps": "18",
        "full_rows_in_base_ready_steps": "15",
        "base_rows_in_base_ready_steps": "3",
        "full_row_ratio_step_mean": "0.825000",
        "full_row_ratio_weighted": "0.833333",
        "base_row_ratio_weighted": "0.166667",
        "zero_full_pair_rows": "0",
        "single_full_pair_rows": "0",
        "single_full_pair_tail_rows": "0",
        "single_full_pair_non_tail_rows": "0",
        "single_full_pair_tail_ratio": "0.000000",
        "full_pairs_all_tail_rows": "2",
        "full_pairs_all_tail_ratio": "0.666667",
        "tail_full_run_len_sum": "6",
        "tail_full_run_len_mean": "3.000000",
        "max_tail_full_run_len": "4",
        "rows_tail_full_run_len_le_1": "0",
        "rows_tail_full_run_len_le_2": "1",
        "rows_tail_full_run_len_le_4": "2",
        "rows_tail_full_run_len_gt_4": "0",
        "rows_full_pair_count_le_1": "0",
        "rows_full_pair_count_le_2": "1",
        "rows_full_pair_count_le_4": "2",
        "rows_full_pair_count_le_8": "2",
        "rows_full_pair_count_gt_8": "1",
    }

    drained = mod.drain_base_exec_summary()
    assert drained == summary
    reset_summary = mod.format_base_exec_summary()
    assert reset_summary is not None
    reset_fields = _parse_summary_fields(reset_summary)
    assert reset_fields["base_rows"] == "0"
    assert reset_fields["base_ready_steps"] == "0"


def test_base_exec_debug_full_row_ratio_examples(monkeypatch):
    monkeypatch.setenv("BASE_EXEC_DEBUG", "1")
    mod = _load_module(
        "elastic_metadata_test_base_exec_full_row_ratio_examples",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    mod.reset_base_exec_debug_state_for_test()

    mod.record_base_exec_debug_step(
        active_rows=10,
        base_row_stats=[
            mod.compute_base_exec_debug_row_pattern_stats(
                num_logical_blocks=8,
                base_pair_ids_in_req=(0,),
            ),
            mod.compute_base_exec_debug_row_pattern_stats(
                num_logical_blocks=8,
                base_pair_ids_in_req=(1,),
            ),
        ],
    )
    mod.record_base_exec_debug_step(
        active_rows=8,
        base_row_stats=[
            mod.compute_base_exec_debug_row_pattern_stats(
                num_logical_blocks=8,
                base_pair_ids_in_req=(0,),
            ),
            mod.compute_base_exec_debug_row_pattern_stats(
                num_logical_blocks=8,
                base_pair_ids_in_req=(1,),
            ),
            mod.compute_base_exec_debug_row_pattern_stats(
                num_logical_blocks=8,
                base_pair_ids_in_req=(2,),
            ),
            mod.compute_base_exec_debug_row_pattern_stats(
                num_logical_blocks=8,
                base_pair_ids_in_req=(3,),
            ),
        ],
    )

    summary = mod.format_base_exec_summary()
    assert summary is not None
    fields = _parse_summary_fields(summary)
    assert fields["base_ready_steps"] == "2"
    assert fields["base_ready_exec_rows_total"] == "6"
    assert fields["rows_in_base_ready_steps"] == "18"
    assert fields["full_rows_in_base_ready_steps"] == "12"
    assert fields["base_rows_in_base_ready_steps"] == "6"
    assert fields["full_row_ratio_step_mean"] == "0.650000"
    assert fields["full_row_ratio_weighted"] == "0.666667"
    assert fields["base_row_ratio_weighted"] == "0.333333"


def test_prefix_tail_exec_summary(monkeypatch):
    monkeypatch.setenv("BASE_EXEC_DEBUG", "1")
    mod = _load_module(
        "elastic_metadata_test_prefix_tail_summary",
        ROOT / "vllm/v1/attention/elastic_metadata.py",
    )
    mod.reset_prefix_tail_exec_state_for_test()

    mod.record_prefix_tail_exec_step(
        single_tail_candidate_rows=2,
        single_tail_path_rows=1,
        single_tail_fallback_rows=1,
        single_tail_split_not_aligned_rows=1,
        multi_tail_rows_fallback=3,
        all_base_rows_fallback=2,
        single_tail_path_row_stats=[
            mod.PrefixTailExecRowStats(
                num_visible_pairs=10,
                num_base_pairs=9,
                num_full_pairs=1,
            ),
        ],
    )

    summary = mod.format_prefix_tail_exec_summary()
    assert summary is not None
    assert summary.startswith("[ElasticKV][PrefixTailExecSummary] ")
    fields = _parse_summary_fields(summary)
    assert fields == {
        "single_tail_candidate_rows": "2",
        "single_tail_path_rows": "1",
        "single_tail_fallback_rows": "1",
        "single_tail_base_pairs_sum": "9",
        "single_tail_full_pairs_sum": "1",
        "single_tail_split_not_aligned_rows": "1",
        "multi_tail_rows_fallback": "3",
        "all_base_rows_fallback": "2",
        "prefix_tail_segmented_rows": "0",
        "prefix_tail_segmented_tail_pairs_sum": "0",
        "prefix_tail_segmented_tail_run_len_mean": "0.000000",
        "general_mixed_dense_rows": "0",
        "pair_mode_table_built_batches": "0",
        "pair_mode_table_skipped_batches": "0",
    }

    drained = mod.drain_prefix_tail_exec_summary()
    assert drained == summary


def test_base_reconstruct_bit_pattern_fp16_bf16():
    for dtype in (torch.float16, torch.bfloat16):
        raw = torch.randint(
            low=-(1 << 15),
            high=(1 << 15),
            size=(256,),
            dtype=torch.int16,
        )
        x = raw.view(dtype)
        reconstructed = _zero_low8_reference(x)
        expected = torch.empty_like(x)
        expected_bytes = expected.view(torch.uint8).reshape(-1, 2)
        expected_bytes[:, 0].zero_()
        expected_bytes[:, 1].copy_(_high_bytes(x))
        assert torch.equal(reconstructed.view(torch.uint8), expected.view(torch.uint8))


def test_elastic_triton_fast_path_dispatch(monkeypatch):
    monkeypatch.setenv("ELASTICKV_SINGLE_INTERVAL_FASTPATH_2D", "0")
    monkeypatch.setenv("ELASTICKV_SINGLE_INTERVAL_FASTPATH_3D", "0")
    _install_backend_stubs()
    module = _load_module(
        "vllm.v1.attention.backends.elastic_triton_attn_test",
        ROOT / "vllm/v1/attention/backends/elastic_triton_attn.py",
    )
    module.reset_elastic_triton_debug_counters()
    calls: list[str] = []
    module.native_unified_attention = lambda **kwargs: calls.append("native")
    module.elastic_unified_attention = lambda **kwargs: calls.append("elastic")

    impl = module.ElasticTritonAttentionImpl(
        num_heads=2,
        head_size=8,
        scale=1.0,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        kv_sharing_target_layer_name=1,
    )
    metadata = _make_metadata(module, batch_has_base=False, max_query_len=1)
    layer = types.SimpleNamespace(
        _k_scale=torch.ones((1,), dtype=torch.float32),
        _v_scale=torch.ones((1,), dtype=torch.float32),
        _q_scale_float=1.0,
    )
    query = torch.zeros((2, 2, 8), dtype=torch.float16)
    kv_cache = torch.zeros((4, 2, 4, 2, 8), dtype=torch.float16)
    output = torch.empty_like(query)

    impl.forward(layer, query, None, None, kv_cache, metadata, output=output)
    counters = module.get_elastic_triton_debug_counters()
    assert calls == ["native"]
    assert counters["elastic_triton_fast_path_calls"] == 1
    assert counters["elastic_triton_base_ready_calls"] == 0


def test_elastic_triton_base_path_dispatch_and_counters():
    _install_backend_stubs()
    module = _load_module(
        "vllm.v1.attention.backends.elastic_triton_attn_test_base",
        ROOT / "vllm/v1/attention/backends/elastic_triton_attn.py",
    )
    module.reset_elastic_triton_debug_counters()
    calls: list[str] = []
    module.native_unified_attention = lambda **kwargs: calls.append("native")
    module.elastic_unified_attention = lambda **kwargs: calls.append("elastic")

    impl = module.ElasticTritonAttentionImpl(
        num_heads=2,
        head_size=8,
        scale=1.0,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        kv_sharing_target_layer_name=1,
    )
    metadata = _make_metadata(module, batch_has_base=True, max_query_len=1)
    layer = types.SimpleNamespace(
        _k_scale=torch.ones((1,), dtype=torch.float32),
        _v_scale=torch.ones((1,), dtype=torch.float32),
        _q_scale_float=1.0,
    )
    query = torch.zeros((2, 2, 8), dtype=torch.float16)
    kv_cache = torch.zeros((4, 2, 4, 2, 8), dtype=torch.float16)
    output = torch.empty_like(query)

    impl.forward(layer, query, None, None, kv_cache, metadata, output=output)
    counters = module.get_elastic_triton_debug_counters()
    assert calls == ["elastic"]
    assert counters["elastic_triton_base_ready_calls"] == 1
    assert counters["elastic_triton_base_ready_tokens"] == 2
    assert counters["elastic_triton_base_ready_base_blocks"] == 2
    assert counters["elastic_triton_base_ready_native_blocks"] == 2


@pytest.mark.parametrize(
    ("gate_2d", "gate_3d"),
    [(True, True), (False, True), (True, False), (False, False)],
)
def test_elastic_triton_backend_forwards_independent_structured_gates(
    monkeypatch, gate_2d, gate_3d
):
    monkeypatch.setenv(
        "ELASTICKV_SINGLE_INTERVAL_FASTPATH_2D", "1" if gate_2d else "0"
    )
    monkeypatch.setenv(
        "ELASTICKV_SINGLE_INTERVAL_FASTPATH_3D", "1" if gate_3d else "0"
    )
    _install_backend_stubs()
    module = _load_module(
        "vllm.v1.attention.backends.elastic_triton_attn_test_structured_"
        f"{gate_2d}_{gate_3d}",
        ROOT / "vllm/v1/attention/backends/elastic_triton_attn.py",
    )
    calls = []
    module.elastic_unified_attention = lambda **kwargs: calls.append(kwargs)
    impl = module.ElasticTritonAttentionImpl(
        num_heads=2,
        head_size=8,
        scale=1.0,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        kv_sharing_target_layer_name=1,
    )
    metadata = _make_metadata(
        module,
        batch_has_base=True,
        max_query_len=2,
        structured=gate_2d or gate_3d,
        general_fallback_available=not (gate_2d and gate_3d),
    )
    layer = types.SimpleNamespace(
        _k_scale=torch.ones((1,), dtype=torch.float32),
        _v_scale=torch.ones((1,), dtype=torch.float32),
        _q_scale_float=1.0,
    )
    query = torch.zeros((2, 2, 8), dtype=torch.float16)
    kv_cache = torch.zeros((4, 2, 4, 2, 8), dtype=torch.float16)

    impl.forward(
        layer,
        query,
        None,
        None,
        kv_cache,
        metadata,
        output=torch.empty_like(query),
    )

    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["single_interval_structured_2d"] is gate_2d
    assert kwargs["single_interval_structured_3d"] is gate_3d
    assert (kwargs["pair_mode_table"] is None) is (gate_2d and gate_3d)
    assert (kwargs["has_base_seq"] is None) is (gate_2d and gate_3d)
    assert (kwargs["base_interval_begin"] is not None) is (gate_2d or gate_3d)
    assert (kwargs["base_interval_end"] is not None) is (gate_2d or gate_3d)


def test_elastic_triton_non_decode_base_path_dispatch():
    _install_backend_stubs()
    module = _load_module(
        "vllm.v1.attention.backends.elastic_triton_attn_test_prefill",
        ROOT / "vllm/v1/attention/backends/elastic_triton_attn.py",
    )
    module.reset_elastic_triton_debug_counters()
    calls: list[str] = []
    module.native_unified_attention = lambda **kwargs: calls.append("native")
    module.elastic_unified_attention = lambda **kwargs: calls.append("elastic")
    impl = module.ElasticTritonAttentionImpl(
        num_heads=2,
        head_size=8,
        scale=1.0,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        kv_sharing_target_layer_name=1,
    )
    metadata = _make_metadata(
        module,
        batch_has_base=True,
        max_query_len=2,
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
    )
    layer = types.SimpleNamespace(
        _k_scale=torch.ones((1,), dtype=torch.float32),
        _v_scale=torch.ones((1,), dtype=torch.float32),
        _q_scale_float=1.0,
    )
    query = torch.zeros((4, 2, 8), dtype=torch.float16)
    kv_cache = torch.zeros((4, 2, 4, 2, 8), dtype=torch.float16)
    output = torch.empty_like(query)

    impl.forward(layer, query, None, None, kv_cache, metadata, output=output)
    counters = module.get_elastic_triton_debug_counters()
    assert calls == ["elastic"]
    assert counters["base_ready_non_decode_batches"] == 1
    assert counters["base_ready_chunked_prefill_reqs"] == 2
    assert counters["base_ready_non_decode_kernel_calls"] == 1
    assert counters["elastic_triton_unsupported_prefill_with_base"] == 0


def test_elastic_triton_mixed_decode_prefill_base_path_dispatch():
    _install_backend_stubs()
    module = _load_module(
        "vllm.v1.attention.backends.elastic_triton_attn_test_mixed",
        ROOT / "vllm/v1/attention/backends/elastic_triton_attn.py",
    )
    module.reset_elastic_triton_debug_counters()
    calls: list[str] = []
    module.native_unified_attention = lambda **kwargs: calls.append("native")
    module.elastic_unified_attention = lambda **kwargs: calls.append("elastic")
    impl = module.ElasticTritonAttentionImpl(
        num_heads=2,
        head_size=8,
        scale=1.0,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        kv_sharing_target_layer_name=1,
    )
    metadata = _make_metadata(
        module,
        batch_has_base=True,
        max_query_len=2,
        query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
    )
    layer = types.SimpleNamespace(
        _k_scale=torch.ones((1,), dtype=torch.float32),
        _v_scale=torch.ones((1,), dtype=torch.float32),
        _q_scale_float=1.0,
    )
    query = torch.zeros((3, 2, 8), dtype=torch.float16)
    kv_cache = torch.zeros((4, 2, 4, 2, 8), dtype=torch.float16)
    output = torch.empty_like(query)

    impl.forward(layer, query, None, None, kv_cache, metadata, output=output)
    counters = module.get_elastic_triton_debug_counters()
    assert calls == ["elastic"]
    assert counters["base_ready_non_decode_batches"] == 1
    assert counters["base_ready_chunked_prefill_reqs"] == 1
    assert counters["base_ready_mixed_decode_prefill_batches"] == 1


def test_elastic_triton_non_decode_base_path_unsupported_reason_is_specific():
    _install_backend_stubs()
    module = _load_module(
        "vllm.v1.attention.backends.elastic_triton_attn_test_nondecode_unsupported",
        ROOT / "vllm/v1/attention/backends/elastic_triton_attn.py",
    )
    module.reset_elastic_triton_debug_counters()
    impl = module.ElasticTritonAttentionImpl(
        num_heads=2,
        head_size=8,
        scale=1.0,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        kv_sharing_target_layer_name=1,
        attn_type=module.AttentionType.ENCODER_DECODER,
    )
    metadata = _make_metadata(
        module,
        batch_has_base=True,
        max_query_len=2,
        query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
    )
    layer = types.SimpleNamespace(
        _k_scale=torch.ones((1,), dtype=torch.float32),
        _v_scale=torch.ones((1,), dtype=torch.float32),
        _q_scale_float=1.0,
    )
    query = torch.zeros((3, 2, 8), dtype=torch.float16)
    kv_cache = torch.zeros((4, 2, 4, 2, 8), dtype=torch.float16)
    output = torch.empty_like(query)

    with pytest.raises(NotImplementedError, match="decoder self-attention"):
        impl.forward(layer, query, None, None, kv_cache, metadata, output=output)
    counters = module.get_elastic_triton_debug_counters()
    assert counters["base_ready_non_decode_unsupported_cases"] == 1


class _CaptureKernelLaunch:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(**kwargs):
            self.calls.append((grid, kwargs))

        return launch


def _call_cpu_attention_dispatch(
    module,
    *,
    structured: bool,
    use_2d: bool = True,
    block_size: int = 16,
    fastpath_2d_enabled: bool = True,
    fastpath_3d_enabled: bool = True,
):
    batch = 2
    num_heads = 2
    head_size = 32
    q = torch.zeros((batch, num_heads, head_size), dtype=torch.float16)
    k = torch.zeros((8, block_size, num_heads, head_size), dtype=torch.float16)
    v = torch.zeros_like(k)
    pair_mode_table = torch.tensor([[0, 1], [0, 0]], dtype=torch.int32)
    has_base_seq = torch.tensor([True, False], dtype=torch.bool)
    structured_2d = structured and fastpath_2d_enabled
    structured_3d = structured and fastpath_3d_enabled
    general_metadata = not (structured_2d and structured_3d)
    module.elastic_unified_attention(
        q=q,
        k=k,
        v=v,
        out=torch.empty_like(q),
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
        max_seqlen_q=1,
        seqused_k=torch.tensor([64, 32], dtype=torch.int32),
        max_seqlen_k=64,
        softmax_scale=head_size**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=torch.tensor(
            [[0, 1, 6, 6], [2, 3, -1, -1]], dtype=torch.int32
        ),
        pair_mode_table=pair_mode_table if general_metadata else None,
        has_base_seq=has_base_seq if general_metadata else None,
        elastic_layout_kind=(
            torch.tensor([2, 0], dtype=torch.int32)
            if general_metadata
            else None
        ),
        elastic_base_prefix_pair_count=(
            torch.zeros(batch, dtype=torch.int32) if general_metadata else None
        ),
        prefix_tail_seq=(
            torch.zeros(batch, dtype=torch.bool) if general_metadata else None
        ),
        softcap=0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        seq_threshold_3D=1 if use_2d else 8,
        num_par_softmax_segments=2,
        softmax_segm_output=torch.empty(
            (batch, num_heads, 2, head_size), dtype=torch.float32
        ),
        softmax_segm_max=torch.empty((batch, num_heads, 2), dtype=torch.float32),
        softmax_segm_expsum=torch.empty(
            (batch, num_heads, 2), dtype=torch.float32
        ),
        output_scale=None,
        base_interval_begin=(
            torch.tensor([1, 0], dtype=torch.int32)
            if structured_2d or structured_3d
            else None
        ),
        base_interval_end=(
            torch.tensor([2, 0], dtype=torch.int32)
            if structured_2d or structured_3d
            else None
        ),
        single_interval_structured_2d=structured_2d,
        single_interval_structured_3d=structured_3d,
    )


def test_structured_dispatch_is_one_pure_2d_launch():
    _install_kernel_stubs()
    module = _load_module(
        "vllm.v1.attention.ops.elastic_triton_structured_dispatch_test",
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py",
    )
    structured_kernel = _CaptureKernelLaunch()
    general_kernel = _CaptureKernelLaunch()
    module.kernel_structured_attention_2d = structured_kernel
    module.kernel_unified_attention_2d = general_kernel

    _call_cpu_attention_dispatch(module, structured=True)

    assert len(structured_kernel.calls) == 1
    assert not general_kernel.calls
    launch_kwargs = structured_kernel.calls[0][1]
    assert "base_interval_begin_ptr" in launch_kwargs
    assert "base_interval_end_ptr" in launch_kwargs
    assert "pair_mode_table_ptr" not in launch_kwargs
    assert "has_base_seq_ptr" not in launch_kwargs
    assert "layout_kind_ptr" not in launch_kwargs


def test_structured_kernel_source_excludes_arbitrary_layout_machinery():
    source = (
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py"
    ).read_text()
    begin = source.index("def kernel_structured_attention_2d(")
    end = source.index("def kernel_unified_attention_2d(", begin)
    structured_source = source[begin:end]

    assert "pair_mode" not in structured_source
    assert "layout_kind" not in structured_source
    assert "has_base_seq" not in structured_source
    assert "prefix_tail" not in structured_source
    assert "_load_structured_full_tile" in structured_source
    assert "_load_structured_base_tile" in structured_source


def test_disabled_or_multi_island_batch_dispatches_exact_general_2d():
    _install_kernel_stubs()
    module = _load_module(
        "vllm.v1.attention.ops.elastic_triton_structured_disabled_test",
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py",
    )
    structured_kernel = _CaptureKernelLaunch()
    general_kernel = _CaptureKernelLaunch()
    module.kernel_structured_attention_2d = structured_kernel
    module.kernel_unified_attention_2d = general_kernel

    # This is the wrapper state produced both by feature-gate=0 and by a
    # topology classifier rejecting a multi-island row.
    _call_cpu_attention_dispatch(module, structured=False)

    assert not structured_kernel.calls
    assert len(general_kernel.calls) == 1
    assert "pair_mode_table_ptr" in general_kernel.calls[0][1]


def test_structured_3d_dispatch_is_one_pure_launch_plus_existing_reduction():
    _install_kernel_stubs()
    module = _load_module(
        "vllm.v1.attention.ops.elastic_triton_structured_3d_fallback_test",
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py",
    )
    structured_2d = _CaptureKernelLaunch()
    structured_3d = _CaptureKernelLaunch()
    general_3d = _CaptureKernelLaunch()
    reduction = _CaptureKernelLaunch()
    module.kernel_structured_attention_2d = structured_2d
    module.kernel_structured_attention_3d = structured_3d
    module.kernel_unified_attention_3d = general_3d
    module.reduce_segments = reduction

    _call_cpu_attention_dispatch(module, structured=True, use_2d=False)

    assert not structured_2d.calls
    assert len(structured_3d.calls) == 1
    assert not general_3d.calls
    assert len(reduction.calls) == 1
    launch_kwargs = structured_3d.calls[0][1]
    assert "base_interval_begin_ptr" in launch_kwargs
    assert "base_interval_end_ptr" in launch_kwargs
    assert "pair_mode_table_ptr" not in launch_kwargs
    assert "has_base_seq_ptr" not in launch_kwargs
    assert "layout_kind_ptr" not in launch_kwargs


def test_general_3d_fallback_is_unchanged():
    _install_kernel_stubs()
    module = _load_module(
        "vllm.v1.attention.ops.elastic_triton_general_3d_fallback_test",
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py",
    )
    structured_3d = _CaptureKernelLaunch()
    general_3d = _CaptureKernelLaunch()
    reduction = _CaptureKernelLaunch()
    module.kernel_structured_attention_3d = structured_3d
    module.kernel_unified_attention_3d = general_3d
    module.reduce_segments = reduction

    _call_cpu_attention_dispatch(module, structured=False, use_2d=False)

    assert not structured_3d.calls
    assert len(general_3d.calls) == 1
    assert len(reduction.calls) == 1
    assert "pair_mode_table_ptr" in general_3d.calls[0][1]


@pytest.mark.parametrize(
    (
        "fastpath_2d_enabled",
        "fastpath_3d_enabled",
        "use_2d",
        "expected_kernel",
    ),
    [
        (False, True, True, "general_2d"),
        (False, True, False, "structured_3d"),
        (True, False, True, "structured_2d"),
        (True, False, False, "general_3d"),
    ],
)
def test_structured_gates_only_control_their_own_dispatch(
    fastpath_2d_enabled,
    fastpath_3d_enabled,
    use_2d,
    expected_kernel,
):
    _install_kernel_stubs()
    module = _load_module(
        "vllm.v1.attention.ops.elastic_triton_independent_gate_"
        f"{fastpath_2d_enabled}_{fastpath_3d_enabled}_{use_2d}",
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py",
    )
    kernels = {
        "structured_2d": _CaptureKernelLaunch(),
        "general_2d": _CaptureKernelLaunch(),
        "structured_3d": _CaptureKernelLaunch(),
        "general_3d": _CaptureKernelLaunch(),
    }
    module.kernel_structured_attention_2d = kernels["structured_2d"]
    module.kernel_unified_attention_2d = kernels["general_2d"]
    module.kernel_structured_attention_3d = kernels["structured_3d"]
    module.kernel_unified_attention_3d = kernels["general_3d"]
    module.reduce_segments = _CaptureKernelLaunch()

    _call_cpu_attention_dispatch(
        module,
        structured=True,
        use_2d=use_2d,
        fastpath_2d_enabled=fastpath_2d_enabled,
        fastpath_3d_enabled=fastpath_3d_enabled,
    )

    assert len(kernels[expected_kernel].calls) == 1
    assert all(
        not kernel.calls
        for name, kernel in kernels.items()
        if name != expected_kernel
    )


def test_structured_3d_kernel_source_excludes_arbitrary_layout_machinery():
    source = (
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py"
    ).read_text()
    begin = source.index("def kernel_structured_attention_3d(")
    end = source.index("def kernel_unified_attention_2d(", begin)
    structured_source = source[begin:end]

    assert "pair_mode" not in structured_source
    assert "layout_kind" not in structured_source
    assert "has_base_seq" not in structured_source
    assert "prefix_tail" not in structured_source
    assert "NUM_SEGMENTS_PER_SEQ" in structured_source
    assert "_load_structured_full_tile" in structured_source
    assert "_load_structured_base_tile" in structured_source


def test_unaligned_future_block_shape_falls_back_to_general_2d():
    _install_kernel_stubs()
    module = _load_module(
        "vllm.v1.attention.ops.elastic_triton_structured_alignment_test",
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py",
    )
    structured_kernel = _CaptureKernelLaunch()
    general_kernel = _CaptureKernelLaunch()
    module.kernel_structured_attention_2d = structured_kernel
    module.kernel_unified_attention_2d = general_kernel

    _call_cpu_attention_dispatch(module, structured=False, block_size=64)

    assert not structured_kernel.calls
    assert len(general_kernel.calls) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    (
        "block_size",
        "intervals",
        "seq_lens",
        "query_lens",
        "structured",
        "use_2d",
    ),
    [
        # F*B*F*, FULL-only + FBF, and a single interior BASE pair with
        # different begin/end metadata in one structured decode batch.
        (16, ((2, 5), None, (1, 2)), (256, 128, 192), (1, 1, 1), True, True),
        # B*F*, F*B*, and ALL_BASE (both FULL regions empty).
        (16, ((0, 3), (2, 6), (0, 6)), (192, 192, 192), (1, 1, 1), True, True),
        # Chunked prefill: context ends inside BASE; later q-blocks reach the
        # FULL suffix. This exercises partial region visibility.
        (16, ((2, 5),), (192,), (48,), True, True),
        # TILE_SIZE == BLOCK_SIZE production specialization.
        (32, ((1, 3),), (256,), (1,), True, True),
        # Feature-gate=0 equivalent: eligible topology forced to general.
        (16, ((1, 3),), (192,), (1,), False, True),
        # Two BASE islands must remain on the current general path.
        (16, (((1, 3), (4, 6)),), (224,), (1,), False, True),
        # Production-like 16-segment decode. Collectively covers F*B*F*,
        # FULL-only, one interior pair (one segment contains F/B/F), B*F*,
        # F*B*, ALL_BASE, and segments that are pure FULL/pure BASE or cross
        # either fidelity boundary.
        (
            16,
            ((4, 100), None, (1, 2), (0, 3), (100, 256), (0, 256)),
            (8192, 8192, 8192, 8192, 8192, 8192),
            (1, 1, 1, 1, 1, 1),
            True,
            False,
        ),
        # 8193 tokens gives 33 tiles/segment (528 tokens). Segment 1 starts at
        # the second tile of BASE pair 16, exercising a non-pair-aligned
        # segment boundary without introducing per-lane fidelity selection.
        (16, ((16, 18),), (8193,), (1,), True, False),
        # Multi-island must remain exact current general 3D.
        (16, (((1, 3), (7, 9)),), (8192,), (1,), False, False),
        # Feature-gate=0 equivalent for an otherwise eligible 3D interval.
        (16, ((4, 100),), (8192,), (1,), False, False),
    ],
)
def test_structured_regions_match_high_precision_reference(
    block_size, intervals, seq_lens, query_lens, structured, use_2d
):
    _install_kernel_stubs()
    module = _load_module(
        "vllm.v1.attention.ops.elastic_triton_structured_gpu_"
        f"{block_size}_{len(intervals)}_{max(seq_lens)}_{structured}_{use_2d}",
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py",
    )

    device = "cuda"
    dtype = torch.float16
    num_reqs = len(intervals)
    num_heads = 2
    head_size = 32
    num_logical_blocks = tuple(
        (seq_len + block_size - 1) // block_size for seq_len in seq_lens
    )
    max_blocks = max(num_logical_blocks)

    def _base_pair_ids(interval):
        if interval is None:
            return ()
        if interval and isinstance(interval[0], tuple):
            return tuple(
                pair_id
                for begin, end in interval
                for pair_id in range(begin, end)
            )
        begin, end = interval
        return tuple(range(begin, end))

    total_base_pairs = sum(len(_base_pair_ids(interval)) for interval in intervals)
    total_blocks = num_reqs * max_blocks + total_base_pairs + 2

    packed_k = torch.randn(
        total_blocks,
        block_size,
        num_heads,
        head_size,
        device=device,
        dtype=dtype,
    )
    packed_v = torch.randn_like(packed_k)
    original_k = packed_k.clone()
    original_v = packed_v.clone()
    block_table = torch.full(
        (num_reqs, max_blocks), -1, device=device, dtype=torch.int32
    )
    pair_mode_table = torch.zeros(
        (num_reqs, (max_blocks + 1) // 2),
        device=device,
        dtype=torch.int32,
    )
    base_begin = torch.zeros(num_reqs, device=device, dtype=torch.int32)
    base_end = torch.zeros_like(base_begin)

    for req_idx, num_blocks in enumerate(num_logical_blocks):
        native_begin = req_idx * max_blocks
        block_table[req_idx, :num_blocks] = torch.arange(
            native_begin,
            native_begin + num_blocks,
            device=device,
            dtype=torch.int32,
        )

    next_container = num_reqs * max_blocks
    page_elems = block_size * num_heads * head_size
    packed_k_bytes = packed_k.view(torch.uint8).reshape(total_blocks, -1)
    packed_v_bytes = packed_v.view(torch.uint8).reshape(total_blocks, -1)
    for req_idx, interval in enumerate(intervals):
        if interval is None:
            continue
        base_pair_ids = _base_pair_ids(interval)
        if structured:
            base_begin[req_idx] = base_pair_ids[0]
            base_end[req_idx] = base_pair_ids[-1] + 1
        for pair_id in base_pair_ids:
            logical_a = pair_id * 2
            logical_b = logical_a + 1
            native_a = req_idx * max_blocks + logical_a
            native_b = req_idx * max_blocks + logical_b
            container = next_container
            next_container += 1
            packed_k_bytes[container, :page_elems] = _high_bytes(
                original_k[native_a]
            ).reshape(-1)
            packed_k_bytes[container, page_elems : 2 * page_elems] = (
                _high_bytes(original_k[native_b]).reshape(-1)
            )
            packed_v_bytes[container, :page_elems] = _high_bytes(
                original_v[native_a]
            ).reshape(-1)
            packed_v_bytes[container, page_elems : 2 * page_elems] = (
                _high_bytes(original_v[native_b]).reshape(-1)
            )
            block_table[req_idx, logical_a] = container
            block_table[req_idx, logical_b] = container
            pair_mode_table[req_idx, pair_id] = 1

    cu_seqlens_q = torch.tensor(
        [0, *list(torch.tensor(query_lens).cumsum(0).tolist())],
        device=device,
        dtype=torch.int32,
    )
    q = torch.randn(
        sum(query_lens), num_heads, head_size, device=device, dtype=dtype
    )
    out = torch.empty_like(q)
    has_base_seq = pair_mode_table.any(dim=1)
    num_segments = 2 if use_2d else 16
    module.elastic_unified_attention(
        q=q,
        k=packed_k,
        v=packed_v,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max(query_lens),
        seqused_k=torch.tensor(seq_lens, device=device, dtype=torch.int32),
        max_seqlen_k=max(seq_lens),
        softmax_scale=head_size**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        pair_mode_table=None if structured else pair_mode_table,
        has_base_seq=None if structured else has_base_seq,
        elastic_layout_kind=(
            None
            if structured
            else torch.full((num_reqs,), 2, device=device, dtype=torch.int32)
        ),
        elastic_base_prefix_pair_count=(
            None
            if structured
            else torch.zeros(num_reqs, device=device, dtype=torch.int32)
        ),
        prefix_tail_seq=(
            None
            if structured
            else torch.zeros(num_reqs, device=device, dtype=torch.bool)
        ),
        softcap=0.0,
        q_descale=None,
        k_descale=torch.ones(
            (num_reqs, num_heads), device=device, dtype=torch.float32
        ),
        v_descale=torch.ones(
            (num_reqs, num_heads), device=device, dtype=torch.float32
        ),
        seq_threshold_3D=0 if use_2d else num_reqs,
        num_par_softmax_segments=num_segments,
        softmax_segm_output=torch.empty(
            (sum(query_lens), num_heads, num_segments, head_size),
            device=device,
            dtype=torch.float32,
        ),
        softmax_segm_max=torch.empty(
            (sum(query_lens), num_heads, num_segments),
            device=device,
            dtype=torch.float32,
        ),
        softmax_segm_expsum=torch.empty(
            (sum(query_lens), num_heads, num_segments),
            device=device,
            dtype=torch.float32,
        ),
        output_scale=None,
        base_interval_begin=base_begin if structured else None,
        base_interval_end=base_end if structured else None,
        single_interval_structured_2d=structured,
        single_interval_structured_3d=structured,
    )

    ref = _batched_reference(
        q=q,
        packed_k=packed_k,
        packed_v=packed_v,
        block_table=block_table,
        pair_mode_table=pair_mode_table,
        cu_seqlens_q=cu_seqlens_q,
        seq_lens=torch.tensor(seq_lens, device=device, dtype=torch.int32),
        block_size=block_size,
    )
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_elastic_triton_kernel_mixed_native_base_matches_reference():
    _install_kernel_stubs()
    module = _load_module(
        "vllm.v1.attention.ops.elastic_triton_unified_attention_test",
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py",
    )

    device = "cuda"
    dtype = torch.float16
    batch = 2
    block_size = 16
    num_heads = 2
    head_size = 32
    total_blocks = 8

    q = torch.randn(batch, num_heads, head_size, device=device, dtype=dtype)
    original_k = torch.randn(
        total_blocks, block_size, num_heads, head_size, device=device, dtype=dtype
    )
    original_v = torch.randn_like(original_k)

    native_block_table = torch.tensor(
        [[0, 1, 2, 3], [3, 4, -1, -1]], device=device, dtype=torch.int32
    )
    block_table = torch.tensor(
        [[6, 6, 2, 3], [3, 4, -1, -1]], device=device, dtype=torch.int32
    )
    pair_mode_table = torch.tensor(
        [[1, 0], [0, 0]], device=device, dtype=torch.int32
    )
    has_base_seq = torch.tensor([True, False], device=device, dtype=torch.bool)
    seq_lens = torch.tensor([64, 32], device=device, dtype=torch.int32)
    packed_k = original_k.clone()
    packed_v = original_v.clone()

    page_elems = block_size * num_heads * head_size
    packed_k_bytes = packed_k.view(torch.uint8).reshape(total_blocks, -1)
    packed_v_bytes = packed_v.view(torch.uint8).reshape(total_blocks, -1)
    packed_k_bytes[6, :page_elems] = _high_bytes(original_k[0]).reshape(-1)
    packed_k_bytes[6, page_elems : 2 * page_elems] = _high_bytes(original_k[1]).reshape(-1)
    packed_v_bytes[6, :page_elems] = _high_bytes(original_v[0]).reshape(-1)
    packed_v_bytes[6, page_elems : 2 * page_elems] = _high_bytes(original_v[1]).reshape(-1)

    cu_seqlens_q = torch.arange(0, batch + 1, device=device, dtype=torch.int32)
    out = torch.empty_like(q)
    module.elastic_unified_attention(
        q=q,
        k=packed_k,
        v=packed_v,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=1,
        seqused_k=seq_lens,
        max_seqlen_k=int(seq_lens.max().item()),
        softmax_scale=head_size**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        pair_mode_table=pair_mode_table,
        has_base_seq=has_base_seq,
        elastic_layout_kind=torch.tensor(
            [2] + [0] * (batch - 1), device=device, dtype=torch.int32
        ),
        elastic_base_prefix_pair_count=torch.zeros(
            batch, device=device, dtype=torch.int32
        ),
        prefix_tail_seq=torch.zeros_like(has_base_seq),
        softcap=0.0,
        q_descale=None,
        k_descale=torch.ones((batch, num_heads), device=device, dtype=torch.float32),
        v_descale=torch.ones((batch, num_heads), device=device, dtype=torch.float32),
        seq_threshold_3D=1,
        num_par_softmax_segments=2,
        softmax_segm_output=torch.empty((batch, num_heads, 2, 32), device=device, dtype=torch.float32),
        softmax_segm_max=torch.empty((batch, num_heads, 2), device=device, dtype=torch.float32),
        softmax_segm_expsum=torch.empty((batch, num_heads, 2), device=device, dtype=torch.float32),
        alibi_slopes=None,
        output_scale=None,
        qq_bias=None,
        sinks=None,
        mm_prefix_range=None,
        use_alibi_sqrt=False,
    )

    ref = _dense_reference(
        q=q,
        original_k=original_k,
        original_v=original_v,
        native_block_table=native_block_table,
        block_table=block_table,
        pair_mode_table=pair_mode_table,
        seq_lens=seq_lens,
        block_size=block_size,
    )
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_elastic_triton_kernel_native_majority_mixed_2d_matches_reference():
    _install_kernel_stubs()
    module = _load_module(
        "vllm.v1.attention.ops.elastic_triton_unified_attention_test_native_majority",
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py",
    )

    device = "cuda"
    dtype = torch.float16
    batch = 5
    block_size = 16
    num_heads = 2
    head_size = 32
    total_blocks = 12

    q = torch.randn(batch, num_heads, head_size, device=device, dtype=dtype)
    original_k = torch.randn(
        total_blocks, block_size, num_heads, head_size, device=device, dtype=dtype
    )
    original_v = torch.randn_like(original_k)

    native_block_table = torch.tensor(
        [
            [0, 1, 2, -1],
            [3, 4, -1, -1],
            [5, 6, -1, -1],
            [7, 8, -1, -1],
            [9, 10, -1, -1],
        ],
        device=device,
        dtype=torch.int32,
    )
    block_table = torch.tensor(
        [
            [11, 11, 2, -1],
            [3, 4, -1, -1],
            [5, 6, -1, -1],
            [7, 8, -1, -1],
            [9, 10, -1, -1],
        ],
        device=device,
        dtype=torch.int32,
    )
    pair_mode_table = torch.tensor(
        [
            [1, 0],
            [0, 0],
            [0, 0],
            [0, 0],
            [0, 0],
        ],
        device=device,
        dtype=torch.int32,
    )
    has_base_seq = torch.tensor(
        [True, False, False, False, False], device=device, dtype=torch.bool
    )
    seq_lens = torch.tensor([48, 32, 32, 32, 32], device=device, dtype=torch.int32)
    packed_k = original_k.clone()
    packed_v = original_v.clone()

    page_elems = block_size * num_heads * head_size
    packed_k_bytes = packed_k.view(torch.uint8).reshape(total_blocks, -1)
    packed_v_bytes = packed_v.view(torch.uint8).reshape(total_blocks, -1)
    packed_k_bytes[11, :page_elems] = _high_bytes(original_k[0]).reshape(-1)
    packed_k_bytes[11, page_elems : 2 * page_elems] = _high_bytes(
        original_k[1]
    ).reshape(-1)
    packed_v_bytes[11, :page_elems] = _high_bytes(original_v[0]).reshape(-1)
    packed_v_bytes[11, page_elems : 2 * page_elems] = _high_bytes(
        original_v[1]
    ).reshape(-1)

    cu_seqlens_q = torch.arange(0, batch + 1, device=device, dtype=torch.int32)
    out = torch.empty_like(q)
    module.elastic_unified_attention(
        q=q,
        k=packed_k,
        v=packed_v,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=1,
        seqused_k=seq_lens,
        max_seqlen_k=int(seq_lens.max().item()),
        softmax_scale=head_size**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        pair_mode_table=pair_mode_table,
        has_base_seq=has_base_seq,
        elastic_layout_kind=torch.tensor(
            [2] + [0] * (batch - 1), device=device, dtype=torch.int32
        ),
        elastic_base_prefix_pair_count=torch.zeros(
            batch, device=device, dtype=torch.int32
        ),
        prefix_tail_seq=torch.zeros_like(has_base_seq),
        softcap=0.0,
        q_descale=None,
        k_descale=torch.ones((batch, num_heads), device=device, dtype=torch.float32),
        v_descale=torch.ones((batch, num_heads), device=device, dtype=torch.float32),
        seq_threshold_3D=1,
        num_par_softmax_segments=2,
        softmax_segm_output=torch.empty(
            (batch, num_heads, 2, 32), device=device, dtype=torch.float32
        ),
        softmax_segm_max=torch.empty(
            (batch, num_heads, 2), device=device, dtype=torch.float32
        ),
        softmax_segm_expsum=torch.empty(
            (batch, num_heads, 2), device=device, dtype=torch.float32
        ),
        alibi_slopes=None,
        output_scale=None,
        qq_bias=None,
        sinks=None,
        mm_prefix_range=None,
        use_alibi_sqrt=False,
    )

    ref = _dense_reference(
        q=q,
        original_k=original_k,
        original_v=original_v,
        native_block_table=native_block_table,
        block_table=block_table,
        pair_mode_table=pair_mode_table,
        seq_lens=seq_lens,
        block_size=block_size,
    )
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_elastic_triton_kernel_mixed_native_base_matches_reference_3d():
    _install_kernel_stubs()
    module = _load_module(
        "vllm.v1.attention.ops.elastic_triton_unified_attention_test_3d",
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py",
    )

    device = "cuda"
    dtype = torch.float16
    batch = 19
    block_size = 16
    num_heads = 2
    head_size = 32
    total_blocks = 8

    q = torch.randn(batch, num_heads, head_size, device=device, dtype=dtype)
    original_k = torch.randn(
        total_blocks, block_size, num_heads, head_size, device=device, dtype=dtype
    )
    original_v = torch.randn_like(original_k)

    native_block_table = torch.tensor(
        [[0, 1, 2, -1]] + [[3, 4, -1, -1]] * (batch - 1),
        device=device,
        dtype=torch.int32,
    )
    block_table = torch.tensor(
        [[6, 6, 2, -1]] + [[3, 4, -1, -1]] * (batch - 1),
        device=device,
        dtype=torch.int32,
    )
    pair_mode_table = torch.tensor(
        [[1, 0]] + [[0, 0]] * (batch - 1), device=device, dtype=torch.int32
    )
    has_base_seq = torch.tensor(
        [True] + [False] * (batch - 1), device=device, dtype=torch.bool
    )
    seq_lens = torch.tensor(
        [48] + [32] * (batch - 1), device=device, dtype=torch.int32
    )
    packed_k = original_k.clone()
    packed_v = original_v.clone()

    page_elems = block_size * num_heads * head_size
    packed_k_bytes = packed_k.view(torch.uint8).reshape(total_blocks, -1)
    packed_v_bytes = packed_v.view(torch.uint8).reshape(total_blocks, -1)
    packed_k_bytes[6, :page_elems] = _high_bytes(original_k[0]).reshape(-1)
    packed_k_bytes[6, page_elems : 2 * page_elems] = _high_bytes(
        original_k[1]
    ).reshape(-1)
    packed_v_bytes[6, :page_elems] = _high_bytes(original_v[0]).reshape(-1)
    packed_v_bytes[6, page_elems : 2 * page_elems] = _high_bytes(
        original_v[1]
    ).reshape(-1)

    cu_seqlens_q = torch.arange(0, batch + 1, device=device, dtype=torch.int32)
    out = torch.empty_like(q)

    class _Reject2DKernel:
        def __getitem__(self, _grid):
            pytest.fail("19-sequence decode unexpectedly dispatched to 2D")

    module.kernel_unified_attention_2d = _Reject2DKernel()
    module.elastic_unified_attention(
        q=q,
        k=packed_k,
        v=packed_v,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=1,
        seqused_k=seq_lens,
        max_seqlen_k=int(seq_lens.max().item()),
        softmax_scale=head_size**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        pair_mode_table=pair_mode_table,
        has_base_seq=has_base_seq,
        elastic_layout_kind=torch.tensor(
            [2] + [0] * (batch - 1), device=device, dtype=torch.int32
        ),
        elastic_base_prefix_pair_count=torch.zeros(
            batch, device=device, dtype=torch.int32
        ),
        prefix_tail_seq=torch.zeros_like(has_base_seq),
        softcap=0.0,
        q_descale=None,
        k_descale=torch.ones((batch, num_heads), device=device, dtype=torch.float32),
        v_descale=torch.ones((batch, num_heads), device=device, dtype=torch.float32),
        seq_threshold_3D=24,
        num_par_softmax_segments=16,
        softmax_segm_output=torch.empty(
            (batch, num_heads, 16, 32), device=device, dtype=torch.float32
        ),
        softmax_segm_max=torch.empty(
            (batch, num_heads, 16), device=device, dtype=torch.float32
        ),
        softmax_segm_expsum=torch.empty(
            (batch, num_heads, 16), device=device, dtype=torch.float32
        ),
        alibi_slopes=None,
        output_scale=None,
        qq_bias=None,
        sinks=None,
        mm_prefix_range=None,
        use_alibi_sqrt=False,
    )

    ref = _dense_reference(
        q=q,
        original_k=original_k,
        original_v=original_v,
        native_block_table=native_block_table,
        block_table=block_table,
        pair_mode_table=pair_mode_table,
        seq_lens=seq_lens,
        block_size=block_size,
    )
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_elastic_triton_kernel_non_decode_base_matches_reference():
    _install_kernel_stubs()
    module = _load_module(
        "vllm.v1.attention.ops.elastic_triton_unified_attention_test_nondecode",
        ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py",
    )

    device = "cuda"
    dtype = torch.float16
    batch = 2
    block_size = 16
    num_heads = 2
    head_size = 32
    total_blocks = 8

    # Mixed decode + chunked-prefill continuation:
    # req0 has q_len=2 with one historical BASE pair and one current FULL block.
    # req1 has q_len=1 and no BASE blocks.
    q = torch.randn(3, num_heads, head_size, device=device, dtype=dtype)
    packed_k = torch.randn(
        total_blocks, block_size, num_heads, head_size, device=device, dtype=dtype
    )
    packed_v = torch.randn_like(packed_k)
    original_k = packed_k.clone()
    original_v = packed_v.clone()

    block_table = torch.tensor(
        [[6, 6, 2, -1], [3, 4, -1, -1]], device=device, dtype=torch.int32
    )
    pair_mode_table = torch.tensor(
        [[1, 0], [0, 0]], device=device, dtype=torch.int32
    )
    has_base_seq = torch.tensor([True, False], device=device, dtype=torch.bool)
    seq_lens = torch.tensor([48, 32], device=device, dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 2, 3], device=device, dtype=torch.int32)

    page_elems = block_size * num_heads * head_size
    packed_k_bytes = packed_k.view(torch.uint8).reshape(total_blocks, -1)
    packed_v_bytes = packed_v.view(torch.uint8).reshape(total_blocks, -1)
    packed_k_bytes[6, :page_elems] = _high_bytes(original_k[0]).reshape(-1)
    packed_k_bytes[6, page_elems : 2 * page_elems] = _high_bytes(original_k[1]).reshape(-1)
    packed_v_bytes[6, :page_elems] = _high_bytes(original_v[0]).reshape(-1)
    packed_v_bytes[6, page_elems : 2 * page_elems] = _high_bytes(original_v[1]).reshape(-1)

    out = torch.empty_like(q)
    module.elastic_unified_attention(
        q=q,
        k=packed_k,
        v=packed_v,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=2,
        seqused_k=seq_lens,
        max_seqlen_k=int(seq_lens.max().item()),
        softmax_scale=head_size**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        pair_mode_table=pair_mode_table,
        has_base_seq=has_base_seq,
        elastic_layout_kind=torch.tensor(
            [2] + [0] * (batch - 1), device=device, dtype=torch.int32
        ),
        elastic_base_prefix_pair_count=torch.zeros(
            batch, device=device, dtype=torch.int32
        ),
        prefix_tail_seq=torch.zeros_like(has_base_seq),
        softcap=0.0,
        q_descale=None,
        k_descale=torch.ones((2, num_heads), device=device, dtype=torch.float32),
        v_descale=torch.ones((2, num_heads), device=device, dtype=torch.float32),
        seq_threshold_3D=4,
        num_par_softmax_segments=2,
        softmax_segm_output=torch.empty((4, num_heads, 2, 32), device=device, dtype=torch.float32),
        softmax_segm_max=torch.empty((4, num_heads, 2), device=device, dtype=torch.float32),
        softmax_segm_expsum=torch.empty((4, num_heads, 2), device=device, dtype=torch.float32),
        alibi_slopes=None,
        output_scale=None,
        qq_bias=None,
        sinks=None,
        mm_prefix_range=None,
        use_alibi_sqrt=False,
    )

    ref = _batched_reference(
        q=q,
        packed_k=packed_k,
        packed_v=packed_v,
        block_table=block_table,
        pair_mode_table=pair_mode_table,
        cu_seqlens_q=cu_seqlens_q,
        seq_lens=seq_lens,
        block_size=block_size,
    )
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


def test_compileall_target_files():
    import py_compile

    py_compile.compile(
        str(ROOT / "vllm/v1/attention/backends/elastic_triton_attn.py"),
        doraise=True,
    )
    py_compile.compile(
        str(ROOT / "vllm/v1/attention/ops/elastic_triton_unified_attention.py"),
        doraise=True,
    )
