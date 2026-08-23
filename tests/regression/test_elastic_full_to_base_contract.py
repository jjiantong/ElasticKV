# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Pre-fix regression anchors for the production FULL -> BASE contract.

These tests intentionally assert the consumer-visible physical contract. They
are expected to fail before the cross-layer owner enumeration and K/V packing
bugs are fixed.
"""

from __future__ import annotations

import contextlib
import os
import types
from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np
import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor
from vllm.v1.attention.backends.elastic_triton_attn import (
    ElasticTritonAttentionBackend,
    ElasticTritonAttentionImpl,
    ElasticTritonAttentionMetadata,
)
from vllm.v1.attention.elastic_metadata import (
    BASE,
    LAYOUT_PREFIX_BASE_TAIL_FULL,
    NATIVE_FULL,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
)
from vllm.v1.worker.elastic_transition_engine import (
    ElasticTransitionEngine,
    ElasticTransitionTaskType,
)
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.kv_connector_model_runner_mixin import (
    KVConnectorModelRunnerMixin,
)
from vllm.v1.worker.utils import AttentionGroup


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)

BLOCKS = 4
BLOCK_SIZE = 16
NUM_KV_HEADS = 8
HEAD_DIM = 128
DTYPE = torch.float16
DEVICE = torch.device("cuda:0")


@dataclass
class _ProductionCacheHarness:
    runner: GPUModelRunner
    kv_caches: dict[str, torch.Tensor]
    physical_owner_names: list[str]
    backing: torch.Tensor


@contextlib.contextmanager
def _production_cache(
    *,
    num_physical_layers: int,
    exact_alias_for_layer0: bool = False,
    num_blocks: int = BLOCKS,
) -> Iterator[_ProductionCacheHarness]:
    spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_DIM,
        dtype=DTYPE,
    )
    physical_owner_names = [f"layer{i}" for i in range(num_physical_layers)]
    cache_tensors: list[KVCacheTensor] = []
    semantic_names: list[str] = []
    for layer_idx, owner_name in enumerate(physical_owner_names):
        shared_by = [owner_name]
        if layer_idx == 0 and exact_alias_for_layer0:
            shared_by.append(f"{owner_name}_alias")
        cache_tensors.append(
            KVCacheTensor(
                size=num_blocks * spec.page_size_bytes,
                shared_by=shared_by,
            )
        )
        semantic_names.extend(shared_by)

    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=cache_tensors,
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=semantic_names,
                kv_cache_spec=spec,
            )
        ],
    )
    attention_group = AttentionGroup(
        backend=ElasticTritonAttentionBackend,
        layer_names=semantic_names,
        kv_cache_spec=spec,
        kv_cache_group_id=0,
    )
    kv_caches, backing, _ = (
        KVConnectorModelRunnerMixin.allocate_uniform_kv_caches(
            kv_cache_config,
            [[attention_group]],
            "auto",
            DEVICE,
            [BLOCK_SIZE],
        )
    )

    # Lock the test fixture to the production blocks-first allocation rather
    # than a convenient layer-major test-only tensor.
    assert backing.shape == (
        num_blocks,
        num_physical_layers,
        2,
        BLOCK_SIZE,
        NUM_KV_HEADS,
        HEAD_DIM,
    )
    expected_layer_stride = (
        num_physical_layers * 2 * BLOCK_SIZE * NUM_KV_HEADS * HEAD_DIM,
        BLOCK_SIZE * NUM_KV_HEADS * HEAD_DIM,
        NUM_KV_HEADS * HEAD_DIM,
        HEAD_DIM,
        1,
    )
    for owner_name in physical_owner_names:
        owner = kv_caches[owner_name]
        assert owner.shape == (
            num_blocks,
            2,
            BLOCK_SIZE,
            NUM_KV_HEADS,
            HEAD_DIM,
        )
        assert owner.stride() == expected_layer_stride

    runner = object.__new__(GPUModelRunner)
    runner.elastic_kv_caches_dict = kv_caches
    runner.elastic_transition_engine = ElasticTransitionEngine(device=DEVICE)
    runner.attn_groups = [[attention_group]]
    runner._initialize_elastic_transition_registry(kv_cache_config)
    runner._last_kv_use_event = None
    runner._last_kv_use_event_recorded = False
    try:
        yield _ProductionCacheHarness(
            runner=runner,
            kv_caches=kv_caches,
            physical_owner_names=physical_owner_names,
            backing=backing,
        )
    finally:
        runner.elastic_transition_engine.shutdown()


def _signed_int16_bits(high_byte: int, low_byte: int) -> int:
    raw = ((high_byte & 0xFF) << 8) | (low_byte & 0xFF)
    return raw if raw < (1 << 15) else raw - (1 << 16)


def _fill_sentinels(
    harness: _ProductionCacheHarness,
) -> dict[str, torch.Tensor]:
    originals: dict[str, torch.Tensor] = {}
    for layer_idx, owner_name in enumerate(harness.physical_owner_names):
        owner = harness.kv_caches[owner_name]
        for kind_idx, (block_idx, kv_idx) in enumerate(
            ((0, 0), (0, 1), (1, 0), (1, 1))
        ):
            high_byte = layer_idx * 4 + kind_idx + 1
            low_byte = 0xA1 + kind_idx
            owner[block_idx, kv_idx].view(torch.int16).fill_(
                _signed_int16_bits(high_byte, low_byte)
            )
        originals[owner_name] = owner.clone()
    return originals


def _high_bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.uint8).reshape(-1, 2)[:, 1]


def _expected_base_container(
    original: torch.Tensor,
    *,
    kv_idx: int,
    block_a: int = 0,
    block_b: int = 1,
) -> torch.Tensor:
    return torch.cat(
        (
            _high_bytes(original[block_a, kv_idx]),
            _high_bytes(original[block_b, kv_idx]),
        )
    )


def _assert_owner_contract(
    owner: torch.Tensor,
    original: torch.Tensor,
    *,
    context: str,
    block_a: int = 0,
    block_b: int = 1,
) -> None:
    actual_k = owner[block_a, 0].view(torch.uint8).reshape(-1)
    actual_v = owner[block_a, 1].view(torch.uint8).reshape(-1)
    expected_k = _expected_base_container(
        original,
        kv_idx=0,
        block_a=block_a,
        block_b=block_b,
    )
    expected_v = _expected_base_container(
        original,
        kv_idx=1,
        block_a=block_a,
        block_b=block_b,
    )
    assert torch.equal(actual_k, expected_k), (
        f"{context}: K container violates K_A_hi || K_B_hi"
    )
    assert torch.equal(actual_v, expected_v), (
        f"{context}: V container violates V_A_hi || V_B_hi"
    )


@pytest.mark.parametrize("num_physical_layers", [2, 32])
def test_production_hotpath_transitions_every_physical_layer_owner(
    num_physical_layers: int,
) -> None:
    """Bug 1 anchor: every blocks-first layer owner must be touched."""

    with _production_cache(num_physical_layers=num_physical_layers) as harness:
        originals = _fill_sentinels(harness)
        metrics = harness.runner.hotpath_demote_native_full_pairs_to_base_sync(
            [0], [1]
        )
        assert metrics.success is True
        assert metrics.demoted_pairs == 1

        untouched_owners = []
        for owner_name in harness.physical_owner_names:
            actual_a = harness.kv_caches[owner_name][0].view(torch.uint8)
            original_a = originals[owner_name][0].view(torch.uint8)
            if torch.equal(actual_a, original_a):
                untouched_owners.append(owner_name)
        assert not untouched_owners, (
            "FULL -> BASE skipped physical layer owners: "
            f"{untouched_owners}"
        )


def test_production_hotpath_packs_k_and_v_as_independent_containers() -> None:
    """Bug 2 anchor: the producer must match the unbind(1) consumer layout."""

    with _production_cache(num_physical_layers=1) as harness:
        originals = _fill_sentinels(harness)
        metrics = harness.runner.hotpath_demote_native_full_pairs_to_base_sync(
            [0], [1]
        )
        assert metrics.success is True
        _assert_owner_contract(
            harness.kv_caches["layer0"],
            originals["layer0"],
            context="layer0",
        )


def test_exact_shared_by_alias_is_transitioned_exactly_once() -> None:
    """Future fixes must retain dedup for a real exact shared_by alias."""

    with _production_cache(
        num_physical_layers=1,
        exact_alias_for_layer0=True,
    ) as harness:
        owner = harness.kv_caches["layer0"]
        alias = harness.kv_caches["layer0_alias"]
        assert alias is owner
        assert alias.data_ptr() == owner.data_ptr()
        assert alias.storage_offset() == owner.storage_offset()
        assert alias.shape == owner.shape
        assert alias.stride() == owner.stride()

        registry = harness.runner._get_elastic_transition_registry()
        assert len(registry.physical_owners) == 1
        assert registry.physical_owners[0] is owner
        assert len(registry.hotpath_groups) == 1
        assert registry.hotpath_groups[0].num_layers == 1

        originals = _fill_sentinels(harness)
        metrics = harness.runner.hotpath_demote_native_full_pairs_to_base_sync(
            [0], [1]
        )
        assert metrics.success is True
        _assert_owner_contract(
            owner,
            originals["layer0"],
            context="exact shared_by owner",
        )


def test_fused_hotpath_keeps_simultaneous_pairs_isolated() -> None:
    """The fused pair axis must not cross-wire independent A/B pairs."""

    with _production_cache(num_physical_layers=2) as harness:
        originals: dict[str, torch.Tensor] = {}
        for layer_idx, owner_name in enumerate(harness.physical_owner_names):
            owner = harness.kv_caches[owner_name]
            for block_idx in range(BLOCKS):
                for kv_idx in range(2):
                    sentinel_idx = layer_idx * BLOCKS * 2 + block_idx * 2 + kv_idx
                    owner[block_idx, kv_idx].view(torch.int16).fill_(
                        _signed_int16_bits(
                            high_byte=sentinel_idx + 1,
                            low_byte=0x80 + sentinel_idx,
                        )
                    )
            originals[owner_name] = owner.clone()

        metrics = harness.runner.hotpath_demote_native_full_pairs_to_base_sync(
            [0, 2], [1, 3]
        )
        assert metrics.success is True
        assert metrics.demoted_pairs == 2

        for owner_name in harness.physical_owner_names:
            owner = harness.kv_caches[owner_name]
            original = originals[owner_name]
            for pair_idx, (block_a, block_b) in enumerate(((0, 1), (2, 3))):
                _assert_owner_contract(
                    owner,
                    original,
                    context=f"{owner_name} pair{pair_idx}",
                    block_a=block_a,
                    block_b=block_b,
                )


def test_hotpath_waits_for_work_queued_after_cached_kv_event() -> None:
    """The transition must follow the complete model-stream queue."""

    with _production_cache(num_physical_layers=2) as harness:
        # Warm the persistent ID buffers and both Triton modules so compilation
        # cannot hide the ordering race exercised below.
        warmup_metrics = (
            harness.runner.hotpath_demote_native_full_pairs_to_base_sync(
                [2], [3]
            )
        )
        assert warmup_metrics.success is True
        torch.cuda.synchronize(DEVICE)

        for owner_name in harness.physical_owner_names:
            harness.kv_caches[owner_name][:2].zero_()
        torch.cuda.synchronize(DEVICE)

        # This models production: the cached event was recorded after forward,
        # then more asynchronous work was queued on the same CUDA stream before
        # the synchronous demotion RPC arrived.
        cached_kv_event = torch.cuda.Event()
        cached_kv_event.record(torch.cuda.current_stream(DEVICE))
        cached_kv_event.synchronize()
        torch.cuda._sleep(200_000_000)

        expected_high_bytes: dict[str, list[tuple[int, int]]] = {}
        for layer_idx, owner_name in enumerate(harness.physical_owner_names):
            owner = harness.kv_caches[owner_name]
            layer_expected: list[tuple[int, int]] = []
            for kv_idx in range(2):
                high_a = 0x20 + layer_idx * 4 + kv_idx
                high_b = 0x60 + layer_idx * 4 + kv_idx
                owner[0, kv_idx].view(torch.int16).fill_(
                    _signed_int16_bits(high_a, 0xA0 + kv_idx)
                )
                owner[1, kv_idx].view(torch.int16).fill_(
                    _signed_int16_bits(high_b, 0xB0 + kv_idx)
                )
                layer_expected.append((high_a, high_b))
            expected_high_bytes[owner_name] = layer_expected

        registry = harness.runner._get_elastic_transition_registry()
        engine = harness.runner.elastic_transition_engine
        metrics = engine.demote_native_full_pairs_to_base_inplace_sync(
            transition_groups=registry.hotpath_groups,
            pair_gpu_block_id1=[0],
            pair_gpu_block_id2=[1],
            last_kv_use_event=cached_kv_event,
        )
        assert metrics.success is True
        torch.cuda.synchronize(DEVICE)

        for owner_name in harness.physical_owner_names:
            owner = harness.kv_caches[owner_name]
            component_elements = owner[0, 0].numel()
            for kv_idx, (high_a, high_b) in enumerate(
                expected_high_bytes[owner_name]
            ):
                expected = torch.cat(
                    (
                        torch.full(
                            (component_elements,),
                            high_a,
                            dtype=torch.uint8,
                            device=DEVICE,
                        ),
                        torch.full(
                            (component_elements,),
                            high_b,
                            dtype=torch.uint8,
                            device=DEVICE,
                        ),
                    )
                )
                actual = owner[0, kv_idx].view(torch.uint8).reshape(-1)
                assert torch.equal(actual, expected), (
                    f"{owner_name} K/V component {kv_idx} transitioned before "
                    "work queued after the cached KV event"
                )


@pytest.mark.skipif(
    os.environ.get("ELASTICKV_RUN_LARGE_GPU_REGRESSION") != "1",
    reason="requires a 2.25 GiB production-stride allocation",
)
def test_production_hotpath_large_physical_block_ids_are_byte_exact() -> None:
    """Cover the maximum batch immediately beyond signed 32-bit offsets."""

    # A 32-layer Llama cache has a 2 MiB cross-layer physical-block stride.
    # Block 1024 therefore starts at byte offset 2**31, where multiplying an
    # int32 block ID by the stride wraps and produces an invalid GPU address.
    block_ids_a = list(range(1024, 1088))
    block_ids_b = list(range(1088, 1152))
    block_a = block_ids_a[-1]
    block_b = block_ids_b[-1]
    with _production_cache(
        num_physical_layers=32,
        num_blocks=block_b + 1,
    ) as harness:
        group = harness.runner._get_elastic_transition_registry().hotpath_groups[0]
        assert group.block_stride_bytes == 2 * 1024 * 1024
        assert block_ids_a[0] * group.block_stride_bytes == 2**31
        originals: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for layer_idx, owner_name in enumerate(harness.physical_owner_names):
            owner = harness.kv_caches[owner_name]
            for kv_idx in range(2):
                owner[block_a, kv_idx].view(torch.int16).fill_(
                    _signed_int16_bits(
                        high_byte=0x20 + layer_idx * 2 + kv_idx,
                        low_byte=0x60 + kv_idx,
                    )
                )
                owner[block_b, kv_idx].view(torch.int16).fill_(
                    _signed_int16_bits(
                        high_byte=0x80 + layer_idx * 2 + kv_idx,
                        low_byte=0xA0 + kv_idx,
                    )
                )
            originals[owner_name] = (
                owner[block_a].clone(),
                owner[block_b].clone(),
            )

        metrics = harness.runner.hotpath_demote_native_full_pairs_to_base_sync(
            block_ids_a, block_ids_b
        )
        assert metrics.success is True
        assert metrics.demoted_pairs == len(block_ids_a)

        for owner_name in harness.physical_owner_names:
            owner = harness.kv_caches[owner_name]
            original_a, original_b = originals[owner_name]
            original = torch.stack((original_a, original_b))
            actual_k = owner[block_a, 0].view(torch.uint8).reshape(-1)
            actual_v = owner[block_a, 1].view(torch.uint8).reshape(-1)
            assert torch.equal(
                actual_k,
                _expected_base_container(original, kv_idx=0),
            ), f"{owner_name}: large-ID K packing mismatch"
            assert torch.equal(
                actual_v,
                _expected_base_container(original, kv_idx=1),
            ), f"{owner_name}: large-ID V packing mismatch"


def test_non_hotpath_tensor_groups_round_trip_layers_and_kv_components() -> None:
    """Production K/V groups must materialize each component without cross-wire."""

    with _production_cache(num_physical_layers=2) as harness:
        originals = _fill_sentinels(harness)
        prepare_groups = harness.runner._build_elastic_transition_tensor_groups(
            task_type=ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
            pair_gpu_block_id1=0,
            pair_gpu_block_id2=1,
        )
        assert len(prepare_groups) == 2 * len(harness.physical_owner_names)

        for layer_idx, owner_name in enumerate(harness.physical_owner_names):
            owner = harness.kv_caches[owner_name]
            for kv_idx in range(2):
                group = prepare_groups[layer_idx * 2 + kv_idx]
                assert group[0].data_ptr() == owner[0, kv_idx].data_ptr()
                assert group[1].data_ptr() == owner[1, kv_idx].data_ptr()

        harness.runner.elastic_transition_engine._run_gpu_prepare(
            tuple(prepare_groups)
        )
        for owner_name in harness.physical_owner_names:
            _assert_owner_contract(
                harness.kv_caches[owner_name],
                originals[owner_name],
                context=f"{owner_name} non-hotpath prepare",
            )

        restore_groups = harness.runner._build_elastic_transition_tensor_groups(
            task_type=ElasticTransitionTaskType.GPU_ELASTIC_TO_NATIVE,
            pair_gpu_block_id1=0,
            pair_gpu_block_id2=1,
        )
        assert len(restore_groups) == len(prepare_groups)
        harness.runner.elastic_transition_engine._run_gpu_restore(
            tuple(restore_groups)
        )

        for owner_name in harness.physical_owner_names:
            actual = harness.kv_caches[owner_name]
            original = originals[owner_name]
            assert torch.equal(
                actual[:2].view(torch.uint8),
                original[:2].view(torch.uint8),
            ), f"{owner_name}: prepare/materialize round-trip changed FULL bytes"


def _truncate_low8(tensor: torch.Tensor) -> torch.Tensor:
    bits = tensor.view(torch.int16).to(torch.int32)
    return (bits & 0xFF00).to(torch.int16).view(tensor.dtype)


def _dense_gqa_reference(
    query: torch.Tensor,
    original: torch.Tensor,
) -> torch.Tensor:
    q_len, num_query_heads, head_dim = query.shape
    queries_per_kv = num_query_heads // NUM_KV_HEADS
    k_seq = torch.cat(
        (
            _truncate_low8(original[0, 0]),
            _truncate_low8(original[1, 0]),
            original[2, 0],
        ),
        dim=0,
    ).repeat_interleave(queries_per_kv, dim=1)
    v_seq = torch.cat(
        (
            _truncate_low8(original[0, 1]),
            _truncate_low8(original[1, 1]),
            original[2, 1],
        ),
        dim=0,
    ).repeat_interleave(queries_per_kv, dim=1)

    seq_len = 3 * BLOCK_SIZE
    context_len = seq_len - q_len
    output = torch.empty_like(query)
    for query_idx in range(q_len):
        visible_tokens = context_len + query_idx + 1
        scores = torch.einsum(
            "hd,thd->ht",
            query[query_idx].float() * (head_dim**-0.5),
            k_seq[:visible_tokens].float(),
        )
        probabilities = torch.softmax(scores, dim=-1)
        output[query_idx] = torch.einsum(
            "ht,thd->hd",
            probabilities,
            v_seq[:visible_tokens].float(),
        ).to(query.dtype)
    return output


def _make_attention_metadata(
    *,
    query_len: int,
    seq_threshold_3d: int,
    structured: bool = False,
) -> ElasticTritonAttentionMetadata:
    return ElasticTritonAttentionMetadata(
        num_actual_tokens=query_len,
        max_query_len=query_len,
        query_start_loc=torch.tensor(
            [0, query_len], device=DEVICE, dtype=torch.int32
        ),
        max_seq_len=3 * BLOCK_SIZE,
        seq_lens=torch.tensor(
            [3 * BLOCK_SIZE], device=DEVICE, dtype=torch.int32
        ),
        block_table=torch.tensor([[0, 0, 2]], device=DEVICE, dtype=torch.int32),
        slot_mapping=torch.full(
            (query_len,), -1, device=DEVICE, dtype=torch.int64
        ),
        pair_mode_table=(
            None
            if structured
            else torch.tensor(
                [[BASE, NATIVE_FULL]], device=DEVICE, dtype=torch.int32
            )
        ),
        has_base_seq=(
            None
            if structured
            else torch.tensor([True], device=DEVICE, dtype=torch.bool)
        ),
        elastic_layout_kind=(
            None
            if structured
            else torch.tensor(
                [LAYOUT_PREFIX_BASE_TAIL_FULL], device=DEVICE, dtype=torch.int32
            )
        ),
        elastic_base_prefix_pair_count=(
            None
            if structured
            else torch.tensor([1], device=DEVICE, dtype=torch.int32)
        ),
        prefix_tail_seq=(
            None
            if structured
            else torch.tensor([True], device=DEVICE, dtype=torch.bool)
        ),
        elastic_base_interval_begin=(
            torch.tensor([0], device=DEVICE, dtype=torch.int32)
            if structured
            else None
        ),
        elastic_base_interval_end=(
            torch.tensor([1], device=DEVICE, dtype=torch.int32)
            if structured
            else None
        ),
        elastic_single_interval_structured=structured,
        batch_has_base=True,
        seq_threshold_3D=seq_threshold_3d,
        num_par_softmax_segments=16,
        softmax_segm_output=torch.empty(
            (query_len, 32, 16, HEAD_DIM), device=DEVICE, dtype=torch.float32
        ),
        softmax_segm_max=torch.empty(
            (query_len, 32, 16), device=DEVICE, dtype=torch.float32
        ),
        softmax_segm_expsum=torch.empty(
            (query_len, 32, 16), device=DEVICE, dtype=torch.float32
        ),
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
        scheduler_metadata=None,
        prefix_scheduler_metadata=None,
        mm_prefix_range=None,
    )


def _make_full_attention_metadata() -> ElasticTritonAttentionMetadata:
    return replace(
        _make_attention_metadata(query_len=1, seq_threshold_3d=0),
        block_table=torch.tensor(
            [[0, 1, 2]], device=DEVICE, dtype=torch.int32
        ),
        pair_mode_table=None,
        has_base_seq=None,
        elastic_layout_kind=None,
        elastic_base_prefix_pair_count=None,
        prefix_tail_seq=None,
        batch_has_base=False,
    )


class _FidelityGateDispatcher:
    def __init__(self) -> None:
        self.disable_full_calls: list[bool] = []

    def dispatch(
        self,
        *,
        num_tokens: int,
        uniform_decode: bool,
        has_lora: bool,
        disable_full: bool,
    ) -> tuple[CUDAGraphMode, BatchDescriptor]:
        self.disable_full_calls.append(disable_full)
        if disable_full:
            return CUDAGraphMode.PIECEWISE, BatchDescriptor(num_tokens)
        return CUDAGraphMode.FULL, BatchDescriptor(
            num_tokens=num_tokens,
            num_reqs=num_tokens,
            uniform=uniform_decode,
            has_lora=has_lora,
        )


def _configure_fidelity_gate_probe(
    runner: GPUModelRunner,
) -> _FidelityGateDispatcher:
    dispatcher = _FidelityGateDispatcher()
    parallel_config = types.SimpleNamespace(
        tensor_parallel_size=1,
        data_parallel_size=1,
    )
    runner.uniform_decode_query_len = 1
    runner.model_config = types.SimpleNamespace(is_encoder_decoder=False)
    runner.input_batch = types.SimpleNamespace(lora_id_to_lora_request={})
    runner.cudagraph_dispatcher = dispatcher
    runner.parallel_config = parallel_config
    runner.compilation_config = types.SimpleNamespace(
        pass_config=types.SimpleNamespace(enable_sp=False),
    )
    runner.vllm_config = types.SimpleNamespace(
        observability_config=types.SimpleNamespace(cudagraph_metrics=False),
        parallel_config=parallel_config,
    )
    runner._pad_for_sequence_parallelism = lambda num_tokens: num_tokens
    return dispatcher


def _determine_test_execution_mode(
    runner: GPUModelRunner, *, batch_has_base: bool
) -> CUDAGraphMode:
    mode, _, _, _, _ = runner._determine_batch_execution_and_padding(
        num_tokens=1,
        num_reqs=1,
        num_scheduled_tokens_np=np.array([1], dtype=np.int32),
        max_num_scheduled_tokens=1,
        use_cascade_attn=False,
        batch_has_base=batch_has_base,
    )
    return mode


def test_same_shape_full_cudagraph_is_gated_after_pair_demotion() -> None:
    """A mixed batch must not replay a previously captured FULL graph."""

    with _production_cache(num_physical_layers=1) as harness:
        cache = harness.kv_caches["layer0"]
        torch.manual_seed(20260814)
        cache[0, 0].normal_(mean=0.0, std=0.15)
        cache[0, 1].normal_(mean=1.0, std=0.05)
        cache[1, 0].normal_(mean=-1.0, std=0.05)
        cache[1, 1].normal_(mean=2.0, std=0.05)
        cache[2, 0].normal_(mean=0.25, std=0.15)
        cache[2, 1].normal_(mean=-0.5, std=0.05)
        original = cache.clone()

        query = (
            torch.randn((1, 32, HEAD_DIM), device=DEVICE, dtype=DTYPE) * 0.2
        )
        full_metadata = _make_full_attention_metadata()
        mixed_metadata = _make_attention_metadata(
            query_len=1,
            seq_threshold_3d=0,
        )
        implementation = ElasticTritonAttentionImpl(
            num_heads=32,
            head_size=HEAD_DIM,
            scale=HEAD_DIM**-0.5,
            num_kv_heads=NUM_KV_HEADS,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            kv_sharing_target_layer_name=0,
        )
        layer = types.SimpleNamespace(
            _k_scale=torch.ones((1,), device=DEVICE, dtype=torch.float32),
            _v_scale=torch.ones((1,), device=DEVICE, dtype=torch.float32),
            _q_scale_float=1.0,
        )

        def run_attention(
            metadata: ElasticTritonAttentionMetadata,
            output: torch.Tensor,
        ) -> None:
            implementation.forward(
                layer,
                query,
                None,
                None,
                cache,
                metadata,
                output=output,
            )

        # Warm the native kernel before capture, then capture the exact
        # all-FULL attention path at the shape used after demotion.
        full_reference = torch.empty_like(query)
        capture_output = torch.empty_like(query)
        capture_stream = torch.cuda.Stream(device=DEVICE)
        capture_stream.wait_stream(torch.cuda.current_stream(DEVICE))
        with torch.cuda.stream(capture_stream):
            run_attention(full_metadata, full_reference)
        torch.cuda.current_stream(DEVICE).wait_stream(capture_stream)
        torch.cuda.synchronize(DEVICE)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            run_attention(full_metadata, capture_output)
        torch.cuda.current_stream(DEVICE).wait_stream(capture_stream)
        graph.replay()
        torch.cuda.synchronize(DEVICE)
        torch.testing.assert_close(
            capture_output,
            full_reference,
            atol=3e-2,
            rtol=3e-2,
        )

        metrics = harness.runner.hotpath_demote_native_full_pairs_to_base_sync(
            [0], [1]
        )
        assert metrics.success is True

        # The transition is complete and mixed metadata no longer owns B. A
        # poison write therefore models legal allocator reuse without a UAF.
        cache[1].fill_(float("nan"))
        torch.cuda.synchronize(DEVICE)

        mixed_reference = torch.empty_like(query)
        run_attention(mixed_metadata, mixed_reference)
        expected = _dense_gqa_reference(query, original)
        torch.cuda.synchronize(DEVICE)
        torch.testing.assert_close(
            mixed_reference,
            expected,
            atol=3e-2,
            rtol=3e-2,
        )

        # This is the pre-fix replay: the captured native table still reads B,
        # so poisoning makes the representation mismatch deterministic.
        graph.replay()
        torch.cuda.synchronize(DEVICE)
        assert not torch.allclose(
            capture_output,
            mixed_reference,
            atol=3e-2,
            rtol=3e-2,
            equal_nan=True,
        )

        dispatcher = _configure_fidelity_gate_probe(harness.runner)
        assert (
            _determine_test_execution_mode(
                harness.runner,
                batch_has_base=False,
            )
            == CUDAGraphMode.FULL
        )
        assert dispatcher.disable_full_calls[-1] is False

        mixed_mode = _determine_test_execution_mode(
            harness.runner,
            batch_has_base=True,
        )
        assert mixed_mode != CUDAGraphMode.FULL
        assert dispatcher.disable_full_calls[-1] is True

        graph_mode_output = torch.empty_like(query)
        if mixed_mode == CUDAGraphMode.FULL:
            graph.replay()
            graph_mode_output.copy_(capture_output)
        else:
            # Attention is a splitting op in PIECEWISE mode, so it executes
            # here and reevaluates the Elastic fidelity branch.
            run_attention(mixed_metadata, graph_mode_output)
        torch.cuda.synchronize(DEVICE)
        torch.testing.assert_close(
            graph_mode_output,
            mixed_reference,
            atol=3e-2,
            rtol=3e-2,
        )


@pytest.mark.parametrize(
    ("path", "query_len", "seq_threshold_3d", "structured"),
    (
        ("structured_2d_decode", 1, 0, True),
        ("structured_3d_decode", 1, 1, True),
        ("general_2d_decode", 1, 0, False),
        ("general_3d_decode", 1, 1, False),
        ("chunked_prefill", 2, 1, False),
    ),
)
def test_production_transition_then_elastic_attention_matches_reference(
    path: str,
    query_len: int,
    seq_threshold_3d: int,
    structured: bool,
) -> None:
    """Cross-boundary anchor: production transition feeds attention.forward."""

    with _production_cache(num_physical_layers=1) as harness:
        cache = harness.kv_caches["layer0"]
        torch.manual_seed(20260811)
        cache[0, 0].normal_(mean=0.0, std=0.15)
        cache[0, 1].normal_(mean=1.0, std=0.05)
        cache[1, 0].normal_(mean=-1.0, std=0.05)
        cache[1, 1].normal_(mean=2.0, std=0.05)
        cache[2, 0].normal_(mean=0.25, std=0.15)
        cache[2, 1].normal_(mean=-0.5, std=0.05)
        original = cache.clone()

        metrics = harness.runner.hotpath_demote_native_full_pairs_to_base_sync(
            [0], [1]
        )
        assert metrics.success is True
        cache[1].fill_(float("nan"))

        query = (
            torch.randn(
                (query_len, 32, HEAD_DIM),
                device=DEVICE,
                dtype=DTYPE,
            )
            * 0.2
        )
        metadata = _make_attention_metadata(
            query_len=query_len,
            seq_threshold_3d=seq_threshold_3d,
            structured=structured,
        )
        implementation = ElasticTritonAttentionImpl(
            num_heads=32,
            head_size=HEAD_DIM,
            scale=HEAD_DIM**-0.5,
            num_kv_heads=NUM_KV_HEADS,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            kv_sharing_target_layer_name=0,
        )
        layer = types.SimpleNamespace(
            _k_scale=torch.ones((1,), device=DEVICE, dtype=torch.float32),
            _v_scale=torch.ones((1,), device=DEVICE, dtype=torch.float32),
            _q_scale_float=1.0,
        )
        actual = torch.empty_like(query)
        implementation.forward(
            layer,
            query,
            None,
            None,
            cache,
            metadata,
            output=actual,
        )
        expected = _dense_gqa_reference(query, original)
        torch.testing.assert_close(
            actual,
            expected,
            atol=3e-2,
            rtol=3e-2,
        )
