# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import importlib.util
import pathlib
import sys
import time
import types

import torch


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _make_full_tensor(
    num_elements: int, dtype: torch.dtype, device: torch.device | str
) -> torch.Tensor:
    raw = torch.randint(
        low=-(1 << 15),
        high=(1 << 15),
        size=(num_elements,),
        dtype=torch.int16,
        device=device,
    ).contiguous()
    return raw.view(dtype)


def _assert_bitwise_equal(lhs: torch.Tensor, rhs: torch.Tensor) -> None:
    assert lhs.dtype == rhs.dtype
    assert torch.equal(lhs.view(torch.uint8), rhs.view(torch.uint8))


def _roundtrip_pair(
    transition_mod,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
) -> None:
    full_a = _make_full_tensor(256, dtype, device)
    full_b = _make_full_tensor(256, dtype, device)
    container_bytes = full_a.numel() * full_a.element_size()
    base = torch.empty(container_bytes, dtype=torch.uint8, device=device)
    refine = torch.empty(container_bytes, dtype=torch.uint8, device=device)
    out_a = torch.empty_like(full_a)
    out_b = torch.empty_like(full_b)

    transition_mod.pack_native_pair_to_elastic(full_a, full_b, base, refine)
    transition_mod.materialize_elastic_pair_to_native(base, refine, out_a, out_b, dtype)
    _assert_bitwise_equal(full_a, out_a)
    _assert_bitwise_equal(full_b, out_b)


def _inplace_alias_roundtrip_pair(
    transition_mod,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
) -> None:
    original_a = _make_full_tensor(256, dtype, device)
    original_b = _make_full_tensor(256, dtype, device)

    full_a = original_a.clone()
    full_b = original_b.clone()
    base_container = full_a.view(torch.uint8)
    refine_container = full_b.view(torch.uint8)

    transition_mod.pack_native_pair_to_elastic(
        full_a, full_b, base_container, refine_container
    )
    out_full_a = base_container.view(dtype)
    out_full_b = refine_container.view(dtype)
    transition_mod.materialize_elastic_pair_to_native(
        base_container, refine_container, out_full_a, out_full_b, dtype
    )
    _assert_bitwise_equal(original_a, out_full_a)
    _assert_bitwise_equal(original_b, out_full_b)


def _real_cpu_backing_group_roundtrip(transition_mod, *, dtype: torch.dtype) -> None:
    cpu_backing = _make_full_tensor(4 * 2 * 16 * 8 * 128, dtype, "cpu").reshape(
        4, 2, 16, 8, 128
    )
    original_a = cpu_backing[0].clone()
    original_b = cpu_backing[1].clone()
    source_a, source_b, out_base, out_refine = (
        transition_mod.build_inplace_cpu_native_to_elastic_group(
            cpu_backing[0], cpu_backing[1]
        )
    )

    assert source_a.is_contiguous()
    assert source_b.is_contiguous()
    assert out_base.dtype == torch.uint8
    assert out_refine.dtype == torch.uint8

    transition_mod.cpu_pack_native_pair_to_elastic(
        source_a, source_b, out_base, out_refine
    )
    restored_a = torch.empty_like(original_a)
    restored_b = torch.empty_like(original_b)
    transition_mod.materialize_elastic_pair_to_native(
        out_base, out_refine, restored_a, restored_b, dtype
    )
    _assert_bitwise_equal(restored_a, original_a)
    _assert_bitwise_equal(restored_b, original_b)


def _poll_until_completion(engine, timeout_s: float = 5.0):
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        completions = engine.poll_completions()
        if completions:
            return completions
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for ElasticTransition completion")


def _expect_raises(fn, expected_substring: str) -> None:
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        assert expected_substring in str(exc), str(exc)
        return
    raise AssertionError(f"Expected error containing: {expected_substring}")


def _manual_cpu_task_roundtrip(transition_mod, *, dtype: torch.dtype) -> None:
    with torch.inference_mode():
        cpu_backing = _make_full_tensor(4 * 2 * 16 * 8 * 128, dtype, "cpu").reshape(
            4, 2, 16, 8, 128
        )
        original_a = cpu_backing[0].clone()
        original_b = cpu_backing[1].clone()
        tensor_group = transition_mod.build_inplace_cpu_native_to_elastic_group(
            cpu_backing[0], cpu_backing[1]
        )

    engine = transition_mod.ElasticTransitionEngine(device="cpu")
    task_id = engine.submit_task(
        request_id="req-cpu",
        pair_id=11,
        task_type=transition_mod.ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC,
        tensor_groups=[tensor_group],
        pair_cpu_block_id1=31,
        pair_cpu_block_id2=32,
    )
    assert task_id > 0
    completions = _poll_until_completion(engine)
    assert len(completions) == 1
    completion = completions[0]
    assert completion.success is True
    assert (
        completion.task_type
        == transition_mod.ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC
    )
    assert engine.metrics.elastic_transition_tasks_submitted >= 1
    assert engine.metrics.elastic_transition_tasks_completed >= 1
    assert engine.pending_prepare_count() == 0
    engine.shutdown()

    _, _, out_base, out_refine = tensor_group
    restored_a = torch.empty_like(original_a)
    restored_b = torch.empty_like(original_b)
    transition_mod.materialize_elastic_pair_to_native(
        out_base, out_refine, restored_a, restored_b, dtype
    )
    _assert_bitwise_equal(restored_a, original_a)
    _assert_bitwise_equal(restored_b, original_b)


def _hotpath_native_full_to_base_inplace_gpu_test(transition_mod) -> None:
    if not torch.cuda.is_available() or not getattr(transition_mod, "HAS_TRITON", False):
        print("elastic_transition_gpu_tests_skipped")
        return

    engine = transition_mod.ElasticTransitionEngine(
        device=torch.device("cuda", torch.cuda.current_device())
    )
    try:
        block_tensor = _make_full_tensor(4 * 256, torch.float16, "cuda").reshape(4, 256)
        original = block_tensor.clone()
        metrics = engine.demote_native_full_pairs_to_base_inplace_sync(
            block_tensors=[block_tensor],
            pair_gpu_block_id1=[0, 2],
            pair_gpu_block_id2=[1, 3],
        )
        assert metrics.success is True
        assert metrics.demoted_pairs == 2
        block_bytes = block_tensor[0].numel() * block_tensor[0].element_size()
        half_bytes = block_bytes // 2
        for a_block_id, b_block_id in ((0, 1), (2, 3)):
            demoted_bytes = block_tensor[a_block_id].view(torch.uint8)
            original_a_bytes = original[a_block_id].view(torch.uint8)
            original_b_bytes = original[b_block_id].view(torch.uint8)
            assert torch.equal(
                demoted_bytes[:half_bytes],
                original_a_bytes[1::2],
            )
            assert torch.equal(
                demoted_bytes[half_bytes:],
                original_b_bytes[1::2],
            )
    finally:
        engine.shutdown()


def _hotpath_layout_analysis_tests(transition_mod) -> None:
    engine = transition_mod.ElasticTransitionEngine(device="cpu")
    try:
        base = _make_full_tensor(4 * 4 * 8, torch.float16, "cpu").reshape(4, 4, 8)
        outer_noncontig_inner_contig = base[:, :3, :]
        layout = engine._analyze_hotpath_block_tensor_layout(
            outer_noncontig_inner_contig
        )
        assert not isinstance(layout, transition_mod.ElasticHotpathDemotionMetrics)
        assert layout.tensor_is_contiguous is False
        assert layout.block_inner_contiguous is True
        assert layout.block_stride_elems == outer_noncontig_inner_contig.stride(0)
        assert layout.block_numel == outer_noncontig_inner_contig[0].numel()
        assert layout.byte_blocks.untyped_storage().data_ptr() == (
            outer_noncontig_inner_contig.untyped_storage().data_ptr()
        )

        inner_noncontig = base.transpose(1, 2)
        failure = engine._analyze_hotpath_block_tensor_layout(inner_noncontig)
        assert isinstance(failure, transition_mod.ElasticHotpathDemotionMetrics)
        assert failure.success is False
        assert failure.demoted_pairs == 0
        assert failure.hotpath_demotion_kernel_launch_and_sync_time_ms == 0.0
    finally:
        engine.shutdown()


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    platform_utils = types.ModuleType("vllm.utils.platform_utils")
    platform_utils.is_pin_memory_available = lambda: False
    sys.modules["vllm.utils.platform_utils"] = platform_utils
    triton_utils = types.ModuleType("vllm.triton_utils")
    try:
        import triton
        import triton.language as tl
    except ModuleNotFoundError:
        triton_utils.HAS_TRITON = False
        triton_utils.tl = None
        triton_utils.triton = None
    else:
        triton_utils.HAS_TRITON = True
        triton_utils.tl = tl
        triton_utils.triton = triton
    sys.modules["vllm.triton_utils"] = triton_utils
    block_mod = _load_module(
        "elastic_block_state_transition_stub",
        repo_root / "vllm/v1/core/elastic_block_state.py",
    )
    transition_mod = _load_module(
        "elastic_transition_engine_stub_mod",
        repo_root / "vllm/v1/worker/elastic_transition_engine.py",
    )

    transition_source = (
        repo_root / "vllm/v1/worker/elastic_transition_engine.py"
    ).read_text()
    assert "torch.cuda.synchronize" not in transition_source
    assert "submit_cpu_native_to_elastic_intents" not in transition_source
    assert "ELASTICKV_BACKUP_DEBUG" not in transition_source
    assert "BACKUP_STORE_DEBUG" not in transition_source

    _roundtrip_pair(transition_mod, dtype=torch.float16, device="cpu")
    _roundtrip_pair(transition_mod, dtype=torch.bfloat16, device="cpu")
    _inplace_alias_roundtrip_pair(transition_mod, dtype=torch.float16, device="cpu")
    _inplace_alias_roundtrip_pair(transition_mod, dtype=torch.bfloat16, device="cpu")
    _real_cpu_backing_group_roundtrip(transition_mod, dtype=torch.float16)
    _real_cpu_backing_group_roundtrip(transition_mod, dtype=torch.bfloat16)
    _manual_cpu_task_roundtrip(transition_mod, dtype=torch.float16)
    _manual_cpu_task_roundtrip(transition_mod, dtype=torch.bfloat16)
    _hotpath_layout_analysis_tests(transition_mod)

    float32_a = torch.randn(32, dtype=torch.float32)
    float32_b = torch.randn(32, dtype=torch.float32)
    base = torch.empty(128, dtype=torch.uint8)
    refine = torch.empty(128, dtype=torch.uint8)
    _expect_raises(
        lambda: transition_mod.pack_native_pair_to_elastic(
            float32_a, float32_b, base, refine
        ),
        "raw 16-bit dtype",
    )

    non_contiguous_a = torch.randn(8, 8, dtype=torch.float16).transpose(0, 1)
    non_contiguous_b = torch.randn(8, 8, dtype=torch.float16).transpose(0, 1)
    nc_bytes = non_contiguous_a.numel() * non_contiguous_a.element_size()
    _expect_raises(
        lambda: transition_mod.pack_native_pair_to_elastic(
            non_contiguous_a,
            non_contiguous_b,
            torch.empty(nc_bytes, dtype=torch.uint8),
            torch.empty(nc_bytes, dtype=torch.uint8),
        ),
        "contiguous",
    )

    if torch.cuda.is_available():
        _roundtrip_pair(transition_mod, dtype=torch.float16, device="cuda")
        _roundtrip_pair(transition_mod, dtype=torch.bfloat16, device="cuda")
        _inplace_alias_roundtrip_pair(
            transition_mod, dtype=torch.float16, device="cuda"
        )
        _inplace_alias_roundtrip_pair(
            transition_mod, dtype=torch.bfloat16, device="cuda"
        )

        gpu_engine = transition_mod.ElasticTransitionEngine(device="cuda")
        gpu_full_a = _make_full_tensor(4096, torch.float16, "cuda")
        gpu_full_b = _make_full_tensor(4096, torch.float16, "cuda")
        gpu_container_bytes = gpu_full_a.numel() * gpu_full_a.element_size()
        gpu_base = torch.empty(gpu_container_bytes, dtype=torch.uint8, device="cuda")
        gpu_refine = torch.empty(gpu_container_bytes, dtype=torch.uint8, device="cuda")
        task_id = gpu_engine.submit_task(
            request_id="req-gpu",
            pair_id=12,
            task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
            tensor_groups=[(gpu_full_a, gpu_full_b, gpu_base, gpu_refine)],
            pair_gpu_block_id1=41,
            pair_gpu_block_id2=42,
        )
        assert task_id > 0
        gpu_completions = _poll_until_completion(gpu_engine)
        assert len(gpu_completions) == 1
        assert gpu_completions[0].success is True
        assert gpu_engine.pending_prepare_count() == 0
        gpu_engine.shutdown()
        _hotpath_native_full_to_base_inplace_gpu_test(transition_mod)
    else:
        print("elastic_transition_gpu_tests_skipped")

    table = block_mod.LogicalBlockStateTable()
    table.register_native_block("req-1", 0, 101)
    table.register_native_block("req-1", 1, 102)
    table.register_native_block("req-2", 0, 201)

    pair = table.get_pair_by_request_pair_id_in_req("req-1", 0)
    incomplete_pair = table.get_pair_by_request_pair_id_in_req("req-2", 0)
    assert pair is not None
    assert incomplete_pair is not None

    _expect_raises(
        lambda: table.mark_transition_submitted(
            incomplete_pair.pair_id,
            transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
        ),
        "incomplete pair",
    )

    table.mark_transition_submitted(
        pair.pair_id,
        transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
    )
    gpu_prepare_success = transition_mod.ElasticTransitionCompletedEvent(
        request_id="req-1",
        pair_id=pair.pair_id,
        task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
        success=True,
    )
    assert table.apply_transition_completion(gpu_prepare_success) == "applied"
    assert pair.representation == block_mod.ElasticBlockRepresentation.ELASTIC_FULL

    assert (
        table.mark_cpu_full_backup_completed(
            request_id="req-1",
            block_id_in_req=0,
            native_block_id=101,
            cpu_block_id=701,
            cpu_block_sub_index=0,
        )
        == "applied"
    )
    assert (
        table.mark_cpu_full_backup_completed(
            request_id="req-1",
            block_id_in_req=1,
            native_block_id=102,
            cpu_block_id=702,
            cpu_block_sub_index=0,
        )
        == "applied"
    )
    assert pair.cpu_representation == block_mod.ElasticBlockRepresentation.NATIVE_FULL
    assert table._get_pair_cpu_block_sub_index(pair.pair_id, 0) == 0
    assert table._get_pair_cpu_block_sub_index(pair.pair_id, 1) == 0
    assert not hasattr(table, "cpu_native_to_elastic_candidate_pair_ids")

    table.mark_transition_submitted(
        pair.pair_id,
        transition_mod.ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC,
    )
    cpu_completion = transition_mod.ElasticTransitionCompletedEvent(
        request_id="req-1",
        pair_id=pair.pair_id,
        task_type=transition_mod.ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC,
        success=True,
    )
    assert table.apply_transition_completion(cpu_completion) == "applied"
    assert pair.cpu_representation == block_mod.ElasticBlockRepresentation.NATIVE_FULL
    assert table._get_pair_cpu_block_sub_index(pair.pair_id, 0) == 0
    assert table._get_pair_cpu_block_sub_index(pair.pair_id, 1) == 0

    table.check_invariants()

    scheduler_source = (repo_root / "vllm/v1/core/sched/scheduler.py").read_text()
    manager_source = (repo_root / "vllm/v1/core/kv_cache_manager.py").read_text()
    worker_v1_source = (repo_root / "vllm/v1/worker/gpu_model_runner.py").read_text()
    worker_v2_source = (repo_root / "vllm/v1/worker/gpu/model_runner.py").read_text()
    cpu_gpu_source = (repo_root / "vllm/v1/kv_offload/worker/cpu_gpu.py").read_text()
    cpu_offload_source = (repo_root / "vllm/v1/kv_offload/cpu.py").read_text()
    connector_source = (
        repo_root / "vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py"
    ).read_text()
    aggregator_source = (
        repo_root / "vllm/distributed/kv_transfer/kv_connector/utils.py"
    ).read_text()

    assert "apply_elastic_transition_events" in scheduler_source
    assert "emit_cpu_native_to_elastic_intents" not in scheduler_source
    assert "def emit_cpu_native_to_elastic_intents" not in manager_source
    assert "BACKUP_STORE_DEBUG" in manager_source
    assert "ELASTICKV_BACKUP_DEBUG" not in manager_source
    assert "[ElasticKV][BackupStoreDebug]" in manager_source
    assert "[ElasticKV][BackupStoreDebug][control]" not in manager_source
    assert "_attach_transition_feedback" in worker_v1_source
    assert "_attach_transition_feedback" in worker_v2_source
    assert "_submit_elastic_transition_tasks" in worker_v1_source
    assert "_submit_elastic_transition_tasks" in worker_v2_source
    assert "hotpath_demote_native_full_pairs_to_base_sync" in worker_v1_source
    assert "hotpath_demote_native_full_pairs_to_base_sync" in worker_v2_source
    assert "submit_cpu_native_to_elastic_intents" not in worker_v1_source
    assert "submit_cpu_native_to_elastic_intents" not in worker_v2_source
    assert "build_cpu_native_to_elastic_tensor_groups" not in cpu_gpu_source
    assert "build_cpu_native_to_elastic_tensor_groups" not in cpu_offload_source
    assert "build_cpu_native_to_elastic_tensor_groups" not in connector_source
    assert "elastic_transition_completed_events" in aggregator_source

    print("elastic_transition_engine_stub_ok")


if __name__ == "__main__":
    main()
