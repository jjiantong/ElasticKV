# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import time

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
    transition_mod.materialize_elastic_pair_to_native(
        base,
        refine,
        out_a,
        out_b,
        dtype,
    )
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
    original_a_bytes = original_a.view(torch.uint8).clone()
    original_b_bytes = original_b.view(torch.uint8).clone()

    full_a = original_a.clone()
    full_b = original_b.clone()
    base_container = full_a.view(torch.uint8)
    refine_container = full_b.view(torch.uint8)

    transition_mod.pack_native_pair_to_elastic(
        full_a,
        full_b,
        base_container,
        refine_container,
    )

    out_full_a = base_container.view(dtype)
    out_full_b = refine_container.view(dtype)
    transition_mod.materialize_elastic_pair_to_native(
        base_container,
        refine_container,
        out_full_a,
        out_full_b,
        dtype,
    )

    assert torch.equal(out_full_a.view(torch.uint8), original_a_bytes)
    assert torch.equal(out_full_b.view(torch.uint8), original_b_bytes)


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
    assert source_a.untyped_storage().data_ptr() != out_base.untyped_storage().data_ptr()
    assert source_b.untyped_storage().data_ptr() != out_refine.untyped_storage().data_ptr()

    transition_mod.cpu_pack_native_pair_to_elastic(
        source_a,
        source_b,
        out_base,
        out_refine,
    )
    restored_a = torch.empty_like(original_a)
    restored_b = torch.empty_like(original_b)
    transition_mod.materialize_elastic_pair_to_native(
        out_base,
        out_refine,
        restored_a,
        restored_b,
        dtype,
    )
    _assert_bitwise_equal(restored_a, original_a)
    _assert_bitwise_equal(restored_b, original_b)


def _inference_tensor_async_roundtrip(transition_mod, *, dtype: torch.dtype) -> None:
    with torch.inference_mode():
        cpu_backing = _make_full_tensor(4 * 2 * 16 * 8 * 128, dtype, "cpu").reshape(
            4, 2, 16, 8, 128
        )
        original_a = cpu_backing[0].clone()
        original_b = cpu_backing[1].clone()
        tensor_group = transition_mod.build_inplace_cpu_native_to_elastic_group(
            cpu_backing[0], cpu_backing[1]
        )

    source_a, source_b, out_base, out_refine = tensor_group
    engine = transition_mod.ElasticTransitionEngine(device="cpu")
    task_id = engine.submit_task(
        request_id="req-inference",
        pair_id=77,
        task_type=transition_mod.ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC,
        tensor_groups=[tensor_group],
        pair_cpu_block_id1=1001,
        pair_cpu_block_id2=1002,
    )
    assert task_id > 0
    completions = _poll_until_completion(engine)
    assert len(completions) == 1
    assert completions[0].success is True
    assert completions[0].error_message is None
    assert engine.metrics.cpu_split_failure_inference_tensor_update == 0
    engine.shutdown()

    restored_a = torch.empty_like(original_a)
    restored_b = torch.empty_like(original_b)
    transition_mod.materialize_elastic_pair_to_native(
        out_base,
        out_refine,
        restored_a,
        restored_b,
        dtype,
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


class _Intent:
    def __init__(
        self,
        *,
        request_id: str,
        pair_id: int,
        task_type: str,
        pair_cpu_block_id1: int | None = None,
        pair_cpu_block_sub_index1: int | None = None,
        pair_cpu_block_id2: int | None = None,
        pair_cpu_block_sub_index2: int | None = None,
    ) -> None:
        self.request_id = request_id
        self.pair_id = pair_id
        self.task_type = task_type
        self.pair_cpu_block_id1 = pair_cpu_block_id1
        self.pair_cpu_block_sub_index1 = pair_cpu_block_sub_index1
        self.pair_cpu_block_id2 = pair_cpu_block_id2
        self.pair_cpu_block_sub_index2 = pair_cpu_block_sub_index2


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[2]

    block_mod = _load_module(
        "elastic_block_state_transition_stub",
        repo_root / "vllm/v1/core/elastic_block_state.py",
    )
    transition_mod = _load_module(
        "elastic_transition_engine_stub_mod",
        repo_root / "vllm/v1/worker/elastic_transition_engine.py",
    )

    source = (
        repo_root / "vllm/v1/worker/elastic_transition_engine.py"
    ).read_text()
    assert "torch.cuda.synchronize" not in source
    assert "ELASTICKV_BACKUP_DEBUG" in source

    old_debug = os.environ.pop("ELASTICKV_BACKUP_DEBUG", None)
    old_interval = os.environ.pop("ELASTICKV_BACKUP_DEBUG_INTERVAL_SEC", None)
    try:
        default_debug_engine = transition_mod.ElasticTransitionEngine(device="cpu")
        assert default_debug_engine._backup_debug_enabled is False
        default_debug_engine.shutdown()

        os.environ["ELASTICKV_BACKUP_DEBUG"] = "1"
        os.environ["ELASTICKV_BACKUP_DEBUG_INTERVAL_SEC"] = "1"
        debug_engine = transition_mod.ElasticTransitionEngine(device="cpu")
        assert debug_engine._backup_debug_enabled is True
        empty_summary = debug_engine.format_backup_debug_summary()
        assert "[ElasticKV][BackupDebug][worker]" in empty_summary
        assert "cpu_split_avg_ms=0.000" in empty_summary
        assert "cpu_split_submit_ratio=0.000" in empty_summary
        assert "cpu_split_complete_ratio=0.000" in empty_summary
        debug_engine._record_cpu_split_failure_reason("must be contiguous")
        debug_engine._record_cpu_split_failure_reason(
            "Inplace update to inference tensor outside InferenceMode is not allowed."
        )
        debug_summary = debug_engine.format_backup_debug_summary()
        assert "failure_non_contiguous=1" in debug_summary
        assert "failure_inference_tensor_update=1" in debug_summary
        assert "recent_failure_reasons=" in debug_summary
        assert "must be contiguous=1" in debug_summary
        assert (
            "Inplace update to inference tensor outside InferenceMode is not allowed.=1"
            in debug_summary
        )
        debug_engine.shutdown()
    finally:
        if old_debug is None:
            os.environ.pop("ELASTICKV_BACKUP_DEBUG", None)
        else:
            os.environ["ELASTICKV_BACKUP_DEBUG"] = old_debug
        if old_interval is None:
            os.environ.pop("ELASTICKV_BACKUP_DEBUG_INTERVAL_SEC", None)
        else:
            os.environ["ELASTICKV_BACKUP_DEBUG_INTERVAL_SEC"] = old_interval

    _roundtrip_pair(transition_mod, dtype=torch.float16, device="cpu")
    _roundtrip_pair(transition_mod, dtype=torch.bfloat16, device="cpu")
    _inplace_alias_roundtrip_pair(transition_mod, dtype=torch.float16, device="cpu")
    _inplace_alias_roundtrip_pair(transition_mod, dtype=torch.bfloat16, device="cpu")
    _real_cpu_backing_group_roundtrip(transition_mod, dtype=torch.float16)
    _real_cpu_backing_group_roundtrip(transition_mod, dtype=torch.bfloat16)
    _inference_tensor_async_roundtrip(transition_mod, dtype=torch.float16)
    _inference_tensor_async_roundtrip(transition_mod, dtype=torch.bfloat16)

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
    else:
        print("elastic_transition_gpu_roundtrip_skipped")

    cpu_engine = transition_mod.ElasticTransitionEngine(device="cpu")
    cpu_full_a = _make_full_tensor(4096, torch.float16, "cpu")
    cpu_full_b = _make_full_tensor(4096, torch.float16, "cpu")
    cpu_container_bytes = cpu_full_a.numel() * cpu_full_a.element_size()
    cpu_base = torch.empty(cpu_container_bytes, dtype=torch.uint8)
    cpu_refine = torch.empty(cpu_container_bytes, dtype=torch.uint8)

    submit_started = time.perf_counter()
    cpu_task_id = cpu_engine.submit_task(
        request_id="req-cpu",
        pair_id=11,
        task_type=transition_mod.ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC,
        tensor_groups=[(cpu_full_a, cpu_full_b, cpu_base, cpu_refine)],
        pair_cpu_block_id1=31,
        pair_cpu_block_id2=32,
    )
    assert cpu_task_id > 0
    assert (time.perf_counter() - submit_started) < 0.25
    poll_started = time.perf_counter()
    first_poll = cpu_engine.poll_completions()
    assert (time.perf_counter() - poll_started) < 0.25
    if first_poll:
        cpu_completions = first_poll
    else:
        cpu_completions = _poll_until_completion(cpu_engine)
    assert len(cpu_completions) == 1
    cpu_completion = cpu_completions[0]
    assert cpu_completion.success is True
    assert (
        cpu_completion.task_type
        == transition_mod.ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC
    )
    assert cpu_engine.metrics.elastic_transition_tasks_submitted >= 1
    assert cpu_engine.metrics.elastic_transition_tasks_completed >= 1
    assert cpu_engine.pending_prepare_count() == 0
    cpu_engine.shutdown()

    if torch.cuda.is_available():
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
        first_gpu_poll = gpu_engine.poll_completions()
        if first_gpu_poll:
            gpu_completions = first_gpu_poll
        else:
            gpu_completions = _poll_until_completion(gpu_engine)
        assert len(gpu_completions) == 1
        assert gpu_completions[0].success is True
        assert gpu_engine.pending_prepare_count() == 0
        gpu_engine.shutdown()
    else:
        print("elastic_transition_gpu_async_skipped")

    table = block_mod.LogicalBlockStateTable()
    table.register_native_block("req-1", 0, 101)
    table.register_native_block("req-1", 1, 102)
    table.register_native_block("req-2", 0, 201)
    initial_snapshot = table.get_backup_debug_snapshot()
    assert initial_snapshot["logical_blocks_registered_total"] == 3
    assert initial_snapshot["pairs_created_total"] == 2
    assert initial_snapshot["complete_pairs_total"] == 1
    pair = table.get_pair_by_request_pair_id_in_req("req-1", 0)
    assert pair is not None
    incomplete_pair = table.get_pair_by_request_pair_id_in_req("req-2", 0)
    assert incomplete_pair is not None

    _expect_raises(
        lambda: table.mark_transition_submitted(
            incomplete_pair.pair_id,
            transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
        ),
        "incomplete pair",
    )
    _expect_raises(
        lambda: table.mark_transition_submitted(
            pair.pair_id,
            transition_mod.ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC,
        ),
        "pair.cpu_representation == NATIVE_FULL",
    )

    table.mark_transition_submitted(
        pair.pair_id,
        transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
    )
    assert pair.in_flight is True
    assert pair.representation == block_mod.ElasticBlockRepresentation.NATIVE_FULL
    assert table.get_request_entry("req-1").num_inflight_pairs == 1
    _expect_raises(
        lambda: table.mark_transition_submitted(
            pair.pair_id,
            transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
        ),
        "in-flight pair",
    )

    gpu_prepare_success = transition_mod.ElasticTransitionCompletedEvent(
        request_id="req-1",
        pair_id=pair.pair_id,
        task_type=transition_mod.ElasticTransitionTaskType.GPU_NATIVE_TO_ELASTIC,
        success=True,
        elapsed_ms=1.0,
    )
    assert table.apply_transition_completion(gpu_prepare_success) == "applied"
    assert pair.representation == block_mod.ElasticBlockRepresentation.ELASTIC_FULL
    assert pair.in_flight is False
    assert table.get_request_entry("req-1").num_elastic_full_pairs == 1
    assert table.get_request_entry("req-1").demotable_pair_ids == set()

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
    assert list(table.cpu_native_to_elastic_candidate_pair_ids) == []
    mid_snapshot = table.get_backup_debug_snapshot()
    assert mid_snapshot["cpu_full_backup_blocks_recorded_total"] == 1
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
    assert list(table.cpu_native_to_elastic_candidate_pair_ids) == [pair.pair_id]
    assert table.cpu_native_to_elastic_candidates_added == 1
    backup_snapshot = table.get_backup_debug_snapshot()
    assert backup_snapshot["cpu_full_backup_blocks_recorded_total"] == 2
    assert backup_snapshot["cpu_native_full_pairs_total"] == 1
    assert backup_snapshot["cpu_native_to_elastic_candidates_added"] == 1
    duplicate_status = table.mark_cpu_full_backup_completed(
        request_id="req-1",
        block_id_in_req=1,
        native_block_id=102,
        cpu_block_id=702,
        cpu_block_sub_index=0,
    )
    assert duplicate_status == "duplicate_idempotent"
    assert list(table.cpu_native_to_elastic_candidate_pair_ids) == [pair.pair_id]

    candidate_infos = table.pop_cpu_native_to_elastic_candidate_infos(
        max_candidates_per_step=1,
        max_intents_per_step=1,
    )
    assert len(candidate_infos) == 1
    request_id, pair_id, cpu_block_id1, sub_index1, cpu_block_id2, sub_index2 = (
        candidate_infos[0]
    )
    assert request_id == "req-1"
    assert pair_id == pair.pair_id
    assert cpu_block_id1 == 701
    assert sub_index1 == 0
    assert cpu_block_id2 == 702
    assert sub_index2 == 0
    assert pair.in_flight is True
    assert pair.cpu_representation == block_mod.ElasticBlockRepresentation.NATIVE_FULL
    assert table.cpu_native_to_elastic_candidates_popped == 1
    assert table.cpu_native_to_elastic_intents_emitted == 1
    assert list(table.cpu_native_to_elastic_candidate_pair_ids) == []
    assert table.get_request_entry("req-1").demotable_pair_ids == set()

    intent = _Intent(
        request_id="req-1",
        pair_id=pair.pair_id,
        task_type=transition_mod.ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC.value,
        pair_cpu_block_id1=701,
        pair_cpu_block_sub_index1=0,
        pair_cpu_block_id2=702,
        pair_cpu_block_sub_index2=0,
    )
    cpu_prepare_engine = transition_mod.ElasticTransitionEngine(device="cpu")
    cpu_prepare_engine.max_pending_cpu_split_tasks = 1
    cpu_prepare_engine.max_cpu_split_submit_per_step = 1
    cpu_full_a = _make_full_tensor(256, torch.float16, "cpu")
    cpu_full_b = _make_full_tensor(256, torch.float16, "cpu")
    cpu_container_bytes = cpu_full_a.numel() * cpu_full_a.element_size()
    cpu_base = torch.empty(cpu_container_bytes, dtype=torch.uint8)
    cpu_refine = torch.empty(cpu_container_bytes, dtype=torch.uint8)

    def build_groups(_intent):
        assert _intent.pair_id == pair.pair_id
        return [(cpu_full_a, cpu_full_b, cpu_base, cpu_refine)]

    cpu_prepare_engine.submit_cpu_native_to_elastic_intents([intent], build_groups)
    assert cpu_prepare_engine.metrics.cpu_split_intents_received_total == 1
    assert cpu_prepare_engine.metrics.cpu_native_to_elastic_tasks_submitted == 1
    assert cpu_prepare_engine.pending_prepare_count() == 1
    prepare_summary = cpu_prepare_engine.format_backup_debug_summary()
    assert "cpu_split_intents_received=1" in prepare_summary
    assert "cpu_split_tasks_submitted=1" in prepare_summary
    pending_limit_engine = transition_mod.ElasticTransitionEngine(device="cpu")
    pending_limit_engine.max_pending_cpu_split_tasks = 0
    pending_limit_engine.submit_cpu_native_to_elastic_intents([intent], build_groups)
    skipped_pending = pending_limit_engine.poll_completions()
    assert len(skipped_pending) == 1
    assert skipped_pending[0].success is False
    assert skipped_pending[0].error_message == "skipped_pending_limit"
    assert (
        pending_limit_engine.metrics.cpu_native_to_elastic_skipped_pending_limit == 1
    )
    assert pending_limit_engine.metrics.cpu_split_intents_received_total == 1
    assert table.apply_transition_completion(skipped_pending[0]) == "failed"
    assert pair.in_flight is False
    assert pair.cpu_representation == block_mod.ElasticBlockRepresentation.NATIVE_FULL
    assert list(table.cpu_native_to_elastic_candidate_pair_ids) == [pair.pair_id]
    assert table.get_backup_debug_snapshot()["cpu_native_to_elastic_candidates_requeued"] == 1
    pending_limit_engine.shutdown()

    candidate_infos = table.pop_cpu_native_to_elastic_candidate_infos(
        max_candidates_per_step=1,
        max_intents_per_step=1,
    )
    assert len(candidate_infos) == 1
    assert pair.in_flight is True
    assert list(table.cpu_native_to_elastic_candidate_pair_ids) == []

    restore_backlog_engine = transition_mod.ElasticTransitionEngine(device="cpu")
    restore_backlog_engine._pending_restore_gpu[999] = type(
        "_DummyPendingRestore",
        (),
        {"end_event": type("_DummyEvent", (), {"query": lambda self: False})()},
    )()
    restore_backlog_engine.submit_cpu_native_to_elastic_intents([intent], build_groups)
    skipped_restore = restore_backlog_engine.poll_completions()
    assert len(skipped_restore) == 1
    assert skipped_restore[0].success is False
    assert skipped_restore[0].error_message == "skipped_restore_backlog"
    assert (
        restore_backlog_engine.metrics.cpu_native_to_elastic_skipped_restore_backlog
        == 1
    )
    assert restore_backlog_engine.metrics.cpu_split_intents_received_total == 1
    assert table.apply_transition_completion(skipped_restore[0]) == "failed"
    assert pair.in_flight is False
    assert pair.cpu_representation == block_mod.ElasticBlockRepresentation.NATIVE_FULL
    assert list(table.cpu_native_to_elastic_candidate_pair_ids) == [pair.pair_id]
    assert table.get_backup_debug_snapshot()["cpu_native_to_elastic_candidates_requeued"] == 2
    restore_backlog_engine._pending_restore_gpu.clear()
    restore_backlog_engine.shutdown()

    candidate_infos = table.pop_cpu_native_to_elastic_candidate_infos(
        max_candidates_per_step=1,
        max_intents_per_step=1,
    )
    assert len(candidate_infos) == 1
    assert pair.in_flight is True
    assert list(table.cpu_native_to_elastic_candidate_pair_ids) == []

    cpu_completion_events = _poll_until_completion(cpu_prepare_engine)
    assert len(cpu_completion_events) == 1
    assert cpu_completion_events[0].success is True
    assert (
        cpu_completion_events[0].task_type
        == transition_mod.ElasticTransitionTaskType.CPU_NATIVE_TO_ELASTIC
    )
    assert cpu_prepare_engine.metrics.cpu_native_to_elastic_tasks_completed == 1
    complete_summary = cpu_prepare_engine.format_backup_debug_summary()
    assert "cpu_split_tasks_completed=1" in complete_summary
    cpu_prepare_engine.shutdown()

    assert table.apply_transition_completion(cpu_completion_events[0]) == "applied"
    assert pair.cpu_representation == block_mod.ElasticBlockRepresentation.ELASTIC_FULL
    assert pair.in_flight is False
    assert table._get_pair_cpu_block_sub_index(pair.pair_id, 0) is None
    assert table._get_pair_cpu_block_sub_index(pair.pair_id, 1) is None
    assert table.get_request_entry("req-1").demotable_pair_ids == {pair.pair_id}
    success_snapshot = table.get_backup_debug_snapshot()
    assert success_snapshot["cpu_native_to_elastic_candidates_popped"] == 3
    assert success_snapshot["cpu_native_to_elastic_intents_emitted"] == 3
    assert success_snapshot["cpu_elastic_full_pairs_total"] == 1

    table.mark_transition_submitted(
        pair.pair_id,
        transition_mod.ElasticTransitionTaskType.GPU_ELASTIC_TO_NATIVE,
    )
    failure_event = transition_mod.ElasticTransitionCompletedEvent(
        request_id="req-1",
        pair_id=pair.pair_id,
        task_type=transition_mod.ElasticTransitionTaskType.GPU_ELASTIC_TO_NATIVE,
        success=False,
        elapsed_ms=1.0,
        error_message="injected failure",
    )
    assert table.apply_transition_completion(failure_event) == "failed"
    assert pair.representation == block_mod.ElasticBlockRepresentation.ELASTIC_FULL
    assert pair.in_flight is False
    assert table.get_request_entry("req-1").demotable_pair_ids == {pair.pair_id}

    stale_table = block_mod.LogicalBlockStateTable()
    stale_table.register_native_block("req-a", 0, 1001)
    stale_table.register_native_block("req-a", 1, 1002)
    stale_pair = stale_table.get_pair_by_request_pair_id_in_req("req-a", 0)
    assert stale_pair is not None
    stale_pair.cpu_representation = block_mod.ElasticBlockRepresentation.NATIVE_FULL
    stale_pair.pair_cpu_block_id1 = 2001
    stale_pair.pair_cpu_block_id2 = 2002
    stale_table._set_pair_cpu_block_sub_index(stale_pair.pair_id, 0, 0)
    stale_table._set_pair_cpu_block_sub_index(stale_pair.pair_id, 1, 0)
    stale_table.cpu_native_to_elastic_candidate_pair_ids.append(stale_pair.pair_id)
    stale_table._cpu_native_to_elastic_candidate_pair_id_set.add(stale_pair.pair_id)
    stale_pair.cpu_representation = block_mod.ElasticBlockRepresentation.ELASTIC_FULL
    skipped_infos = stale_table.pop_cpu_native_to_elastic_candidate_infos(
        max_candidates_per_step=1,
        max_intents_per_step=1,
    )
    assert skipped_infos == []
    stale_snapshot = stale_table.get_backup_debug_snapshot()
    assert stale_snapshot["cpu_native_to_elastic_candidates_popped"] == 1
    assert stale_snapshot["cpu_native_to_elastic_intents_emitted"] == 0
    assert stale_snapshot["cpu_split_candidates_skipped_not_native_full"] == 1

    finished_table = block_mod.LogicalBlockStateTable()
    finished_table.register_native_block("req-b", 0, 3001)
    finished_table.register_native_block("req-b", 1, 3002)
    finished_pair = finished_table.get_pair_by_request_pair_id_in_req("req-b", 0)
    assert finished_pair is not None
    finished_pair.cpu_representation = block_mod.ElasticBlockRepresentation.NATIVE_FULL
    finished_pair.pair_cpu_block_id1 = 4001
    finished_pair.pair_cpu_block_id2 = 4002
    finished_table._set_pair_cpu_block_sub_index(finished_pair.pair_id, 0, 0)
    finished_table._set_pair_cpu_block_sub_index(finished_pair.pair_id, 1, 0)
    finished_table.cpu_native_to_elastic_candidate_pair_ids.append(finished_pair.pair_id)
    finished_table._cpu_native_to_elastic_candidate_pair_id_set.add(finished_pair.pair_id)
    finished_table.remove_request("req-b")
    finished_infos = finished_table.pop_cpu_native_to_elastic_candidate_infos(
        max_candidates_per_step=1,
        max_intents_per_step=1,
    )
    assert finished_infos == []
    finished_snapshot = finished_table.get_backup_debug_snapshot()
    assert finished_snapshot["cpu_native_to_elastic_candidates_popped"] == 1
    assert finished_snapshot["cpu_split_candidates_skipped_request_finished"] == 1

    scan_table = block_mod.LogicalBlockStateTable()
    scan_table.register_native_block("req-c", 0, 5001)
    scan_table.register_native_block("req-c", 1, 5002)
    scan_table.register_native_block("req-d", 0, 6001)
    scan_table.register_native_block("req-d", 1, 6002)
    scan_table.register_native_block("req-e", 0, 7001)
    scan_table.register_native_block("req-e", 1, 7002)
    stale_pair_1 = scan_table.get_pair_by_request_pair_id_in_req("req-c", 0)
    stale_pair_2 = scan_table.get_pair_by_request_pair_id_in_req("req-d", 0)
    valid_pair = scan_table.get_pair_by_request_pair_id_in_req("req-e", 0)
    assert stale_pair_1 is not None and stale_pair_2 is not None and valid_pair is not None
    for idx, stale_pair in enumerate((stale_pair_1, stale_pair_2), start=1):
        stale_pair.cpu_representation = block_mod.ElasticBlockRepresentation.NATIVE_FULL
        stale_pair.pair_cpu_block_id1 = 8000 + idx * 10 + 1
        stale_pair.pair_cpu_block_id2 = 8000 + idx * 10 + 2
        scan_table._set_pair_cpu_block_sub_index(stale_pair.pair_id, 0, 0)
        scan_table._set_pair_cpu_block_sub_index(stale_pair.pair_id, 1, 0)
        scan_table.cpu_native_to_elastic_candidate_pair_ids.append(stale_pair.pair_id)
        scan_table._cpu_native_to_elastic_candidate_pair_id_set.add(stale_pair.pair_id)
    valid_pair.cpu_representation = block_mod.ElasticBlockRepresentation.NATIVE_FULL
    valid_pair.pair_cpu_block_id1 = 9001
    valid_pair.pair_cpu_block_id2 = 9002
    scan_table._set_pair_cpu_block_sub_index(valid_pair.pair_id, 0, 0)
    scan_table._set_pair_cpu_block_sub_index(valid_pair.pair_id, 1, 0)
    scan_table.cpu_native_to_elastic_candidate_pair_ids.append(valid_pair.pair_id)
    scan_table._cpu_native_to_elastic_candidate_pair_id_set.add(valid_pair.pair_id)
    scan_table.remove_request("req-c")
    scan_table.remove_request("req-d")
    scanned_infos = scan_table.pop_cpu_native_to_elastic_candidate_infos(
        max_candidates_per_step=32,
        max_intents_per_step=1,
    )
    assert len(scanned_infos) == 1
    assert scanned_infos[0][0] == "req-e"
    scan_snapshot = scan_table.get_backup_debug_snapshot()
    assert scan_snapshot["cpu_native_to_elastic_candidates_popped"] == 3
    assert scan_snapshot["cpu_native_to_elastic_intents_emitted"] == 1
    assert scan_snapshot["cpu_split_candidates_skipped_request_finished"] == 2

    table.check_invariants()

    outputs_source = (repo_root / "vllm/v1/outputs.py").read_text()
    assert "elastic_transition_completed_events" in outputs_source
    assert "elastic_transition_tasks" in outputs_source or "elastic_transition_tasks" in (
        repo_root / "vllm/v1/core/sched/output.py"
    ).read_text()
    scheduler_source = (repo_root / "vllm/v1/core/sched/scheduler.py").read_text()
    assert "apply_elastic_transition_events" in scheduler_source
    assert "if kv_connector_output.elastic_transition_completed_events" in scheduler_source
    assert "emit_cpu_native_to_elastic_intents()" in scheduler_source
    manager_source = (repo_root / "vllm/v1/core/kv_cache_manager.py").read_text()
    assert "def apply_elastic_transition_events" in manager_source
    assert "def emit_cpu_native_to_elastic_intents" in manager_source
    assert "_elastic_transition_failed_event_count" in manager_source
    assert "ELASTICKV_BACKUP_DEBUG" in manager_source
    assert "[ElasticKV][BackupDebug][control]" in manager_source
    assert "cpu_split_emit_calls" in manager_source
    assert "cpu_split_emit_calls_with_intent" in manager_source
    assert "cpu_split_emit_calls_only_stale" in manager_source
    assert "max_cpu_split_candidates_checked_per_step = 32" in manager_source
    assert "cpu_split_candidates_skipped_request_finished" in manager_source
    aggregator_source = (
        repo_root / "vllm/distributed/kv_transfer/kv_connector/utils.py"
    ).read_text()
    assert "elastic_transition_completed_events" in aggregator_source
    worker_v1_source = (repo_root / "vllm/v1/worker/gpu_model_runner.py").read_text()
    worker_v2_source = (repo_root / "vllm/v1/worker/gpu/model_runner.py").read_text()
    assert "_attach_transition_feedback" in worker_v1_source
    assert "_attach_transition_feedback" in worker_v2_source
    assert "kv_connector_output = self._attach_transition_feedback(None)" in worker_v1_source
    assert "kv_connector_output = self._attach_transition_feedback(None)" in worker_v2_source
    assert "submit_cpu_native_to_elastic_intents" in worker_v1_source
    assert "submit_cpu_native_to_elastic_intents" in worker_v2_source
    assert "cpu_pack_native_pair_to_elastic" not in scheduler_source
    cpu_gpu_source = (
        repo_root / "vllm/v1/kv_offload/worker/cpu_gpu.py"
    ).read_text()
    assert "build_inplace_cpu_native_to_elastic_group" in cpu_gpu_source
    assert "_cpu_split_completion_unknown_pair_total" in manager_source

    print("elastic_transition_engine_stub_ok")


if __name__ == "__main__":
    main()
