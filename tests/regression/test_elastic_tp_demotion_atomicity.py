# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
import importlib.util
import inspect
import pathlib
import sys
import types
from types import SimpleNamespace

import pytest
import torch


ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def demotion_modules():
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
    transition = _load_module(
        "elastic_transition_engine_tp_atomicity_test",
        ROOT / "vllm/v1/worker/elastic_transition_engine.py",
    )
    orchestration = _load_module(
        "elastic_tp_demotion_orchestration_test",
        ROOT / "vllm/v1/engine/elastic_demotion.py",
    )
    return transition, orchestration


class _FakeParticipant:
    def __init__(self, transition, *, prepare_success: bool = True) -> None:
        self._transition = transition
        self.prepare_success = prepare_success
        self.execute_failure = False
        self.execute_returns_failure = False
        self.prepared_transaction_id: int | None = None
        self.mutation_count = 0

    def prepare(self, transaction_id: int):
        self.prepared_transaction_id = transaction_id if self.prepare_success else None
        return self._transition.ElasticHotpathDemotionMetrics(
            demoted_pairs=0,
            success=self.prepare_success,
        )

    def execute(self, transaction_id: int, expected_pairs: int):
        if self.prepared_transaction_id != transaction_id:
            raise RuntimeError("transaction mismatch")
        self.prepared_transaction_id = None
        if self.execute_failure:
            raise RuntimeError("simulated destructive kernel failure")
        if self.execute_returns_failure:
            return self._transition.ElasticHotpathDemotionMetrics(
                demoted_pairs=0,
                success=False,
            )
        self.mutation_count += 1
        return self._transition.ElasticHotpathDemotionMetrics(
            demoted_pairs=expected_pairs,
            success=True,
        )


class _FakeCollective:
    def __init__(self, participants: list[_FakeParticipant]) -> None:
        self.participants = participants
        self.calls: list[tuple[str, tuple]] = []

    def __call__(self, method: str, *, args: tuple):
        self.calls.append((method, args))
        if method == "hotpath_prepare_native_full_pairs_to_base_sync":
            transaction_id, block_ids_a, _block_ids_b = args
            assert len(block_ids_a) == 2
            return [p.prepare(transaction_id) for p in self.participants]
        if method == "hotpath_execute_prepared_native_full_pairs_to_base_sync":
            (transaction_id,) = args
            return [p.execute(transaction_id, 2) for p in self.participants]
        raise AssertionError(f"unexpected RPC method: {method}")


@pytest.mark.parametrize("participant_count", [2, 4])
def test_tp_prepare_partial_failure_never_executes_and_retry_replaces_slots(
    demotion_modules, participant_count
):
    transition, orchestration = demotion_modules
    failing_participant = participant_count - 1
    participants = [_FakeParticipant(transition) for _ in range(participant_count)]
    participants[failing_participant].prepare_success = False
    collective = _FakeCollective(participants)
    orchestrator = orchestration._ElasticTPDemotionOrchestrator(participant_count)

    results = orchestrator.run(collective, [10, 12], [11, 13])
    assert not all(result.success for result in results)
    assert [method for method, _ in collective.calls] == [
        "hotpath_prepare_native_full_pairs_to_base_sync"
    ]
    assert all(participant.mutation_count == 0 for participant in participants)
    assert [participant.prepared_transaction_id for participant in participants] == [
        None if idx == failing_participant else 0 for idx in range(participant_count)
    ]

    # There is only one slot per worker: the retry replaces transaction 0
    # rather than accumulating abandoned prepared plans.
    participants[failing_participant].prepare_success = True
    retry_results = orchestrator.run(collective, [20, 22], [21, 23])
    assert all(result.success for result in retry_results)
    assert [method for method, _ in collective.calls[-2:]] == [
        "hotpath_prepare_native_full_pairs_to_base_sync",
        "hotpath_execute_prepared_native_full_pairs_to_base_sync",
    ]
    assert collective.calls[-2][1][0] == 1
    assert collective.calls[-1][1] == (1,)
    assert all(participant.mutation_count == 1 for participant in participants)
    assert all(
        participant.prepared_transaction_id is None for participant in participants
    )


@pytest.mark.parametrize("participant_count", [2, 4])
def test_tp_all_prepare_success_executes_exactly_once(
    demotion_modules, participant_count
):
    transition, orchestration = demotion_modules
    participants = [_FakeParticipant(transition) for _ in range(participant_count)]
    collective = _FakeCollective(participants)

    results = orchestration._ElasticTPDemotionOrchestrator(participant_count).run(
        collective, [30, 32], [31, 33]
    )

    assert all(result.success for result in results)
    assert [method for method, _ in collective.calls] == [
        "hotpath_prepare_native_full_pairs_to_base_sync",
        "hotpath_execute_prepared_native_full_pairs_to_base_sync",
    ]
    assert all(participant.mutation_count == 1 for participant in participants)


@pytest.mark.parametrize("participant_count", [2, 4])
def test_execute_runtime_failure_propagates_as_fatal(
    demotion_modules, participant_count
):
    transition, orchestration = demotion_modules
    participants = [_FakeParticipant(transition) for _ in range(participant_count)]
    participants[1].execute_failure = True
    collective = _FakeCollective(participants)

    with pytest.raises(RuntimeError, match="destructive kernel failure"):
        orchestration._ElasticTPDemotionOrchestrator(participant_count).run(
            collective, [40, 42], [41, 43]
        )

    assert [method for method, _ in collective.calls] == [
        "hotpath_prepare_native_full_pairs_to_base_sync",
        "hotpath_execute_prepared_native_full_pairs_to_base_sync",
    ]


def test_execute_recoverable_result_is_rejected_as_fatal(demotion_modules):
    transition, orchestration = demotion_modules
    participants = [_FakeParticipant(transition) for _ in range(4)]
    participants[1].execute_returns_failure = True

    with pytest.raises(RuntimeError, match="recoverable failure"):
        orchestration._ElasticTPDemotionOrchestrator(4).run(
            _FakeCollective(participants), [50, 52], [51, 53]
        )


def test_demotion_transaction_namespaces_are_replica_local(demotion_modules):
    transition, orchestration = demotion_modules
    collective_a = _FakeCollective([_FakeParticipant(transition) for _ in range(2)])
    collective_b = _FakeCollective([_FakeParticipant(transition) for _ in range(2)])
    replica_a = orchestration._ElasticTPDemotionOrchestrator(2)
    replica_b = orchestration._ElasticTPDemotionOrchestrator(2)

    replica_a.run(collective_a, [10, 12], [11, 13])
    replica_b.run(collective_b, [20, 22], [21, 23])

    assert collective_a.calls[0][1][0] == 0
    assert collective_b.calls[0][1][0] == 0


def test_stale_and_duplicate_execute_cannot_mutate(demotion_modules):
    transition, _ = demotion_modules
    engine = transition.ElasticTransitionEngine(device="cpu")
    prepared = SimpleNamespace(transaction_id=101)
    engine._prepared_hotpath_demotion = prepared
    mutations: list[int] = []

    def execute(plan):
        mutations.append(plan.transaction_id)
        return transition.ElasticHotpathDemotionMetrics(
            demoted_pairs=2,
            success=True,
        )

    engine._execute_prepared_hotpath_demotion = execute
    try:
        with pytest.raises(RuntimeError, match="transaction mismatch"):
            engine.execute_prepared_native_full_pairs_to_base_inplace_sync(100)
        assert engine._prepared_hotpath_demotion is prepared
        assert mutations == []

        result = engine.execute_prepared_native_full_pairs_to_base_inplace_sync(101)
        assert result.success is True
        assert mutations == [101]
        assert engine._prepared_hotpath_demotion is None

        with pytest.raises(RuntimeError, match="No prepared"):
            engine.execute_prepared_native_full_pairs_to_base_inplace_sync(101)
        assert mutations == [101]

        engine._prepared_hotpath_demotion = SimpleNamespace(transaction_id=101)
        failed_prepare = engine.prepare_native_full_pairs_to_base_inplace_sync(
            transaction_id=102,
            transition_groups=(),
            pair_gpu_block_id1=[0],
            pair_gpu_block_id2=[1],
        )
        assert failed_prepare.success is False
        assert engine._prepared_hotpath_demotion is None

        engine._prepared_hotpath_demotion = SimpleNamespace(transaction_id=103)

        def fail_execute(_plan):
            raise RuntimeError("simulated fatal execute")

        engine._execute_prepared_hotpath_demotion = fail_execute
        with pytest.raises(RuntimeError, match="fatal execute"):
            engine.execute_prepared_native_full_pairs_to_base_inplace_sync(103)
        assert engine._prepared_hotpath_demotion is None
        with pytest.raises(RuntimeError, match="No prepared"):
            engine.execute_prepared_native_full_pairs_to_base_inplace_sync(103)
    finally:
        engine.shutdown()


def test_prepare_contains_no_kv_kernel_launch_and_tp1_remains_combined(
    demotion_modules,
):
    transition, orchestration = demotion_modules
    prepare_source = inspect.getsource(
        transition.ElasticTransitionEngine._prepare_hotpath_demotion
    )
    execute_source = inspect.getsource(
        transition.ElasticTransitionEngine._execute_prepared_hotpath_demotion
    )
    combined_source = inspect.getsource(
        transition.ElasticTransitionEngine.demote_native_full_pairs_to_base_inplace_sync
    )

    assert "_hotpath_pack_a_inplace_kernel" not in prepare_source
    assert "_hotpath_pack_b_to_a_kernel" not in prepare_source
    assert "_hotpath_pack_a_inplace_kernel" in execute_source
    assert "_hotpath_pack_b_to_a_kernel" in execute_source
    assert "synchronize_id_staging=False" in combined_source
    assert "self._prepared_hotpath_demotion" not in combined_source
    with pytest.raises(ValueError, match="multiple workers"):
        orchestration._ElasticTPDemotionOrchestrator(1)


def test_tp1_engine_callback_contains_exactly_one_combined_rpc():
    core_tree = ast.parse((ROOT / "vllm/v1/engine/core.py").read_text())
    engine_core = next(
        node
        for node in core_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "EngineCore"
    )
    single_phase = next(
        node
        for node in engine_core.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_run_hotpath_native_full_demoter"
    )
    collective_calls = [
        node
        for node in ast.walk(single_phase)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "collective_rpc"
    ]
    assert len(collective_calls) == 1
    assert any(
        isinstance(node, ast.Constant)
        and node.value == "hotpath_demote_native_full_pairs_to_base_sync"
        for node in ast.walk(single_phase)
    )


def test_tp1_combined_engine_path_prepares_and_executes_once_without_slot(
    demotion_modules,
):
    transition, _ = demotion_modules
    engine = transition.ElasticTransitionEngine(device="cpu")
    plan = SimpleNamespace(transaction_id=None)
    prepare_calls: list[dict] = []
    execute_calls: list[object] = []

    def prepare(**kwargs):
        prepare_calls.append(kwargs)
        return plan

    def execute(prepared):
        execute_calls.append(prepared)
        return transition.ElasticHotpathDemotionMetrics(
            demoted_pairs=1,
            success=True,
        )

    engine._prepare_hotpath_demotion = prepare
    engine._execute_prepared_hotpath_demotion = execute
    try:
        result = engine.demote_native_full_pairs_to_base_inplace_sync(
            block_tensors=[torch.empty(1)],
            pair_gpu_block_id1=[0],
            pair_gpu_block_id2=[1],
        )
        assert result.success is True
        assert len(prepare_calls) == 1
        assert prepare_calls[0]["transaction_id"] is None
        assert prepare_calls[0]["synchronize_id_staging"] is False
        assert execute_calls == [plan]
        assert engine._prepared_hotpath_demotion is None
    finally:
        engine.shutdown()


def test_real_cuda_prepare_does_not_mutate_before_execute(demotion_modules):
    transition, _ = demotion_modules
    if not torch.cuda.is_available() or not transition.HAS_TRITON:
        pytest.skip("requires CUDA and Triton")

    device = torch.device("cuda", torch.cuda.current_device())
    engine = transition.ElasticTransitionEngine(device=device)
    block_tensor = torch.randn(
        (4, 2, 128), dtype=torch.float16, device=device
    ).contiguous()
    original = block_tensor.clone()
    registry = transition.build_elastic_transition_registry(((block_tensor,),))
    try:
        prepared = engine.prepare_native_full_pairs_to_base_inplace_sync(
            transaction_id=501,
            transition_groups=registry.hotpath_groups,
            pair_gpu_block_id1=[0, 2],
            pair_gpu_block_id2=[1, 3],
        )
        assert prepared.success is True
        assert torch.equal(block_tensor, original)

        executed = engine.execute_prepared_native_full_pairs_to_base_inplace_sync(501)
        assert executed.success is True
        assert executed.demoted_pairs == 2
        assert not torch.equal(block_tensor, original)
    finally:
        engine.shutdown()
