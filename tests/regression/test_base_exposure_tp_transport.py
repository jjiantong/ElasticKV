# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MD02: BASE exposure must reach the drain process at TP>1, unchanged in meaning.

The metric itself is not redefined here.  numerator and denominator keep the
definitions exercised by tests/regression/test_quality_exposure_global_ratio.py:

    numerator   = sum over steps, over scheduled requests, of the number of
                  visible KV block-pairs backed by BASE precision
    denominator = sum over steps, over scheduled requests, of the number of
                  visible KV block-pairs

What changes is only *where* those two integers are accumulated when the
attention worker is a different process from the scheduler that drains them.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import pathlib
import re
import sys
import types
from types import SimpleNamespace

import pytest

from vllm.v1.attention import elastic_metadata
from vllm.v1.attention.elastic_metadata import (
    drain_quality_exposure_summary,
    record_quality_exposure_step,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNNER_SOURCE = ROOT / "vllm/v1/worker/gpu_model_runner.py"

_SUMMARY = re.compile(
    r"global_base_visible_pairs=(\d+) "
    r"global_total_visible_pairs=(\d+) "
    r"global_base_visible_pair_ratio=([0-9.]+)"
)


@pytest.fixture(autouse=True)
def _fresh_quality_exposure_stats(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(elastic_metadata, "_QUALITY_EXPOSURE_STATS_ENABLED", True)
    monkeypatch.setattr(
        elastic_metadata,
        "_quality_exposure_cumulative_stats",
        elastic_metadata.QualityExposureCumulativeStats(),
    )


def _drain() -> tuple[int, int, float]:
    summary = drain_quality_exposure_summary()
    assert summary is not None
    match = _SUMMARY.search(summary)
    assert match is not None, summary
    return int(match.group(1)), int(match.group(2)), float(match.group(3))


class _Runner:
    """Carries only the attributes the production handoff touches.

    ``count_step`` mirrors the guarded branch in
    ``GPUModelRunner._build_attention_metadata``; the structural test below
    pins that the production branch really has this shape, so the mirror
    cannot drift silently.
    """

    take_exposure = GPUModelRunner._take_elastic_base_exposure

    def __init__(self, world_size: int) -> None:
        self._elastic_exposure_needs_transport = world_size > 1
        self._elastic_exposure_pending_base = 0
        self._elastic_exposure_pending_total = 0

    def count_step(self, base_pairs: int, total_pairs: int) -> None:
        if total_pairs <= 0:
            return
        if self._elastic_exposure_needs_transport:
            self._elastic_exposure_pending_base += base_pairs
            self._elastic_exposure_pending_total += total_pairs
        else:
            record_quality_exposure_step(
                global_base_visible_pairs_this_step=base_pairs,
                global_total_visible_pairs_this_step=total_pairs,
            )


def _scheduler_side(exposure: tuple[int, int] | None) -> None:
    """The Scheduler.update_from_output arm, isolated."""
    if exposure is not None:
        record_quality_exposure_step(
            global_base_visible_pairs_this_step=exposure[0],
            global_total_visible_pairs_this_step=exposure[1],
        )


# --------------------------------------------------------------------------
# TP1: the existing path, untouched
# --------------------------------------------------------------------------


def test_world_size_one_records_in_process_and_never_sets_the_field() -> None:
    runner = _Runner(world_size=1)
    runner.count_step(20, 100)
    runner.count_step(30, 100)

    # Nothing is deferred, so no output ever carries the field and the
    # scheduler arm is a no-op: TP1 cannot double count.
    assert runner.take_exposure() is None
    _scheduler_side(None)

    assert _drain() == (50, 200, 0.25)


# --------------------------------------------------------------------------
# TP>1: the deltas travel, exactly once
# --------------------------------------------------------------------------


def test_world_size_gt_one_defers_then_hands_off_once() -> None:
    runner = _Runner(world_size=4)
    runner.count_step(20, 100)
    runner.count_step(30, 100)

    # The worker process accumulated nothing of its own.
    assert _drain() == (0, 0, 0.0)

    exposure = runner.take_exposure()
    assert exposure == (50, 200)
    # A second step with no counting must not re-send the same pairs.
    assert runner.take_exposure() is None


def test_transported_deltas_produce_the_same_summary_as_in_process() -> None:
    steps = [(20, 100), (0, 60), (7, 40)]

    in_process = _Runner(world_size=1)
    for base, total in steps:
        in_process.count_step(base, total)
    tp1_summary = _drain()

    elastic_metadata._quality_exposure_cumulative_stats = (
        elastic_metadata.QualityExposureCumulativeStats()
    )

    worker = _Runner(world_size=8)
    for base, total in steps:
        worker.count_step(base, total)
        _scheduler_side(worker.take_exposure())
    tp8_summary = _drain()

    assert tp8_summary == tp1_summary == (27, 200, 0.135)


def test_all_full_tp_gt_one_reports_zero_over_a_positive_denominator() -> None:
    worker = _Runner(world_size=4)
    worker.count_step(0, 128)
    worker.count_step(0, 96)
    _scheduler_side(worker.take_exposure())

    numerator, denominator, ratio = _drain()
    assert numerator == 0
    assert denominator == 224  # not 0/0
    assert ratio == 0.0


def test_non_zero_tp_gt_one_case_keeps_numerator_below_denominator() -> None:
    worker = _Runner(world_size=4)
    worker.count_step(12, 200)
    _scheduler_side(worker.take_exposure())

    numerator, denominator, ratio = _drain()
    assert numerator > 0
    assert denominator > numerator
    assert ratio == pytest.approx(12 / 200)


# --------------------------------------------------------------------------
# TP fan-in must not multiply the logical counters
# --------------------------------------------------------------------------


def _load_aggregator(monkeypatch: pytest.MonkeyPatch):
    for package_name in (
        "vllm",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.kv_offload",
    ):
        package = types.ModuleType(package_name)
        package.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, package_name, package)

    config_mod = types.ModuleType("vllm.config")
    config_mod.VllmConfig = object
    config_mod.get_current_vllm_config = lambda: None
    config_mod.get_layers_from_vllm_config = lambda *args, **kwargs: {}
    monkeypatch.setitem(sys.modules, "vllm.config", config_mod)

    factory_mod = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.factory")
    factory_mod.KVConnectorFactory = object
    monkeypatch.setitem(
        sys.modules, "vllm.distributed.kv_transfer.kv_connector.factory", factory_mod
    )

    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda name: SimpleNamespace(
        debug=lambda *args, **kwargs: None,
        info_once=lambda *args, **kwargs: None,
    )
    monkeypatch.setitem(sys.modules, "vllm.logger", logger_mod)

    layer_mod = types.ModuleType("vllm.model_executor.layers.attention_layer_base")
    layer_mod.AttentionLayerBase = object
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.attention_layer_base", layer_mod
    )

    backend_mod = types.ModuleType("vllm.v1.attention.backend")
    backend_mod.AttentionBackend = object
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backend", backend_mod)

    for name, relative in (
        ("vllm.v1.kv_offload.elastic_cpu_backing", "vllm/v1/kv_offload/elastic_cpu_backing.py"),
        ("vllm.v1.kv_offload.elastic_restore", "vllm/v1/kv_offload/elastic_restore.py"),
    ):
        spec = importlib.util.spec_from_file_location(name, ROOT / relative)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        assert spec.loader is not None
        spec.loader.exec_module(module)

    @dataclasses.dataclass
    class _KVConnectorOutput:
        finished_sending: set[str] | None = None
        finished_recving: set[str] | None = None
        kv_connector_stats: object | None = None
        kv_cache_events: object | None = None
        elastic_backup_events: list[object] = dataclasses.field(default_factory=list)
        elastic_transition_completed_events: list[object] = dataclasses.field(
            default_factory=list
        )
        elastic_restore_completed_events: list[object] = dataclasses.field(
            default_factory=list
        )
        elastic_restore_debug_snapshot: dict[str, int | float] | None = None
        invalid_block_ids: set[int] = dataclasses.field(default_factory=set)
        expected_finished_count: int = 0

    @dataclasses.dataclass
    class _ModelRunnerOutput:
        kv_connector_output: _KVConnectorOutput | None = None
        elastic_base_exposure: tuple[int, int] | None = None

    outputs_mod = types.ModuleType("vllm.v1.outputs")
    outputs_mod.KVConnectorOutput = _KVConnectorOutput
    outputs_mod.ModelRunnerOutput = _ModelRunnerOutput
    monkeypatch.setitem(sys.modules, "vllm.v1.outputs", outputs_mod)

    spec = importlib.util.spec_from_file_location(
        "base_exposure_utils_under_test",
        ROOT / "vllm/distributed/kv_transfer/kv_connector/utils.py",
    )
    utils_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "base_exposure_utils_under_test", utils_mod)
    assert spec.loader is not None
    spec.loader.exec_module(utils_mod)
    return utils_mod, _KVConnectorOutput, _ModelRunnerOutput


@pytest.mark.parametrize("tensor_parallel_size", [2, 4, 8])
def test_aggregate_returns_one_ranks_exposure_not_the_sum(
    monkeypatch: pytest.MonkeyPatch, tensor_parallel_size: int
) -> None:
    """Every TP rank counts the same logical pairs, so the fan-in must not add.

    TP shards the head dimension inside a KV block; the block table, the
    sequence lengths and therefore the pair counts are replicated.  Summing
    them would multiply both counters by TP.
    """
    utils_mod, kv_output_type, model_output_type = _load_aggregator(monkeypatch)

    aggregator = utils_mod.KVOutputAggregator(
        expected_finished_count=tensor_parallel_size,
        expected_elastic_participant_count=tensor_parallel_size,
    )
    outputs = [
        model_output_type(
            kv_connector_output=kv_output_type(),
            elastic_base_exposure=(50, 200),
        )
        for _ in range(tensor_parallel_size)
    ]

    aggregated = aggregator.aggregate(outputs)

    assert aggregated is not None
    assert aggregated.elastic_base_exposure == (50, 200)


# --------------------------------------------------------------------------
# DP: per-replica counters, summed offline
# --------------------------------------------------------------------------


def test_dp_replicas_aggregate_by_summing_counters_not_ratios() -> None:
    """Each DP replica has its own EngineCore, so each drains its own pair.

    The global exposure is sum(numerators)/sum(denominators).  An unweighted
    mean of the per-replica ratios is a different, wrong number whenever the
    replicas carry different amounts of work, which this asserts.
    """
    replicas = [(90, 100), (10, 900)]

    global_numerator = sum(numerator for numerator, _ in replicas)
    global_denominator = sum(denominator for _, denominator in replicas)
    global_ratio = global_numerator / global_denominator

    unweighted_mean = sum(n / d for n, d in replicas) / len(replicas)

    assert (global_numerator, global_denominator) == (100, 1000)
    assert global_ratio == pytest.approx(0.1)
    assert unweighted_mean == pytest.approx(0.4556, abs=1e-4)
    assert global_ratio != pytest.approx(unweighted_mean)

    # And a single replica drains exactly its own counters, never its peer's.
    worker = _Runner(world_size=4)
    worker.count_step(*replicas[0])
    _scheduler_side(worker.take_exposure())
    assert _drain() == (90, 100, 0.9)


# --------------------------------------------------------------------------
# structural guards: the production code really has the two arms
# --------------------------------------------------------------------------


def test_model_runner_output_carries_the_exposure_field() -> None:
    fields = {field.name: field for field in dataclasses.fields(ModelRunnerOutput)}
    assert "elastic_base_exposure" in fields
    assert fields["elastic_base_exposure"].default is None


def test_build_attention_metadata_branches_on_the_transport_flag() -> None:
    """The in-process record must sit in the else arm of the transport check."""
    tree = ast.parse(RUNNER_SOURCE.read_text())

    def _calls(node: ast.AST) -> set[str]:
        return {
            child.func.id
            for child in ast.walk(node)
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
        }

    branches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Attribute)
        and node.test.attr == "_elastic_exposure_needs_transport"
    ]
    assert len(branches) == 1, "expected exactly one transport branch"

    branch = branches[0]
    assert "record_quality_exposure_step" not in _calls_body(branch.body)
    assert "record_quality_exposure_step" in _calls_body(branch.orelse)

    # and the only other caller in this module is none: the deferred arm must
    # not also record locally.
    module_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "record_quality_exposure_step"
    ]
    assert len(module_calls) == 1


def _calls_body(body: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for statement in body:
        for child in ast.walk(statement):
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
                names.add(child.func.id)
    return names


def test_exposure_field_is_attached_from_the_take_helper() -> None:
    source = RUNNER_SOURCE.read_text()
    assert "elastic_base_exposure=self._take_elastic_base_exposure()" in source


def test_async_scheduling_returns_the_same_output_object() -> None:
    """The one place the exposure field could be silently dropped.

    With asynchronous scheduling the worker returns an AsyncGPUModelRunnerOutput
    wrapper and the scheduler process later calls get_output().  If get_output
    built a fresh ModelRunnerOutput instead of returning the wrapped one, every
    field set at construction time - including elastic_base_exposure - would be
    lost, and the metric would silently read 0/0 again on exactly the builds
    that log "Asynchronous scheduling is enabled".
    """
    tree = ast.parse(RUNNER_SOURCE.read_text())

    wrapper = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == "AsyncGPUModelRunnerOutput"
    )
    get_output = next(
        node
        for node in wrapper.body
        if isinstance(node, ast.FunctionDef) and node.name == "get_output"
    )

    # It must not mint a new ModelRunnerOutput.
    constructed = {
        child.func.id
        for child in ast.walk(get_output)
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
    }
    assert "ModelRunnerOutput" not in constructed

    # It must read the wrapped output and return that same local.
    reads_wrapped = any(
        isinstance(child, ast.Attribute) and child.attr == "_model_runner_output"
        for child in ast.walk(get_output)
    )
    assert reads_wrapped

    returns = [child for child in ast.walk(get_output) if isinstance(child, ast.Return)]
    assert len(returns) == 1
    returned = returns[0].value
    assert isinstance(returned, ast.Name), ast.dump(returned)

    assigned_from_wrapped = any(
        isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == returned.id
            for target in node.targets
        )
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "_model_runner_output"
        for node in ast.walk(get_output)
    )
    assert assigned_from_wrapped, "get_output must return the wrapped ModelRunnerOutput"


def test_pooling_output_does_not_carry_the_field() -> None:
    """Documents a known, unreachable-in-scope gap rather than hiding it.

    Only the generation ModelRunnerOutput carries elastic_base_exposure.  The
    pooling path builds its own ModelRunnerOutput without the field, so at
    world_size > 1 a pooling run would buffer deltas that are never flushed -
    an under-report, never a double count.  ElasticKV is a generation-time KV
    mechanism and _validate_elastic_topology admits only the V1 generation
    runner, so this path is not reachable in the supported scope; the test
    exists so that changing it is a deliberate act.
    """
    source = RUNNER_SOURCE.read_text()
    assert source.count("elastic_base_exposure=self._take_elastic_base_exposure()") == 1
