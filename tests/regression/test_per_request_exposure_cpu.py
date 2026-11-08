# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise production counters/lifecycle with CPU scalars, without importing vLLM.

The metadata module needs only a logger stub. Runner accounting fragments and
scheduler lifecycle methods are compiled from their real ASTs, not reimplemented;
this keeps the tests independent of CUDA libraries and model initialization.
"""

from __future__ import annotations

import ast
import enum
import importlib.util
import json
import re
import sys
import types
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from threading import Event, get_ident
from typing import Any, cast
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "vllm/v1/worker/gpu_model_runner.py"
SCHEDULER = ROOT / "vllm/v1/core/sched/scheduler.py"


def _exec(nodes, namespace):
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    tree = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(tree, str(ROOT), "exec"), namespace)


def _function(path, name):
    return next(n for n in ast.walk(ast.parse(path.read_text()))
                if isinstance(n, ast.FunctionDef) and n.name == name)


@pytest.fixture
def metadata(monkeypatch):
    monkeypatch.delenv("ELASTICKV_PER_REQUEST_EXPOSURE", raising=False)
    logger = types.SimpleNamespace(info=lambda *args: None)
    logger_module = types.ModuleType("vllm.logger")
    logger_module.init_logger = lambda name: logger
    name = "_per_request_exposure_metadata_cpu"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "vllm/v1/attention/elastic_metadata.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {
        "vllm": types.ModuleType("vllm"),
        "vllm.logger": logger_module,
        name: module,
    }):
        spec.loader.exec_module(module)
    yield module
    recorder = module.get_per_request_exposure_recorder()
    if recorder is not None:
        recorder.close()


def _config(*, async_mode=False, speculative=None, **parallel):
    return types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(
            **dict(world_size=1, data_parallel_size=1,
                   distributed_executor_backend="uni") | parallel
        ),
        scheduler_config=types.SimpleNamespace(async_scheduling=async_mode),
        speculative_config=speculative,
    )


def _enabled(metadata, monkeypatch, path, *, async_mode=False):
    monkeypatch.setattr(metadata, "_PER_REQUEST_EXPOSURE_ENABLED", True)
    monkeypatch.setenv("ELASTICKV_PER_REQUEST_EXPOSURE_PATH", str(path))
    return metadata.init_per_request_exposure_recorder(_config(async_mode=async_mode))


@dataclass
class _Scalar:
    value: int

    def item(self):
        return self.value


class _NoRead:
    def __getitem__(self, index):
        raise AssertionError("disabled/capture path read sequence lengths")


def _account_step(metadata, recorder, rows, *, capture=False, quality=True,
                  profile=False):
    """Rows are (request_id, seq_len, BASE logical-pair ids), no GPU objects."""
    namespace = dict(metadata.__dict__)
    namespace["cdiv"] = lambda a, b: (a + b - 1) // b
    _exec([_function(RUNNER, "_collect_base_req_rows_and_global_visible_pair_total"),
           _function(RUNNER, "_count_global_visible_pairs")], namespace)
    build = _function(RUNNER, "_build_attention_metadata")
    # Execute the production capture/inline gates as well as the production
    # numerator and global-counter updates, without the tensor/kernel setup.
    gate_names = {"should_record_quality_exposure", "per_request_exposure",
                  "record_quality_exposure_inline"}
    gates = [n for n in build.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id in gate_names for t in n.targets)]
    namespace.update(
        self=types.SimpleNamespace(
            _per_request_exposure=recorder, _elastic_exposure_needs_transport=False
        ),
        for_cudagraph_capture=capture,
        quality_exposure_stats_enabled=lambda: quality,
        should_record_runtime_profile_exposure=profile and not capture,
    )
    _exec(gates, namespace)
    metadata._QUALITY_EXPOSURE_STATS_ENABLED = quality
    requests = {
        req: types.SimpleNamespace(elastic_attention_metadata=(
            metadata.ElasticAttentionRequestMetadata(
                base_pair_ids_in_req=tuple(base),
                base_pair_block_ids=tuple(100 + i for i in base),
            ) if base else None
        ))
        for req, _, base in rows
    }
    scheduled = [row[0] for row in rows]
    seq_lens = [_Scalar(row[1]) for row in rows]
    collect = namespace["_collect_base_req_rows_and_global_visible_pair_total"]
    base_rows, total = collect(
        scheduled_req_ids=scheduled, requests=requests,
        seq_lens_cpu=seq_lens, kernel_block_size=16,
        record_quality_exposure=namespace["record_quality_exposure_inline"],
        per_request_exposure=namespace["per_request_exposure"],
    )
    namespace.update(global_total_visible_pairs_this_step=total,
                     global_base_visible_pairs_this_step=0,
                     scheduled_req_ids=scheduled, seq_lens_cpu=seq_lens,
                     kernel_block_size=16, base_reqs=base_rows,
                     prepared_base_rows=[])
    numerator = next(n for n in ast.walk(build) if isinstance(n, ast.If)
                     and isinstance(n.test, ast.Name)
                     and n.test.id == "record_quality_exposure_inline")
    for index, req, elastic in base_rows:
        blocks = (rows[index][1] + 15) // 16
        _, visible = metadata.build_dense_block_table_for_prefix_base_request(
            native_block_table_row=list(range(blocks)),
            num_logical_blocks=blocks, elastic_metadata=elastic,
        )
        if not visible:
            continue
        namespace.update(req_id=req, visible_base_pair_ids=visible)
        namespace["prepared_base_rows"].append(types.SimpleNamespace(
            req_idx=index, visible_base_pair_ids=visible
        ))
        _exec([numerator], namespace)
    profile_block = next(n for n in build.body if isinstance(n, ast.If)
                         and isinstance(n.test, ast.Name)
                         and n.test.id == "should_record_runtime_profile_exposure"
                         and any(isinstance(t, ast.Name)
                                 and t.id == "global_total_visible_pairs_this_step"
                                 and isinstance(t.ctx, ast.Store)
                                 for t in ast.walk(n)))
    _exec([profile_block], namespace)
    record = next(n for n in build.body if isinstance(n, ast.If)
                  and isinstance(n.test, ast.BoolOp)
                  and any(isinstance(t, ast.Name)
                          and t.id == "should_record_quality_exposure"
                          for t in n.test.values))
    _exec([record], namespace)


def _records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _drain(metadata):
    stats = metadata._quality_exposure_cumulative_stats
    counts = stats.global_base_visible_pairs, stats.global_total_visible_pairs
    metadata.drain_quality_exposure_summary()
    return counts


def _scheduler(metadata, recorder, *, async_mode=False):
    namespace = dict(metadata.__dict__)
    status_namespace = {"enum": enum}
    _exec([next(n for n in ast.parse((ROOT / "vllm/v1/request.py").read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == "RequestStatus")],
          status_namespace)
    status = status_namespace["RequestStatus"]
    namespace.update(RequestStatus=status, deque=deque,
                     remove_all=lambda rows, removed:
                     [r for r in rows if r not in removed])
    names = ("add_request", "finish_requests", "_free_request", "_free_blocks",
             "_preempt_request", "_observe_run_summary_queue_state", "shutdown")
    _exec([_function(SCHEDULER, name) for name in names], namespace)

    class Queue(list):
        def add_request(self, req):
            self.append(req)

        def prepend_request(self, req):
            self.insert(0, req)

        def remove_requests(self, reqs):
            self[:] = [r for r in self if r not in reqs]

    obj = types.SimpleNamespace(
        _per_request_exposure=recorder, requests={}, running=[], waiting=Queue(),
        scheduler_config=types.SimpleNamespace(async_scheduling=async_mode),
        log_stats=False, _closed_loop_debug_enabled=False, _hotpath_timing_debug=False,
        _run_summary_prev_busy=False, _run_summary_seen_activity=False,
        finished_req_ids=set(), finished_req_ids_dict=None,
        encoder_cache_manager=types.SimpleNamespace(free=lambda req: None),
        kv_cache_manager=types.SimpleNamespace(free=lambda req: None),
        kv_event_publisher=None, connector=None,
    )
    obj._connector_finished = lambda req: (False, None)
    obj._ensure_run_summary_fields_initialized = lambda: None
    obj._reset_run_summary_counters = lambda: None

    def busy():
        obj._run_summary_prev_busy = obj._run_summary_seen_activity = True

    obj._mark_run_summary_busy = busy
    for name in names:
        setattr(obj, name, types.MethodType(namespace[name], obj))
    return obj, status


def _request(request_id, status):
    class Request:
        pass

    req = Request()
    req.request_id = request_id
    req.status = status.WAITING
    req.resumable = False
    req.num_computed_tokens = 0
    req.spec_token_ids = []
    req.num_preemptions = 0
    req.is_finished = lambda: status.is_finished(req.status)
    return req


@contextmanager
def _async_uni_engine(metadata, recorder, terminal):
    """Real queue/RPC/output functions; CPU model and scheduler-result stubs.

    The pool represents uni's existing output thread. The CPU worker calls the
    production accounting fragments; only its model forward and result-driven
    stop decision are substituted. No engine/model/GPU is initialized.
    """
    scheduler, status = _scheduler(metadata, recorder, async_mode=True)
    request = _request("req", status)
    scheduler.add_request(request)
    scheduler.waiting.remove(request)
    request.status = status.RUNNING
    scheduler.running.append(request)
    batches = deque([
        types.SimpleNamespace(index=0, rows=[("req", 33, (0,))]),
        types.SimpleNamespace(index=1, rows=[("req", 65, (0, 1))]),
    ])
    gates = [Event(), Event()]
    state = types.SimpleNamespace(
        scheduler=scheduler, status=status, gates=gates,
        metadata_threads=[], output_threads=[], logs=[],
        worker_stopped=False,
    )
    namespace = dict(metadata.__dict__, Future=Future, Any=Any, cast=cast,
                     ModelRunnerOutput=types.SimpleNamespace, RequestStatus=status)
    _exec([_function(RUNNER, "get_output")], namespace)
    output_type = type("CPUAsyncOutput", (), {"get_output": namespace["get_output"]})
    namespace["AsyncModelRunnerOutput"] = output_type
    executor_source = ROOT / "vllm/v1/executor/uniproc_executor.py"
    core_source = ROOT / "vllm/v1/engine/core.py"
    _exec([_function(ROOT / "vllm/v1/serial_utils.py", "run_method")], namespace)
    uni_names = ("collective_rpc", "execute_model", "sample_tokens", "shutdown")
    _exec([_function(executor_source, name) for name in uni_names], namespace)
    uni_methods = {name: namespace[name] for name in uni_names}
    _exec([_function(core_source, name) for name in (
        "step_with_batch_queue", "_process_aborts_queue", "abort_requests", "shutdown"
    )],
          namespace)

    class CPUWorker:
        def execute_model(self, batch):
            state.metadata_threads.append(get_ident())
            _account_step(metadata, recorder, batch.rows)
            self.output = types.SimpleNamespace(index=batch.index)
            # Keep B0's output pending until B1 has finished its CPU accounting.
            if batch.index == 1:
                gates[0].set()
            return None

        def sample_tokens(self, grammar):
            output = self.output

            def copy_ready():
                state.output_threads.append(get_ident())
                assert gates[output.index].wait(5), "CPU output gate timed out"

            wrapper = output_type()
            wrapper._model_runner_output = output
            wrapper._invalid_req_indices = []
            wrapper._sampled_token_ids = wrapper._logprobs_tensors = None
            wrapper._logprobs_tensors_cpu = None
            wrapper.async_copy_ready_event = types.SimpleNamespace(
                synchronize=copy_ready
            )
            wrapper.sampled_token_ids_cpu = types.SimpleNamespace(
                shape=(1, 1), tolist=lambda: [[1]]
            )
            return wrapper

        def shutdown(self):
            state.worker_stopped = True

    def schedule():
        batch = batches.popleft()
        batch.total_num_scheduled_tokens = 1
        batch.pending_structured_output_tokens = False
        return batch

    def update_from_output(batch, output):
        # The actual update_from_output needs a loaded engine's caches/sampler.
        # Its stop decision is a stub; finish_requests/free/idle are production.
        if output.index == 0 and "req" in scheduler.requests:
            scheduler.finish_requests("req", getattr(status, terminal))
        scheduler._observe_run_summary_queue_state()
        return {}

    scheduler.schedule = schedule
    scheduler.has_requests = lambda: bool(batches)
    scheduler.get_grammar_bitmask = lambda batch: None
    scheduler.update_from_output = update_from_output
    with ThreadPoolExecutor(max_workers=1) as pool:
        executor = types.SimpleNamespace(
            driver_worker=CPUWorker(), async_output_thread=pool
        )
        for name in uni_names:
            setattr(executor, name, types.MethodType(uni_methods[name], executor))
        engine = types.SimpleNamespace(
            scheduler=scheduler, model_executor=executor,
            batch_queue=deque(maxlen=2), batch_queue_size=2,
            is_ec_producer=False, is_pooling_model=False, use_spec_decode=False,
            aborts_queue=Queue(), log_error_detail=lambda *args: nullcontext(),
            log_iteration_details=lambda *args: nullcontext(),
            structured_output_manager=types.SimpleNamespace(clear_backend=lambda: None),
        )
        for name in ("step_with_batch_queue", "_process_aborts_queue", "abort_requests",
                     "shutdown"):
            setattr(engine, name, types.MethodType(namespace[name], engine))
        state.engine = engine
        with patch.object(metadata.logger, "info",
                          side_effect=lambda fmt, *args: state.logs.append(fmt % args)):
            try:
                yield state
            finally:
                for gate in gates:
                    gate.set()


def test_default_off_allocates_no_recorder_or_file(metadata, monkeypatch, tmp_path):
    path = tmp_path / "off.jsonl"
    monkeypatch.setenv("ELASTICKV_PER_REQUEST_EXPOSURE_PATH", str(path))
    with patch("builtins.open", side_effect=AssertionError("opened output")):
        assert not metadata._PER_REQUEST_EXPOSURE_ENABLED
        # Disabled initialization must not even inspect the runtime config.
        assert metadata.init_per_request_exposure_recorder(object()) is None
        assert metadata.get_per_request_exposure_recorder() is None
    assert not path.exists()


def test_disabled_helper_has_no_new_counts_or_cpu_reads(metadata):
    namespace = {"cdiv": lambda a, b: (a + b - 1) // b}
    _exec([_function(RUNNER, "_collect_base_req_rows_and_global_visible_pair_total")],
          namespace)
    assert namespace["_collect_base_req_rows_and_global_visible_pair_total"](
        scheduled_req_ids=["full"],
        requests={"full": types.SimpleNamespace(elastic_attention_metadata=None)},
        seq_lens_cpu=_NoRead(), kernel_block_size=16, record_quality_exposure=False,
    ) == ([], 0)
    _account_step(metadata, None, [("full", 65, ())], quality=True)
    assert _drain(metadata) == (0, 3)


@pytest.mark.parametrize("parallel", [
    {"world_size": 2}, {"data_parallel_size": 2},
    {"distributed_executor_backend": "mp"},
])
@pytest.mark.parametrize("async_mode", [False, True])
def test_unsupported_topology_rejected_before_open(
    metadata, monkeypatch, tmp_path, parallel, async_mode
):
    monkeypatch.setattr(metadata, "_PER_REQUEST_EXPOSURE_ENABLED", True)
    path = tmp_path / "unsupported.jsonl"
    monkeypatch.setenv("ELASTICKV_PER_REQUEST_EXPOSURE_PATH", str(path))
    with pytest.raises(ValueError, match="TP=DP=1"):
        metadata.init_per_request_exposure_recorder(
            _config(async_mode=async_mode, **parallel)
        )
    assert not path.exists()


def test_async_uni_initializes_recorder(metadata, monkeypatch, tmp_path):
    path = tmp_path / "async.jsonl"
    recorder = _enabled(metadata, monkeypatch, path, async_mode=True)
    assert recorder is metadata.get_per_request_exposure_recorder()
    assert not recorder._active and not recorder._pending
    assert not path.read_text()


def test_async_speculative_rejected_before_open(metadata, monkeypatch, tmp_path):
    monkeypatch.setattr(metadata, "_PER_REQUEST_EXPOSURE_ENABLED", True)
    config = _config(async_mode=True, speculative=object())
    with pytest.raises(ValueError, match="async speculative"):
        metadata.init_per_request_exposure_recorder(config)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("path", ["", "relative.jsonl"])
def test_output_path_required(metadata, monkeypatch, path):
    monkeypatch.setattr(metadata, "_PER_REQUEST_EXPOSURE_ENABLED", True)
    monkeypatch.setenv("ELASTICKV_PER_REQUEST_EXPOSURE_PATH", path)
    with pytest.raises(ValueError, match="new absolute file"):
        metadata.init_per_request_exposure_recorder(_config())


def test_exclusive_file_and_single_owner(metadata, monkeypatch, tmp_path):
    path = tmp_path / "existing.jsonl"
    path.write_text("keep\n")
    with pytest.raises(FileExistsError):
        _enabled(metadata, monkeypatch, path)
    assert path.read_text() == "keep\n"
    recorder = _enabled(metadata, monkeypatch, tmp_path / "new.jsonl")
    with pytest.raises(RuntimeError, match="one per-request"):
        metadata.init_per_request_exposure_recorder(_config())
    recorder.close()


def test_all_target_multiple_steps(metadata, monkeypatch, tmp_path):
    path = tmp_path / "target.jsonl"
    recorder = _enabled(metadata, monkeypatch, path)
    recorder.start("full")
    _account_step(metadata, recorder, [("full", 33, ())])
    _account_step(metadata, recorder, [("full", 65, ())])
    recorder.finish("full", "FINISHED_LENGTH_CAPPED")
    recorder.flush()
    assert _drain(metadata) == (0, 5)
    assert _records(path) == [dict(request_id="full", base_visible_pairs=0,
                                   total_visible_pairs=5, status="completed")]


@pytest.mark.parametrize("profile", [False, True])
def test_mixed_rows_boundaries_and_global_integer_equality(
    metadata, monkeypatch, tmp_path, profile
):
    path = tmp_path / "mixed.jsonl"
    recorder = _enabled(metadata, monkeypatch, path)
    for request_id in ("changing", "full", "long"):
        recorder.start(request_id)
    # ceil(33/16)=3 blocks -> 2 pairs; only BASE pair 0 is visible.
    _account_step(metadata, recorder, [
        ("changing", 33, (0, 2, 8)), ("full", 1, ()), ("long", 96, (1, 2)),
    ], profile=profile)
    # Same request returns to FULL. Partial fifth block -> third pair.
    _account_step(metadata, recorder, [
        ("changing", 65, ()), ("full", 17, ()), ("long", 97, (0, 3, 9)),
    ], profile=profile)
    # A future-only BASE pair must not contribute to the numerator.
    _account_step(metadata, recorder, [("changing", 66, (8,))], profile=profile)
    for request_id in ("changing", "full", "long"):
        recorder.finish(request_id, "FINISHED_STOPPED")
    recorder.flush()
    records = {r["request_id"]: r for r in _records(path)}
    assert [(records[r]["base_visible_pairs"], records[r]["total_visible_pairs"])
            for r in ("changing", "full", "long")] == [(1, 8), (0, 2), (4, 7)]
    assert _drain(metadata) == (5, 17)
    assert (sum(r["base_visible_pairs"] for r in records.values()),
            sum(r["total_visible_pairs"] for r in records.values())) == (5, 17)


def test_capture_excluded_and_global_switch_independent(
    metadata, monkeypatch, tmp_path
):
    path = tmp_path / "capture.jsonl"
    recorder = _enabled(metadata, monkeypatch, path)
    recorder.start("req")
    _account_step(metadata, recorder, [("req", 65, (0, 1))], capture=True)
    assert recorder._active == {"req": [0, 0]}
    assert _drain(metadata) == (0, 0)
    _account_step(metadata, recorder, [("req", 65, (0, 1))], quality=False)
    assert recorder._active == {"req": [2, 3]}
    assert _drain(metadata) == (0, 0)  # Do not turn on the original global flag.


@pytest.mark.parametrize("async_mode", [False, True])
def test_scheduler_completion_cancel_error_idle_and_multiple_intervals(
    metadata, monkeypatch, tmp_path, async_mode
):
    path = tmp_path / "lifecycle.jsonl"
    recorder = _enabled(metadata, monkeypatch, path, async_mode=async_mode)
    scheduler, status = _scheduler(metadata, recorder, async_mode=async_mode)
    intervals = []
    for request_id, finish_status in (
        ("done", status.FINISHED_STOPPED),
        ("cancel", status.FINISHED_ABORTED),
        ("error", status.FINISHED_ERROR),
    ):
        request = _request(request_id, status)
        scheduler.add_request(request)
        scheduler.waiting.remove(request)
        request.status = status.RUNNING
        scheduler.running.append(request)
        _account_step(metadata, recorder, [(request_id, 65, (0,))])
        # Save integers before the real busy->idle method drains global stats.
        stats = metadata._quality_exposure_cumulative_stats
        intervals.append((stats.global_base_visible_pairs,
                          stats.global_total_visible_pairs))
        scheduler.finish_requests(request_id, finish_status)
        scheduler.finish_requests(request_id, finish_status)  # duplicate notification
        scheduler._observe_run_summary_queue_state()
        assert not recorder._active
        if not async_mode:
            assert not recorder._pending
        assert not scheduler.requests
    never_executed = _request("waiting-cancel", status)
    scheduler.add_request(never_executed)
    scheduler.finish_requests("waiting-cancel", status.FINISHED_ABORTED)
    if async_mode:
        assert not path.read_text() and len(recorder._pending) == 4
        scheduler.shutdown()
    records = _records(path)
    assert [r["status"] for r in records] == [
        "completed", "cancelled", "failed", "cancelled"
    ]
    assert len({r["request_id"] for r in records}) == 4
    assert records[-1]["total_visible_pairs"] == 0
    assert (sum(r["base_visible_pairs"] for r in records),
            sum(r["total_visible_pairs"] for r in records)) == (
                sum(b for b, _ in intervals), sum(t for _, t in intervals)) == (3, 9)


def test_final_completion_without_another_worker_step(metadata, monkeypatch, tmp_path):
    path = tmp_path / "last.jsonl"
    recorder = _enabled(metadata, monkeypatch, path)
    scheduler, status = _scheduler(metadata, recorder)
    request = _request("last", status)
    scheduler.add_request(request)
    scheduler.waiting.remove(request)  # It was admitted before model execution.
    _account_step(metadata, recorder, [("last", 1, ())])
    request.status = status.FINISHED_STOPPED
    scheduler._free_request(request)  # Same hook as normal model-output completion.
    scheduler._observe_run_summary_queue_state()
    assert len(_records(path)) == 1
    assert not recorder._active


def test_delayed_kv_free_does_not_delay_or_duplicate_record(
    metadata, monkeypatch, tmp_path
):
    path = tmp_path / "delayed.jsonl"
    recorder = _enabled(metadata, monkeypatch, path)
    scheduler, status = _scheduler(metadata, recorder)
    scheduler._connector_finished = lambda req: (True, None)
    request = _request("delayed", status)
    scheduler.add_request(request)
    _account_step(metadata, recorder, [("delayed", 17, (0,))])
    scheduler.finish_requests("delayed", status.FINISHED_STOPPED)
    assert request.request_id in scheduler.requests
    assert len(_records(path)) == 1
    scheduler.finish_requests("delayed", status.FINISHED_ABORTED)
    scheduler._free_blocks(request)
    scheduler._observe_run_summary_queue_state()
    assert len(_records(path)) == 1


def test_zero_length_and_padded_rows(metadata, monkeypatch, tmp_path):
    path = tmp_path / "zero.jsonl"
    recorder = _enabled(metadata, monkeypatch, path)
    recorder.start("zero")
    _account_step(metadata, recorder, [("zero", 0, ()), (None, 1000, ())])
    assert recorder._active == {"zero": [0, 0]}
    assert _drain(metadata) == (0, 0)
    recorder.finish("zero", "FINISHED_IGNORED")
    recorder.flush()
    assert _records(path)[0]["status"] == "ignored"


@pytest.mark.parametrize("async_mode", [False, True])
def test_buffered_completions_shutdown_and_id_reuse(
    metadata, monkeypatch, tmp_path, async_mode
):
    path = tmp_path / "buffered.jsonl"
    recorder = _enabled(metadata, monkeypatch, path, async_mode=async_mode)
    for _ in range(300):
        recorder.start("reused-id")
        recorder.finish("reused-id", "FINISHED_STOPPED")
        assert not recorder._active
    assert len(recorder._pending) == 300
    assert not _records(path)
    recorder.start("interrupted")
    _account_step(metadata, recorder, [("interrupted", 33, (0,))])
    scheduler, _ = _scheduler(metadata, recorder, async_mode=async_mode)
    scheduler.shutdown()
    scheduler.shutdown()
    records = _records(path)
    assert len(records) == 301
    assert records[-1] == dict(request_id="interrupted", base_visible_pairs=1,
                               total_visible_pairs=2, status="interrupted")
    assert not recorder._active and not recorder._pending
    assert recorder._output.closed
    assert (sum(r["base_visible_pairs"] for r in records),
            sum(r["total_visible_pairs"] for r in records)) == _drain(metadata)


@pytest.mark.parametrize("end", ["idle", "shutdown"])
@pytest.mark.parametrize("async_mode", [False, True])
def test_more_than_128_completions_only_write_at_idle_or_shutdown(
    metadata, monkeypatch, tmp_path, end, async_mode
):
    path = tmp_path / "busy.jsonl"
    recorder = _enabled(metadata, monkeypatch, path, async_mode=async_mode)
    scheduler, status = _scheduler(metadata, recorder, async_mode=async_mode)
    metadata._QUALITY_EXPOSURE_STATS_ENABLED = True
    keeper = _request("keeper", status)
    scheduler.add_request(keeper)
    recorder.add_base("keeper", 2)
    recorder.add_total("keeper", 5)
    metadata.record_quality_exposure_step(
        global_base_visible_pairs_this_step=2,
        global_total_visible_pairs_this_step=5,
    )
    with patch.object(recorder, "flush", side_effect=AssertionError("busy I/O")), \
         patch("json.dumps", side_effect=AssertionError("busy JSON")):
        for i in range(300):
            request_id = f"completed-{i}"
            scheduler.add_request(_request(request_id, status))
            recorder.add_base(request_id, 1)
            recorder.add_total(request_id, 3)
            metadata.record_quality_exposure_step(
                global_base_visible_pairs_this_step=1,
                global_total_visible_pairs_this_step=3,
            )
            scheduler.finish_requests(request_id, status.FINISHED_STOPPED)
    assert len(recorder._pending) == 300
    assert not path.read_text()
    stats = metadata._quality_exposure_cumulative_stats
    expected = stats.global_base_visible_pairs, stats.global_total_visible_pairs
    if end == "idle":
        scheduler.finish_requests("keeper", status.FINISHED_STOPPED)
        if async_mode:
            assert not path.read_text() and len(recorder._pending) == 301
            scheduler.shutdown()
    else:
        scheduler.shutdown()
    records = _records(path)
    assert len(records) == len({r["request_id"] for r in records}) == 301
    assert records[-1]["status"] == (
        "completed" if end == "idle" else "interrupted"
    )
    assert not recorder._active and not recorder._pending
    assert (sum(r["base_visible_pairs"] for r in records),
            sum(r["total_visible_pairs"] for r in records)) == expected == (302, 905)


def test_reused_request_id_starts_fresh_counters_after_finish(
    metadata, monkeypatch, tmp_path
):
    path = tmp_path / "reused.jsonl"
    recorder = _enabled(metadata, monkeypatch, path)
    scheduler, status = _scheduler(metadata, recorder)
    scheduler.add_request(_request("same-id", status))
    old_counters = recorder._active["same-id"]
    _account_step(metadata, recorder, [("same-id", 33, (0,))])
    scheduler.finish_requests("same-id", status.FINISHED_STOPPED)
    scheduler.add_request(_request("same-id", status))
    assert recorder._active["same-id"] == [0, 0]
    assert recorder._active["same-id"] is not old_counters
    _account_step(metadata, recorder, [("same-id", 65, ())])
    scheduler.finish_requests("same-id", status.FINISHED_ABORTED)
    assert [(r["base_visible_pairs"], r["total_visible_pairs"], r["status"])
            for r in _records(path)] == [(1, 2, "completed"), (0, 3, "cancelled")]


@pytest.mark.parametrize("async_mode", [False, True])
def test_repeated_preemption_and_resume_keep_one_request_record(
    metadata, monkeypatch, tmp_path, async_mode
):
    path = tmp_path / "preempted.jsonl"
    recorder = _enabled(metadata, monkeypatch, path, async_mode=async_mode)
    scheduler, status = _scheduler(metadata, recorder, async_mode=async_mode)
    request = _request("preempted", status)
    scheduler.add_request(request)
    counters = recorder._active[request.request_id]
    with patch.object(scheduler, "_free_request",
                      side_effect=AssertionError("preemption ended request")):
        for seq_len, base in ((33, (0,)), (65, ()), (97, (0, 3))):
            scheduler.waiting.remove(request)
            request.status = status.RUNNING
            _account_step(metadata, recorder, [(request.request_id, seq_len, base)])
            # The real caller removes the running entry before preemption.
            scheduler._preempt_request(request, 0.0)
            scheduler._observe_run_summary_queue_state()
            assert request.status == status.PREEMPTED
            assert scheduler.requests[request.request_id] is request
            assert recorder._active[request.request_id] is counters
            assert not recorder._pending and not path.read_text()
    assert request.num_preemptions == 3
    scheduler.waiting.remove(request)
    request.status = status.RUNNING
    scheduler.running.append(request)
    _account_step(metadata, recorder, [(request.request_id, 65, ())])
    stats = metadata._quality_exposure_cumulative_stats
    expected = stats.global_base_visible_pairs, stats.global_total_visible_pairs
    scheduler.finish_requests(request.request_id, status.FINISHED_STOPPED)
    if async_mode:
        assert not path.read_text()
        scheduler.shutdown()
    assert _records(path) == [dict(
        request_id=request.request_id, base_visible_pairs=3,
        total_visible_pairs=12, status="completed",
    )]
    assert expected == (3, 12)


def test_initializer_assignments_share_one_recorder_and_output(
    metadata, monkeypatch, tmp_path
):
    path = tmp_path / "shared.jsonl"
    monkeypatch.setattr(metadata, "_PER_REQUEST_EXPOSURE_ENABLED", True)
    monkeypatch.setenv("ELASTICKV_PER_REQUEST_EXPOSURE_PATH", str(path))

    def assignment(source, class_name):
        cls = next(n for n in ast.parse(source.read_text()).body
                   if isinstance(n, ast.ClassDef) and n.name == class_name)
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                    and n.name == "__init__")
        return next(n for n in init.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Attribute)
                            and t.attr == "_per_request_exposure" for t in n.targets))

    runner_assignment = assignment(RUNNER, "GPUModelRunner")
    scheduler_assignment = assignment(SCHEDULER, "Scheduler")
    runner = types.SimpleNamespace()
    scheduler = types.SimpleNamespace()
    namespace = dict(metadata.__dict__, vllm_config=_config(), self=runner)
    with patch("builtins.open", wraps=open) as opened:
        _exec([runner_assignment], namespace)
        namespace["self"] = scheduler
        _exec([scheduler_assignment], namespace)
        assert opened.call_count == 1
    recorder = runner._per_request_exposure
    assert scheduler._per_request_exposure is recorder
    assert metadata.get_per_request_exposure_recorder() is recorder
    scheduler._per_request_exposure.start("shared")
    runner._per_request_exposure.add_base("shared", 1)
    runner._per_request_exposure.add_total("shared", 3)
    scheduler._per_request_exposure.finish("shared", "FINISHED_STOPPED")
    with patch.object(recorder._output, "write", wraps=recorder._output.write) as wrote:
        scheduler._per_request_exposure.flush()
        scheduler._per_request_exposure.flush()
        assert wrote.call_count == 1
    assert _records(path) == [dict(
        request_id="shared", base_visible_pairs=1,
        total_visible_pairs=3, status="completed",
    )]


def test_no_serialization_or_io_during_steps(metadata, monkeypatch, tmp_path):
    recorder = _enabled(metadata, monkeypatch, tmp_path / "no-hot-io.jsonl")
    recorder.start("req")
    with patch("json.dumps", side_effect=AssertionError("per-step JSON")), \
         patch.object(recorder, "flush", side_effect=AssertionError("per-step I/O")):
        _account_step(metadata, recorder, [("req", 65, (0, 1))])
        _account_step(metadata, recorder, [("req", 66, ())])
    assert recorder._active["req"] == [2, 6]


@pytest.mark.parametrize("async_mode", [False, True])
def test_disabled_lifecycle_has_no_recorder_work(metadata, tmp_path, async_mode):
    scheduler, status = _scheduler(metadata, None, async_mode=async_mode)
    request = _request("off", status)
    with patch.object(metadata.PerRequestExposureRecorder, "start",
                      side_effect=AssertionError):
        scheduler.add_request(request)
        scheduler.finish_requests("off", status.FINISHED_ABORTED)
        scheduler._observe_run_summary_queue_state()
        scheduler.shutdown()
    assert metadata.get_per_request_exposure_recorder() is None
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("terminal, cancel", [
    ("FINISHED_STOPPED", False), ("FINISHED_ABORTED", True),
    ("FINISHED_ERROR", False),
])
def test_async_uni_two_batches_finish_before_late_output(
    metadata, monkeypatch, tmp_path, terminal, cancel
):
    path = tmp_path / "inflight.jsonl"
    recorder = _enabled(metadata, monkeypatch, path, async_mode=True)
    with _async_uni_engine(metadata, recorder, terminal) as state:
        engine = state.engine
        with patch("json.dumps", side_effect=AssertionError("serving JSON")), \
             patch.object(recorder, "flush", side_effect=AssertionError("serving I/O")):
            assert engine.step_with_batch_queue() == (None, True)
            assert recorder._active["req"] == [1, 2]
            assert not engine.batch_queue[-1][0].done()
            if cancel:
                engine.aborts_queue.put(["req"])
            engine.step_with_batch_queue()  # B1 counts before B0 terminates req.
            assert not state.scheduler.running and not state.scheduler.waiting
            assert len(engine.batch_queue) == 1
            assert not engine.batch_queue[-1][0].done()
            assert not recorder._active and len(recorder._pending) == 1
            assert recorder._pending[0][1:3] == (3, 5)
            pending = tuple(recorder._pending)
            state.gates[1].set()
            engine.step_with_batch_queue()  # Consume B1's late output.
            assert not engine.batch_queue
            assert tuple(recorder._pending) == pending
            state.scheduler._observe_run_summary_queue_state()
            assert not path.read_text()  # Even true idle does not write in async.
        assert state.metadata_threads == [get_ident(), get_ident()]
        assert len(state.output_threads) == 2
        assert all(t != get_ident() for t in state.output_threads)
        engine.shutdown()
        assert state.worker_stopped and recorder._output.closed
        records = _records(path)
        assert len(records) == 1
        assert records[0]["status"] == {
            "FINISHED_STOPPED": "completed", "FINISHED_ABORTED": "cancelled",
            "FINISHED_ERROR": "failed",
        }[terminal]
        intervals = [tuple(map(int, re.search(
            r"global_base_visible_pairs=(\d+) global_total_visible_pairs=(\d+)",
            line,
        ).groups())) for line in state.logs if "[QualityExposure]" in line]
        assert intervals
        assert (sum(r["base_visible_pairs"] for r in records),
                sum(r["total_visible_pairs"] for r in records)) == (
                    sum(b for b, _ in intervals), sum(t for _, t in intervals)
                ) == (3, 5)


def test_async_shutdown_retains_interrupted_counts_with_pending_output(
    metadata, monkeypatch, tmp_path
):
    path = tmp_path / "pending-shutdown.jsonl"
    recorder = _enabled(metadata, monkeypatch, path, async_mode=True)
    with _async_uni_engine(metadata, recorder, "FINISHED_STOPPED") as state:
        state.engine.step_with_batch_queue()
        future = state.engine.batch_queue[-1][0]
        assert not future.done()
        state.engine.shutdown()
        records = _records(path)
        assert records == [dict(request_id="req", base_visible_pairs=1,
                                total_visible_pairs=2, status="interrupted")]
        state.gates[0].set()
        future.result(timeout=5)  # Real get_output does not touch closed recorder.
        assert _records(path) == records
        assert _drain(metadata) == (1, 2)


def test_metadata_failure_is_partial_not_a_complete_run(
    metadata, monkeypatch, tmp_path
):
    path = tmp_path / "partial.jsonl"
    recorder = _enabled(metadata, monkeypatch, path, async_mode=True)
    scheduler, status = _scheduler(metadata, recorder, async_mode=True)
    scheduler.add_request(_request("partial", status))
    with (
        patch.object(recorder, "add_base", side_effect=RuntimeError("metadata failed")),
        pytest.raises(RuntimeError, match="metadata failed"),
    ):
        _account_step(metadata, recorder, [("partial", 65, (0,))])
    assert _drain(metadata) == (0, 0)  # Whole-step global commit was not reached.
    scheduler.shutdown()
    record = _records(path)[0]
    assert record["status"] == "interrupted"
    assert record["total_visible_pairs"] == 3
    # This failed interval is deliberately not asserted to conserve integers;
    # an interrupted metadata build cannot be accepted as a successful run.
