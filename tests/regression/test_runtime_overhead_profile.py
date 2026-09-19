# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_profile_module():
    path = ROOT / "vllm/v1/runtime_overhead_profile.py"
    spec = importlib.util.spec_from_file_location("runtime_overhead_profile_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


profile_mod = _load_profile_module()


def _load_summarizer():
    path = ROOT / "scripts/evaluation/summarize_runtime_overhead_profile.py"
    spec = importlib.util.spec_from_file_location("runtime_overhead_summarizer", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_profile_disabled_env_creates_no_aggregate(monkeypatch):
    monkeypatch.delenv(profile_mod.RUNTIME_OVERHEAD_PROFILE_ENV, raising=False)
    assert profile_mod._enabled_from_env() is False
    monkeypatch.setattr(profile_mod, "_RUNTIME_OVERHEAD_PROFILE", None)
    assert profile_mod.get_runtime_overhead_profile() is None
    assert profile_mod.get_active_runtime_overhead_profile() is None


def test_profile_arms_once_excludes_startup_and_dumps_once(monkeypatch):
    profile = profile_mod.RuntimeOverheadProfile()
    monkeypatch.setattr(profile_mod, "_RUNTIME_OVERHEAD_PROFILE", profile)

    # Dummy/capture-time consumers see no active profile before real schedule().
    assert profile_mod.get_active_runtime_overhead_profile() is None
    assert profile.worker_elastic_metadata_calls == 0

    profile.arm()
    assert profile_mod.get_active_runtime_overhead_profile() is profile
    profile.scheduler_steps = 3
    profile.worker_elastic_metadata_calls = 2

    # A later busy interval must not reset the benchmark-lifetime aggregate.
    profile.arm()
    assert profile.scheduler_steps == 3
    assert profile.worker_elastic_metadata_calls == 2

    summary = profile.claim_summary(source="engine_core", tensor_parallel_size=1)
    assert summary is not None
    prefix, encoded = summary.split(" ", 1)
    assert prefix == profile_mod.RUNTIME_OVERHEAD_PROFILE_PREFIX
    payload = json.loads(encoded)
    assert payload["scheduler_steps"] == 3
    assert payload["metadata"]["worker_calls"] == 2
    assert profile.claim_summary(source="engine_core", tensor_parallel_size=1) is None


def test_offline_summarizer_preserves_raw_and_computes_disjoint_totals():
    summarizer = _load_summarizer()
    payload = {
        "version": 1,
        "source": "engine_core",
        "pid": 123,
        "tensor_parallel_size": 1,
        "scheduler_steps": 10,
        "worker_execute_calls": 10,
        "nonempty_model_steps": 8,
        "control": {
            "shortage_probe_calls": 4,
            "shortage_probe_time_ns": 1_000_000,
            "demotion_planning_calls": 2,
            "demotion_planning_time_ns": 2_000_000,
            "promotion_planning_calls": 10,
            "promotion_planning_time_ns": 3_000_000,
            "restore_source_prep_calls": 10,
            "restore_source_prep_time_ns": 4_000_000,
            "async_issue_calls": 1,
            "async_issue_time_ns": 5_000_000,
        },
        "demotion": {
            "transition_invocations": 2,
            "transition_time_ns": 20_000_000,
            "successful_batches": 1,
            "demoted_pairs": 16,
        },
        "metadata": {
            "scheduler_calls": 10,
            "scheduler_time_ns": 6_000_000,
            "worker_calls": 8,
            "worker_time_ns": 7_000_000,
            "backend_calls": 8,
            "backend_time_ns": 8_000_000,
        },
        "promotion": {"successful_issue_count": 1, "promoted_pairs": 4},
        "base_visible_pairs": 25,
        "total_visible_pairs": 100,
        "native_preemptions": 0,
    }
    log = f"INFO {summarizer.SUMMARY_PREFIX} {json.dumps(payload)}\n"
    assert summarizer.parse_summary_lines(log) == [payload]

    result = summarizer.summarize(payload)
    derived = result["derived"]
    assert result["raw"] == payload
    assert derived["control"]["total_time_ns"] == 15_000_000
    assert derived["control"]["amortized_ms_per_step"] == 1.5
    assert derived["demotion"]["trigger_share_percent"] == 20.0
    assert derived["demotion"]["cost_per_call_ms"] == 10.0
    assert derived["metadata"]["total_time_ns"] == 21_000_000
    assert derived["metadata"]["amortized_ms_per_step"] == 2.1
    assert derived["total_critical_path"]["time_ns"] == 56_000_000
    assert derived["total_critical_path"]["amortized_ms_per_step"] == 5.6
    assert derived["base_exposure_ratio"] == 0.25
    assert all(derived["sanity"].values())
