#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Summarize one ElasticKV runtime-overhead aggregate from a server log."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

SUMMARY_PREFIX = "ELASTICKV_RUNTIME_OVERHEAD_PROFILE_SUMMARY"
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def parse_summary_lines(text: str) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = ANSI_ESCAPE.sub("", raw_line)
        marker_index = line.find(SUMMARY_PREFIX)
        if marker_index < 0:
            continue
        encoded = line[marker_index + len(SUMMARY_PREFIX) :].strip()
        summaries.append(json.loads(encoded))
    return summaries


def _component_metrics(
    calls: int, time_ns: int, scheduler_steps: int
) -> dict[str, Any]:
    return {
        "calls": calls,
        "time_ns": time_ns,
        "trigger_share_percent": (
            calls / scheduler_steps * 100.0 if scheduler_steps else None
        ),
        "cost_per_call_ms": time_ns / calls / 1e6 if calls else None,
        "amortized_ms_per_step": (
            time_ns / scheduler_steps / 1e6 if scheduler_steps else None
        ),
    }


def summarize(payload: dict[str, Any]) -> dict[str, Any]:
    scheduler_steps = int(payload["scheduler_steps"])
    control = payload["control"]
    demotion = payload["demotion"]
    metadata = payload["metadata"]

    control_specs = {
        "shortage_probe": ("shortage_probe_calls", "shortage_probe_time_ns"),
        "demotion_planning": (
            "demotion_planning_calls",
            "demotion_planning_time_ns",
        ),
        "promotion_planning": (
            "promotion_planning_calls",
            "promotion_planning_time_ns",
        ),
        "restore_source_prep": (
            "restore_source_prep_calls",
            "restore_source_prep_time_ns",
        ),
        "async_issue": ("async_issue_calls", "async_issue_time_ns"),
    }
    control_subregions = {
        name: _component_metrics(
            int(control[calls_key]),
            int(control[time_key]),
            scheduler_steps,
        )
        for name, (calls_key, time_key) in control_specs.items()
    }
    control_time_ns = sum(item["time_ns"] for item in control_subregions.values())

    metadata_specs = {
        "scheduler": ("scheduler_calls", "scheduler_time_ns"),
        "worker": ("worker_calls", "worker_time_ns"),
        "backend": ("backend_calls", "backend_time_ns"),
    }
    metadata_subregions = {
        name: _component_metrics(
            int(metadata[calls_key]),
            int(metadata[time_key]),
            scheduler_steps,
        )
        for name, (calls_key, time_key) in metadata_specs.items()
    }
    metadata_time_ns = sum(item["time_ns"] for item in metadata_subregions.values())

    demotion_metrics = _component_metrics(
        int(demotion["transition_invocations"]),
        int(demotion["transition_time_ns"]),
        scheduler_steps,
    )
    demotion_metrics.update(
        successful_batches=int(demotion["successful_batches"]),
        demoted_pairs=int(demotion["demoted_pairs"]),
    )

    total_critical_path_time_ns = (
        control_time_ns + demotion_metrics["time_ns"] + metadata_time_ns
    )
    total_visible_pairs = int(payload["total_visible_pairs"])
    base_visible_pairs = int(payload["base_visible_pairs"])

    return {
        "raw": payload,
        "derived": {
            "control": {
                "subregions": control_subregions,
                "total_time_ns": control_time_ns,
                "amortized_ms_per_step": (
                    control_time_ns / scheduler_steps / 1e6 if scheduler_steps else None
                ),
            },
            "demotion": demotion_metrics,
            "metadata": {
                "subregions": metadata_subregions,
                "total_time_ns": metadata_time_ns,
                "amortized_ms_per_step": (
                    metadata_time_ns / scheduler_steps / 1e6
                    if scheduler_steps
                    else None
                ),
            },
            "total_critical_path": {
                "time_ns": total_critical_path_time_ns,
                "amortized_ms_per_step": (
                    total_critical_path_time_ns / scheduler_steps / 1e6
                    if scheduler_steps
                    else None
                ),
            },
            "base_exposure_ratio": (
                base_visible_pairs / total_visible_pairs
                if total_visible_pairs
                else None
            ),
            "sanity": {
                "tp1": int(payload["tensor_parallel_size"]) == 1,
                "scheduler_worker_execute_match": (
                    int(payload["worker_execute_calls"]) == scheduler_steps
                ),
                "nonempty_worker_metadata_match": (
                    int(payload["nonempty_model_steps"])
                    == int(metadata["worker_calls"])
                ),
                "demotion_invocations_cover_successes": (
                    int(demotion["transition_invocations"])
                    >= int(demotion["successful_batches"])
                ),
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("server_log", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    summaries = parse_summary_lines(args.server_log.read_text(encoding="utf-8"))
    if len(summaries) != 1:
        parser.error(
            f"expected exactly one {SUMMARY_PREFIX} record, found {len(summaries)}"
        )
    result = summarize(summaries[0])
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        args.output.write_text(encoded, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
