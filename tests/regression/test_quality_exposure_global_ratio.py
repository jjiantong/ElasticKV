# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import re
import types
from dataclasses import dataclass

import pytest
import torch

from vllm.v1.attention import elastic_metadata
from vllm.v1.attention.elastic_metadata import (
    ElasticAttentionRequestMetadata,
    compute_base_exec_debug_row_stats,
)
from vllm.v1.worker.gpu_model_runner import (
    _collect_base_req_rows_and_global_visible_pair_total,
)


@dataclass(frozen=True)
class _Row:
    total_pairs: int
    base_pairs: int = 0


@pytest.fixture(autouse=True)
def _enable_fresh_quality_exposure_stats(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(elastic_metadata, "_QUALITY_EXPOSURE_STATS_ENABLED", True)
    monkeypatch.setattr(
        elastic_metadata,
        "_quality_exposure_cumulative_stats",
        elastic_metadata.QualityExposureCumulativeStats(),
    )


def _record_step(rows: list[_Row]) -> None:
    block_size = 1
    scheduled_req_ids = [f"req-{idx}" for idx in range(len(rows))]
    requests = {}
    for req_id, row in zip(scheduled_req_ids, rows):
        metadata = None
        if row.base_pairs:
            base_pair_ids = tuple(range(row.base_pairs))
            metadata = ElasticAttentionRequestMetadata(
                base_pair_ids_in_req=base_pair_ids,
                base_pair_block_ids=base_pair_ids,
            )
        requests[req_id] = types.SimpleNamespace(
            elastic_attention_metadata=metadata
        )

    seq_lens_cpu = torch.tensor(
        [row.total_pairs * 2 * block_size for row in rows],
        dtype=torch.int32,
    )
    base_req_rows, global_total_visible_pairs = (
        _collect_base_req_rows_and_global_visible_pair_total(
            scheduled_req_ids=scheduled_req_ids,
            requests=requests,
            seq_lens_cpu=seq_lens_cpu,
            kernel_block_size=block_size,
            record_quality_exposure=True,
        )
    )

    global_base_visible_pairs = 0
    for req_idx, _, metadata in base_req_rows:
        row_stats = compute_base_exec_debug_row_stats(
            num_logical_blocks=int(seq_lens_cpu[req_idx].item()),
            base_pair_ids_in_req=metadata.base_pair_ids_in_req,
        )
        assert row_stats is not None
        _, num_base_pairs, _ = row_stats
        global_base_visible_pairs += num_base_pairs

    elastic_metadata.record_quality_exposure_step(
        global_base_visible_pairs_this_step=global_base_visible_pairs,
        global_total_visible_pairs_this_step=global_total_visible_pairs,
    )


def _run_steps(steps: list[list[_Row]]) -> tuple[int, int, float]:
    for rows in steps:
        _record_step(rows)
    summary = elastic_metadata.drain_quality_exposure_summary()
    assert summary is not None
    assert "mixed_" not in summary
    assert "native_visible_pairs" not in summary
    match = re.search(
        r"global_base_visible_pairs=(\d+) "
        r"global_total_visible_pairs=(\d+) "
        r"global_base_visible_pair_ratio=([-+0-9.eE]+)",
        summary,
    )
    assert match is not None
    return int(match[1]), int(match[2]), float(match[3])


def test_all_full_step_contributes_global_denominator() -> None:
    assert _run_steps([[_Row(total_pairs=100)]]) == (0, 100, 0.0)


def test_mixed_step_counts_base_and_full_pairs() -> None:
    assert _run_steps([[_Row(total_pairs=100, base_pairs=20)]]) == (
        20,
        100,
        0.2,
    )


def test_full_only_row_in_base_active_step_contributes_denominator() -> None:
    assert _run_steps(
        [[_Row(total_pairs=20, base_pairs=20), _Row(total_pairs=80)]]
    ) == (20, 100, 0.2)


def test_all_full_then_mixed_uses_global_denominator() -> None:
    assert _run_steps(
        [
            [_Row(total_pairs=100)],
            [_Row(total_pairs=100, base_pairs=20)],
        ]
    ) == (20, 200, 0.1)


def test_multiple_all_full_steps_before_mixed_are_counted() -> None:
    base, total, ratio = _run_steps(
        [
            [_Row(total_pairs=100)],
            [_Row(total_pairs=100)],
            [_Row(total_pairs=100, base_pairs=20)],
        ]
    )
    assert (base, total) == (20, 300)
    assert ratio == pytest.approx(20 / 300, abs=5e-7)


def test_entire_all_full_run_has_positive_denominator() -> None:
    base, total, ratio = _run_steps(
        [
            [_Row(total_pairs=100)],
            [_Row(total_pairs=50)],
            [_Row(total_pairs=25)],
        ]
    )
    assert base == 0
    assert total == 175
    assert total > 0
    assert ratio == 0.0


def test_cudagraph_capture_gate_excludes_denominator() -> None:
    base_req_rows, total = _collect_base_req_rows_and_global_visible_pair_total(
        scheduled_req_ids=["full"],
        requests={
            "full": types.SimpleNamespace(elastic_attention_metadata=None)
        },
        seq_lens_cpu=torch.tensor([200], dtype=torch.int32),
        kernel_block_size=1,
        record_quality_exposure=False,
    )
    assert base_req_rows == []
    assert total == 0
