# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any


class _ElasticTPDemotionOrchestrator:
    """Engine-side two-phase orchestration for destructive TP demotion."""

    def __init__(self, expected_participant_count: int) -> None:
        if expected_participant_count <= 1:
            raise ValueError("TP demotion orchestration requires multiple workers")
        self._expected_participant_count = expected_participant_count
        self._transaction_ids = itertools.count()

    def _check_participant_count(self, results: list[Any], phase: str) -> None:
        if len(results) != self._expected_participant_count:
            raise RuntimeError(
                "Elastic TP demotion received an unexpected worker result count: "
                f"phase={phase} expected={self._expected_participant_count} "
                f"actual={len(results)}"
            )

    def run(
        self,
        collective_rpc: Callable[..., list[Any]],
        pair_gpu_block_id1: list[int],
        pair_gpu_block_id2: list[int],
    ) -> list[Any]:
        transaction_id = next(self._transaction_ids)
        prepare_results = collective_rpc(
            "hotpath_prepare_native_full_pairs_to_base_sync",
            args=(
                transaction_id,
                pair_gpu_block_id1,
                pair_gpu_block_id2,
            ),
        )
        self._check_participant_count(prepare_results, "prepare")
        if not all(
            bool(getattr(result, "success", False)) for result in prepare_results
        ):
            # Successful participants retain at most one small prepared slot. A
            # later PREPARE atomically replaces it, so no abort RPC is needed.
            return prepare_results

        execute_results = collective_rpc(
            "hotpath_execute_prepared_native_full_pairs_to_base_sync",
            args=(transaction_id,),
        )
        self._check_participant_count(execute_results, "execute")

        expected_pairs = len(pair_gpu_block_id1)
        for result in execute_results:
            if not bool(getattr(result, "success", False)):
                raise RuntimeError(
                    "Elastic TP demotion EXECUTE returned a recoverable failure "
                    "after destructive mutation became possible"
                )
            if int(getattr(result, "demoted_pairs", -1)) != expected_pairs:
                raise RuntimeError(
                    "Elastic TP demotion EXECUTE returned an unexpected pair count: "
                    f"expected={expected_pairs} "
                    f"actual={getattr(result, 'demoted_pairs', None)}"
                )
        return execute_results
