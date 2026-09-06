# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any


def _validate_elastic_topology(vllm_config: Any, *, use_v2_model_runner: bool) -> int:
    """Validate the deliberately narrow ElasticKV distributed support scope.

    Returns the number of TP participants in this EngineCore replica.  Dense
    internal DP creates one EngineCore per replica, so DP is intentionally not
    part of this count.
    """
    parallel_config = vllm_config.parallel_config
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config

    if use_v2_model_runner:
        raise RuntimeError("ELASTIC_TRITON_ATTN does not support the V2 model runner")
    if model_config.is_moe:
        raise RuntimeError("ELASTIC_TRITON_ATTN does not support MoE models")
    if parallel_config.enable_expert_parallel or parallel_config.enable_eplb:
        raise RuntimeError(
            "ELASTIC_TRITON_ATTN does not support expert parallelism or EPLB"
        )
    if parallel_config.pipeline_parallel_size != 1:
        raise RuntimeError("ELASTIC_TRITON_ATTN requires pipeline_parallel_size=1")
    if parallel_config.prefill_context_parallel_size != 1:
        raise RuntimeError(
            "ELASTIC_TRITON_ATTN does not support prefill context parallelism"
        )
    if parallel_config.decode_context_parallel_size != 1:
        raise RuntimeError(
            "ELASTIC_TRITON_ATTN does not support decode context parallelism"
        )
    if parallel_config.nnodes != 1:
        raise RuntimeError("ELASTIC_TRITON_ATTN supports only single-node execution")
    if parallel_config.data_parallel_backend != "mp":
        raise RuntimeError(
            "ELASTIC_TRITON_ATTN supports only the internal multiprocessing "
            "data-parallel backend"
        )
    if (
        parallel_config.data_parallel_external_lb
        or parallel_config.data_parallel_hybrid_lb
    ):
        raise RuntimeError(
            "ELASTIC_TRITON_ATTN does not support external or hybrid "
            "data-parallel launch modes"
        )

    tp_size = parallel_config.tensor_parallel_size
    executor_backend = parallel_config.distributed_executor_backend
    supported_executor_backends = {"uni", "mp"} if tp_size == 1 else {"mp"}
    if executor_backend not in supported_executor_backends:
        expected = "'uni' or 'mp'" if tp_size == 1 else "'mp'"
        raise RuntimeError(
            "ELASTIC_TRITON_ATTN requires the "
            f"{expected} executor backend for TP={tp_size}; "
            f"got {executor_backend!r}"
        )

    # Under the supported PP=PCP=1, world_size must be exactly the number of
    # workers in this TP replica. In particular, world_size_across_dp must not
    # be used for Elastic quorum or two-phase demotion.
    if parallel_config.world_size != tp_size:
        raise RuntimeError(
            "ELASTIC_TRITON_ATTN worker topology is not replica-local TP: "
            f"world_size={parallel_config.world_size} TP={tp_size}"
        )
    if cache_config.kv_offloading_size is None:
        raise RuntimeError(
            "ELASTIC_TRITON_ATTN requires native CPU KV offloading; set "
            "kv_offloading_size"
        )
    if cache_config.kv_offloading_backend != "native":
        raise RuntimeError(
            "ELASTIC_TRITON_ATTN requires kv_offloading_backend='native'"
        )
    kv_transfer_config = vllm_config.kv_transfer_config
    if (
        kv_transfer_config is None
        or kv_transfer_config.kv_connector != "OffloadingConnector"
    ):
        raise RuntimeError(
            "ELASTIC_TRITON_ATTN requires the native OffloadingConnector"
        )
    if kv_transfer_config.kv_role != "kv_both":
        raise RuntimeError(
            "ELASTIC_TRITON_ATTN requires OffloadingConnector role 'kv_both'"
        )
    if (
        kv_transfer_config.kv_connector_extra_config.get(
            "spec_name", "CPUOffloadingSpec"
        )
        != "CPUOffloadingSpec"
    ):
        raise RuntimeError("ELASTIC_TRITON_ATTN requires the native CPUOffloadingSpec")
    return tp_size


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
