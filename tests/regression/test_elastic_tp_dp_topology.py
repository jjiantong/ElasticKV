# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import pytest


ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_topology_module():
    name = "elastic_tp_dp_topology_under_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "vllm/v1/engine/elastic_demotion.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _config(*, tp: int = 1, dp: int = 1, **overrides):
    parallel = SimpleNamespace(
        tensor_parallel_size=tp,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        data_parallel_size=dp,
        data_parallel_backend="mp",
        data_parallel_external_lb=False,
        data_parallel_hybrid_lb=False,
        enable_expert_parallel=False,
        enable_eplb=False,
        distributed_executor_backend="uni" if tp == 1 else "mp",
        nnodes=1,
        world_size=tp,
        world_size_across_dp=tp * dp,
        data_parallel_index=0,
    )
    model = SimpleNamespace(is_moe=False)
    cache = SimpleNamespace(
        kv_offloading_size=20.0,
        kv_offloading_backend="native",
    )
    transfer = SimpleNamespace(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={},
    )

    for key, value in overrides.items():
        owner_name, field = key.split("__", 1)
        owner = {
            "parallel": parallel,
            "model": model,
            "cache": cache,
            "transfer": transfer,
        }[owner_name]
        setattr(owner, field, value)
    return SimpleNamespace(
        parallel_config=parallel,
        model_config=model,
        cache_config=cache,
        kv_transfer_config=transfer,
    )


@pytest.mark.parametrize("tp,dp", [(1, 1), (2, 1), (4, 1), (1, 2), (4, 2)])
def test_supported_dense_internal_dp_topologies_return_local_tp_count(tp, dp):
    module = _load_topology_module()
    config = _config(tp=tp, dp=dp)

    assert (
        module._validate_elastic_topology(
            config,
            use_v2_model_runner=False,
        )
        == tp
    )


@pytest.mark.parametrize(
    "overrides,use_v2,error",
    [
        ({}, True, "V2 model runner"),
        ({"model__is_moe": True}, False, "MoE"),
        ({"parallel__enable_expert_parallel": True}, False, "expert parallelism"),
        ({"parallel__pipeline_parallel_size": 2}, False, "pipeline_parallel"),
        (
            {"parallel__prefill_context_parallel_size": 2},
            False,
            "prefill context parallelism",
        ),
        (
            {"parallel__decode_context_parallel_size": 2},
            False,
            "decode context parallelism",
        ),
        ({"parallel__nnodes": 2}, False, "single-node"),
        ({"parallel__data_parallel_backend": "ray"}, False, "multiprocessing"),
        ({"parallel__data_parallel_external_lb": True}, False, "external or hybrid"),
        ({"parallel__data_parallel_hybrid_lb": True}, False, "external or hybrid"),
        ({"parallel__distributed_executor_backend": "ray"}, False, "executor backend"),
        (
            {"parallel__distributed_executor_backend": "external_launcher"},
            False,
            "executor backend",
        ),
        ({"parallel__world_size": 8}, False, "replica-local TP"),
        ({"cache__kv_offloading_size": None}, False, "kv_offloading_size"),
        ({"cache__kv_offloading_backend": "lmcache"}, False, "native"),
        ({"transfer__kv_connector": "OtherConnector"}, False, "OffloadingConnector"),
        ({"transfer__kv_role": "kv_producer"}, False, "kv_both"),
        (
            {"transfer__kv_connector_extra_config": {"spec_name": "CustomSpec"}},
            False,
            "CPUOffloadingSpec",
        ),
    ],
)
def test_unsupported_topologies_fail_fast(overrides, use_v2, error):
    module = _load_topology_module()
    config = _config(tp=4, dp=2, **overrides)

    with pytest.raises(RuntimeError, match=error):
        module._validate_elastic_topology(
            config,
            use_v2_model_runner=use_v2,
        )


def test_tp1_internal_dp_uses_local_single_worker_semantics():
    module = _load_topology_module()
    replica_a = _config(tp=1, dp=2)
    replica_b = _config(tp=1, dp=1)
    # Dense internal DP normalizes each child to DP=1 while retaining its
    # replica index elsewhere. Neither the original nor normalized config can
    # make a TP1 child enter a distributed TP protocol.
    assert module._validate_elastic_topology(replica_a, use_v2_model_runner=False) == 1
    assert module._validate_elastic_topology(replica_b, use_v2_model_runner=False) == 1
