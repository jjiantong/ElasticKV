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
    model = SimpleNamespace(is_moe=False, use_mla=False)
    cache = SimpleNamespace(
        kv_offloading_size=20.0,
        kv_offloading_backend="native",
        cache_dtype="auto",
        block_size=16,
    )
    scheduler = SimpleNamespace(disable_hybrid_kv_cache_manager=True)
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
            "scheduler": scheduler,
        }[owner_name]
        setattr(owner, field, value)
    return SimpleNamespace(
        parallel_config=parallel,
        model_config=model,
        cache_config=cache,
        kv_transfer_config=transfer,
        scheduler_config=scheduler,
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
        ({"parallel__enable_expert_parallel": True}, False, "expert parallelism"),
        ({"parallel__enable_eplb": True}, False, "EPLB"),
        (
            {"model__is_moe": True, "parallel__enable_expert_parallel": True},
            False,
            "expert parallelism disabled",
        ),
        ({"model__is_moe": True, "parallel__enable_eplb": True}, False, "EPLB"),
        ({"model__use_mla": True}, False, "MLA"),
        ({"model__is_moe": True, "model__use_mla": True}, False, "MLA"),
        ({"cache__cache_dtype": "fp8"}, False, "fp8 KV"),
        ({"cache__cache_dtype": "fp8_e4m3"}, False, "fp8 KV"),
        ({"model__is_moe": True, "cache__cache_dtype": "fp8_e5m2"}, False, "fp8 KV"),
        ({"cache__block_size": 8}, False, "multiple of 16"),
        (
            {"scheduler__disable_hybrid_kv_cache_manager": False},
            False,
            "disable-hybrid-kv-cache-manager",
        ),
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


@pytest.mark.parametrize("tp,dp", [(1, 1), (2, 1), (4, 1), (1, 2), (2, 2), (4, 2)])
def test_standard_kv_moe_with_ep_disabled_is_accepted_with_local_tp_quorum(tp, dp):
    """MI355X_09: standard-KV MoE + EP disabled is accepted on every dense
    topology, and acceptance does not widen the Elastic quorum to TP x DP."""
    module = _load_topology_module()
    config = _config(tp=tp, dp=dp, model__is_moe=True)

    assert module._validate_elastic_topology(config, use_v2_model_runner=False) == tp


def test_moe_acceptance_keeps_world_size_replica_local():
    module = _load_topology_module()
    # A MoE replica whose world_size claims TP x DP is still rejected: the
    # quorum stays the local TP group, never the DP-wide worker set.
    config = _config(tp=4, dp=2, model__is_moe=True, parallel__world_size=8)
    with pytest.raises(RuntimeError, match="replica-local TP"):
        module._validate_elastic_topology(config, use_v2_model_runner=False)
    # ...and the same MoE replica with the correct replica-local world_size
    # returns exactly TP.
    config = _config(tp=4, dp=2, model__is_moe=True)
    assert module._validate_elastic_topology(config, use_v2_model_runner=False) == 4


def test_missing_optional_config_fields_keep_dense_acceptance():
    """The new checks read optional fields defensively: a config object that
    predates them (no use_mla / cache_dtype / block_size / scheduler_config)
    is still accepted exactly as before."""
    module = _load_topology_module()
    config = _config(tp=2, dp=1)
    del config.model_config.use_mla
    del config.cache_config.cache_dtype
    del config.cache_config.block_size
    del config.scheduler_config
    assert module._validate_elastic_topology(config, use_v2_model_runner=False) == 2


def test_tp1_internal_dp_uses_local_single_worker_semantics():
    module = _load_topology_module()
    replica_a = _config(tp=1, dp=2)
    replica_b = _config(tp=1, dp=1)
    # Dense internal DP normalizes each child to DP=1 while retaining its
    # replica index elsewhere. Neither the original nor normalized config can
    # make a TP1 child enter a distributed TP protocol.
    assert module._validate_elastic_topology(replica_a, use_v2_model_runner=False) == 1
    assert module._validate_elastic_topology(replica_b, use_v2_model_runner=False) == 1
