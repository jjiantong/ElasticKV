# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MI355X_09: liveness guard for asynchronous external KV reloads.

A preempted request re-admitted through a CPU offloading hit owns the GPU
blocks of its whole reloaded prefix while it waits for the reload.  If that
prefix plus one prefill chunk cannot fit in the currently free blocks, the
request can never take its next chunk once nothing else is running; two such
holders deadlocked a 3277-block pool (0 running / 4 waiting, 3070 blocks held,
observed on Llama-3.1-70B TP4xDP2 and reproduced on Llama-3.1-8B TP1).  The
scheduler now declines such reloads and lets the request recompute.

The guard is a pure function so it can be tested without a GPU.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCHEDULER = ROOT / "vllm/v1/core/sched/scheduler.py"


def _load_guard():
    """Extract the pure helper from scheduler.py without importing vllm."""
    tree = ast.parse(SCHEDULER.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_async_kv_reload_fits":
            module = ast.Module(body=[node], type_ignores=[])
            namespace: dict = {}
            exec(compile(module, str(SCHEDULER), "exec"), namespace)
            return namespace["_async_kv_reload_fits"]
    raise AssertionError("_async_kv_reload_fits not found in scheduler.py")


BLOCK = 16
CHUNK = 8192  # max_num_batched_tokens


@pytest.mark.parametrize(
    "ext,free,expected",
    [
        # 30000-token prompt, whole prefix offloaded: 1875 reload blocks + 1 chunk
        # (the remaining 400 tokens -> 25 blocks) = 1900 <= free
        (30000, 1900, True),
        (30000, 1899, False),
        # 19136-token hit on the same prompt: 1196 reload + 512 chunk = 1708
        (19136, 1708, True),
        (19136, 1707, False),
        (19136, 204, False),  # the observed stuck state
        # tiny hit always fits when the pool is empty
        (16, 3276, True),
    ],
)
def test_guard_requires_reload_plus_one_chunk(ext, free, expected):
    fits = _load_guard()
    assert (
        fits(
            num_local_computed_tokens=0,
            num_external_tokens=ext,
            num_request_tokens=30400,
            block_size=BLOCK,
            chunk_tokens=CHUNK,
            num_free_blocks=free,
        )
        is expected
    )


def test_no_external_tokens_never_declines():
    fits = _load_guard()
    assert fits(
        num_local_computed_tokens=0,
        num_external_tokens=0,
        num_request_tokens=30400,
        block_size=BLOCK,
        chunk_tokens=CHUNK,
        num_free_blocks=0,
    )


def test_local_prefix_counts_toward_the_reload_footprint():
    fits = _load_guard()
    # 4096 local + 8192 external computed = 768 blocks, remaining 512 tokens -> 32
    assert fits(
        num_local_computed_tokens=4096,
        num_external_tokens=8192,
        num_request_tokens=12800,
        block_size=BLOCK,
        chunk_tokens=CHUNK,
        num_free_blocks=800,
    )
    assert not fits(
        num_local_computed_tokens=4096,
        num_external_tokens=8192,
        num_request_tokens=12800,
        block_size=BLOCK,
        chunk_tokens=CHUNK,
        num_free_blocks=799,
    )


def test_fully_reloaded_request_still_needs_one_block_for_its_next_token():
    fits = _load_guard()
    # every prompt token reloaded (num_request_tokens == computed): remaining is
    # clamped to 1 token so the decode step has a block to write into
    assert fits(
        num_local_computed_tokens=0,
        num_external_tokens=1024,
        num_request_tokens=1024,
        block_size=BLOCK,
        chunk_tokens=CHUNK,
        num_free_blocks=65,
    )
    assert not fits(
        num_local_computed_tokens=0,
        num_external_tokens=1024,
        num_request_tokens=1024,
        block_size=BLOCK,
        chunk_tokens=CHUNK,
        num_free_blocks=64,
    )
