# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import types

import numpy as np
import pytest

from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor
from vllm.v1.worker.gpu_model_runner import GPUModelRunner


class _RecordingCudagraphDispatcher:
    def __init__(self) -> None:
        self.disable_full_calls: list[bool] = []

    def dispatch(
        self,
        *,
        num_tokens: int,
        uniform_decode: bool,
        has_lora: bool,
        disable_full: bool,
    ) -> tuple[CUDAGraphMode, BatchDescriptor]:
        self.disable_full_calls.append(disable_full)
        if disable_full:
            return CUDAGraphMode.PIECEWISE, BatchDescriptor(num_tokens)
        return CUDAGraphMode.FULL, BatchDescriptor(
            num_tokens=num_tokens,
            num_reqs=num_tokens,
            uniform=uniform_decode,
            has_lora=has_lora,
        )


def _make_runner() -> tuple[GPUModelRunner, _RecordingCudagraphDispatcher]:
    runner = object.__new__(GPUModelRunner)
    dispatcher = _RecordingCudagraphDispatcher()
    parallel_config = types.SimpleNamespace(
        tensor_parallel_size=1,
        data_parallel_size=1,
    )
    runner.uniform_decode_query_len = 1
    runner.model_config = types.SimpleNamespace(is_encoder_decoder=False)
    runner.input_batch = types.SimpleNamespace(lora_id_to_lora_request={})
    runner.cudagraph_dispatcher = dispatcher
    runner.parallel_config = parallel_config
    runner.compilation_config = types.SimpleNamespace(
        pass_config=types.SimpleNamespace(enable_sp=False),
    )
    runner.vllm_config = types.SimpleNamespace(
        observability_config=types.SimpleNamespace(cudagraph_metrics=False),
        parallel_config=parallel_config,
    )
    runner._pad_for_sequence_parallelism = lambda num_tokens: num_tokens
    return runner, dispatcher


@pytest.mark.parametrize(
    ("batch_has_base", "expected_mode", "expected_disable_full"),
    (
        (False, CUDAGraphMode.FULL, False),
        (True, CUDAGraphMode.PIECEWISE, True),
    ),
)
def test_elastic_fidelity_gates_only_full_cudagraph(
    batch_has_base: bool,
    expected_mode: CUDAGraphMode,
    expected_disable_full: bool,
) -> None:
    runner, dispatcher = _make_runner()

    mode, _, _, _, _ = runner._determine_batch_execution_and_padding(
        num_tokens=1,
        num_reqs=1,
        num_scheduled_tokens_np=np.array([1], dtype=np.int32),
        max_num_scheduled_tokens=1,
        use_cascade_attn=False,
        batch_has_base=batch_has_base,
    )

    assert mode == expected_mode
    assert dispatcher.disable_full_calls == [expected_disable_full]
