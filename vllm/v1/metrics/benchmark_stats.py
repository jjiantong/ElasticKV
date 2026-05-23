# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import torch

_T = TypeVar("_T")


@dataclass
class AttentionStatsDelta:
    attention_total_time_ms: float = 0.0
    attention_layer_calls: int = 0


@dataclass
class ModelExecutionStatsDelta:
    model_execution_total_time_ms: float = 0.0
    model_execution_calls: int = 0


@dataclass
class _PendingCudaTiming:
    start_event: torch.cuda.Event
    end_event: torch.cuda.Event


class _CudaEventTimingRecorder:
    def __init__(self) -> None:
        self._pending = deque[_PendingCudaTiming]()
        self._ready_total_time_ms = 0.0
        self._ready_calls = 0

    def harvest_ready(self) -> None:
        while self._pending:
            pending = self._pending[0]
            if not pending.end_event.query():
                break
            self._pending.popleft()
            self._ready_calls += 1
            self._ready_total_time_ms += pending.start_event.elapsed_time(
                pending.end_event
            )

    def drain(self) -> tuple[float, int]:
        self.harvest_ready()
        total_time_ms = self._ready_total_time_ms
        calls = self._ready_calls
        self._ready_total_time_ms = 0.0
        self._ready_calls = 0
        return total_time_ms, calls

    def time_call(self, tensor: torch.Tensor, fn: Callable[[], _T]) -> _T:
        if not self._should_time(tensor):
            return fn()

        self.harvest_ready()

        stream = torch.cuda.current_stream(device=tensor.device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record(stream)
        result = fn()
        end_event.record(stream)
        self._pending.append(
            _PendingCudaTiming(
                start_event=start_event,
                end_event=end_event,
            )
        )
        self.harvest_ready()
        return result

    @staticmethod
    def _should_time(tensor: torch.Tensor) -> bool:
        if torch.version.cuda is None:
            return False
        if not tensor.is_cuda:
            return False
        with torch.cuda.device(tensor.device):
            if torch.cuda.is_current_stream_capturing():
                return False
        return True


_attention_timing_recorder = _CudaEventTimingRecorder()
_model_execution_timing_recorder = _CudaEventTimingRecorder()


def _find_cuda_tensor(candidate: object) -> torch.Tensor | None:
    if isinstance(candidate, torch.Tensor):
        return candidate
    if isinstance(candidate, dict):
        for value in candidate.values():
            tensor = _find_cuda_tensor(value)
            if tensor is not None:
                return tensor
        return None
    if isinstance(candidate, (list, tuple)):
        for value in candidate:
            tensor = _find_cuda_tensor(value)
            if tensor is not None:
                return tensor
        return None
    tensors = getattr(candidate, "tensors", None)
    if isinstance(tensors, dict):
        return _find_cuda_tensor(tensors)
    return None

def time_attention_backend_call(
    tensor: torch.Tensor,
    fn: Callable[[], _T],
    *,
    backend_name: str | None = None,
    attn_metadata: object | None = None,
) -> _T:
    del backend_name
    del attn_metadata
    return _attention_timing_recorder.time_call(tensor, fn)


def time_model_execution_call(
    candidate: object, fn: Callable[[], _T]
) -> _T:
    tensor = _find_cuda_tensor(candidate)
    if tensor is None:
        return fn()
    return _model_execution_timing_recorder.time_call(tensor, fn)


def harvest_attention_timings() -> None:
    _attention_timing_recorder.harvest_ready()
    _model_execution_timing_recorder.harvest_ready()


def drain_attention_stats() -> AttentionStatsDelta:
    total_time_ms, calls = _attention_timing_recorder.drain()
    return AttentionStatsDelta(
        attention_total_time_ms=total_time_ms,
        attention_layer_calls=calls,
    )


def drain_model_execution_stats() -> ModelExecutionStatsDelta:
    total_time_ms, calls = _model_execution_timing_recorder.drain()
    return ModelExecutionStatsDelta(
        model_execution_total_time_ms=total_time_ms,
        model_execution_calls=calls,
    )
