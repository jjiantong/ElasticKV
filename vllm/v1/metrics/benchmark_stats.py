# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import torch

_T = TypeVar("_T")
_DEBUG_ENV_VALUES = {"1", "true", "on", "yes"}
_ELASTIC_ATTN_DEBUG_ENABLED = (
    os.getenv("ELASTIC_ATTN_DEBUG", "").lower() in _DEBUG_ENV_VALUES
)


@dataclass
class AttentionStatsDelta:
    attention_total_time_ms: float = 0.0
    attention_layer_calls: int = 0


@dataclass
class ElasticAttentionDebugStatsDelta:
    native_fast_path_attention_calls: int = 0
    native_fast_path_attention_total_time_ms: float = 0.0
    elastic_unified_kernel_calls: int = 0
    elastic_unified_kernel_total_time_ms: float = 0.0
    native_path_logical_blocks_sum: int = 0
    elastic_path_logical_blocks_sum: int = 0


@dataclass
class ModelExecutionStatsDelta:
    model_execution_total_time_ms: float = 0.0
    model_execution_calls: int = 0


@dataclass
class _PendingCudaTiming:
    start_event: torch.cuda.Event
    end_event: torch.cuda.Event


@dataclass
class _PendingElasticAttentionDebugTiming:
    start_event: torch.cuda.Event | None
    end_event: torch.cuda.Event | None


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


class _ElasticAttentionDebugTimingRecorder:
    def __init__(self) -> None:
        self._pending = deque[_PendingElasticAttentionDebugTiming]()
        self._ready_total_time_ms = 0.0
        self._ready_calls = 0

    def harvest_ready(self) -> None:
        while self._pending:
            pending = self._pending[0]
            if pending.end_event is not None and not pending.end_event.query():
                break
            self._pending.popleft()
            self._ready_calls += 1
            if pending.start_event is not None and pending.end_event is not None:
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

    def time_call(
        self,
        tensor: torch.Tensor,
        fn: Callable[[], _T],
    ) -> _T:
        if not _ELASTIC_ATTN_DEBUG_ENABLED:
            return fn()

        if not _CudaEventTimingRecorder._should_time(tensor):
            result = fn()
            self._ready_calls += 1
            return result

        self.harvest_ready()

        stream = torch.cuda.current_stream(device=tensor.device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record(stream)
        result = fn()
        end_event.record(stream)
        self._pending.append(
            _PendingElasticAttentionDebugTiming(
                start_event=start_event,
                end_event=end_event,
            )
        )
        self.harvest_ready()
        return result


_attention_timing_recorder = _CudaEventTimingRecorder()
_model_execution_timing_recorder = _CudaEventTimingRecorder()
_native_fast_path_debug_recorder = _ElasticAttentionDebugTimingRecorder()
_elastic_unified_debug_recorder = _ElasticAttentionDebugTimingRecorder()
_native_path_logical_blocks_sum = 0
_elastic_path_logical_blocks_sum = 0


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


def elastic_attn_debug_enabled() -> bool:
    return _ELASTIC_ATTN_DEBUG_ENABLED


def time_attention_backend_call(
    tensor: torch.Tensor,
    fn: Callable[[], _T],
    *,
    backend_name: str | None = None,
    attn_metadata: object | None = None,
) -> _T:
    del attn_metadata
    if _ELASTIC_ATTN_DEBUG_ENABLED and backend_name != "ELASTIC_TRITON_ATTN":
        return _native_fast_path_debug_recorder.time_call(
            tensor,
            lambda: _attention_timing_recorder.time_call(tensor, fn),
        )
    return _attention_timing_recorder.time_call(tensor, fn)


def time_native_fast_path_attention_call(
    tensor: torch.Tensor,
    fn: Callable[[], _T],
) -> _T:
    return _native_fast_path_debug_recorder.time_call(tensor, fn)


def time_elastic_unified_attention_call(
    tensor: torch.Tensor,
    fn: Callable[[], _T],
) -> _T:
    return _elastic_unified_debug_recorder.time_call(tensor, fn)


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
    if _ELASTIC_ATTN_DEBUG_ENABLED:
        _native_fast_path_debug_recorder.harvest_ready()
        _elastic_unified_debug_recorder.harvest_ready()


def record_elastic_attention_path_logical_blocks(
    *,
    batch_has_base: bool,
    total_logical_blocks: int,
) -> None:
    if not _ELASTIC_ATTN_DEBUG_ENABLED or total_logical_blocks <= 0:
        return

    global _native_path_logical_blocks_sum
    global _elastic_path_logical_blocks_sum
    if batch_has_base:
        _elastic_path_logical_blocks_sum += total_logical_blocks
    else:
        _native_path_logical_blocks_sum += total_logical_blocks


def drain_attention_stats() -> AttentionStatsDelta:
    total_time_ms, calls = _attention_timing_recorder.drain()
    return AttentionStatsDelta(
        attention_total_time_ms=total_time_ms,
        attention_layer_calls=calls,
    )


def drain_elastic_attention_debug_stats() -> ElasticAttentionDebugStatsDelta | None:
    if not _ELASTIC_ATTN_DEBUG_ENABLED:
        return None

    global _native_path_logical_blocks_sum
    global _elastic_path_logical_blocks_sum
    native_total_time_ms, native_calls = _native_fast_path_debug_recorder.drain()
    elastic_total_time_ms, elastic_calls = _elastic_unified_debug_recorder.drain()
    native_path_logical_blocks_sum = _native_path_logical_blocks_sum
    elastic_path_logical_blocks_sum = _elastic_path_logical_blocks_sum
    _native_path_logical_blocks_sum = 0
    _elastic_path_logical_blocks_sum = 0
    return ElasticAttentionDebugStatsDelta(
        native_fast_path_attention_calls=native_calls,
        native_fast_path_attention_total_time_ms=native_total_time_ms,
        elastic_unified_kernel_calls=elastic_calls,
        elastic_unified_kernel_total_time_ms=elastic_total_time_ms,
        native_path_logical_blocks_sum=native_path_logical_blocks_sum,
        elastic_path_logical_blocks_sum=elastic_path_logical_blocks_sum,
    )


def drain_model_execution_stats() -> ModelExecutionStatsDelta:
    total_time_ms, calls = _model_execution_timing_recorder.drain()
    return ModelExecutionStatsDelta(
        model_execution_total_time_ms=total_time_ms,
        model_execution_calls=calls,
    )
