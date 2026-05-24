# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

import torch

_T = TypeVar("_T")


def time_attention_backend_call(
    tensor: torch.Tensor,
    fn: Callable[[], _T],
    *,
    backend_name: str | None = None,
    attn_metadata: object | None = None,
) -> _T:
    del tensor
    del backend_name
    del attn_metadata
    return fn()


def time_model_execution_call(
    candidate: object, fn: Callable[[], _T]
) -> _T:
    del candidate
    return fn()


def harvest_attention_timings() -> None:
    return
