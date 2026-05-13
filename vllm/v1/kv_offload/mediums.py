# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC

import numpy as np

from vllm.v1.kv_offload.abstract import LoadStoreSpec


class BlockIDsLoadStoreSpec(LoadStoreSpec, ABC):
    """
    Spec for loading/storing KV blocks from given block numbers.
    """

    def __init__(self, block_ids: list[int]):
        self.block_ids = np.array(block_ids, dtype=np.int64)

    def __repr__(self) -> str:
        return repr(self.block_ids)


class GPULoadStoreSpec(BlockIDsLoadStoreSpec):
    """
    Spec for loading/storing a KV block to GPU memory.
    """

    @staticmethod
    def medium() -> str:
        return "GPU"


class CPULoadStoreSpec(BlockIDsLoadStoreSpec):
    """
    Spec for loading/storing a KV block to CPU memory.
    """

    @staticmethod
    def medium() -> str:
        return "CPU"


class CPUBlockSubIndicesLoadStoreSpec(CPULoadStoreSpec):
    """
    Spec for loading CPU KV data from specific GPU-sized sub-blocks.
    """

    def __init__(self, block_ids: list[int], block_sub_indices: list[int]):
        super().__init__(block_ids)
        if len(block_ids) != len(block_sub_indices):
            raise ValueError(
                "block_ids and block_sub_indices must have matching length"
            )
        self.block_sub_indices = np.array(block_sub_indices, dtype=np.int64)

    def __repr__(self) -> str:
        return (
            f"CPUBlockSubIndicesLoadStoreSpec("
            f"block_ids={self.block_ids.tolist()},"
            f"block_sub_indices={self.block_sub_indices.tolist()})"
        )
