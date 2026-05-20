from dataclasses import dataclass
from typing import Sequence


NATIVE_FULL = 0
BASE = 1


@dataclass(frozen=True)
class ElasticAttentionRequestMetadata:
    """Sparse per-request ElasticKV attention metadata.

    Only BASE pairs need to be transmitted. All logical blocks not covered by
    ``base_pair_ids_in_req`` are interpreted as native full blocks.
    """

    base_pair_ids_in_req: tuple[int, ...]
    base_pair_block_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.base_pair_ids_in_req) != len(self.base_pair_block_ids):
            raise ValueError(
                "base_pair_ids_in_req and base_pair_block_ids must have matching "
                "lengths"
            )

    @property
    def has_base(self) -> bool:
        return bool(self.base_pair_ids_in_req)


def build_pair_mode_table_for_request(
    native_block_table_row: Sequence[int],
    num_logical_blocks: int,
    elastic_metadata: ElasticAttentionRequestMetadata | None,
) -> tuple[list[int], list[int], bool]:
    """Build dense block/pair-mode tables for a single request.

    BASE slot selection is implicit in the paired-container layout:
    logical block 2p maps to slot 0 and logical block 2p + 1 maps to slot 1.
    The kernel derives the slot from logical_block_idx parity directly.
    """

    dense_block_table = list(native_block_table_row[:num_logical_blocks])
    num_pairs = (num_logical_blocks + 1) // 2
    pair_mode_table = [NATIVE_FULL] * num_pairs
    has_base = False

    if elastic_metadata is None or not elastic_metadata.has_base:
        return dense_block_table, pair_mode_table, has_base

    for pair_id_in_req, pair_gpu_block_id1 in zip(
        elastic_metadata.base_pair_ids_in_req,
        elastic_metadata.base_pair_block_ids,
    ):
        if pair_id_in_req >= num_pairs:
            continue
        logical_block_a = pair_id_in_req * 2
        if logical_block_a >= num_logical_blocks:
            continue
        dense_block_table[logical_block_a] = pair_gpu_block_id1
        pair_mode_table[pair_id_in_req] = BASE
        has_base = True

        logical_block_b = logical_block_a + 1
        if logical_block_b < num_logical_blocks:
            dense_block_table[logical_block_b] = pair_gpu_block_id1

    return dense_block_table, pair_mode_table, has_base
