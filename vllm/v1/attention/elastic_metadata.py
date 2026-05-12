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


def build_block_mode_tables_for_request(
    native_block_table_row: Sequence[int],
    num_logical_blocks: int,
    elastic_metadata: ElasticAttentionRequestMetadata | None,
) -> tuple[list[int], list[int], list[int], bool]:
    """Build dense block/mode/slot tables for a single request."""

    dense_block_table = list(native_block_table_row[:num_logical_blocks])
    block_mode_table = [NATIVE_FULL] * num_logical_blocks
    base_slot_table = [0] * num_logical_blocks
    has_base = False

    if elastic_metadata is None or not elastic_metadata.has_base:
        return dense_block_table, block_mode_table, base_slot_table, has_base

    for pair_id_in_req, pair_gpu_block_id1 in zip(
        elastic_metadata.base_pair_ids_in_req,
        elastic_metadata.base_pair_block_ids,
    ):
        logical_block_a = pair_id_in_req * 2
        if logical_block_a >= num_logical_blocks:
            continue
        dense_block_table[logical_block_a] = pair_gpu_block_id1
        block_mode_table[logical_block_a] = BASE
        base_slot_table[logical_block_a] = 0
        has_base = True

        logical_block_b = logical_block_a + 1
        if logical_block_b < num_logical_blocks:
            dense_block_table[logical_block_b] = pair_gpu_block_id1
            block_mode_table[logical_block_b] = BASE
            base_slot_table[logical_block_b] = 1

    return dense_block_table, block_mode_table, base_slot_table, has_base
