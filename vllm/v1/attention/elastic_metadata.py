import os
from dataclasses import dataclass
from typing import Sequence

from vllm.logger import init_logger


logger = init_logger(__name__)

NATIVE_FULL = 0
BASE = 1


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


_BASE_EXEC_DEBUG_ENABLED = _env_flag("BASE_EXEC_DEBUG")


def base_exec_debug_enabled() -> bool:
    return _BASE_EXEC_DEBUG_ENABLED


@dataclass
class BaseExecDebugCumulativeStats:
    base_rows: int = 0
    visible_pairs_sum: int = 0
    base_pairs_sum: int = 0
    base_ratio_row_sum: float = 0.0
    base_ratio_min: float = 1.0
    base_ratio_max: float = 0.0
    rows_ratio_le_1pct: int = 0
    rows_ratio_le_5pct: int = 0
    rows_ratio_le_10pct: int = 0
    rows_ratio_le_20pct: int = 0
    rows_ratio_ge_50pct: int = 0
    base_ready_exec_rows_total: int = 0
    base_ready_steps: int = 0
    rows_in_base_ready_steps: int = 0
    full_rows_in_base_ready_steps: int = 0
    base_rows_in_base_ready_steps: int = 0
    full_row_ratio_step_sum: float = 0.0


_base_exec_debug_cumulative_stats = BaseExecDebugCumulativeStats()


def compute_base_exec_debug_row_stats(
    *,
    num_logical_blocks: int,
    base_pair_ids_in_req: Sequence[int],
) -> tuple[int, int, float] | None:
    num_visible_pairs = (num_logical_blocks + 1) // 2
    if num_visible_pairs <= 0:
        return None

    num_base_pairs = sum(
        1 for pair_id in base_pair_ids_in_req if pair_id < num_visible_pairs
    )
    base_ratio = num_base_pairs / num_visible_pairs
    return num_visible_pairs, num_base_pairs, base_ratio


def record_base_exec_debug_step(
    *,
    active_rows: int,
    base_row_pair_counts: Sequence[tuple[int, int]],
) -> None:
    if not _BASE_EXEC_DEBUG_ENABLED:
        return

    global _base_exec_debug_cumulative_stats
    stats = _base_exec_debug_cumulative_stats
    base_rows_this_step = 0

    for num_visible_pairs, num_base_pairs in base_row_pair_counts:
        if num_visible_pairs <= 0 or num_base_pairs <= 0:
            continue
        ratio = num_base_pairs / num_visible_pairs
        stats.base_rows += 1
        stats.visible_pairs_sum += num_visible_pairs
        stats.base_pairs_sum += num_base_pairs
        stats.base_ratio_row_sum += ratio
        stats.base_ratio_min = min(stats.base_ratio_min, ratio)
        stats.base_ratio_max = max(stats.base_ratio_max, ratio)
        stats.base_ready_exec_rows_total += 1
        base_rows_this_step += 1
        if ratio <= 0.01:
            stats.rows_ratio_le_1pct += 1
        if ratio <= 0.05:
            stats.rows_ratio_le_5pct += 1
        if ratio <= 0.10:
            stats.rows_ratio_le_10pct += 1
        if ratio <= 0.20:
            stats.rows_ratio_le_20pct += 1
        if ratio >= 0.50:
            stats.rows_ratio_ge_50pct += 1

    if base_rows_this_step <= 0:
        return

    full_rows_this_step = max(0, active_rows - base_rows_this_step)
    stats.base_ready_steps += 1
    stats.rows_in_base_ready_steps += active_rows
    stats.full_rows_in_base_ready_steps += full_rows_this_step
    stats.base_rows_in_base_ready_steps += base_rows_this_step
    if active_rows > 0:
        stats.full_row_ratio_step_sum += full_rows_this_step / active_rows


def format_base_exec_summary() -> str | None:
    if not _BASE_EXEC_DEBUG_ENABLED:
        return None

    stats = _base_exec_debug_cumulative_stats
    base_ratio_row_mean = (
        stats.base_ratio_row_sum / stats.base_rows if stats.base_rows > 0 else 0.0
    )
    base_ratio_pair_weighted = (
        stats.base_pairs_sum / stats.visible_pairs_sum
        if stats.visible_pairs_sum > 0
        else 0.0
    )
    full_row_ratio_step_mean = (
        stats.full_row_ratio_step_sum / stats.base_ready_steps
        if stats.base_ready_steps > 0
        else 0.0
    )
    full_row_ratio_weighted = (
        stats.full_rows_in_base_ready_steps / stats.rows_in_base_ready_steps
        if stats.rows_in_base_ready_steps > 0
        else 0.0
    )
    base_row_ratio_weighted = (
        stats.base_rows_in_base_ready_steps / stats.rows_in_base_ready_steps
        if stats.rows_in_base_ready_steps > 0
        else 0.0
    )
    base_ratio_min = stats.base_ratio_min if stats.base_rows > 0 else 0.0
    base_ratio_max = stats.base_ratio_max if stats.base_rows > 0 else 0.0

    return (
        "[ElasticKV][BaseExecSummary] "
        "base_ready_steps=%d "
        "base_ready_exec_rows_total=%d "
        "base_rows=%d "
        "visible_pairs_sum=%d "
        "base_pairs_sum=%d "
        "base_ratio_row_mean=%.6f "
        "base_ratio_pair_weighted=%.6f "
        "base_ratio_min=%.6f "
        "base_ratio_max=%.6f "
        "rows_ratio_le_1pct=%d "
        "rows_ratio_le_5pct=%d "
        "rows_ratio_le_10pct=%d "
        "rows_ratio_le_20pct=%d "
        "rows_ratio_ge_50pct=%d "
        "rows_in_base_ready_steps=%d "
        "full_rows_in_base_ready_steps=%d "
        "base_rows_in_base_ready_steps=%d "
        "full_row_ratio_step_mean=%.6f "
        "full_row_ratio_weighted=%.6f "
        "base_row_ratio_weighted=%.6f"
    ) % (
        stats.base_ready_steps,
        stats.base_ready_exec_rows_total,
        stats.base_rows,
        stats.visible_pairs_sum,
        stats.base_pairs_sum,
        base_ratio_row_mean,
        base_ratio_pair_weighted,
        base_ratio_min,
        base_ratio_max,
        stats.rows_ratio_le_1pct,
        stats.rows_ratio_le_5pct,
        stats.rows_ratio_le_10pct,
        stats.rows_ratio_le_20pct,
        stats.rows_ratio_ge_50pct,
        stats.rows_in_base_ready_steps,
        stats.full_rows_in_base_ready_steps,
        stats.base_rows_in_base_ready_steps,
        full_row_ratio_step_mean,
        full_row_ratio_weighted,
        base_row_ratio_weighted,
    )


def drain_base_exec_summary() -> str | None:
    if not _BASE_EXEC_DEBUG_ENABLED:
        return None
    summary = format_base_exec_summary()
    reset_base_exec_debug_state_for_test()
    return summary


def reset_base_exec_debug_state_for_test() -> None:
    global _base_exec_debug_cumulative_stats
    _base_exec_debug_cumulative_stats = BaseExecDebugCumulativeStats()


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
