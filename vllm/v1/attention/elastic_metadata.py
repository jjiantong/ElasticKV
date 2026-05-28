import os
from dataclasses import dataclass
from typing import Sequence

from vllm.logger import init_logger


logger = init_logger(__name__)

NATIVE_FULL = 0
BASE = 1

LAYOUT_NATIVE_ONLY = 0
LAYOUT_PREFIX_BASE_TAIL_FULL = 1
LAYOUT_GENERAL_MIXED = 2


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


_BASE_EXEC_DEBUG_ENABLED = _env_flag("BASE_EXEC_DEBUG")
_QUALITY_EXPOSURE_STATS_ENABLED = _env_flag("ELASTICKV_BASE_EXPOSURE_STATS")


def base_exec_debug_enabled() -> bool:
    return _BASE_EXEC_DEBUG_ENABLED


def quality_exposure_stats_enabled() -> bool:
    return _QUALITY_EXPOSURE_STATS_ENABLED


@dataclass
class BaseExecDebugCumulativeStats:
    base_rows: int = 0
    visible_pairs_sum: int = 0
    base_pairs_sum: int = 0
    full_pairs_sum: int = 0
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
    rows_with_full_pairs: int = 0
    zero_full_pair_rows: int = 0
    single_full_pair_rows: int = 0
    single_full_pair_tail_rows: int = 0
    single_full_pair_non_tail_rows: int = 0
    full_pairs_all_tail_rows: int = 0
    tail_full_run_len_sum: int = 0
    max_tail_full_run_len: int = 0
    rows_tail_full_run_len_le_1: int = 0
    rows_tail_full_run_len_le_2: int = 0
    rows_tail_full_run_len_le_4: int = 0
    rows_tail_full_run_len_gt_4: int = 0
    rows_full_pair_count_le_1: int = 0
    rows_full_pair_count_le_2: int = 0
    rows_full_pair_count_le_4: int = 0
    rows_full_pair_count_le_8: int = 0
    rows_full_pair_count_gt_8: int = 0


_base_exec_debug_cumulative_stats = BaseExecDebugCumulativeStats()


@dataclass
class PrefixTailExecCumulativeStats:
    single_tail_candidate_rows: int = 0
    single_tail_path_rows: int = 0
    single_tail_fallback_rows: int = 0
    single_tail_base_pairs_sum: int = 0
    single_tail_full_pairs_sum: int = 0
    single_tail_split_not_aligned_rows: int = 0
    multi_tail_rows_fallback: int = 0
    all_base_rows_fallback: int = 0
    prefix_tail_segmented_rows: int = 0
    prefix_tail_segmented_tail_pairs_sum: int = 0
    general_mixed_dense_rows: int = 0
    pair_mode_table_built_batches: int = 0
    pair_mode_table_skipped_batches: int = 0


_prefix_tail_exec_cumulative_stats = PrefixTailExecCumulativeStats()


@dataclass
class QualityExposureCumulativeStats:
    global_base_visible_pairs: int = 0
    global_total_visible_pairs: int = 0
    mixed_base_visible_pairs: int = 0
    mixed_total_visible_pairs: int = 0
    native_visible_pairs: int = 0


_quality_exposure_cumulative_stats = QualityExposureCumulativeStats()


@dataclass(frozen=True)
class BaseExecDebugRowPatternStats:
    num_visible_pairs: int
    num_base_pairs: int
    num_full_pairs: int
    single_full_pair_tail: bool
    single_full_pair_non_tail: bool
    full_pairs_all_tail: bool
    tail_full_run_len: int


@dataclass(frozen=True)
class PrefixTailExecRowStats:
    num_visible_pairs: int
    num_base_pairs: int
    num_full_pairs: int


@dataclass(frozen=True)
class PrefixTailExecCandidateStats:
    num_visible_pairs: int
    num_base_pairs: int
    num_full_pairs: int
    is_single_tail: bool
    is_multi_tail: bool
    is_all_base: bool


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


def compute_base_exec_debug_row_pattern_stats(
    *,
    num_logical_blocks: int,
    base_pair_ids_in_req: Sequence[int],
) -> BaseExecDebugRowPatternStats | None:
    num_visible_pairs = (num_logical_blocks + 1) // 2
    if num_visible_pairs <= 0:
        return None

    visible_base_pair_ids = sorted(
        pair_id for pair_id in base_pair_ids_in_req if pair_id < num_visible_pairs
    )
    num_base_pairs = len(visible_base_pair_ids)
    num_full_pairs = num_visible_pairs - num_base_pairs
    if num_full_pairs <= 0:
        return BaseExecDebugRowPatternStats(
            num_visible_pairs=num_visible_pairs,
            num_base_pairs=num_base_pairs,
            num_full_pairs=0,
            single_full_pair_tail=False,
            single_full_pair_non_tail=False,
            full_pairs_all_tail=False,
            tail_full_run_len=0,
        )

    base_pair_set = set(visible_base_pair_ids)
    full_pairs = [
        pair_id
        for pair_id in range(num_visible_pairs)
        if pair_id not in base_pair_set
    ]
    single_full_pair_tail = (
        num_full_pairs == 1 and full_pairs[0] == num_visible_pairs - 1
    )
    single_full_pair_non_tail = (
        num_full_pairs == 1 and full_pairs[0] != num_visible_pairs - 1
    )
    expected_tail_start = num_visible_pairs - num_full_pairs
    full_pairs_all_tail = full_pairs == list(
        range(expected_tail_start, num_visible_pairs)
    )
    tail_full_run_len = num_full_pairs if full_pairs_all_tail else 0
    return BaseExecDebugRowPatternStats(
        num_visible_pairs=num_visible_pairs,
        num_base_pairs=num_base_pairs,
        num_full_pairs=num_full_pairs,
        single_full_pair_tail=single_full_pair_tail,
        single_full_pair_non_tail=single_full_pair_non_tail,
        full_pairs_all_tail=full_pairs_all_tail,
        tail_full_run_len=tail_full_run_len,
    )


def compute_prefix_tail_exec_candidate_stats(
    *,
    num_logical_blocks: int,
    base_pair_ids_in_req: Sequence[int],
) -> PrefixTailExecCandidateStats | None:
    num_visible_pairs = (num_logical_blocks + 1) // 2
    if num_visible_pairs <= 0:
        return None

    visible_base_pair_ids = sorted(
        pair_id for pair_id in base_pair_ids_in_req if pair_id < num_visible_pairs
    )
    if not visible_base_pair_ids:
        return None

    expected = 0
    for pair_id in visible_base_pair_ids:
        if pair_id != expected:
            return None
        expected += 1

    num_base_pairs = expected
    if num_base_pairs <= 0:
        return None
    num_full_pairs = num_visible_pairs - num_base_pairs
    return PrefixTailExecCandidateStats(
        num_visible_pairs=num_visible_pairs,
        num_base_pairs=num_base_pairs,
        num_full_pairs=num_full_pairs,
        is_single_tail=(num_visible_pairs >= 2 and num_full_pairs == 1),
        is_multi_tail=num_full_pairs > 1,
        is_all_base=num_full_pairs == 0,
    )


def build_prefix_tail_exec_metadata_for_request(
    *,
    num_logical_blocks: int,
    base_pair_ids_in_req: Sequence[int],
) -> PrefixTailExecRowStats | None:
    candidate = compute_prefix_tail_exec_candidate_stats(
        num_logical_blocks=num_logical_blocks,
        base_pair_ids_in_req=base_pair_ids_in_req,
    )
    if candidate is None or not candidate.is_single_tail:
        return None

    return PrefixTailExecRowStats(
        num_visible_pairs=candidate.num_visible_pairs,
        num_base_pairs=candidate.num_base_pairs,
        num_full_pairs=candidate.num_full_pairs,
    )


def record_quality_exposure_step(
    *,
    global_total_visible_pairs_this_step: int,
    mixed_total_visible_pairs_this_step: int,
    mixed_base_visible_pairs_this_step: int,
) -> None:
    if not _QUALITY_EXPOSURE_STATS_ENABLED:
        return

    global _quality_exposure_cumulative_stats
    stats = _quality_exposure_cumulative_stats
    native_visible_pairs_this_step = max(
        0,
        global_total_visible_pairs_this_step - mixed_total_visible_pairs_this_step,
    )
    stats.global_base_visible_pairs += mixed_base_visible_pairs_this_step
    stats.global_total_visible_pairs += global_total_visible_pairs_this_step
    stats.mixed_base_visible_pairs += mixed_base_visible_pairs_this_step
    stats.mixed_total_visible_pairs += mixed_total_visible_pairs_this_step
    stats.native_visible_pairs += native_visible_pairs_this_step


def drain_quality_exposure_summary(
    *,
    demoted_pairs: int | str,
    restored_pairs: int | str,
) -> str | None:
    if not _QUALITY_EXPOSURE_STATS_ENABLED:
        return None

    global _quality_exposure_cumulative_stats
    stats = _quality_exposure_cumulative_stats
    global_ratio = (
        stats.global_base_visible_pairs / stats.global_total_visible_pairs
        if stats.global_total_visible_pairs > 0
        else 0.0
    )
    mixed_ratio = (
        stats.mixed_base_visible_pairs / stats.mixed_total_visible_pairs
        if stats.mixed_total_visible_pairs > 0
        else 0.0
    )
    summary = (
        "[ElasticKV][QualityExposure] "
        "global_base_visible_pairs=%d "
        "global_total_visible_pairs=%d "
        "global_base_visible_pair_ratio=%.6f "
        "mixed_base_visible_pairs=%d "
        "mixed_total_visible_pairs=%d "
        "mixed_base_visible_pair_ratio=%.6f "
        "native_visible_pairs=%d "
        "global_ratio_scope=all_metadata_visible_pairs "
        "mixed_ratio_scope=mixed_metadata_visible_pairs "
        "demoted_pairs=%s "
        "restored_pairs=%s"
    ) % (
        stats.global_base_visible_pairs,
        stats.global_total_visible_pairs,
        global_ratio,
        stats.mixed_base_visible_pairs,
        stats.mixed_total_visible_pairs,
        mixed_ratio,
        stats.native_visible_pairs,
        demoted_pairs,
        restored_pairs,
    )
    _quality_exposure_cumulative_stats = QualityExposureCumulativeStats()
    return summary


def record_base_exec_debug_step(
    *,
    active_rows: int,
    base_row_stats: Sequence[BaseExecDebugRowPatternStats],
) -> None:
    if not _BASE_EXEC_DEBUG_ENABLED:
        return

    global _base_exec_debug_cumulative_stats
    stats = _base_exec_debug_cumulative_stats
    base_rows_this_step = 0

    for row_stats in base_row_stats:
        num_visible_pairs = row_stats.num_visible_pairs
        num_base_pairs = row_stats.num_base_pairs
        num_full_pairs = row_stats.num_full_pairs
        if num_visible_pairs <= 0 or num_base_pairs <= 0:
            continue
        ratio = num_base_pairs / num_visible_pairs
        stats.base_rows += 1
        stats.visible_pairs_sum += num_visible_pairs
        stats.base_pairs_sum += num_base_pairs
        stats.full_pairs_sum += num_full_pairs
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
        if num_full_pairs == 0:
            stats.zero_full_pair_rows += 1
        else:
            stats.rows_with_full_pairs += 1
            if num_full_pairs <= 1:
                stats.rows_full_pair_count_le_1 += 1
            if num_full_pairs <= 2:
                stats.rows_full_pair_count_le_2 += 1
            if num_full_pairs <= 4:
                stats.rows_full_pair_count_le_4 += 1
            if num_full_pairs <= 8:
                stats.rows_full_pair_count_le_8 += 1
            if num_full_pairs > 8:
                stats.rows_full_pair_count_gt_8 += 1
        if num_full_pairs == 1:
            stats.single_full_pair_rows += 1
            if row_stats.single_full_pair_tail:
                stats.single_full_pair_tail_rows += 1
            if row_stats.single_full_pair_non_tail:
                stats.single_full_pair_non_tail_rows += 1
        if row_stats.full_pairs_all_tail:
            stats.full_pairs_all_tail_rows += 1
            stats.tail_full_run_len_sum += row_stats.tail_full_run_len
            stats.max_tail_full_run_len = max(
                stats.max_tail_full_run_len, row_stats.tail_full_run_len
            )
            if row_stats.tail_full_run_len <= 1:
                stats.rows_tail_full_run_len_le_1 += 1
            if row_stats.tail_full_run_len <= 2:
                stats.rows_tail_full_run_len_le_2 += 1
            if row_stats.tail_full_run_len <= 4:
                stats.rows_tail_full_run_len_le_4 += 1
            if row_stats.tail_full_run_len > 4:
                stats.rows_tail_full_run_len_gt_4 += 1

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
    full_pair_count_mean = (
        stats.full_pairs_sum / stats.base_rows if stats.base_rows > 0 else 0.0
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
    single_full_pair_tail_ratio = (
        stats.single_full_pair_tail_rows / stats.single_full_pair_rows
        if stats.single_full_pair_rows > 0
        else 0.0
    )
    full_pairs_all_tail_ratio = (
        stats.full_pairs_all_tail_rows / stats.rows_with_full_pairs
        if stats.rows_with_full_pairs > 0
        else 0.0
    )
    tail_full_run_len_mean = (
        stats.tail_full_run_len_sum / stats.full_pairs_all_tail_rows
        if stats.full_pairs_all_tail_rows > 0
        else 0.0
    )

    return (
        "[ElasticKV][BaseExecSummary] "
        "base_ready_steps=%d "
        "base_ready_exec_rows_total=%d "
        "base_rows=%d "
        "visible_pairs_sum=%d "
        "base_pairs_sum=%d "
        "full_pairs_sum=%d "
        "base_ratio_row_mean=%.6f "
        "base_ratio_pair_weighted=%.6f "
        "full_pair_count_mean=%.6f "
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
        "base_row_ratio_weighted=%.6f "
        "zero_full_pair_rows=%d "
        "single_full_pair_rows=%d "
        "single_full_pair_tail_rows=%d "
        "single_full_pair_non_tail_rows=%d "
        "single_full_pair_tail_ratio=%.6f "
        "full_pairs_all_tail_rows=%d "
        "full_pairs_all_tail_ratio=%.6f "
        "tail_full_run_len_sum=%d "
        "tail_full_run_len_mean=%.6f "
        "max_tail_full_run_len=%d "
        "rows_tail_full_run_len_le_1=%d "
        "rows_tail_full_run_len_le_2=%d "
        "rows_tail_full_run_len_le_4=%d "
        "rows_tail_full_run_len_gt_4=%d "
        "rows_full_pair_count_le_1=%d "
        "rows_full_pair_count_le_2=%d "
        "rows_full_pair_count_le_4=%d "
        "rows_full_pair_count_le_8=%d "
        "rows_full_pair_count_gt_8=%d"
    ) % (
        stats.base_ready_steps,
        stats.base_ready_exec_rows_total,
        stats.base_rows,
        stats.visible_pairs_sum,
        stats.base_pairs_sum,
        stats.full_pairs_sum,
        base_ratio_row_mean,
        base_ratio_pair_weighted,
        full_pair_count_mean,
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
        stats.zero_full_pair_rows,
        stats.single_full_pair_rows,
        stats.single_full_pair_tail_rows,
        stats.single_full_pair_non_tail_rows,
        single_full_pair_tail_ratio,
        stats.full_pairs_all_tail_rows,
        full_pairs_all_tail_ratio,
        stats.tail_full_run_len_sum,
        tail_full_run_len_mean,
        stats.max_tail_full_run_len,
        stats.rows_tail_full_run_len_le_1,
        stats.rows_tail_full_run_len_le_2,
        stats.rows_tail_full_run_len_le_4,
        stats.rows_tail_full_run_len_gt_4,
        stats.rows_full_pair_count_le_1,
        stats.rows_full_pair_count_le_2,
        stats.rows_full_pair_count_le_4,
        stats.rows_full_pair_count_le_8,
        stats.rows_full_pair_count_gt_8,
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


def record_prefix_tail_exec_step(
    *,
    single_tail_candidate_rows: int,
    single_tail_path_rows: int,
    single_tail_fallback_rows: int,
    single_tail_split_not_aligned_rows: int,
    multi_tail_rows_fallback: int,
    all_base_rows_fallback: int,
    single_tail_path_row_stats: Sequence[PrefixTailExecRowStats],
    prefix_tail_segmented_rows: int = 0,
    prefix_tail_segmented_tail_pairs_sum: int = 0,
    general_mixed_dense_rows: int = 0,
    pair_mode_table_built_batches: int = 0,
    pair_mode_table_skipped_batches: int = 0,
) -> None:
    if not _BASE_EXEC_DEBUG_ENABLED:
        return

    global _prefix_tail_exec_cumulative_stats
    stats = _prefix_tail_exec_cumulative_stats
    stats.single_tail_candidate_rows += single_tail_candidate_rows
    stats.single_tail_path_rows += single_tail_path_rows
    stats.single_tail_fallback_rows += single_tail_fallback_rows
    stats.single_tail_split_not_aligned_rows += (
        single_tail_split_not_aligned_rows
    )
    stats.multi_tail_rows_fallback += multi_tail_rows_fallback
    stats.all_base_rows_fallback += all_base_rows_fallback
    stats.prefix_tail_segmented_rows += prefix_tail_segmented_rows
    stats.prefix_tail_segmented_tail_pairs_sum += (
        prefix_tail_segmented_tail_pairs_sum
    )
    stats.general_mixed_dense_rows += general_mixed_dense_rows
    stats.pair_mode_table_built_batches += pair_mode_table_built_batches
    stats.pair_mode_table_skipped_batches += pair_mode_table_skipped_batches

    for row_stats in single_tail_path_row_stats:
        num_visible_pairs = row_stats.num_visible_pairs
        num_base_pairs = row_stats.num_base_pairs
        num_full_pairs = row_stats.num_full_pairs
        if num_visible_pairs <= 0:
            continue
        stats.single_tail_base_pairs_sum += num_base_pairs
        stats.single_tail_full_pairs_sum += num_full_pairs


def format_prefix_tail_exec_summary() -> str | None:
    if not _BASE_EXEC_DEBUG_ENABLED:
        return None

    stats = _prefix_tail_exec_cumulative_stats
    prefix_tail_segmented_tail_run_len_mean = (
        stats.prefix_tail_segmented_tail_pairs_sum / stats.prefix_tail_segmented_rows
        if stats.prefix_tail_segmented_rows > 0
        else 0.0
    )
    return (
        "[ElasticKV][PrefixTailExecSummary] "
        "single_tail_candidate_rows=%d "
        "single_tail_path_rows=%d "
        "single_tail_fallback_rows=%d "
        "single_tail_base_pairs_sum=%d "
        "single_tail_full_pairs_sum=%d "
        "single_tail_split_not_aligned_rows=%d "
        "multi_tail_rows_fallback=%d "
        "all_base_rows_fallback=%d "
        "prefix_tail_segmented_rows=%d "
        "prefix_tail_segmented_tail_pairs_sum=%d "
        "prefix_tail_segmented_tail_run_len_mean=%.6f "
        "general_mixed_dense_rows=%d "
        "pair_mode_table_built_batches=%d "
        "pair_mode_table_skipped_batches=%d"
    ) % (
        stats.single_tail_candidate_rows,
        stats.single_tail_path_rows,
        stats.single_tail_fallback_rows,
        stats.single_tail_base_pairs_sum,
        stats.single_tail_full_pairs_sum,
        stats.single_tail_split_not_aligned_rows,
        stats.multi_tail_rows_fallback,
        stats.all_base_rows_fallback,
        stats.prefix_tail_segmented_rows,
        stats.prefix_tail_segmented_tail_pairs_sum,
        prefix_tail_segmented_tail_run_len_mean,
        stats.general_mixed_dense_rows,
        stats.pair_mode_table_built_batches,
        stats.pair_mode_table_skipped_batches,
    )


def drain_prefix_tail_exec_summary() -> str | None:
    if not _BASE_EXEC_DEBUG_ENABLED:
        return None
    summary = format_prefix_tail_exec_summary()
    reset_prefix_tail_exec_state_for_test()
    return summary


def reset_prefix_tail_exec_state_for_test() -> None:
    global _prefix_tail_exec_cumulative_stats
    _prefix_tail_exec_cumulative_stats = PrefixTailExecCumulativeStats()


@dataclass(frozen=True)
class ElasticAttentionRequestMetadata:
    """Sparse per-request ElasticKV attention metadata.

    Only BASE pairs need to be transmitted. All logical blocks not covered by
    ``base_pair_ids_in_req`` are interpreted as native full blocks.
    """

    base_pair_ids_in_req: tuple[int, ...]
    base_pair_block_ids: tuple[int, ...]
    layout_kind: int = LAYOUT_GENERAL_MIXED
    base_prefix_pair_count: int = 0

    def __post_init__(self) -> None:
        if len(self.base_pair_ids_in_req) != len(self.base_pair_block_ids):
            raise ValueError(
                "base_pair_ids_in_req and base_pair_block_ids must have matching "
                "lengths"
            )
        if self.layout_kind not in (
            LAYOUT_NATIVE_ONLY,
            LAYOUT_PREFIX_BASE_TAIL_FULL,
            LAYOUT_GENERAL_MIXED,
        ):
            raise ValueError(f"Unsupported layout_kind: {self.layout_kind}")
        if self.base_prefix_pair_count < 0:
            raise ValueError("base_prefix_pair_count must be non-negative")

    @property
    def has_base(self) -> bool:
        return bool(self.base_pair_ids_in_req)


def classify_base_pair_layout(
    base_pair_ids_in_req: Sequence[int],
) -> tuple[int, int]:
    if not base_pair_ids_in_req:
        return LAYOUT_NATIVE_ONLY, 0

    expected_pair_id = 0
    for pair_id in base_pair_ids_in_req:
        if pair_id != expected_pair_id:
            return LAYOUT_GENERAL_MIXED, 0
        expected_pair_id += 1
    return LAYOUT_PREFIX_BASE_TAIL_FULL, expected_pair_id


def build_dense_block_table_for_prefix_base_request(
    native_block_table_row: Sequence[int],
    num_logical_blocks: int,
    elastic_metadata: ElasticAttentionRequestMetadata | None,
) -> tuple[list[int], tuple[int, ...]]:
    dense_block_table = list(native_block_table_row[:num_logical_blocks])
    visible_base_pair_ids: list[int] = []

    if elastic_metadata is None or not elastic_metadata.has_base:
        return dense_block_table, ()

    num_pairs = (num_logical_blocks + 1) // 2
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
        visible_base_pair_ids.append(pair_id_in_req)

        logical_block_b = logical_block_a + 1
        if logical_block_b < num_logical_blocks:
            dense_block_table[logical_block_b] = pair_gpu_block_id1

    return dense_block_table, tuple(visible_base_pair_ids)


def build_pair_mode_table_for_request(
    native_block_table_row: Sequence[int],
    num_logical_blocks: int,
    elastic_metadata: ElasticAttentionRequestMetadata | None,
) -> tuple[list[int], list[int], bool]:
    dense_block_table, pair_mode_table, has_base, _ = (
        _build_pair_mode_table_for_request_impl(
            native_block_table_row=native_block_table_row,
            num_logical_blocks=num_logical_blocks,
            elastic_metadata=elastic_metadata,
        )
    )
    return dense_block_table, pair_mode_table, has_base


def build_pair_mode_table_for_request_with_visible_base_pair_ids(
    native_block_table_row: Sequence[int],
    num_logical_blocks: int,
    elastic_metadata: ElasticAttentionRequestMetadata | None,
) -> tuple[list[int], list[int], bool, tuple[int, ...]]:
    return _build_pair_mode_table_for_request_impl(
        native_block_table_row=native_block_table_row,
        num_logical_blocks=num_logical_blocks,
        elastic_metadata=elastic_metadata,
    )


def _build_pair_mode_table_for_request_impl(
    *,
    native_block_table_row: Sequence[int],
    num_logical_blocks: int,
    elastic_metadata: ElasticAttentionRequestMetadata | None,
) -> tuple[list[int], list[int], bool, tuple[int, ...]]:
    """Build dense block/pair-mode tables for a single request.

    BASE slot selection is implicit in the paired-container layout:
    logical block 2p maps to slot 0 and logical block 2p + 1 maps to slot 1.
    The kernel derives the slot from logical_block_idx parity directly.
    """

    dense_block_table = list(native_block_table_row[:num_logical_blocks])
    num_pairs = (num_logical_blocks + 1) // 2
    pair_mode_table = [NATIVE_FULL] * num_pairs
    has_base = False
    visible_base_pair_ids: list[int] = []

    if elastic_metadata is None or not elastic_metadata.has_base:
        return dense_block_table, pair_mode_table, has_base, ()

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
        visible_base_pair_ids.append(pair_id_in_req)

        logical_block_b = logical_block_a + 1
        if logical_block_b < num_logical_blocks:
            dense_block_table[logical_block_b] = pair_gpu_block_id1

    return dense_block_table, pair_mode_table, has_base, tuple(visible_base_pair_ids)
