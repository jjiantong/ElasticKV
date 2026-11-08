import os
from dataclasses import dataclass, field
from typing import Sequence

from vllm.logger import init_logger


logger = init_logger(__name__)

NATIVE_FULL = 0
BASE = 1

LAYOUT_NATIVE_ONLY = 0
LAYOUT_PREFIX_BASE_TAIL_FULL = 1
LAYOUT_GENERAL_MIXED = 2

BASE_INTERVAL_ALL_BASE = "ALL_BASE"
BASE_INTERVAL_B_STAR_F_STAR = "B_STAR_F_STAR"
BASE_INTERVAL_F_STAR_B_STAR = "F_STAR_B_STAR"
BASE_INTERVAL_F_STAR_B_STAR_F_STAR = "F_STAR_B_STAR_F_STAR"
BASE_INTERVAL_MULTI_BASE_RUN = "MULTI_BASE_RUN"

_BASE_INTERVAL_TOPOLOGIES = (
    BASE_INTERVAL_ALL_BASE,
    BASE_INTERVAL_B_STAR_F_STAR,
    BASE_INTERVAL_F_STAR_B_STAR,
    BASE_INTERVAL_F_STAR_B_STAR_F_STAR,
    BASE_INTERVAL_MULTI_BASE_RUN,
)


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


_BASE_EXEC_DEBUG_ENABLED = _env_flag("BASE_EXEC_DEBUG")
_QUALITY_EXPOSURE_STATS_ENABLED = _env_flag("ELASTICKV_BASE_EXPOSURE_STATS")
_PER_REQUEST_EXPOSURE_ENABLED = _env_flag("ELASTICKV_PER_REQUEST_EXPOSURE")
_SINGLE_INTERVAL_FASTPATH_2D_ENABLED = _env_flag(
    "ELASTICKV_SINGLE_INTERVAL_FASTPATH_2D", default=True
)
_SINGLE_INTERVAL_FASTPATH_3D_ENABLED = _env_flag(
    "ELASTICKV_SINGLE_INTERVAL_FASTPATH_3D", default=True
)


def base_exec_debug_enabled() -> bool:
    return _BASE_EXEC_DEBUG_ENABLED


def quality_exposure_stats_enabled() -> bool:
    return _QUALITY_EXPOSURE_STATS_ENABLED


class PerRequestExposureRecorder:
    """TP=DP=1 counters shared by the in-process runner and scheduler.

    Active state is two integers per request. Completed records stay in memory
    until scheduler idle (sync only) or normal shutdown. Async serving never
    formats or writes completed records before shutdown.
    Memory grows with completions since the last flush. Abrupt process death
    loses active counters and any unflushed completed records.
    """

    def __init__(self, path: str) -> None:
        # Exclusive creation: never truncate or append to an earlier run.
        self._output = open(path, "x", encoding="utf-8")  # noqa: SIM115
        self._active: dict[str, list[int]] = {}
        self._pending: list[tuple[str, int, int, str]] = []
        self._closed = False

    def start(self, request_id: str) -> None:
        if request_id in self._active:
            raise RuntimeError(f"duplicate exposure request: {request_id}")
        self._active[request_id] = [0, 0]

    def add_total(self, request_id: str, pairs: int) -> None:
        self._active[request_id][1] += pairs

    def add_base(self, request_id: str, pairs: int) -> None:
        self._active[request_id][0] += pairs

    def finish(self, request_id: str, status: str) -> None:
        counts = self._active.pop(request_id, None)
        if counts is None:
            return  # Repeated finish notifications do not duplicate a record.
        if status in ("FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED"):
            status = "completed"
        elif status == "FINISHED_ABORTED":
            status = "cancelled"
        elif status == "FINISHED_ERROR":
            status = "failed"
        elif status == "FINISHED_IGNORED":
            status = "ignored"
        self._pending.append((request_id, counts[0], counts[1], status))

    def flush(self) -> None:
        if not self._pending:
            return
        import json

        self._output.write(
            "".join(
                json.dumps({
                    "request_id": request_id,
                    "base_visible_pairs": base,
                    "total_visible_pairs": total,
                    "status": status,
                }) + "\n"
                for request_id, base, total, status in self._pending
            )
        )
        self._output.flush()
        self._pending.clear()

    def close(self) -> None:
        if self._closed:
            return
        for request_id in list(self._active):
            self.finish(request_id, "interrupted")
        self.flush()
        self._output.close()
        self._closed = True


# No recorder, dictionary, buffer, or file is allocated when the flag is off.
_per_request_exposure_recorder: PerRequestExposureRecorder | None = None


def init_per_request_exposure_recorder(
    vllm_config,
) -> PerRequestExposureRecorder | None:
    """Opt in with ELASTICKV_PER_REQUEST_EXPOSURE and an exclusive output PATH.

    ELASTICKV_BASE_EXPOSURE_STATS remains independent; enable it as well to
    validate the emitted request integers against all global drain intervals.
    """
    if not _PER_REQUEST_EXPOSURE_ENABLED:
        return None
    parallel = vllm_config.parallel_config
    if (
        parallel.world_size != 1
        or parallel.data_parallel_size != 1
        or parallel.distributed_executor_backend != "uni"
    ):
        raise ValueError(
            "ELASTICKV_PER_REQUEST_EXPOSURE requires TP=DP=1 and the uni executor"
        )
    if (
        vllm_config.scheduler_config.async_scheduling
        and vllm_config.speculative_config is not None
    ):
        raise ValueError(
            "ELASTICKV_PER_REQUEST_EXPOSURE does not support async speculative decoding"
        )
    path = os.getenv("ELASTICKV_PER_REQUEST_EXPOSURE_PATH", "")
    if not path or not os.path.isabs(path):
        raise ValueError(
            "ELASTICKV_PER_REQUEST_EXPOSURE_PATH must name a new absolute file"
        )
    global _per_request_exposure_recorder
    if (
        _per_request_exposure_recorder is not None
        and not _per_request_exposure_recorder._closed
    ):
        raise RuntimeError("only one per-request exposure recorder per process")
    _per_request_exposure_recorder = PerRequestExposureRecorder(path)
    return _per_request_exposure_recorder


def get_per_request_exposure_recorder() -> PerRequestExposureRecorder | None:
    return _per_request_exposure_recorder


def single_interval_fastpath_2d_enabled() -> bool:
    """Return the server-lifetime gate for structured 2D attention."""

    return _SINGLE_INTERVAL_FASTPATH_2D_ENABLED


def single_interval_fastpath_3d_enabled() -> bool:
    """Return the server-lifetime gate for structured 3D attention."""

    return _SINGLE_INTERVAL_FASTPATH_3D_ENABLED


def get_single_base_interval(
    visible_base_pair_ids: Sequence[int],
) -> tuple[int, int] | None:
    """Return the half-open BASE interval, or ``None`` for a non-single run.

    The input is the already-visible sparse BASE metadata used to build the
    attention block table. An empty input describes a FULL-only row and is not
    itself a BASE interval.
    """

    if not visible_base_pair_ids:
        return None

    begin = int(visible_base_pair_ids[0])
    if begin < 0:
        return None
    previous = begin
    for pair_id in visible_base_pair_ids[1:]:
        pair_id = int(pair_id)
        if pair_id != previous + 1:
            return None
        previous = pair_id
    return begin, previous + 1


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
class BaseIntervalTopologyTotals:
    row_occurrences: int = 0
    query_token_sum: int = 0
    visible_pair_sum: int = 0
    base_pair_sum: int = 0
    attention_work_proxy: int = 0


def _new_base_interval_topology_totals() -> dict[str, BaseIntervalTopologyTotals]:
    return {
        topology: BaseIntervalTopologyTotals()
        for topology in _BASE_INTERVAL_TOPOLOGIES
    }


@dataclass
class BaseIntervalCoverageCumulativeStats:
    base_rows: int = 0
    single_interval_rows: int = 0
    fbf_rows: int = 0
    multi_island_rows: int = 0
    base_query_tokens: int = 0
    base_visible_pairs: int = 0
    base_pairs: int = 0
    base_attention_work_proxy: int = 0
    single_interval_attention_work_proxy: int = 0
    single_interval_2d_attention_work_proxy: int = 0
    single_interval_3d_attention_work_proxy: int = 0
    fbf_attention_work_proxy: int = 0
    multi_island_attention_work_proxy: int = 0
    single_interval_2d_batches: int = 0
    single_interval_3d_batches: int = 0
    mixed_batches: int = 0
    all_single_interval_mixed_batches: int = 0
    mixed_batches_with_multi_island: int = 0
    all_single_interval_mixed_batch_base_attention_work_proxy: int = 0
    base_runs_1: int = 0
    base_runs_2: int = 0
    base_runs_3: int = 0
    base_runs_ge4: int = 0
    base_run_count_sum: int = 0
    base_run_count_max: int = 0
    topology_totals: dict[str, BaseIntervalTopologyTotals] = field(
        default_factory=_new_base_interval_topology_totals
    )


_base_interval_coverage_cumulative_stats = (
    BaseIntervalCoverageCumulativeStats()
)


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
class BaseIntervalCoverageRowStats:
    topology: str
    num_visible_pairs: int
    num_base_pairs: int
    num_base_runs: int
    query_tokens: int
    sequence_length: int
    attention_work_proxy: int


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


def compute_causal_suffix_attention_work_proxy(
    *, query_tokens: int, sequence_length: int
) -> int:
    """Exact for full causal suffix attention; a proxy for windowed masks."""
    if query_tokens < 0 or sequence_length < query_tokens:
        raise ValueError(
            "query_tokens must be non-negative and no greater than sequence_length"
        )
    return (
        query_tokens * (sequence_length - query_tokens)
        + query_tokens * (query_tokens + 1) // 2
    )


def compute_base_interval_coverage_row_stats(
    *,
    visible_base_pair_ids: Sequence[int],
    num_visible_pairs: int,
    query_tokens: int,
    sequence_length: int,
) -> BaseIntervalCoverageRowStats | None:
    if num_visible_pairs <= 0 or query_tokens <= 0:
        return None
    if sequence_length < query_tokens:
        return None

    sorted_visible_base_pair_ids = sorted(
        pair_id
        for pair_id in visible_base_pair_ids
        if 0 <= pair_id < num_visible_pairs
    )
    if not sorted_visible_base_pair_ids:
        return None

    num_base_runs = 1 + sum(
        pair_id != previous_pair_id + 1
        for previous_pair_id, pair_id in zip(
            sorted_visible_base_pair_ids,
            sorted_visible_base_pair_ids[1:],
        )
    )
    num_base_pairs = len(sorted_visible_base_pair_ids)
    first_base_pair = sorted_visible_base_pair_ids[0]
    last_base_pair = sorted_visible_base_pair_ids[-1]
    if num_base_runs > 1:
        topology = BASE_INTERVAL_MULTI_BASE_RUN
    elif num_base_pairs == num_visible_pairs:
        topology = BASE_INTERVAL_ALL_BASE
    elif first_base_pair == 0:
        topology = BASE_INTERVAL_B_STAR_F_STAR
    elif last_base_pair == num_visible_pairs - 1:
        topology = BASE_INTERVAL_F_STAR_B_STAR
    else:
        topology = BASE_INTERVAL_F_STAR_B_STAR_F_STAR

    return BaseIntervalCoverageRowStats(
        topology=topology,
        num_visible_pairs=num_visible_pairs,
        num_base_pairs=num_base_pairs,
        num_base_runs=num_base_runs,
        query_tokens=query_tokens,
        sequence_length=sequence_length,
        attention_work_proxy=compute_causal_suffix_attention_work_proxy(
            query_tokens=query_tokens,
            sequence_length=sequence_length,
        ),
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
    global_base_visible_pairs_this_step: int,
    global_total_visible_pairs_this_step: int,
) -> None:
    if not _QUALITY_EXPOSURE_STATS_ENABLED:
        return

    global _quality_exposure_cumulative_stats
    stats = _quality_exposure_cumulative_stats
    stats.global_base_visible_pairs += global_base_visible_pairs_this_step
    stats.global_total_visible_pairs += global_total_visible_pairs_this_step


def drain_quality_exposure_summary() -> str | None:
    if not _QUALITY_EXPOSURE_STATS_ENABLED:
        return None

    global _quality_exposure_cumulative_stats
    stats = _quality_exposure_cumulative_stats
    global_ratio = (
        stats.global_base_visible_pairs / stats.global_total_visible_pairs
        if stats.global_total_visible_pairs > 0
        else 0.0
    )
    summary = (
        "[ElasticKV][QualityExposure] "
        "global_base_visible_pairs=%d "
        "global_total_visible_pairs=%d "
        "global_base_visible_pair_ratio=%.6f"
    ) % (
        stats.global_base_visible_pairs,
        stats.global_total_visible_pairs,
        global_ratio,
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


def record_base_interval_coverage_batch(
    row_stats: Sequence[BaseIntervalCoverageRowStats],
    *,
    single_interval_2d_attention_work_proxy: int,
    single_interval_3d_attention_work_proxy: int,
) -> None:
    if not _BASE_EXEC_DEBUG_ENABLED or not row_stats:
        return

    batch_single_interval_attention_work_proxy = sum(
        row.attention_work_proxy for row in row_stats if row.num_base_runs == 1
    )
    classified_single_interval_attention_work_proxy = (
        single_interval_2d_attention_work_proxy
        + single_interval_3d_attention_work_proxy
    )
    if (
        single_interval_2d_attention_work_proxy < 0
        or single_interval_3d_attention_work_proxy < 0
        or classified_single_interval_attention_work_proxy
        != batch_single_interval_attention_work_proxy
    ):
        raise ValueError(
            "2D/3D single-interval work must be non-negative and sum to "
            "the batch single-interval attention work proxy"
        )

    global _base_interval_coverage_cumulative_stats
    stats = _base_interval_coverage_cumulative_stats
    stats.single_interval_2d_attention_work_proxy += (
        single_interval_2d_attention_work_proxy
    )
    stats.single_interval_3d_attention_work_proxy += (
        single_interval_3d_attention_work_proxy
    )
    if single_interval_2d_attention_work_proxy > 0:
        stats.single_interval_2d_batches += 1
    if single_interval_3d_attention_work_proxy > 0:
        stats.single_interval_3d_batches += 1
    all_single_interval = True
    batch_base_attention_work_proxy = 0
    for row in row_stats:
        stats.base_rows += 1
        stats.base_query_tokens += row.query_tokens
        stats.base_visible_pairs += row.num_visible_pairs
        stats.base_pairs += row.num_base_pairs
        stats.base_attention_work_proxy += row.attention_work_proxy
        stats.base_run_count_sum += row.num_base_runs
        stats.base_run_count_max = max(
            stats.base_run_count_max, row.num_base_runs
        )
        batch_base_attention_work_proxy += row.attention_work_proxy

        topology_totals = stats.topology_totals[row.topology]
        topology_totals.row_occurrences += 1
        topology_totals.query_token_sum += row.query_tokens
        topology_totals.visible_pair_sum += row.num_visible_pairs
        topology_totals.base_pair_sum += row.num_base_pairs
        topology_totals.attention_work_proxy += row.attention_work_proxy

        if row.num_base_runs == 1:
            stats.single_interval_rows += 1
            stats.single_interval_attention_work_proxy += row.attention_work_proxy
            stats.base_runs_1 += 1
        elif row.num_base_runs == 2:
            stats.base_runs_2 += 1
            all_single_interval = False
        elif row.num_base_runs == 3:
            stats.base_runs_3 += 1
            all_single_interval = False
        else:
            stats.base_runs_ge4 += 1
            all_single_interval = False

        if row.topology == BASE_INTERVAL_F_STAR_B_STAR_F_STAR:
            stats.fbf_rows += 1
            stats.fbf_attention_work_proxy += row.attention_work_proxy
        elif row.topology == BASE_INTERVAL_MULTI_BASE_RUN:
            stats.multi_island_rows += 1
            stats.multi_island_attention_work_proxy += row.attention_work_proxy

    stats.mixed_batches += 1
    if all_single_interval:
        stats.all_single_interval_mixed_batches += 1
        stats.all_single_interval_mixed_batch_base_attention_work_proxy += (
            batch_base_attention_work_proxy
        )
    else:
        stats.mixed_batches_with_multi_island += 1


def format_base_interval_coverage_summary() -> str | None:
    if not _BASE_EXEC_DEBUG_ENABLED:
        return None

    stats = _base_interval_coverage_cumulative_stats
    single_interval_row_ratio = (
        stats.single_interval_rows / stats.base_rows
        if stats.base_rows > 0
        else 0.0
    )
    fbf_row_ratio = (
        stats.fbf_rows / stats.base_rows if stats.base_rows > 0 else 0.0
    )
    single_interval_work_ratio = (
        stats.single_interval_attention_work_proxy
        / stats.base_attention_work_proxy
        if stats.base_attention_work_proxy > 0
        else 0.0
    )
    single_interval_2d_work_ratio = (
        stats.single_interval_2d_attention_work_proxy
        / stats.base_attention_work_proxy
        if stats.base_attention_work_proxy > 0
        else 0.0
    )
    single_interval_3d_work_ratio = (
        stats.single_interval_3d_attention_work_proxy
        / stats.base_attention_work_proxy
        if stats.base_attention_work_proxy > 0
        else 0.0
    )
    fbf_work_ratio = (
        stats.fbf_attention_work_proxy / stats.base_attention_work_proxy
        if stats.base_attention_work_proxy > 0
        else 0.0
    )
    all_single_interval_batch_ratio = (
        stats.all_single_interval_mixed_batches / stats.mixed_batches
        if stats.mixed_batches > 0
        else 0.0
    )

    fields = [
        "[ElasticKV][BaseIntervalCoverageSummary]",
        f"base_rows={stats.base_rows}",
        f"single_interval_rows={stats.single_interval_rows}",
        f"fbf_rows={stats.fbf_rows}",
        f"multi_island_rows={stats.multi_island_rows}",
        f"single_interval_row_ratio={single_interval_row_ratio:.6f}",
        f"fbf_row_ratio={fbf_row_ratio:.6f}",
        f"base_query_tokens={stats.base_query_tokens}",
        f"base_visible_pairs={stats.base_visible_pairs}",
        f"base_pairs={stats.base_pairs}",
        f"base_attention_work_proxy={stats.base_attention_work_proxy}",
        "single_interval_attention_work_proxy="
        f"{stats.single_interval_attention_work_proxy}",
        "single_interval_2d_attention_work_proxy="
        f"{stats.single_interval_2d_attention_work_proxy}",
        "single_interval_3d_attention_work_proxy="
        f"{stats.single_interval_3d_attention_work_proxy}",
        f"fbf_attention_work_proxy={stats.fbf_attention_work_proxy}",
        "multi_island_attention_work_proxy="
        f"{stats.multi_island_attention_work_proxy}",
        f"single_interval_work_ratio={single_interval_work_ratio:.6f}",
        f"single_interval_2d_work_ratio={single_interval_2d_work_ratio:.6f}",
        f"single_interval_3d_work_ratio={single_interval_3d_work_ratio:.6f}",
        f"fbf_work_ratio={fbf_work_ratio:.6f}",
        f"single_interval_2d_batches={stats.single_interval_2d_batches}",
        f"single_interval_3d_batches={stats.single_interval_3d_batches}",
        f"mixed_batches={stats.mixed_batches}",
        "all_single_interval_mixed_batches="
        f"{stats.all_single_interval_mixed_batches}",
        "mixed_batches_with_multi_island="
        f"{stats.mixed_batches_with_multi_island}",
        "all_single_interval_batch_ratio="
        f"{all_single_interval_batch_ratio:.6f}",
        "all_single_interval_mixed_batch_base_attention_work_proxy="
        f"{stats.all_single_interval_mixed_batch_base_attention_work_proxy}",
        f"base_runs_1={stats.base_runs_1}",
        f"base_runs_2={stats.base_runs_2}",
        f"base_runs_3={stats.base_runs_3}",
        f"base_runs_ge4={stats.base_runs_ge4}",
        f"base_run_count_sum={stats.base_run_count_sum}",
        f"max_base_runs={stats.base_run_count_max}",
        "attention_work_metric=causal_suffix_attention_work_proxy",
    ]
    topology_field_prefixes = {
        BASE_INTERVAL_ALL_BASE: "all_base",
        BASE_INTERVAL_B_STAR_F_STAR: "b_star_f_star",
        BASE_INTERVAL_F_STAR_B_STAR: "f_star_b_star",
        BASE_INTERVAL_F_STAR_B_STAR_F_STAR: "fbf",
        BASE_INTERVAL_MULTI_BASE_RUN: "multi_island",
    }
    for topology in _BASE_INTERVAL_TOPOLOGIES:
        prefix = topology_field_prefixes[topology]
        totals = stats.topology_totals[topology]
        fields.extend(
            (
                f"{prefix}_row_occurrences={totals.row_occurrences}",
                f"{prefix}_query_token_sum={totals.query_token_sum}",
                f"{prefix}_visible_pair_sum={totals.visible_pair_sum}",
                f"{prefix}_base_pair_sum={totals.base_pair_sum}",
                f"{prefix}_attention_work_proxy={totals.attention_work_proxy}",
            )
        )
    return " ".join(fields)


def drain_base_interval_coverage_summary() -> str | None:
    if not _BASE_EXEC_DEBUG_ENABLED:
        return None
    summary = format_base_interval_coverage_summary()
    reset_base_interval_coverage_state_for_test()
    return summary


def reset_base_interval_coverage_state_for_test() -> None:
    global _base_interval_coverage_cumulative_stats
    _base_interval_coverage_cumulative_stats = (
        BaseIntervalCoverageCumulativeStats()
    )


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
