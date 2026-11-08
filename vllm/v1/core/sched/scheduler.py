# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import os
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from vllm import envs
from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.distributed.kv_events import EventPublisherFactory, KVEventBatch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsReader,
)
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.v1.attention.elastic_metadata import (
    base_exec_debug_enabled,
    drain_base_interval_coverage_summary,
    drain_base_exec_summary,
    drain_prefix_tail_exec_summary,
    drain_quality_exposure_summary,
    get_per_request_exposure_recorder,
    quality_exposure_stats_enabled,
    record_quality_exposure_step,
)
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
    compute_encoder_budget,
)
from vllm.v1.core.elastic_block_state import (
    ElasticBlockRepresentation,
    ElasticRequestReadiness,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.sched.interface import SchedulerInterface
from vllm.v1.core.sched.output import (
    CachedRequestData,
    ElasticKVRestoreTaskIntent,
    ElasticTransitionTaskIntent,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.core.sched.utils import check_stop, remove_all
from vllm.v1.engine import EngineCoreEventType, EngineCoreOutput, EngineCoreOutputs
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.kv_offload.elastic_restore import ElasticKVBlockTableRemap
from vllm.v1.metrics.perf import ModelMetrics, PerfStats
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm.v1.runtime_overhead_profile import get_runtime_overhead_profile
from vllm.v1.spec_decode.metrics import SpecDecodingStats
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.utils import record_function_or_nullcontext

logger = init_logger(__name__)

HOTPATH_DEMOTION_MIN_BATCH_PAIRS = 16
HOTPATH_DEMOTION_RESERVE_LEAK_BLOCKS_PER_STEP = 2
RESTORE_MAX_PAIRS_PER_STEP = 16


def _elastic_closed_loop_debug_enabled_from_env() -> bool:
    return os.getenv("ELASTICKV_CLOSED_LOOP_DEBUG", "") in {
        "1",
        "true",
        "True",
        "TRUE",
        "yes",
        "on",
    }


def _elastic_closed_loop_debug_interval_sec_from_env() -> float:
    raw_value = os.getenv("ELASTICKV_CLOSED_LOOP_DEBUG_INTERVAL_SEC", "20")
    try:
        return max(1.0, float(raw_value))
    except ValueError:
        return 5.0


def _elastic_hotpath_timing_debug_enabled_from_env() -> bool:
    return os.getenv("ELASTICKV_HOTPATH_TIMING_DEBUG", "") == "1"


def _async_kv_reload_fits(
    *,
    num_local_computed_tokens: int,
    num_external_tokens: int,
    num_request_tokens: int,
    block_size: int,
    chunk_tokens: int,
    num_free_blocks: int,
) -> bool:
    """Liveness guard for asynchronous external KV reloads.

    A request admitted for an asynchronous connector reload (for example the
    native CPU offloading reload of a preempted request) parks in
    WAITING_FOR_REMOTE_KVS while it already owns the GPU blocks of the whole
    reloaded prefix.  Once the reload lands it still needs the blocks of its
    next prefill chunk.  If reload + one chunk cannot fit in the blocks that are
    free right now, and nothing is running to free more, the request holds its
    prefix forever and the scheduler spins; two such holders deadlock the pool.
    The reload is only an optimisation over recomputation, so it is admitted
    only when it can make progress on its own; a reload that would fit an empty
    pool waits (holding nothing) until enough blocks are free, one that never
    fits recomputes.
    """
    if num_external_tokens <= 0:
        return True
    computed = num_local_computed_tokens + num_external_tokens
    remaining = max(num_request_tokens - computed, 1)
    chunk = min(remaining, max(chunk_tokens, 1))
    needed = -(-computed // block_size) + -(-chunk // block_size)
    return needed <= num_free_blocks


class Scheduler(SchedulerInterface):
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.scheduler_config = vllm_config.scheduler_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.kv_cache_config = kv_cache_config
        self.kv_events_config = vllm_config.kv_events_config
        self.parallel_config = vllm_config.parallel_config
        self.log_stats = log_stats
        self._per_request_exposure = get_per_request_exposure_recorder()
        self._workload_telemetry_enabled = envs.ELASTICKV_WORKLOAD_TELEMETRY
        self._workload_telemetry_output_cls = None
        if self._workload_telemetry_enabled:
            from vllm.v1.engine import EngineCoreOutputsWithWorkloadTelemetry

            self._workload_telemetry_output_cls = (
                EngineCoreOutputsWithWorkloadTelemetry
            )
        self.observability_config = vllm_config.observability_config
        self.kv_metrics_collector: KVCacheMetricsCollector | None = None
        if self.observability_config.kv_cache_metrics:
            self.kv_metrics_collector = KVCacheMetricsCollector(
                self.observability_config.kv_cache_metrics_sample,
            )
        self.structured_output_manager = structured_output_manager
        self.is_encoder_decoder = vllm_config.model_config.is_encoder_decoder

        # include_finished_set controls whether a separate set of finished
        # request ids should be included in the EngineCoreOutputs returned
        # by update_from_outputs(). This is currently used in the multi-engine
        # case to track request lifetimes efficiently.
        self.finished_req_ids_dict: dict[int, set[str]] | None = (
            defaultdict(set) if include_finished_set else None
        )
        self.prev_step_scheduled_req_ids: set[str] = set()
        self._native_preempt_count = 0
        self._steps_with_native_preempt = 0
        self._native_preempted_request_ids: set[str] = set()
        self._elastic_preempt_avoided_count = 0
        self._free_demotion_before_preempt_success_count = 0
        self._base_ready_requests_detected = 0
        self._base_ready_requests_scheduled = 0
        self._exact_ready_requests_scheduled = 0
        self._base_ready_pairs_executed = 0
        self._base_ready_blocks_executed = 0
        self._scheduler_steps = 0
        self._shortage_estimator_steps = 0
        self._shortage_estimator_predicted_pressure_steps = 0
        self._shortage_estimator_positive_shortage_blocks_sum = 0
        self._shortage_estimator_total_time_ms = 0.0
        self._closed_loop_debug_enabled = (
            _elastic_closed_loop_debug_enabled_from_env()
        )
        self._closed_loop_debug_interval_sec = (
            _elastic_closed_loop_debug_interval_sec_from_env()
        )
        self._hotpath_timing_debug = (
            _elastic_hotpath_timing_debug_enabled_from_env()
        )
        self._hotpath_timing_stats = {} if self._hotpath_timing_debug else None
        self._runtime_overhead_profile = get_runtime_overhead_profile()
        self._last_closed_loop_debug_log_at: float | None = None
        self._run_summary_prev_busy = False
        self._run_summary_seen_activity = False
        self._run_summary_scheduler_steps = 0
        self._run_summary_shortage_estimator_predicted_pressure_steps = 0
        self._run_summary_shortage_estimator_positive_shortage_blocks_sum = 0
        self._run_summary_shortage_estimator_total_time_ms = 0.0
        self._run_summary_hotpath_demotion_freed_blocks_sum = 0
        self._run_summary_hotpath_demotion_demoted_pairs_min = 0
        self._run_summary_hotpath_demotion_demoted_pairs_max = 0
        self._run_summary_restore_pairs_submitted_sum = 0
        self._run_summary_restore_pairs_completed_sum = 0
        self._run_summary_restore_pairs_failed_sum = 0
        self._run_summary_restore_pairs_missing_backing_sum = 0
        self._run_summary_exact_ready_steps = 0
        self._run_summary_base_ready_steps = 0
        self._run_summary_post_schedule_free_gpu_blocks_sum = 0
        self._run_summary_post_schedule_free_gpu_blocks_steps = 0
        self._run_summary_post_schedule_free_gpu_blocks_max = 0
        self._run_summary_pressure_post_schedule_free_gpu_blocks_sum = 0
        self._run_summary_pressure_post_schedule_free_gpu_blocks_steps = 0
        self._run_summary_pressure_post_schedule_free_gpu_blocks_min = 0
        self._run_summary_pressure_post_schedule_free_gpu_blocks_max = 0
        self._hotpath_native_full_demoter: (
            Callable[[list[int], list[int]], dict[str, Any]] | None
        ) = None
        self._hotpath_demotion_attempt_steps = 0
        self._hotpath_demotion_demoted_pairs_sum = 0
        self._hotpath_demotion_freed_blocks_sum = 0
        self._hotpath_demotion_failed_steps = 0
        self.demotion_reserve_blocks = 0
        self.max_restore_pairs_per_step = RESTORE_MAX_PAIRS_PER_STEP
        # This Scheduler is replica-local under ordinary dense internal DP.
        # A distributed restore operation exists only when local TP has >1 rank.
        self._elastic_restore_operation_counter = (
            itertools.count()
            if self.parallel_config.tensor_parallel_size > 1
            else None
        )
        self._pending_elastic_block_table_remaps: list[
            ElasticKVBlockTableRemap
        ] = []

        # Scheduling constraints.
        self.max_num_running_reqs = self.scheduler_config.max_num_seqs
        self.max_num_scheduled_tokens = self.scheduler_config.max_num_batched_tokens
        # Liveness guard bookkeeping (see _async_kv_reload_fits).
        self.async_kv_reload_declined_total = 0
        self.async_kv_reload_deferred_total = 0
        self._waiting_head_starved_failures = 0
        self.max_model_len = vllm_config.model_config.max_model_len
        self.enable_kv_cache_events = (
            self.kv_events_config is not None
            and self.kv_events_config.enable_kv_cache_events
        )

        # Create KVConnector for the Scheduler. Note that each Worker
        # will have a corresponding KVConnector with Role=WORKER.
        # KV Connector pushes/pull of remote KVs for P/D and offloading.
        self.connector = None
        self.connector_prefix_cache_stats: PrefixCacheStats | None = None
        self.recompute_kv_load_failures = True
        if self.vllm_config.kv_transfer_config is not None:
            assert not self.is_encoder_decoder, (
                "Encoder-decoder models are not currently supported with KV connectors"
            )
            self.connector = KVConnectorFactory.create_connector(
                config=self.vllm_config,
                role=KVConnectorRole.SCHEDULER,
                kv_cache_config=self.kv_cache_config,
            )
            if self.log_stats:
                self.connector_prefix_cache_stats = PrefixCacheStats()
            kv_load_failure_policy = (
                self.vllm_config.kv_transfer_config.kv_load_failure_policy
            )
            self.recompute_kv_load_failures = kv_load_failure_policy == "recompute"

        self.kv_event_publisher = EventPublisherFactory.create(
            self.kv_events_config,
            self.parallel_config.data_parallel_index,
        )
        self.ec_connector = None
        if self.vllm_config.ec_transfer_config is not None:
            self.ec_connector = ECConnectorFactory.create_connector(
                config=self.vllm_config, role=ECConnectorRole.SCHEDULER
            )

        self._elastic_backend_enabled = (
            self.vllm_config.attention_config.backend is not None
            and self.vllm_config.attention_config.backend.name
            == "ELASTIC_TRITON_ATTN"
        )

        self.block_size = block_size
        self.dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        self.pcp_world_size = vllm_config.parallel_config.prefill_context_parallel_size

        # req_id -> Request
        self.requests: dict[str, Request] = {}
        # Scheduling policy
        try:
            self.policy = SchedulingPolicy(self.scheduler_config.policy)
        except ValueError as e:
            raise ValueError(
                f"Unknown scheduling policy: {self.scheduler_config.policy}"
            ) from e
        # Priority queues for requests.
        self.waiting = create_request_queue(self.policy)
        self.running: list[Request] = []

        # The request IDs that are finished in between the previous and the
        # current steps. This is used to notify the workers about the finished
        # requests so that they can free the cached states for those requests.
        # This is flushed at the end of each scheduling step.
        self.finished_req_ids: set[str] = set()

        # Counter for requests waiting for streaming input. Used to calculate
        # number of unfinished requests
        self.num_waiting_for_streaming_input: int = 0

        # KV Connector: requests in process of async KV loading or recving
        self.finished_recving_kv_req_ids: set[str] = set()
        self.failed_recving_kv_req_ids: set[str] = set()

        # Encoder-related.
        # Calculate encoder cache size if applicable
        # NOTE: For now we use the same budget for both compute and space.
        # This can be changed when we make encoder cache for embedding caching
        # across requests.
        encoder_compute_budget, encoder_cache_size = compute_encoder_budget(
            model_config=vllm_config.model_config,
            scheduler_config=vllm_config.scheduler_config,
            mm_registry=mm_registry,
        )

        # NOTE(woosuk): Here, "encoder" includes the vision encoder (and
        # projector if needed) for MM models as well as encoder-decoder
        # transformers.
        self.max_num_encoder_input_tokens = encoder_compute_budget
        # NOTE: For the models without encoder (e.g., text-only models),
        # the encoder cache will not be initialized because cache size is 0
        # for these models.
        self.encoder_cache_manager = (
            EncoderDecoderCacheManager(cache_size=encoder_cache_size)
            if self.is_encoder_decoder
            else EncoderCacheManager(cache_size=encoder_cache_size)
        )
        # For encoder-decoder models, allocate the maximum number of tokens for Cross
        # Attn blocks, as for Whisper its input is always padded to the maximum length.
        # TODO (NickLucche): Generalize to models with variable-length encoder inputs.
        self._num_encoder_max_input_tokens = (
            MULTIMODAL_REGISTRY.get_encdec_max_encoder_len(vllm_config.model_config)
        )

        speculative_config = vllm_config.speculative_config
        self.use_eagle = False
        self.num_spec_tokens = self.num_lookahead_tokens = 0
        if speculative_config:
            self.num_spec_tokens = speculative_config.num_speculative_tokens
            if speculative_config.use_eagle():
                self.use_eagle = True
                self.num_lookahead_tokens = self.num_spec_tokens
            if speculative_config.uses_draft_model():
                self.num_lookahead_tokens = self.num_spec_tokens

        # Create the KV cache manager.
        self.kv_cache_manager = KVCacheManager(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            enable_caching=self.cache_config.enable_prefix_caching,
            use_eagle=self.use_eagle,
            log_stats=self.log_stats,
            enable_kv_cache_events=self.enable_kv_cache_events,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=self.pcp_world_size,
            hash_block_size=self.block_size,
            metrics_collector=self.kv_metrics_collector,
            workload_telemetry_enabled=self._workload_telemetry_enabled,
        )
        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.use_v2_model_runner = envs.VLLM_USE_V2_MODEL_RUNNER

        def has_mamba_layers(kv_cache_config: KVCacheConfig) -> bool:
            return any(
                isinstance(group_spec.kv_cache_spec, MambaSpec)
                for group_spec in kv_cache_config.kv_cache_groups
            )

        self.has_mamba_layers = has_mamba_layers(kv_cache_config)
        self.need_mamba_block_aligned_split = (
            self.has_mamba_layers and self.cache_config.mamba_cache_mode == "align"
        )
        self.perf_metrics: ModelMetrics | None = None
        if self.log_stats and vllm_config.observability_config.enable_mfu_metrics:
            self.perf_metrics = ModelMetrics(vllm_config)

        if self.vllm_config.model_config.enable_return_routed_experts:
            assert self.dcp_world_size == 1 and self.pcp_world_size == 1, (
                "enable_return_routed_experts does not support context parallelism "
                "(dcp_world_size > 1 or pcp_world_size > 1)"
            )

            self.routed_experts_reader = RoutedExpertsReader.create()

            assert len(kv_cache_config.kv_cache_groups) > 0, (
                "enable_return_routed_experts requires at least one kv cache group"
            )
            self.max_num_kv_tokens = (
                kv_cache_config.num_blocks // len(kv_cache_config.kv_cache_groups) + 1
            ) * self.block_size

            self.routed_experts_reader.attach_buffer(
                max_num_kv_tokens=self.max_num_kv_tokens,
                vllm_config=self.vllm_config,
            )

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        assert num_external_computed_tokens == 0, (
            "External KV connector is not verified yet"
        )
        # TODO: need check for resume requests
        if request.num_output_tokens == 0:  # prefill
            # To enable block-aligned caching of the Mamba state, `num_new_tokens`
            # must be a multiple of `block_size`.
            # As an exception, if `num_new_tokens` is less than `block_size`, the
            # state is simply not cached, requiring no special handling.
            # Additionally, when Eagle mode is enabled, FullAttn prunes the last
            # matching block. To prevent this from causing a Mamba cache miss, the
            # last chunk must be larger than `block_size`.
            block_size = self.cache_config.block_size
            last_cache_position = (
                request.num_prompt_tokens - request.num_prompt_tokens % block_size
            )
            # eagle prune
            if self.use_eagle:
                last_cache_position = max(last_cache_position - block_size, 0)
            num_computed_tokens = (
                request.num_computed_tokens
                + num_new_local_computed_tokens
                + num_external_computed_tokens
            )
            num_computed_tokens_after_sched = num_computed_tokens + num_new_tokens
            if num_computed_tokens_after_sched < last_cache_position:
                # align to block_size
                num_new_tokens = num_new_tokens // block_size * block_size
            elif (
                num_computed_tokens
                < last_cache_position
                < num_computed_tokens_after_sched
            ):
                # force to cache the last chunk
                num_new_tokens = last_cache_position - num_computed_tokens
            else:
                # prefill the last few tokens
                pass
        return num_new_tokens

    def _iter_prepare_candidate_requests(
        self, scheduled_req_ids: set[str]
    ) -> Iterable[Request]:
        for request in self._get_prepare_scan_order_requests():
            request_status = getattr(request.status, "value", request.status)
            running_status_token = getattr(RequestStatus, "RUNNING", "running")
            running_status = getattr(running_status_token, "value", running_status_token)
            if request_status != running_status:
                continue
            if request.request_id in scheduled_req_ids:
                continue
            if RequestStatus.is_finished(request.status):
                continue
            yield request

    def _get_prepare_scan_order_requests(self) -> list[Request]:
        if self.policy == SchedulingPolicy.PRIORITY:
            return sorted(
                self.running,
                key=lambda r: (r.priority, r.arrival_time),
                reverse=True,
            )
        return list(reversed(self.running))

    def _get_prepare_remaining_tokens(self, request: Request) -> int:
        return max(request.num_tokens - request.num_computed_tokens, 0)

    def set_hotpath_native_full_demoter(
        self,
        callback: Callable[[list[int], list[int]], dict[str, Any]] | None,
    ) -> None:
        self._hotpath_native_full_demoter = callback

    def _get_shortage_estimator_safe_upper_bound(self) -> int | None:
        kv_cache_config = getattr(self, "kv_cache_config", None)
        kv_cache_groups = getattr(kv_cache_config, "kv_cache_groups", ())
        if len(kv_cache_groups) != 1:
            return None

        kv_cache_spec = kv_cache_groups[0].kv_cache_spec
        if not isinstance(kv_cache_spec, FullAttentionSpec):
            return None

        # At most K requests can receive positive token counts, where each n_i
        # is at least 1 and sum(n_i) <= T. Existing FullAttention blocks cover
        # the computed prefix, so request i needs at most ceil((n_i + L) / B)
        # new blocks. Since ceil(x / B) = 1 + floor((x - 1) / B), summing and
        # using sum(floor(x_i)) <= floor(sum(x_i)) gives the bound below. The
        # result is nondecreasing in K for L >= 0, so using the maximum possible
        # K is safe even when some running requests receive no tokens.
        token_budget = self.max_num_scheduled_tokens
        num_requests = min(len(self.running), token_budget)
        if num_requests == 0:
            return 0
        effective_block_size = (
            kv_cache_spec.block_size * self.dcp_world_size * self.pcp_world_size
        )
        return num_requests + (
            token_budget + num_requests * (self.num_lookahead_tokens - 1)
        ) // effective_block_size

    def _estimate_running_request_num_new_tokens(
        self,
        request: Request,
        *,
        token_budget: int,
    ) -> int:
        if self.use_pp and request.num_output_placeholders > 0:
            return 0

        if (
            request.num_output_placeholders > 0
            and request.num_computed_tokens + 2 - request.num_output_placeholders
            >= request.num_prompt_tokens + request.max_tokens
        ):
            return 0

        num_new_tokens = (
            request.num_tokens_with_spec
            + request.num_output_placeholders
            - request.num_computed_tokens
        )
        if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:
            num_new_tokens = self.scheduler_config.long_prefill_token_threshold
        num_new_tokens = min(num_new_tokens, token_budget)
        num_new_tokens = min(
            num_new_tokens, self.max_model_len - 1 - request.num_computed_tokens
        )

        # v1 estimator keeps encoder-heavy paths side-effect free by not trying
        # to emulate encoder cache / budget mutations. Current ElasticKV
        # benchmark runs are decoder-only, so this conservative skip is fine.
        if request.has_encoder_inputs:
            return 0

        if self.need_mamba_block_aligned_split:
            num_new_tokens = self._mamba_block_aligned_split(request, num_new_tokens)
        return max(num_new_tokens, 0)

    def _run_running_block_shortage_estimator(self) -> int:
        timer_start: float | None = None
        if self._closed_loop_debug_enabled:
            timer_start = time.perf_counter()

        free_blocks_before_schedule = self.kv_cache_manager.get_num_free_blocks()
        safe_upper_bound = self._get_shortage_estimator_safe_upper_bound()
        required_new_blocks = 0
        shortage_blocks = 0
        guard_skipped = (
            safe_upper_bound is not None
            and free_blocks_before_schedule >= safe_upper_bound
        )

        if not guard_skipped:
            runtime_profile = getattr(self, "_runtime_overhead_profile", None)
            probe_t0_ns: int | None = None
            if runtime_profile is not None and runtime_profile.armed:
                runtime_profile.shortage_probe_calls += 1
                probe_t0_ns = time.monotonic_ns()
            token_budget = self.max_num_scheduled_tokens
            for request in self.running:
                if token_budget <= 0:
                    break
                num_new_tokens = self._estimate_running_request_num_new_tokens(
                    request,
                    token_budget=token_budget,
                )
                if num_new_tokens == 0:
                    continue
                token_budget -= num_new_tokens
                required_new_blocks += (
                    self.kv_cache_manager.estimate_num_blocks_to_allocate_for_running_request(
                        request,
                        num_new_tokens=num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )
                )
            shortage_blocks = max(0, required_new_blocks - free_blocks_before_schedule)
            if probe_t0_ns is not None:
                probe_elapsed_ns = time.monotonic_ns() - probe_t0_ns
                runtime_profile.shortage_probe_time_ns += probe_elapsed_ns

        if getattr(self, "_hotpath_timing_debug", False):
            stats = self._hotpath_timing_stats
            assert stats is not None
            key = (
                "shortage_estimator_fast_guard_hits"
                if guard_skipped
                else "shortage_estimator_full_scans"
            )
            stats[key] = stats.get(key, 0) + 1

        if self._closed_loop_debug_enabled:
            self._ensure_run_summary_fields_initialized()
            self._shortage_estimator_steps += 1
            if shortage_blocks > 0:
                self._shortage_estimator_predicted_pressure_steps += 1
                self._run_summary_shortage_estimator_predicted_pressure_steps += 1
                self._shortage_estimator_positive_shortage_blocks_sum += (
                    shortage_blocks
                )
                self._run_summary_shortage_estimator_positive_shortage_blocks_sum += (
                    shortage_blocks
                )
            assert timer_start is not None
            elapsed_ms = (time.perf_counter() - timer_start) * 1000.0
            self._shortage_estimator_total_time_ms += elapsed_ms
            self._run_summary_shortage_estimator_total_time_ms += elapsed_ms

        return shortage_blocks

    def _maybe_run_hotpath_native_full_demotion(
        self,
        shortage_blocks: int,
        *,
        request_historical_frontiers: dict[str, int] | None = None,
    ) -> tuple[bool, int]:
        if shortage_blocks <= 0:
            return False, 0

        runtime_profile = getattr(self, "_runtime_overhead_profile", None)
        planning_t0_ns: int | None = None
        if runtime_profile is not None and runtime_profile.armed:
            runtime_profile.demotion_planning_calls += 1
            planning_t0_ns = time.monotonic_ns()
        target_pairs = max(
            shortage_blocks,
            HOTPATH_DEMOTION_MIN_BATCH_PAIRS,
        )
        if self._closed_loop_debug_enabled:
            self._ensure_run_summary_fields_initialized()
            self._hotpath_demotion_attempt_steps += 1

        candidate_requests = self._get_prepare_scan_order_requests()
        if self._hotpath_timing_debug:
            collect_filter_t0 = time.perf_counter()
            candidates = self.kv_cache_manager.collect_hotpath_demotion_candidate_pairs(
                [request.request_id for request in candidate_requests],
                target_pairs=target_pairs,
                request_historical_frontiers=request_historical_frontiers,
            )
            if not candidates:
                self._record_hotpath_total_time(
                    "hotpath_demotion_collect_filter",
                    time.perf_counter() - collect_filter_t0,
                )
                if planning_t0_ns is not None:
                    planning_elapsed_ns = time.monotonic_ns() - planning_t0_ns
                    runtime_profile.demotion_planning_time_ns += planning_elapsed_ns
                return True, 0

            valid_candidates = self.kv_cache_manager.filter_hotpath_demotion_candidates(
                candidates,
                request_historical_frontiers=request_historical_frontiers,
            )
            self._record_hotpath_total_time(
                "hotpath_demotion_collect_filter",
                time.perf_counter() - collect_filter_t0,
            )
        else:
            candidates = self.kv_cache_manager.collect_hotpath_demotion_candidate_pairs(
                [request.request_id for request in candidate_requests],
                target_pairs=target_pairs,
                request_historical_frontiers=request_historical_frontiers,
            )
            if not candidates:
                if planning_t0_ns is not None:
                    planning_elapsed_ns = time.monotonic_ns() - planning_t0_ns
                    runtime_profile.demotion_planning_time_ns += planning_elapsed_ns
                return True, 0

            valid_candidates = self.kv_cache_manager.filter_hotpath_demotion_candidates(
                candidates,
                request_historical_frontiers=request_historical_frontiers,
            )
        if not valid_candidates:
            if planning_t0_ns is not None:
                planning_elapsed_ns = time.monotonic_ns() - planning_t0_ns
                runtime_profile.demotion_planning_time_ns += planning_elapsed_ns
            return True, 0

        if self._hotpath_native_full_demoter is None:
            if planning_t0_ns is not None:
                planning_elapsed_ns = time.monotonic_ns() - planning_t0_ns
                runtime_profile.demotion_planning_time_ns += planning_elapsed_ns
            if self._closed_loop_debug_enabled:
                self._hotpath_demotion_failed_steps += 1
            return True, 0

        pair_gpu_block_id1 = [
            candidate.pair_gpu_block_id1 for candidate in valid_candidates
        ]
        pair_gpu_block_id2 = [
            candidate.pair_gpu_block_id2 for candidate in valid_candidates
        ]
        if planning_t0_ns is not None:
            planning_elapsed_ns = time.monotonic_ns() - planning_t0_ns
            runtime_profile.demotion_planning_time_ns += planning_elapsed_ns

        transition_t0_ns: int | None = None
        if runtime_profile is not None and runtime_profile.armed:
            runtime_profile.demotion_transition_invocations += 1
            transition_t0_ns = time.monotonic_ns()
        try:
            if self._hotpath_timing_debug:
                demoter_t0 = time.perf_counter()
                metrics = self._hotpath_native_full_demoter(
                    pair_gpu_block_id1,
                    pair_gpu_block_id2,
                )
                self._record_hotpath_total_time(
                    "hotpath_demotion_demoter_wall_time",
                    time.perf_counter() - demoter_t0,
                )
                stats = self._hotpath_timing_stats
                assert stats is not None
                for key in (
                    "hotpath_demotion_ids_prepare_time_ms",
                    "hotpath_demotion_layout_analyze_time_ms",
                    "hotpath_demotion_ids_cpu_build_time_ms",
                    "hotpath_demotion_ids_gpu_alloc_time_ms",
                    "hotpath_demotion_ids_h2d_copy_time_ms",
                    "hotpath_demotion_wait_current_stream_time_ms",
                    "hotpath_demotion_kernel_launch_and_sync_time_ms",
                    "hotpath_demotion_post_wait_time_ms",
                ):
                    if key in metrics:
                        total_key = key.replace("_time_ms", "_total_time_ms")
                        stats[total_key] = stats.get(total_key, 0.0) + float(
                            metrics[key]
                        )
            else:
                metrics = self._hotpath_native_full_demoter(
                    pair_gpu_block_id1,
                    pair_gpu_block_id2,
                )
        except Exception:
            if transition_t0_ns is not None:
                transition_elapsed_ns = time.monotonic_ns() - transition_t0_ns
                runtime_profile.demotion_transition_time_ns += transition_elapsed_ns
            if self._closed_loop_debug_enabled:
                self._hotpath_demotion_failed_steps += 1
            raise

        if not bool(metrics.get("success", True)):
            if transition_t0_ns is not None:
                transition_elapsed_ns = time.monotonic_ns() - transition_t0_ns
                runtime_profile.demotion_transition_time_ns += transition_elapsed_ns
            if self._closed_loop_debug_enabled:
                self._ensure_run_summary_fields_initialized()
                self._hotpath_demotion_failed_steps += 1
            return True, 0

        if self._hotpath_timing_debug:
            commit_t0 = time.perf_counter()
            demoted_pairs, freed_blocks = (
                self.kv_cache_manager.commit_hotpath_native_full_pairs_to_base(
                    valid_candidates,
                    request_historical_frontiers=request_historical_frontiers,
                )
            )
            self._record_hotpath_total_time(
                "hotpath_demotion_commit", time.perf_counter() - commit_t0
            )
        else:
            demoted_pairs, freed_blocks = (
                self.kv_cache_manager.commit_hotpath_native_full_pairs_to_base(
                    valid_candidates,
                    request_historical_frontiers=request_historical_frontiers,
                )
            )

        if transition_t0_ns is not None:
            transition_elapsed_ns = time.monotonic_ns() - transition_t0_ns
            runtime_profile.demotion_transition_time_ns += transition_elapsed_ns
            if demoted_pairs > 0:
                runtime_profile.successful_demotion_batches += 1
                runtime_profile.demoted_pairs += demoted_pairs

        if self._closed_loop_debug_enabled:
            self._ensure_run_summary_fields_initialized()
            self._hotpath_demotion_demoted_pairs_sum += demoted_pairs
            self._hotpath_demotion_freed_blocks_sum += freed_blocks
            self._run_summary_hotpath_demotion_freed_blocks_sum += freed_blocks
            if demoted_pairs > 0:
                if self._run_summary_hotpath_demotion_demoted_pairs_min == 0:
                    self._run_summary_hotpath_demotion_demoted_pairs_min = (
                        demoted_pairs
                    )
                else:
                    self._run_summary_hotpath_demotion_demoted_pairs_min = min(
                        self._run_summary_hotpath_demotion_demoted_pairs_min,
                        demoted_pairs,
                    )
                self._run_summary_hotpath_demotion_demoted_pairs_max = max(
                    self._run_summary_hotpath_demotion_demoted_pairs_max,
                    demoted_pairs,
                )
        return True, demoted_pairs

    def _maybe_log_closed_loop_debug_summary(
        self,
        *,
        scheduled_requests_this_step: int,
        step_exact_ready_requests: int,
        step_base_ready_requests: int,
    ) -> None:
        if not self._closed_loop_debug_enabled:
            return
        now = time.monotonic()
        if (
            self._last_closed_loop_debug_log_at is not None
            and (now - self._last_closed_loop_debug_log_at)
            < self._closed_loop_debug_interval_sec
        ):
            return
        self._last_closed_loop_debug_log_at = now
        logger.info(
            "%s",
            self._format_closed_loop_debug_summary(
                scheduled_requests_this_step=scheduled_requests_this_step,
                step_exact_ready_requests=step_exact_ready_requests,
                step_base_ready_requests=step_base_ready_requests,
            ),
        )

    def _mark_run_summary_busy(self) -> None:
        if not (
            self._closed_loop_debug_enabled
            or getattr(self, "_hotpath_timing_debug", False)
            or base_exec_debug_enabled()
            or quality_exposure_stats_enabled()
        ):
            return
        self._ensure_run_summary_fields_initialized()
        self._run_summary_seen_activity = True
        self._run_summary_prev_busy = True

    def _ensure_run_summary_fields_initialized(self) -> None:
        if not hasattr(self, "_hotpath_timing_debug"):
            self._hotpath_timing_debug = False
        if not hasattr(self, "_hotpath_timing_stats"):
            self._hotpath_timing_stats = None
        if hasattr(self, "_run_summary_scheduler_steps"):
            return
        self._run_summary_prev_busy = False
        self._run_summary_seen_activity = False
        self._reset_run_summary_counters()

    def _record_hotpath_time(self, name: str, elapsed_sec: float) -> None:
        stats = getattr(self, "_hotpath_timing_stats", None)
        if stats is None:
            return
        total_key = f"{name}_total_time_ms"
        calls_key = f"{name}_calls"
        stats[total_key] = stats.get(total_key, 0.0) + elapsed_sec * 1000.0
        stats[calls_key] = stats.get(calls_key, 0) + 1

    def _record_hotpath_total_time_only(self, name: str, elapsed_sec: float) -> None:
        stats = getattr(self, "_hotpath_timing_stats", None)
        if stats is None:
            return
        total_key = f"{name}_total_time_ms"
        stats[total_key] = stats.get(total_key, 0.0) + elapsed_sec * 1000.0

    def _record_hotpath_total_time(self, name: str, elapsed_sec: float) -> None:
        stats = getattr(self, "_hotpath_timing_stats", None)
        if stats is None:
            return
        total_key = f"{name}_total_time_ms"
        stats[total_key] = stats.get(total_key, 0.0) + elapsed_sec * 1000.0

    def _record_run_summary_scheduler_step(self) -> None:
        if not self._closed_loop_debug_enabled:
            return
        self._ensure_run_summary_fields_initialized()
        self._run_summary_scheduler_steps += 1

    def _record_run_summary_step_readiness(
        self,
        *,
        scheduled_requests_this_step: int,
        step_base_ready_requests: int,
    ) -> None:
        if not self._closed_loop_debug_enabled or scheduled_requests_this_step == 0:
            return
        self._ensure_run_summary_fields_initialized()
        if step_base_ready_requests > 0:
            self._run_summary_base_ready_steps += 1
        else:
            self._run_summary_exact_ready_steps += 1

    def _record_run_summary_post_schedule_free_gpu_blocks(
        self,
        value: int,
        *,
        is_pressure_step: bool,
    ) -> None:
        if not self._closed_loop_debug_enabled:
            return
        self._ensure_run_summary_fields_initialized()
        self._run_summary_post_schedule_free_gpu_blocks_sum += value
        if self._run_summary_post_schedule_free_gpu_blocks_steps == 0:
            self._run_summary_post_schedule_free_gpu_blocks_max = value
        else:
            self._run_summary_post_schedule_free_gpu_blocks_max = max(
                self._run_summary_post_schedule_free_gpu_blocks_max,
                value,
            )
        self._run_summary_post_schedule_free_gpu_blocks_steps += 1
        if is_pressure_step:
            self._run_summary_pressure_post_schedule_free_gpu_blocks_sum += value
            if self._run_summary_pressure_post_schedule_free_gpu_blocks_steps == 0:
                self._run_summary_pressure_post_schedule_free_gpu_blocks_min = value
                self._run_summary_pressure_post_schedule_free_gpu_blocks_max = value
            else:
                self._run_summary_pressure_post_schedule_free_gpu_blocks_min = min(
                    self._run_summary_pressure_post_schedule_free_gpu_blocks_min,
                    value,
                )
                self._run_summary_pressure_post_schedule_free_gpu_blocks_max = max(
                    self._run_summary_pressure_post_schedule_free_gpu_blocks_max,
                    value,
                )
            self._run_summary_pressure_post_schedule_free_gpu_blocks_steps += 1

    def _observe_run_summary_queue_state(self) -> None:
        if (
            self._per_request_exposure is not None
            # Async batches may remain in flight when these queues are empty.
            and not self.scheduler_config.async_scheduling
            and not self.running
            and not self.waiting
        ):
            self._per_request_exposure.flush()
        hotpath_debug = getattr(self, "_hotpath_timing_debug", False)
        base_exec_debug = base_exec_debug_enabled()
        quality_exposure_debug = quality_exposure_stats_enabled()
        if not (
            self._closed_loop_debug_enabled
            or hotpath_debug
            or base_exec_debug
            or quality_exposure_debug
        ):
            return
        self._ensure_run_summary_fields_initialized()
        busy = len(self.running) > 0 or len(self.waiting) > 0
        if busy:
            self._mark_run_summary_busy()
            return
        if self._run_summary_prev_busy and self._run_summary_seen_activity:
            if self._closed_loop_debug_enabled:
                logger.info("%s", self._format_run_summary())
            if base_exec_debug:
                base_exec_summary = drain_base_exec_summary()
                if base_exec_summary is not None:
                    logger.info("%s", base_exec_summary)
                base_interval_coverage_summary = (
                    drain_base_interval_coverage_summary()
                )
                if base_interval_coverage_summary is not None:
                    logger.info("%s", base_interval_coverage_summary)
                prefix_tail_exec_summary = drain_prefix_tail_exec_summary()
                if prefix_tail_exec_summary is not None:
                    logger.info("%s", prefix_tail_exec_summary)
            if hotpath_debug:
                summary = self._format_hotpath_timing_summary()
                if summary is not None:
                    logger.info("%s", summary)
            if quality_exposure_debug:
                quality_exposure_summary = drain_quality_exposure_summary()
                if quality_exposure_summary is not None:
                    logger.info("%s", quality_exposure_summary)
            self._reset_run_summary_counters()
            self._run_summary_seen_activity = False
        self._run_summary_prev_busy = False

    def _reset_run_summary_counters(self) -> None:
        self._run_summary_scheduler_steps = 0
        self._run_summary_shortage_estimator_predicted_pressure_steps = 0
        self._run_summary_shortage_estimator_positive_shortage_blocks_sum = 0
        self._run_summary_shortage_estimator_total_time_ms = 0.0
        self._run_summary_hotpath_demotion_freed_blocks_sum = 0
        self._run_summary_hotpath_demotion_demoted_pairs_min = 0
        self._run_summary_hotpath_demotion_demoted_pairs_max = 0
        self._run_summary_restore_pairs_submitted_sum = 0
        self._run_summary_restore_pairs_completed_sum = 0
        self._run_summary_restore_pairs_failed_sum = 0
        self._run_summary_restore_pairs_missing_backing_sum = 0
        self._run_summary_exact_ready_steps = 0
        self._run_summary_base_ready_steps = 0
        self._run_summary_post_schedule_free_gpu_blocks_sum = 0
        self._run_summary_post_schedule_free_gpu_blocks_steps = 0
        self._run_summary_post_schedule_free_gpu_blocks_max = 0
        self._run_summary_pressure_post_schedule_free_gpu_blocks_sum = 0
        self._run_summary_pressure_post_schedule_free_gpu_blocks_steps = 0
        self._run_summary_pressure_post_schedule_free_gpu_blocks_min = 0
        self._run_summary_pressure_post_schedule_free_gpu_blocks_max = 0
        stats = getattr(self, "_hotpath_timing_stats", None)
        if stats is not None:
            stats.clear()
        kv_cache_manager = getattr(self, "kv_cache_manager", None)
        if kv_cache_manager is not None and hasattr(
            kv_cache_manager, "reset_hotpath_timing_counters"
        ):
            kv_cache_manager.reset_hotpath_timing_counters()
        connector = getattr(self, "connector", None)
        if connector is not None and hasattr(
            connector, "reset_hotpath_timing_counters"
        ):
            connector.reset_hotpath_timing_counters()

    def _format_run_summary(self) -> str:
        self._ensure_run_summary_fields_initialized()
        post_schedule_free_gpu_blocks_steps = (
            self._run_summary_post_schedule_free_gpu_blocks_steps
        )
        post_schedule_free_gpu_blocks_avg = (
            self._run_summary_post_schedule_free_gpu_blocks_sum
            / post_schedule_free_gpu_blocks_steps
            if post_schedule_free_gpu_blocks_steps > 0
            else 0.0
        )
        pressure_post_schedule_free_gpu_blocks_steps = (
            self._run_summary_pressure_post_schedule_free_gpu_blocks_steps
        )
        pressure_post_schedule_free_gpu_blocks_avg = (
            self._run_summary_pressure_post_schedule_free_gpu_blocks_sum
            / pressure_post_schedule_free_gpu_blocks_steps
            if pressure_post_schedule_free_gpu_blocks_steps > 0
            else 0.0
        )
        return (
            "[ElasticKV][RunSummary] scheduler_steps=%d "
            "shortage_estimator_predicted_pressure_steps=%d "
            "shortage_estimator_positive_shortage_blocks_sum=%d "
            "shortage_estimator_total_time_ms=%.3f "
            "hotpath_demotion_freed_blocks_sum=%d "
            "hotpath_demotion_demoted_pairs_min=%d "
            "hotpath_demotion_demoted_pairs_max=%d "
            "restore_pairs_submitted_sum=%d "
            "restore_pairs_completed_sum=%d "
            "restore_pairs_failed_sum=%d "
            "restore_pairs_missing_backing_sum=%d "
            "async_kv_reload_declined_total=%d "
            "async_kv_reload_deferred_total=%d "
            "exact_ready_steps=%d "
            "base_ready_steps=%d "
            "post_schedule_free_gpu_blocks_sum=%d "
            "post_schedule_free_gpu_blocks_avg=%.3f "
            "post_schedule_free_gpu_blocks_max=%d "
            "pressure_post_schedule_free_gpu_blocks_steps=%d "
            "pressure_post_schedule_free_gpu_blocks_avg=%.3f "
            "pressure_post_schedule_free_gpu_blocks_min=%d "
            "pressure_post_schedule_free_gpu_blocks_max=%d"
        ) % (
            self._run_summary_scheduler_steps,
            self._run_summary_shortage_estimator_predicted_pressure_steps,
            self._run_summary_shortage_estimator_positive_shortage_blocks_sum,
            self._run_summary_shortage_estimator_total_time_ms,
            self._run_summary_hotpath_demotion_freed_blocks_sum,
            self._run_summary_hotpath_demotion_demoted_pairs_min,
            self._run_summary_hotpath_demotion_demoted_pairs_max,
            self._run_summary_restore_pairs_submitted_sum,
            self._run_summary_restore_pairs_completed_sum,
            self._run_summary_restore_pairs_failed_sum,
            self._run_summary_restore_pairs_missing_backing_sum,
            self.async_kv_reload_declined_total,
            self.async_kv_reload_deferred_total,
            self._run_summary_exact_ready_steps,
            self._run_summary_base_ready_steps,
            self._run_summary_post_schedule_free_gpu_blocks_sum,
            post_schedule_free_gpu_blocks_avg,
            self._run_summary_post_schedule_free_gpu_blocks_max,
            pressure_post_schedule_free_gpu_blocks_steps,
            pressure_post_schedule_free_gpu_blocks_avg,
            self._run_summary_pressure_post_schedule_free_gpu_blocks_min,
            self._run_summary_pressure_post_schedule_free_gpu_blocks_max,
        )

    def _format_hotpath_timing_summary(self) -> str | None:
        stats = getattr(self, "_hotpath_timing_stats", None)
        fields = dict(stats) if stats is not None else {}
        if self._shortage_estimator_steps > 0:
            fields["shortage_estimator_total_time_ms"] = (
                self._shortage_estimator_total_time_ms
            )
            fields["shortage_estimator_calls"] = self._shortage_estimator_steps
        kv_cache_manager = getattr(self, "kv_cache_manager", None)
        if kv_cache_manager is not None and hasattr(
            kv_cache_manager, "get_hotpath_timing_fields"
        ):
            fields.update(kv_cache_manager.get_hotpath_timing_fields())
        connector = getattr(self, "connector", None)
        if connector is not None and hasattr(
            connector, "get_hotpath_timing_fields"
        ):
            fields.update(connector.get_hotpath_timing_fields())
        ordered_fields = [
            "scheduler_schedule_total_time_ms",
            "scheduler_schedule_calls",
            "scheduler_update_from_output_total_time_ms",
            "scheduler_update_from_output_calls",
            "scheduler_update_from_output_kv_xfer_finished_total_time_ms",
            "scheduler_update_from_output_elastic_backup_apply_total_time_ms",
            "running_schedule_total_time_ms",
            "running_schedule_calls",
            "running_request_readiness_total_time_ms",
            "running_request_readiness_calls",
            "running_allocate_slots_total_time_ms",
            "running_allocate_slots_calls",
            "running_schedule_other_total_time_ms",
            "running_elastic_attention_metadata_total_time_ms",
            "running_elastic_attention_metadata_calls",
            "running_restore_emit_total_time_ms",
            "running_restore_emit_calls",
            "waiting_schedule_total_time_ms",
            "waiting_schedule_calls",
            "shortage_estimator_total_time_ms",
            "shortage_estimator_calls",
            "shortage_estimator_fast_guard_hits",
            "shortage_estimator_full_scans",
            "hotpath_demotion_total_time_ms",
            "hotpath_demotion_calls",
            "hotpath_demotion_collect_filter_total_time_ms",
            "hotpath_demotion_demoter_wall_time_ms",
            "hotpath_demotion_commit_total_time_ms",
            "hotpath_demotion_ids_prepare_total_time_ms",
            "hotpath_demotion_layout_analyze_total_time_ms",
            "hotpath_demotion_ids_cpu_build_total_time_ms",
            "hotpath_demotion_ids_gpu_alloc_total_time_ms",
            "hotpath_demotion_ids_h2d_copy_total_time_ms",
            "hotpath_demotion_wait_current_stream_total_time_ms",
            "hotpath_demotion_kernel_launch_and_sync_total_time_ms",
            "hotpath_demotion_post_wait_total_time_ms",
            "ordinary_load_lookup_total_time_ms",
            "ordinary_load_lookup_calls",
            "restore_intent_emit_total_time_ms",
            "restore_intent_emit_calls",
            "connector_meta_build_total_time_ms",
            "connector_meta_build_calls",
            "backup_store_plan_total_time_ms",
            "backup_store_plan_calls",
            "kv_allocate_slots_total_time_ms",
            "kv_allocate_slots_calls",
            "remove_skipped_blocks_total_time_ms",
            "remove_skipped_blocks_calls",
        ]
        tokens = []
        if "running_schedule_total_time_ms" in fields:
            running_total = float(fields["running_schedule_total_time_ms"])
            running_readiness = float(
                fields.get("running_request_readiness_total_time_ms", 0.0)
            )
            running_allocate = float(
                fields.get("running_allocate_slots_total_time_ms", 0.0)
            )
            fields["running_schedule_other_total_time_ms"] = max(
                0.0,
                running_total - running_readiness - running_allocate,
            )
        for key in ordered_fields:
            if key not in fields:
                continue
            value = fields[key]
            if key.endswith("_total_time_ms"):
                tokens.append(f"{key}={float(value):.3f}")
            else:
                tokens.append(f"{key}={int(value)}")
        if not tokens:
            return None
        return "[ElasticKV][HotPathTimingScheduler] " + " ".join(tokens)

    def _format_closed_loop_debug_summary(
        self,
        *,
        scheduled_requests_this_step: int,
        step_exact_ready_requests: int,
        step_base_ready_requests: int,
    ) -> str:
        return (
            "[ElasticKV][ClosedLoopDebug] scheduler_steps=%d num_waiting=%d "
            "num_running=%d scheduled_requests_this_step=%d "
            "exact_ready_requests=%d base_ready_requests=%d "
            "hotpath_demotion_attempt_steps=%d "
            "hotpath_demotion_demoted_pairs_sum=%d "
            "hotpath_demotion_failed_steps=%d "
            "base_metadata_unsafe_base_pairs_detected=%d"
        ) % (
            self._scheduler_steps,
            len(self.waiting),
            len(self.running),
            scheduled_requests_this_step,
            step_exact_ready_requests,
            step_base_ready_requests,
            self._hotpath_demotion_attempt_steps,
            self._hotpath_demotion_demoted_pairs_sum,
            self._hotpath_demotion_failed_steps,
            self.kv_cache_manager.base_metadata_unsafe_base_pairs_detected,
        )

    def _resolve_request_readiness(
        self,
        request: Request,
    ) -> ElasticRequestReadiness | None:
        request_entry = self.kv_cache_manager.logical_block_state_table.get_request_entry(
            request.request_id
        )
        if request_entry is None or not request_entry.pair_ids:
            return ElasticRequestReadiness.EXACT_READY
        readiness = self.kv_cache_manager.get_request_readiness(request.request_id)
        if readiness == ElasticRequestReadiness.EXACT_READY:
            return readiness
        if readiness == ElasticRequestReadiness.BASE_READY:
            self._base_ready_requests_detected += 1
            if not self._elastic_backend_enabled:
                raise RuntimeError(
                    "ElasticKV BASE_READY execution requires "
                    "--attention-backend ELASTIC_TRITON_ATTN"
                )
            return readiness
        if readiness == ElasticRequestReadiness.UNAVAILABLE:
            return None
        return None

    def _emit_gpu_prepare_intents(
        self,
        scheduled_req_ids: set[str],
        elastic_transition_tasks: list[ElasticTransitionTaskIntent],
    ) -> None:
        del scheduled_req_ids, elastic_transition_tasks

    def _emit_restore_intents(
        self,
        scheduled_base_ready_req_ids_in_order: Sequence[str],
        elastic_restore_tasks: list[ElasticKVRestoreTaskIntent],
        *,
        elastic_attention_request_metadata: dict[str, Any] | None = None,
        free_blocks_before_restore: int | None = None,
    ) -> None:
        if not self._elastic_backend_enabled:
            return

        max_restore_pairs_per_step = getattr(self, "max_restore_pairs_per_step", 8)
        if max_restore_pairs_per_step <= 0:
            return

        if free_blocks_before_restore is None:
            free_blocks_before_restore = self.kv_cache_manager.get_num_free_blocks()
        restore_budget_pairs = min(
            free_blocks_before_restore // 2,
            max_restore_pairs_per_step,
        )
        if restore_budget_pairs <= 0:
            return

        debug_enabled = getattr(self.kv_cache_manager, "_restore_debug_enabled", False)
        state_table = self.kv_cache_manager.logical_block_state_table
        metadata_by_request = elastic_attention_request_metadata or {}
        restore_operation_counter = getattr(
            self, "_elastic_restore_operation_counter", None
        )
        emitted = 0
        budget_hit = False

        for request_id in scheduled_base_ready_req_ids_in_order:
            if emitted >= restore_budget_pairs:
                budget_hit = True
                break
            request = self.requests.get(request_id)
            if request is None or request.is_finished():
                continue
            request_entry = state_table.get_request_entry(request_id)
            if request_entry is None:
                continue
            if debug_enabled:
                self.kv_cache_manager.restore_candidate_requests_visited += 1

            request_metadata = metadata_by_request.get(request_id)
            pair_ids_in_req = (
                tuple(getattr(request_metadata, "base_pair_ids_in_req", ()))
                if request_metadata is not None
                else ()
            )
            if pair_ids_in_req:
                pair_id_iter: Iterable[int] = (
                    pair.pair_id
                    for pair_id_in_req in reversed(pair_ids_in_req)
                    if (
                        pair := state_table.get_pair_by_request_pair_id_in_req(
                            request_id, pair_id_in_req
                        )
                    )
                    is not None
                )
            else:
                pair_id_iter = reversed(request_entry.pair_ids)

            for pair_id in pair_id_iter:
                if emitted >= restore_budget_pairs:
                    budget_hit = True
                    break
                if debug_enabled:
                    self.kv_cache_manager.restore_pairs_visited += 1
                pair = state_table.get_pair_by_id(pair_id)
                if pair is None:
                    self.kv_cache_manager.restore_skipped_invalid_or_finished += 1
                    continue
                if pair.representation != ElasticBlockRepresentation.BASE:
                    continue
                if (
                    pair.restore_target_gpu_block_id1 is not None
                    or pair.restore_target_gpu_block_id2 is not None
                ):
                    self.kv_cache_manager.restore_skipped_inflight += 1
                    continue
                if (
                    pair.cpu_representation
                    != ElasticBlockRepresentation.NATIVE_FULL
                    or pair.pair_cpu_block_id1 is None
                    or pair.pair_cpu_block_id2 is None
                ):
                    self.kv_cache_manager.restore_skipped_cpu_not_native_full += 1
                    continue
                if (
                    pair.keep_full
                    or pair.pair_gpu_block_id1 is None
                    or pair.pair_gpu_block_id2 is not None
                    or not state_table._pair_is_complete(pair_id)
                ):
                    self.kv_cache_manager.restore_skipped_invalid_or_finished += 1
                    continue
                restore_intent = self.kv_cache_manager.build_restore_intent(
                    request_id,
                    pair_id,
                    operation_id=(
                        next(restore_operation_counter)
                        if restore_operation_counter is not None
                        else None
                    ),
                    refresh_request_entry=False,
                )
                if restore_intent is None:
                    continue
                elastic_restore_tasks.append(restore_intent)
                emitted += 1

        if debug_enabled and budget_hit:
            self.kv_cache_manager.restore_early_stop_budget_hit += 1
            if restore_budget_pairs == max_restore_pairs_per_step:
                self.kv_cache_manager.restore_skipped_cap_limit += 1
        self.kv_cache_manager.maybe_log_restore_debug_summary()

    def _take_pending_elastic_block_table_remaps(
        self,
    ) -> tuple[ElasticKVBlockTableRemap, ...]:
        remaps = self._pending_elastic_block_table_remaps
        if not remaps:
            return ()
        self._pending_elastic_block_table_remaps = []
        return tuple(remaps)

    def schedule(self) -> SchedulerOutput:
        schedule_t0 = (
            time.perf_counter() if self._hotpath_timing_debug else None
        )
        self._scheduler_steps += 1
        runtime_profile = self._runtime_overhead_profile
        if runtime_profile is not None:
            runtime_profile.arm()
            runtime_profile.scheduler_steps += 1
        if (
            self._closed_loop_debug_enabled or self._hotpath_timing_debug
        ) and (
            len(self.running) > 0 or len(self.waiting) > 0
        ):
            self._mark_run_summary_busy()
        if self._closed_loop_debug_enabled and (
            len(self.running) > 0 or len(self.waiting) > 0
        ):
            self._record_run_summary_scheduler_step()
        # NOTE(woosuk) on the scheduling algorithm:
        # There's no "decoding phase" nor "prefill phase" in the scheduler.
        # Each request just has the num_computed_tokens and
        # num_tokens_with_spec. num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec. This is general enough to cover
        # chunked prefills, prefix caching, speculative decoding,
        # and the "jump decoding" optimization in the future.

        scheduled_new_reqs: list[Request] = []
        scheduled_resumed_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        # Encoder-related.
        scheduled_encoder_inputs: dict[str, list[int]] = {}
        encoder_compute_budget = self.max_num_encoder_input_tokens
        # Spec decode-related.
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        elastic_transition_tasks: list[ElasticTransitionTaskIntent] = []
        elastic_restore_tasks: list[ElasticKVRestoreTaskIntent] = []
        scheduled_req_readiness: dict[str, ElasticRequestReadiness] = {}
        historical_computed_frontiers = {
            request.request_id: min(request.num_computed_tokens, self.max_model_len)
            for request in self.running
        }

        # For logging.
        scheduled_timestamp = time.monotonic()
        shortage_blocks = self._run_running_block_shortage_estimator()
        is_pressure_step = shortage_blocks > 0
        demoted_pairs_this_step = 0
        if shortage_blocks > 0:
            if self._hotpath_timing_debug:
                demotion_t0 = time.perf_counter()
                skip_waiting_admission, demoted_pairs_this_step = (
                    self._maybe_run_hotpath_native_full_demotion(
                        shortage_blocks,
                        request_historical_frontiers=historical_computed_frontiers,
                    )
                )
                self._record_hotpath_time(
                    "hotpath_demotion", time.perf_counter() - demotion_t0
                )
            else:
                skip_waiting_admission, demoted_pairs_this_step = (
                    self._maybe_run_hotpath_native_full_demotion(
                        shortage_blocks,
                        request_historical_frontiers=historical_computed_frontiers,
                    )
                )
        else:
            skip_waiting_admission = False

        # First, schedule the RUNNING requests.
        running_t0 = time.perf_counter() if self._hotpath_timing_debug else None
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            historical_computed_frontiers.setdefault(
                request.request_id,
                min(request.num_computed_tokens, self.max_model_len),
            )

            # do not schedule another step for the same request while it still has
            # output placeholders for PP.
            # TODO: support PP + async scheduling without this limit
            if self.use_pp and request.num_output_placeholders > 0:
                req_index += 1
                continue

            if (
                request.num_output_placeholders > 0
                # This is (num_computed_tokens + 1) - (num_output_placeholders - 1).
                # Since output placeholders are also included in the computed tokens
                # count, we subtract (num_output_placeholders - 1) to remove any draft
                # tokens, so that we can be sure no further steps are needed even if
                # they are all rejected.
                and request.num_computed_tokens + 2 - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            ):
                # Async scheduling: Avoid scheduling an extra step when we are sure that
                # the previous step has reached request.max_tokens. We don't schedule
                # partial draft tokens since this prevents uniform decode optimizations.
                req_index += 1
                continue

            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = self.scheduler_config.long_prefill_token_threshold
            num_new_tokens = min(num_new_tokens, token_budget)

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = min(
                num_new_tokens, self.max_model_len - 1 - request.num_computed_tokens
            )

            # Schedule encoder inputs.
            encoder_inputs_to_schedule = None
            external_load_encoder_input: list[int] = []
            new_encoder_compute_budget = encoder_compute_budget
            if request.has_encoder_inputs:
                (
                    encoder_inputs_to_schedule,
                    num_new_tokens,
                    new_encoder_compute_budget,
                    external_load_encoder_input,
                ) = self._try_schedule_encoder_inputs(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    encoder_compute_budget,
                    shift_computed_tokens=1 if self.use_eagle else 0,
                )

            if self.need_mamba_block_aligned_split:
                num_new_tokens = self._mamba_block_aligned_split(
                    request, num_new_tokens
                )

            if num_new_tokens == 0:
                # The request cannot be scheduled because one of the following
                # reasons:
                # 1. No new tokens to schedule. This may happen when
                #    (1) PP>1 and we have already scheduled all prompt tokens
                #    but they are not finished yet.
                #    (2) Async scheduling and the request has reached to either
                #    its max_total_tokens or max_model_len.
                # 2. The encoder budget is exhausted.
                # 3. The encoder cache is exhausted.
                # 4. Insufficient budget for a block-aligned chunk in hybrid
                #    models with mamba cache mode \"align\".
                # NOTE(woosuk): Here, by doing `continue` instead of `break`,
                # we do not strictly follow the FCFS scheduling policy and
                # allow the lower-priority requests to be scheduled.
                req_index += 1
                continue

            if self._hotpath_timing_debug:
                readiness_t0 = time.perf_counter()
                readiness = self._resolve_request_readiness(
                    request
                )
                self._record_hotpath_time(
                    "running_request_readiness",
                    time.perf_counter() - readiness_t0,
                )
            else:
                readiness = self._resolve_request_readiness(
                    request
                )
            if readiness is None:
                req_index += 1
                continue

            # Schedule newly needed KV blocks for the request.
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    if self._hotpath_timing_debug:
                        allocate_t0 = time.perf_counter()
                        new_blocks = self.kv_cache_manager.allocate_slots(
                            request,
                            num_new_tokens,
                            num_lookahead_tokens=self.num_lookahead_tokens,
                        )
                        self._record_hotpath_time(
                            "running_allocate_slots",
                            time.perf_counter() - allocate_t0,
                        )
                    else:
                        new_blocks = self.kv_cache_manager.allocate_slots(
                            request,
                            num_new_tokens,
                            num_lookahead_tokens=self.num_lookahead_tokens,
                        )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break
                    self.kv_cache_manager.allocate_slots_failures_total += 1

                    # The request cannot be scheduled.
                    # Preempt the lowest-priority request.
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                        self.running.remove(preempted_req)
                        if preempted_req in scheduled_running_reqs:
                            scheduled_running_reqs.remove(preempted_req)
                            token_budget += num_scheduled_tokens[
                                preempted_req.request_id
                            ]
                            req_to_new_blocks.pop(preempted_req.request_id)
                            num_scheduled_tokens.pop(preempted_req.request_id)
                            scheduled_spec_decode_tokens.pop(
                                preempted_req.request_id, None
                            )
                            preempted_encoder_inputs = scheduled_encoder_inputs.pop(
                                preempted_req.request_id, None
                            )
                            if preempted_encoder_inputs:
                                # Restore encoder compute budget if the preempted
                                # request had encoder inputs scheduled in this step.
                                num_embeds_to_restore = sum(
                                    preempted_req.get_num_encoder_embeds(i)
                                    for i in preempted_encoder_inputs
                                )
                                encoder_compute_budget += num_embeds_to_restore
                            req_index -= 1
                    else:
                        preempted_req = self.running.pop()

                    self._preempt_request(preempted_req, scheduled_timestamp)
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if new_blocks is None:
                # Cannot schedule this request.
                break

            # Schedule the request.
            scheduled_running_reqs.append(request)
            req_to_new_blocks[request.request_id] = new_blocks
            num_scheduled_tokens[request.request_id] = num_new_tokens
            scheduled_req_readiness[request.request_id] = readiness
            token_budget -= num_new_tokens
            req_index += 1

            # Speculative decode related.
            if request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if num_scheduled_spec_tokens > 0:
                    # Trim spec_token_ids list to num_scheduled_spec_tokens.
                    del request.spec_token_ids[num_scheduled_spec_tokens:]
                    scheduled_spec_decode_tokens[request.request_id] = (
                        request.spec_token_ids
                    )
                # New spec tokens will be set in `update_draft_token_ids` before the
                # next step when applicable.
                request.spec_token_ids = []

            # Encoder-related.
            if encoder_inputs_to_schedule:
                scheduled_encoder_inputs[request.request_id] = (
                    encoder_inputs_to_schedule
                )
                # Allocate the encoder cache.
                for i in encoder_inputs_to_schedule:
                    self.encoder_cache_manager.allocate(request, i)
                encoder_compute_budget = new_encoder_compute_budget
            if external_load_encoder_input:
                for i in external_load_encoder_input:
                    self.encoder_cache_manager.allocate(request, i)
                    if self.ec_connector is not None:
                        self.ec_connector.update_state_after_alloc(request, i)
        if running_t0 is not None:
            self._record_hotpath_time(
                "running_schedule", time.perf_counter() - running_t0
            )

        # Record the LoRAs in scheduled_running_reqs
        scheduled_loras: set[int] = set()
        if self.lora_config:
            scheduled_loras = set(
                req.lora_request.lora_int_id
                for req in scheduled_running_reqs
                if req.lora_request and req.lora_request.lora_int_id > 0
            )
            assert len(scheduled_loras) <= self.lora_config.max_loras

        # Use a temporary RequestQueue to collect requests that need to be
        # skipped and put back at the head of the waiting queue later
        skipped_waiting_requests = create_request_queue(self.policy)
        external_load_encoder_input: list[int] | None = None

        # Next, schedule the WAITING requests.
        waiting_t0 = time.perf_counter() if self._hotpath_timing_debug else None
        if not preempted_reqs and not skip_waiting_admission:
            while self.waiting and token_budget > 0:
                if len(self.running) == self.max_num_running_reqs:
                    break

                request = self.waiting.peek_request()
                historical_computed_frontiers.setdefault(
                    request.request_id,
                    min(request.num_computed_tokens, self.max_model_len),
                )

                # KVTransfer: skip request if still waiting for remote kvs.
                if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                    is_ready = self._update_waiting_for_remote_kv(request)
                    if is_ready:
                        if request.num_preemptions:
                            # We must be loading for a resumed preemption
                            # rather than a new request.
                            request.status = RequestStatus.PREEMPTED
                        else:
                            request.status = RequestStatus.WAITING
                    else:
                        logger.debug(
                            "%s is still in WAITING_FOR_REMOTE_KVS state.",
                            request.request_id,
                        )
                        self.waiting.pop_request()
                        skipped_waiting_requests.prepend_request(request)
                        continue

                # Skip request if the structured output request is still waiting
                # for FSM compilation.
                if request.status == RequestStatus.WAITING_FOR_FSM:
                    structured_output_req = request.structured_output_request
                    if structured_output_req and structured_output_req.grammar:
                        request.status = RequestStatus.WAITING
                    else:
                        self.waiting.pop_request()
                        skipped_waiting_requests.prepend_request(request)
                        continue

                # Streaming: skip request if still waiting for next streaming req.
                if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                    assert not request.streaming_queue
                    self.waiting.pop_request()
                    skipped_waiting_requests.prepend_request(request)
                    continue

                # Check that adding the request still respects the max_loras
                # constraint.
                if (
                    self.lora_config
                    and request.lora_request
                    and (
                        len(scheduled_loras) == self.lora_config.max_loras
                        and request.lora_request.lora_int_id not in scheduled_loras
                    )
                ):
                    # Scheduling would exceed max_loras, skip.
                    self.waiting.pop_request()
                    skipped_waiting_requests.prepend_request(request)
                    continue

                num_external_computed_tokens = 0
                load_kv_async = False

                # Get already-cached tokens.
                if request.num_computed_tokens == 0:
                    # Get locally-cached tokens.
                    new_computed_blocks, num_new_local_computed_tokens = (
                        self.kv_cache_manager.get_computed_blocks(request)
                    )

                    # Get externally-cached tokens if using a KVConnector.
                    if self.connector is not None:
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                request, num_new_local_computed_tokens
                            )
                        )

                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            self.waiting.pop_request()
                            skipped_waiting_requests.prepend_request(request)
                            continue

                        if load_kv_async and not _async_kv_reload_fits(
                            num_local_computed_tokens=num_new_local_computed_tokens,
                            num_external_tokens=ext_tokens,
                            num_request_tokens=request.num_tokens,
                            block_size=self.block_size,
                            chunk_tokens=self.max_num_scheduled_tokens,
                            num_free_blocks=self.kv_cache_manager.get_num_free_blocks(),
                        ):
                            if _async_kv_reload_fits(
                                num_local_computed_tokens=num_new_local_computed_tokens,
                                num_external_tokens=ext_tokens,
                                num_request_tokens=request.num_tokens,
                                block_size=self.block_size,
                                chunk_tokens=self.max_num_scheduled_tokens,
                                num_free_blocks=self.kv_cache_manager.block_pool.num_gpu_blocks - 1,
                            ):
                                # The reload plus one chunk fits an empty pool but
                                # not the blocks free right now: wait without
                                # holding anything.  Every holder was admitted
                                # under the same rule, so one of them can always
                                # take its next chunk and eventually free blocks;
                                # parking this request now could leave no such
                                # holder (the observed deadlock).
                                self.async_kv_reload_deferred_total += 1
                                self.waiting.pop_request()
                                skipped_waiting_requests.prepend_request(request)
                                continue
                            # The reload can never coexist with a prefill chunk:
                            # recompute chunk by chunk like any preempted request.
                            self.async_kv_reload_declined_total += 1
                            ext_tokens = 0
                            load_kv_async = False

                        request.num_external_computed_tokens = ext_tokens
                        num_external_computed_tokens = ext_tokens

                    # Total computed tokens (local + external).
                    num_computed_tokens = (
                        num_new_local_computed_tokens + num_external_computed_tokens
                    )
                else:
                    # KVTransfer: WAITING reqs have num_computed_tokens > 0
                    # after async KV recvs are completed.
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = request.num_computed_tokens

                historical_computed_frontiers[request.request_id] = min(
                    num_computed_tokens, self.max_model_len
                )

                encoder_inputs_to_schedule = None
                external_load_encoder_input = []
                new_encoder_compute_budget = encoder_compute_budget

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                else:
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens
                    threshold = self.scheduler_config.long_prefill_token_threshold
                    if 0 < threshold < num_new_tokens:
                        num_new_tokens = threshold

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > token_budget
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        break

                    num_new_tokens = min(num_new_tokens, token_budget)
                    assert num_new_tokens > 0

                    # Schedule encoder inputs.
                    if request.has_encoder_inputs:
                        (
                            encoder_inputs_to_schedule,
                            num_new_tokens,
                            new_encoder_compute_budget,
                            external_load_encoder_input,
                        ) = self._try_schedule_encoder_inputs(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            encoder_compute_budget,
                            shift_computed_tokens=1 if self.use_eagle else 0,
                        )
                        if num_new_tokens == 0:
                            # The request cannot be scheduled.
                            break

                if self.need_mamba_block_aligned_split:
                    num_new_tokens = self._mamba_block_aligned_split(
                        request,
                        num_new_tokens,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                    )
                    if num_new_tokens == 0:
                        break

                readiness = self._resolve_request_readiness(
                    request
                )
                if readiness is None:
                    self.waiting.pop_request()
                    skipped_waiting_requests.prepend_request(request)
                    continue

                # Handles an edge case when P/D Disaggregation
                # is used with Spec Decoding where an
                # extra block gets allocated which
                # creates a mismatch between the number
                # of local and remote blocks.
                effective_lookahead_tokens = (
                    0 if request.num_computed_tokens == 0 else self.num_lookahead_tokens
                )

                num_encoder_tokens = (
                    self._num_encoder_max_input_tokens
                    if self.is_encoder_decoder and request.has_encoder_inputs
                    else 0
                )

                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    num_new_tokens,
                    num_new_computed_tokens=num_new_local_computed_tokens,
                    new_computed_blocks=new_computed_blocks,
                    num_lookahead_tokens=effective_lookahead_tokens,
                    num_external_computed_tokens=num_external_computed_tokens,
                    delay_cache_blocks=load_kv_async,
                    num_encoder_tokens=num_encoder_tokens,
                )

                if new_blocks is None:
                    self.kv_cache_manager.allocate_slots_failures_total += 1
                    if not self.running:
                        self._maybe_warn_waiting_head_starved(request)
                    else:
                        self._waiting_head_starved_failures = 0
                    # The request cannot be scheduled.
                    # NOTE: we need to untouch the request from the encode
                    # cache manager.
                    if request.has_encoder_inputs:
                        self.encoder_cache_manager.free(request)
                    break

                self._waiting_head_starved_failures = 0
                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                if self.connector is not None:
                    elastic_reload_targets = self.connector.update_state_after_alloc(
                        request,
                        self.kv_cache_manager.get_blocks(request.request_id),
                        num_external_computed_tokens,
                    )
                    if elastic_reload_targets:
                        self.kv_cache_manager.mark_elastic_cpu_reloads_pending(
                            elastic_reload_targets
                        )

                # Request was already popped from self.waiting
                # unless it was re-added above due to new_blocks being None.
                request = self.waiting.pop_request()
                if load_kv_async:
                    # If loading async, allocate memory and put request
                    # into the WAITING_FOR_REMOTE_KV state.
                    skipped_waiting_requests.prepend_request(request)
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    continue

                self._update_connector_prefix_cache_stats(request)

                self.running.append(request)
                if self.log_stats:
                    request.record_event(
                        EngineCoreEventType.SCHEDULED, scheduled_timestamp
                    )
                if request.status == RequestStatus.WAITING:
                    scheduled_new_reqs.append(request)
                elif request.status == RequestStatus.PREEMPTED:
                    scheduled_resumed_reqs.append(request)
                else:
                    raise RuntimeError(f"Invalid request status: {request.status}")

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request.request_id] = (
                    self.kv_cache_manager.get_blocks(request.request_id)
                )
                num_scheduled_tokens[request.request_id] = num_new_tokens
                scheduled_req_readiness[request.request_id] = readiness
                token_budget -= num_new_tokens
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens
                # Count the number of prefix cached tokens.
                if request.num_cached_tokens < 0:
                    request.num_cached_tokens = num_computed_tokens
                # Encoder-related.
                if encoder_inputs_to_schedule:
                    scheduled_encoder_inputs[request.request_id] = (
                        encoder_inputs_to_schedule
                    )
                    # Allocate the encoder cache.
                    for i in encoder_inputs_to_schedule:
                        self.encoder_cache_manager.allocate(request, i)
                    encoder_compute_budget = new_encoder_compute_budget
                # Allocate for external load encoder cache
            if external_load_encoder_input:
                for i in external_load_encoder_input:
                    self.encoder_cache_manager.allocate(request, i)
                    if self.ec_connector is not None:
                        self.ec_connector.update_state_after_alloc(request, i)
        if waiting_t0 is not None:
            self._record_hotpath_time(
                "waiting_schedule", time.perf_counter() - waiting_t0
            )
        # Put back any skipped requests at the head of the waiting queue
        if skipped_waiting_requests:
            self.waiting.prepend_requests(skipped_waiting_requests)

        if preempted_reqs:
            self._native_preempt_count += len(preempted_reqs)
            self._steps_with_native_preempt += 1
            self._native_preempted_request_ids.update(
                req.request_id for req in preempted_reqs
            )

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens

        assert token_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_resumed_reqs) + len(
            scheduled_running_reqs
        ) <= len(self.running)

        # Get the longest common prefix among all requests in the running queue.
        # This can be potentially used for cascade attention.
        num_common_prefix_blocks = [0] * len(self.kv_cache_config.kv_cache_groups)
        with record_function_or_nullcontext("schedule: get_num_common_prefix_blocks"):
            if self.running:
                any_request = self.running[0]
                num_common_prefix_blocks = (
                    self.kv_cache_manager.get_num_common_prefix_blocks(
                        any_request.request_id
                    )
                )

        # Construct the scheduler output.
        if self.use_v2_model_runner:
            scheduled_new_reqs = scheduled_new_reqs + scheduled_resumed_reqs
            scheduled_resumed_reqs = []
            new_reqs_data = [
                NewRequestData.from_request(
                    req,
                    req_to_new_blocks[req.request_id].get_block_ids(),
                    req._all_token_ids,
                )
                for req in scheduled_new_reqs
            ]
        else:
            new_reqs_data = [
                NewRequestData.from_request(
                    req, req_to_new_blocks[req.request_id].get_block_ids()
                )
                for req in scheduled_new_reqs
            ]

        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = self._make_cached_request_data(
                scheduled_running_reqs,
                scheduled_resumed_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
            )

        # Record the request ids that were scheduled in this step.
        self.prev_step_scheduled_req_ids.clear()
        self.prev_step_scheduled_req_ids.update(num_scheduled_tokens.keys())

        scheduled_req_ids_in_order = list(num_scheduled_tokens)
        scheduled_req_ids = set(scheduled_req_ids_in_order)

        legacy_elastic_metadata_t0 = (
            time.perf_counter() if self._hotpath_timing_debug else None
        )
        runtime_elastic_metadata_t0_ns: int | None = None
        if runtime_profile is not None:
            runtime_profile.scheduler_elastic_metadata_calls += 1
            runtime_elastic_metadata_t0_ns = time.monotonic_ns()
        elastic_attention_request_metadata = {
            req_id: metadata
            for req_id in num_scheduled_tokens
            if (
                metadata := (
                    self.kv_cache_manager.get_elastic_attention_request_metadata(
                        req_id,
                        historical_computed_frontier=historical_computed_frontiers.get(
                            req_id, 0
                        ),
                    )
                )
            )
            is not None
        }
        runtime_elastic_metadata_elapsed_ns: int | None = None
        if runtime_elastic_metadata_t0_ns is not None:
            runtime_elastic_metadata_elapsed_ns = (
                time.monotonic_ns() - runtime_elastic_metadata_t0_ns
            )
        if legacy_elastic_metadata_t0 is not None:
            self._record_hotpath_time(
                "running_elastic_attention_metadata",
                time.perf_counter() - legacy_elastic_metadata_t0,
            )
        if runtime_elastic_metadata_elapsed_ns is not None:
            runtime_profile.scheduler_elastic_metadata_time_ns += (
                runtime_elastic_metadata_elapsed_ns
            )

        scheduled_base_ready_req_ids_in_order: list[str] = []
        for req_id, readiness in scheduled_req_readiness.items():
            if readiness == ElasticRequestReadiness.EXACT_READY:
                self._exact_ready_requests_scheduled += 1
            elif readiness == ElasticRequestReadiness.BASE_READY:
                self._base_ready_requests_scheduled += 1
                scheduled_base_ready_req_ids_in_order.append(req_id)
                num_base_pairs_executed = len(
                    getattr(
                        elastic_attention_request_metadata.get(req_id),
                        "base_pair_ids_in_req",
                        (),
                    )
                )
                self._base_ready_pairs_executed += num_base_pairs_executed
                self._base_ready_blocks_executed += num_base_pairs_executed * 2

        promotion_planning_t0_ns: int | None = None
        if runtime_profile is not None:
            runtime_profile.promotion_planning_calls += 1
            promotion_planning_t0_ns = time.monotonic_ns()
        if shortage_blocks > 0:
            extra_blocks = max(0, demoted_pairs_this_step - shortage_blocks)
            self.demotion_reserve_blocks = max(
                self.demotion_reserve_blocks,
                extra_blocks,
            )
        else:
            self.demotion_reserve_blocks = max(
                0,
                self.demotion_reserve_blocks
                - HOTPATH_DEMOTION_RESERVE_LEAK_BLOCKS_PER_STEP,
            )
            if self._elastic_backend_enabled and scheduled_base_ready_req_ids_in_order:
                effective_free_blocks = max(
                    0,
                    self.kv_cache_manager.get_num_free_blocks()
                    - self.demotion_reserve_blocks,
                )
                restore_budget_pairs = min(
                    effective_free_blocks // 2,
                    getattr(self, "max_restore_pairs_per_step", 8),
                )
                if restore_budget_pairs > 0:
                    restore_tasks_before_emit = len(elastic_restore_tasks)
                    if self._hotpath_timing_debug:
                        restore_t0 = time.perf_counter()
                        self._emit_restore_intents(
                            scheduled_base_ready_req_ids_in_order,
                            elastic_restore_tasks,
                            elastic_attention_request_metadata=elastic_attention_request_metadata,
                            free_blocks_before_restore=effective_free_blocks,
                        )
                        restore_elapsed = time.perf_counter() - restore_t0
                        self._record_hotpath_time(
                            "restore_intent_emit",
                            restore_elapsed,
                        )
                        self._record_hotpath_time(
                            "running_restore_emit",
                            restore_elapsed,
                        )
                    else:
                        self._emit_restore_intents(
                            scheduled_base_ready_req_ids_in_order,
                            elastic_restore_tasks,
                            elastic_attention_request_metadata=elastic_attention_request_metadata,
                            free_blocks_before_restore=effective_free_blocks,
                        )
                    restore_pairs_submitted = (
                        len(elastic_restore_tasks) - restore_tasks_before_emit
                    )
                    if restore_pairs_submitted > 0:
                        self._run_summary_restore_pairs_submitted_sum += (
                            restore_pairs_submitted
                        )
        if promotion_planning_t0_ns is not None:
            promotion_planning_elapsed_ns = (
                time.monotonic_ns() - promotion_planning_t0_ns
            )
            runtime_profile.promotion_planning_time_ns += (
                promotion_planning_elapsed_ns
            )
        self.kv_cache_manager.maybe_log_backup_debug_summary()
        step_exact_ready_requests = sum(
            readiness == ElasticRequestReadiness.EXACT_READY
            for readiness in scheduled_req_readiness.values()
        )
        step_base_ready_requests = sum(
            readiness == ElasticRequestReadiness.BASE_READY
            for readiness in scheduled_req_readiness.values()
        )
        self._record_run_summary_step_readiness(
            scheduled_requests_this_step=len(num_scheduled_tokens),
            step_base_ready_requests=step_base_ready_requests,
        )
        self._maybe_log_closed_loop_debug_summary(
            scheduled_requests_this_step=len(num_scheduled_tokens),
            step_exact_ready_requests=step_exact_ready_requests,
            step_base_ready_requests=step_base_ready_requests,
        )

        elastic_block_table_remaps = (
            self._take_pending_elastic_block_table_remaps()
            if self._pending_elastic_block_table_remaps
            else ()
        )
        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            num_common_prefix_blocks=num_common_prefix_blocks,
            preempted_req_ids={req.request_id for req in preempted_reqs},
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            elastic_attention_request_metadata=elastic_attention_request_metadata,
            elastic_transition_tasks=elastic_transition_tasks,
            elastic_restore_tasks=elastic_restore_tasks,
            elastic_block_table_remaps=elastic_block_table_remaps,
        )

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        if self.connector is not None:
            if self._hotpath_timing_debug:
                connector_meta_t0 = time.perf_counter()
                meta: KVConnectorMetadata = self.connector.build_connector_meta(
                    scheduler_output
                )
                self._record_hotpath_time(
                    "connector_meta_build",
                    time.perf_counter() - connector_meta_t0,
                )
            else:
                meta = self.connector.build_connector_meta(scheduler_output)
            scheduler_output.kv_connector_metadata = meta

        # Build the connector meta for ECConnector
        if self.ec_connector is not None:
            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

        if self._closed_loop_debug_enabled and (
            len(self.running) > 0 or len(self.waiting) > 0
        ):
            self._record_run_summary_post_schedule_free_gpu_blocks(
                self.kv_cache_manager.get_num_free_blocks(),
                is_pressure_step=is_pressure_step,
            )

        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        self._observe_run_summary_queue_state()
        if schedule_t0 is not None:
            self._record_hotpath_time(
                "scheduler_schedule", time.perf_counter() - schedule_t0
            )
        return scheduler_output

    def _maybe_warn_waiting_head_starved(self, request: Request) -> None:
        """Rate-limited warning: the head of the waiting queue has not been able
        to get its blocks for a sustained streak of scheduling steps while
        nothing is running.  Short streaks are normal (a finished request whose
        blocks are freed once its asynchronous CPU store completes); a long one
        means the pool is held by requests that cannot progress."""
        self._waiting_head_starved_failures += 1
        n = self._waiting_head_starved_failures
        if n == 2000 or (n > 2000 and n % 100000 == 0):
            logger.warning(
                "Waiting request %s cannot be allocated while no request is "
                "running (status=%s computed=%d free_blocks=%d waiting=%d "
                "consecutive_failures=%d): GPU blocks are held by non-running requests",
                request.request_id,
                request.status,
                request.num_computed_tokens,
                self.kv_cache_manager.get_num_free_blocks(),
                len(self.waiting),
                n,
            )

    def _preempt_request(self, request: Request, timestamp: float) -> None:
        """Preempt a request and put it back to the waiting queue.

        NOTE: The request should be popped from the running queue outside of this
        method.
        """
        assert request.status == RequestStatus.RUNNING, (
            "Only running requests can be preempted"
        )
        self.kv_cache_manager.free(request)
        self.encoder_cache_manager.free(request)
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        request.spec_token_ids.clear()
        request.num_preemptions += 1
        if self.log_stats:
            request.record_event(EngineCoreEventType.PREEMPTED, timestamp)

        # Put the request back to the waiting queue.
        self.waiting.prepend_request(request)

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        # Advance the number of computed tokens for the request AFTER
        # the request is scheduled.
        # 1. The scheduler_output of the current step has to include the
        #    original number of scheduled tokens to determine input IDs.
        # 2. Advance the number of computed tokens here allowing us to
        #    schedule the prefill request again immediately in the next
        #    scheduling step.
        # 3. If some tokens (e.g. spec tokens) are rejected later, the number of
        #    computed tokens will be adjusted in update_from_output.
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        for req_id, num_scheduled_token in num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled_token

            # NOTE: _free_encoder_inputs relies on num_computed_tokens, which
            # may be updated again in _update_from_output for speculative
            # decoding. However, it is safe to call the method here because
            # encoder inputs are always part of the prompt, not the output,
            # and thus are unaffected by speculative decoding.
            if request.has_encoder_inputs:
                self._free_encoder_inputs(request)

        # Clear the finished request IDs.
        # NOTE: We shouldn't do self.finished_req_ids.clear() here because
        # it will also affect the scheduler output.
        self.finished_req_ids = set()

    def _update_request_as_session(
        self, session: Request, update: StreamingUpdate
    ) -> None:
        """
        Updates the waiting session with the next streaming update.

        Discards the last sampled output token from the prior input chunk.
        """

        # Current streaming input behaviour: Keep only computed output tokens
        # (discard final sampled output token).
        num_computed_tokens = session.num_computed_tokens
        kept_output_tokens = session._all_token_ids[
            session.num_prompt_tokens : num_computed_tokens
        ]
        del session._all_token_ids[num_computed_tokens:]
        session._output_token_ids.clear()
        assert session.prompt_token_ids is not None
        # Extend prompt with kept output tokens.
        session.prompt_token_ids.extend(kept_output_tokens)

        if update.mm_features:
            base = session.num_tokens
            for mm_feature in update.mm_features:
                mm_feature.mm_position = replace(
                    mm_feature.mm_position, offset=mm_feature.mm_position.offset + base
                )
            session.mm_features.extend(update.mm_features)

        session._all_token_ids.extend(update.prompt_token_ids or ())
        session.prompt_token_ids.extend(update.prompt_token_ids or ())
        # Update block hashes for the new tokens
        # (mirrors Request.append_output_token_ids)
        if session.get_hash_new_full_blocks is not None:
            session.block_hashes.extend(session.get_hash_new_full_blocks())
        session.num_prompt_tokens = len(session.prompt_token_ids)
        session.arrival_time = update.arrival_time
        session.sampling_params = update.sampling_params
        if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            self.num_waiting_for_streaming_input -= 1
        session.status = RequestStatus.WAITING

        if self.log_stats:
            session.record_event(EngineCoreEventType.QUEUED)

    def _make_cached_request_data(
        self,
        running_reqs: list[Request],
        resumed_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        spec_decode_tokens: dict[str, list[int]],
        req_to_new_blocks: dict[str, KVCacheBlocks],
    ) -> CachedRequestData:
        req_ids: list[str] = []
        new_token_ids: list[list[int]] = []
        new_block_ids: list[tuple[list[int], ...] | None] = []
        all_token_ids: dict[str, list[int]] = {}
        num_computed_tokens: list[int] = []
        num_output_tokens: list[int] = []
        resumed_req_ids = set()

        num_running_reqs = len(running_reqs)
        for idx, req in enumerate(itertools.chain(running_reqs, resumed_reqs)):
            req_id = req.request_id
            req_ids.append(req_id)
            if self.use_pp:
                # When using PP, the scheduler sends the sampled tokens back,
                # because there's no direct communication between the first-
                # stage worker and the last-stage worker. Otherwise, we don't
                # need to send the sampled tokens back because the model runner
                # will cache them.
                num_tokens = num_scheduled_tokens[req_id] - len(
                    spec_decode_tokens.get(req_id, ())
                )
                token_ids = req.all_token_ids[
                    req.num_computed_tokens : req.num_computed_tokens + num_tokens
                ]
                new_token_ids.append(token_ids)
            scheduled_in_prev_step = req_id in self.prev_step_scheduled_req_ids
            if idx >= num_running_reqs:
                assert not scheduled_in_prev_step
                resumed_req_ids.add(req_id)
            if not scheduled_in_prev_step:
                all_token_ids[req_id] = req.all_token_ids.copy()
            new_block_ids.append(
                req_to_new_blocks[req_id].get_block_ids(allow_none=True)
            )
            num_computed_tokens.append(req.num_computed_tokens)
            num_output_tokens.append(
                req.num_output_tokens + req.num_output_placeholders
            )

        return CachedRequestData(
            req_ids=req_ids,
            resumed_req_ids=resumed_req_ids,
            new_token_ids=new_token_ids,
            all_token_ids=all_token_ids,
            new_block_ids=new_block_ids,
            num_computed_tokens=num_computed_tokens,
            num_output_tokens=num_output_tokens,
        )

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[int], int, int, list[int]]:
        """
        Determine which encoder inputs need to be scheduled in the current step,
        and update `num_new_tokens` and encoder token budget accordingly.

        An encoder input will be scheduled if:
        - Its output tokens overlap with the range of tokens being computed
        in this step, i.e.,
        [num_computed_tokens, num_computed_tokens + num_new_tokens).
        - It is not already computed and stored in the encoder cache.
        - It is not exist on remote encoder cache (via ECConnector)
        - There is sufficient encoder token budget to process it.
        - The encoder cache has space to store it.

        If an encoder input cannot be scheduled due to cache or budget
        limitations, the method adjusts `num_new_tokens` to schedule only the
        decoder tokens up to just before the unschedulable encoder input.

        Note that num_computed_tokens includes both locally cached
        blocks and externally cached blocks (via KVConnector).
        """
        if num_new_tokens == 0 or not request.has_encoder_inputs:
            return [], num_new_tokens, encoder_compute_budget, []
        encoder_inputs_to_schedule: list[int] = []
        mm_features = request.mm_features
        assert mm_features is not None
        assert len(mm_features) > 0
        external_load_encoder_input = []

        # NOTE: since scheduler operates on the request level (possibly with
        # multiple encoder inputs per request), we need to create temporary
        # trackers for accounting at the encoder input level.
        mm_hashes_to_schedule = set()
        num_embeds_to_schedule = 0
        for i, mm_feature in enumerate(mm_features):
            start_pos = mm_feature.mm_position.offset
            num_encoder_tokens = mm_feature.mm_position.length
            num_encoder_embeds = mm_feature.mm_position.get_num_embeds
            item_identifier = mm_feature.identifier

            # The encoder output is needed if the two ranges overlap:
            # [num_computed_tokens, num_computed_tokens + num_new_tokens) and
            # [start_pos, start_pos + num_encoder_tokens)
            if (
                start_pos
                >= num_computed_tokens + num_new_tokens + shift_computed_tokens
            ):
                # The encoder input is not needed in this step.
                break

            if self.is_encoder_decoder and num_computed_tokens > 0:
                assert start_pos == 0, (
                    "Encoder input should be processed at the beginning of "
                    "the sequence when encoder-decoder models are used."
                )
                # Encoder input has already been computed
                # The calculation here is a bit different. We don't turn encoder
                # output into tokens that get processed by the decoder and
                # reflected in num_computed_tokens. Instead, start_pos reflects
                # the position where we need to ensure we calculate encoder
                # inputs. This should always be 0 to ensure we calculate encoder
                # inputs before running the decoder.  Once we've calculated some
                # decoder tokens (num_computed_tokens > 0), then we know we
                # already calculated encoder inputs and can skip here.
                continue
            elif start_pos + num_encoder_tokens <= num_computed_tokens:
                # The encoder input is already computed and stored
                # in the decoder's KV cache.
                continue

            if not self.is_encoder_decoder:
                # We are not using the encoder cache for encoder-decoder models,
                # yet.
                if item_identifier in mm_hashes_to_schedule:
                    # The same encoder input has already been scheduled in the
                    # current step.
                    continue

                if self.encoder_cache_manager.check_and_update_cache(request, i):
                    # The encoder input is already computed and cached from a
                    # previous step.
                    continue

            # If no encoder input chunking is allowed, we do not want to
            # partially schedule a multimodal item. If the scheduled range would
            # only cover part of the mm input, roll back to before the mm item.
            if (
                self.scheduler_config.disable_chunked_mm_input
                and num_computed_tokens < start_pos
                and (num_computed_tokens + num_new_tokens)
                < (start_pos + num_encoder_tokens)
            ):
                num_new_tokens = start_pos - num_computed_tokens
                break
            if not self.encoder_cache_manager.can_allocate(
                request, i, encoder_compute_budget, num_embeds_to_schedule
            ):
                # The encoder cache is full or the encoder budget is exhausted.
                # NOTE(woosuk): We assume that the encoder input tokens should
                # be processed altogether, as the encoder usually uses
                # bidirectional attention.
                if num_computed_tokens + shift_computed_tokens < start_pos:
                    # We only schedule the decoder tokens just before the
                    # encoder input.
                    num_new_tokens = start_pos - (
                        num_computed_tokens + shift_computed_tokens
                    )
                else:
                    # Because of prefix caching, num_computed_tokens is greater
                    # than start_pos even though its encoder input is not
                    # available. In this case, we can't schedule any token for
                    # the request in this step.
                    num_new_tokens = 0
                break

            # Calculate the number of embeddings to schedule in the current range
            # of scheduled encoder placholder tokens.
            start_idx_rel = max(0, num_computed_tokens - start_pos)
            end_idx_rel = min(
                num_encoder_tokens, num_computed_tokens + num_new_tokens - start_pos
            )
            curr_embeds_start, curr_embeds_end = (
                mm_feature.mm_position.get_embeds_indices_in_range(
                    start_idx_rel, end_idx_rel
                )
            )
            # There's no embeddings in the current range of encoder placeholder tokens
            # so we can skip the encoder input.
            if curr_embeds_end - curr_embeds_start == 0:
                continue

            if self.ec_connector is not None and self.ec_connector.has_cache_item(
                item_identifier
            ):
                mm_hashes_to_schedule.add(item_identifier)
                external_load_encoder_input.append(i)
                num_embeds_to_schedule += num_encoder_embeds
                continue

            num_embeds_to_schedule += num_encoder_embeds
            encoder_compute_budget -= num_encoder_embeds
            mm_hashes_to_schedule.add(item_identifier)
            encoder_inputs_to_schedule.append(i)

        return (
            encoder_inputs_to_schedule,
            num_new_tokens,
            encoder_compute_budget,
            external_load_encoder_input,
        )

    def get_grammar_bitmask(
        self, scheduler_output: SchedulerOutput
    ) -> GrammarOutput | None:
        # Collect list of scheduled request ids that use structured output.
        # The corresponding rows of the bitmask will be in this order.
        # PERF: in case of chunked prefill,
        # request might not include any new tokens.
        # Therefore, we might introduce some additional
        # cycle to fill in the bitmask, which could be a big no-op.
        structured_output_request_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if (req := self.requests.get(req_id)) and req.use_structured_output
        ]
        if not structured_output_request_ids:
            return None

        bitmask = self.structured_output_manager.grammar_bitmask(
            self.requests,
            structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens,
        )
        return GrammarOutput(structured_output_request_ids, bitmask)

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        update_t0 = (
            time.perf_counter() if self._hotpath_timing_debug else None
        )
        sampled_token_ids = model_runner_output.sampled_token_ids
        logprobs = model_runner_output.logprobs
        prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        pooler_outputs = model_runner_output.pooler_output
        num_nans_in_logits = model_runner_output.num_nans_in_logits
        kv_connector_output = model_runner_output.kv_connector_output
        cudagraph_stats = model_runner_output.cudagraph_stats

        # ElasticKV BASE exposure.  At world_size > 1 the attention workers
        # counted in their own processes and handed the step deltas to this
        # output; record them here, in the process whose module-global
        # _quality_exposure_cumulative_stats
        # _observe_run_summary_queue_state drains and logs.  world_size == 1
        # never sets the field, so this cannot double count, and each DP
        # replica keeps its own counters because each has its own EngineCore.
        elastic_base_exposure = model_runner_output.elastic_base_exposure
        if elastic_base_exposure is not None:
            record_quality_exposure_step(
                global_base_visible_pairs_this_step=elastic_base_exposure[0],
                global_total_visible_pairs_this_step=elastic_base_exposure[1],
            )

        # execute_model() has returned on every worker, so any sparse restore
        # remaps carried by this output are now installed in worker execution
        # state and their COW source pages can be reused safely.
        if scheduler_output.elastic_block_table_remaps:
            self.kv_cache_manager.acknowledge_elastic_block_table_remaps(
                scheduler_output.elastic_block_table_remaps
            )

        perf_stats: PerfStats | None = None
        if self.perf_metrics and self.perf_metrics.is_enabled():
            perf_stats = self.perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)

        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        spec_decoding_stats: SpecDecodingStats | None = None
        kv_connector_stats: KVConnectorStats | None = (
            kv_connector_output.kv_connector_stats if kv_connector_output else None
        )
        if kv_connector_stats and self.connector:
            kv_stats = self.connector.get_kv_connector_stats()
            if kv_stats:
                kv_connector_stats = kv_connector_stats.aggregate(kv_stats)

        failed_kv_load_req_ids = None
        if kv_connector_output and kv_connector_output.invalid_block_ids:
            # These blocks contain externally computed tokens that failed to
            # load. Identify affected requests and adjust their computed token
            # count to trigger recomputation of the invalid blocks.
            failed_kv_load_req_ids = self._handle_invalid_blocks(
                kv_connector_output.invalid_block_ids
            )

        # NOTE(woosuk): As len(num_scheduled_tokens) can be up to 1K or more,
        # the below loop can be a performance bottleneck. We should do our best
        # to avoid expensive operations inside the loop.
        stopped_running_reqs: set[Request] = set()
        stopped_preempted_reqs: set[Request] = set()
        for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
            assert num_tokens_scheduled > 0
            if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
                # skip failed or rescheduled requests from KV load failure
                continue
            request = self.requests.get(req_id)
            if request is None:
                # The request is already finished. This can happen if the
                # request is aborted while the model is executing it (e.g.,
                # in pipeline parallelism).
                continue

            req_index = model_runner_output.req_id_to_index[req_id]
            generated_token_ids = (
                sampled_token_ids[req_index] if sampled_token_ids else []
            )

            scheduled_spec_token_ids = (
                scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            )
            if scheduled_spec_token_ids:
                num_draft_tokens = len(scheduled_spec_token_ids)
                num_accepted = len(generated_token_ids) - 1
                num_rejected = num_draft_tokens - num_accepted
                # num_computed_tokens represents the number of tokens
                # processed in the current step, considering scheduled
                # tokens and rejections. If some tokens are rejected,
                # num_computed_tokens is decreased by the number of rejected
                # tokens.
                if request.num_computed_tokens > 0:
                    request.num_computed_tokens -= num_rejected
                # If async scheduling, num_output_placeholders also includes
                # the scheduled spec tokens count and so is similarly adjusted.
                if request.num_output_placeholders > 0:
                    request.num_output_placeholders -= num_rejected
                spec_decoding_stats = self.make_spec_decoding_stats(
                    spec_decoding_stats,
                    num_draft_tokens=num_draft_tokens,
                    num_accepted_tokens=num_accepted,
                    num_invalid_spec_tokens=scheduler_output.num_invalid_spec_tokens,
                    request_id=req_id,
                )

            stopped = False
            new_logprobs = None
            new_token_ids = generated_token_ids
            pooler_output = pooler_outputs[req_index] if pooler_outputs else None
            kv_transfer_params = None
            status_before_stop = request.status

            # Check for stop and update request status.
            if new_token_ids:
                new_token_ids, stopped = self._update_request_with_output(
                    request, new_token_ids
                )
            elif request.pooling_params and pooler_output is not None:
                # Pooling stops as soon as there is output.
                request.status = RequestStatus.FINISHED_STOPPED
                stopped = True

            routed_experts = None
            finish_reason = None
            if stopped:
                routed_experts = self._get_routed_experts(request)

                # Capture finish_reason BEFORE _handle_stopped_request, which may
                # reset the status to WAITING for streaming requests that continue.
                finish_reason = request.get_finished_reason()
                finished = self._handle_stopped_request(request)
                if finished:
                    kv_transfer_params = self._free_request(request)

                if status_before_stop == RequestStatus.RUNNING:
                    stopped_running_reqs.add(request)
                else:
                    stopped_preempted_reqs.add(request)

            # Extract sample logprobs if needed.
            if (
                request.sampling_params is not None
                and request.sampling_params.logprobs is not None
                and logprobs
            ):
                new_logprobs = logprobs.slice_request(req_index, len(new_token_ids))

            if new_token_ids and self.structured_output_manager.should_advance(request):
                struct_output_request = request.structured_output_request
                assert struct_output_request is not None
                assert struct_output_request.grammar is not None
                ok = struct_output_request.grammar.accept_tokens(req_id, new_token_ids)
                if not ok:
                    logger.warning(
                        "Unexpected: grammar rejected tokens %s for request %s.",
                        new_token_ids,
                        req_id,
                    )

            if num_nans_in_logits is not None and req_id in num_nans_in_logits:
                request.num_nans_in_logits = num_nans_in_logits[req_id]

            # Get prompt logprobs for this request.
            prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
            if (
                new_token_ids
                or pooler_output is not None
                or kv_transfer_params
                or stopped
            ):
                # Add EngineCoreOutput for this Request.
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=req_id,
                        new_token_ids=new_token_ids,
                        finish_reason=finish_reason,
                        new_logprobs=new_logprobs,
                        new_prompt_logprobs_tensors=prompt_logprobs_tensors,
                        pooling_output=pooler_output,
                        stop_reason=request.stop_reason,
                        events=request.take_events(),
                        kv_transfer_params=kv_transfer_params,
                        trace_headers=request.trace_headers,
                        num_cached_tokens=request.num_cached_tokens,
                        routed_experts=routed_experts,
                        num_nans_in_logits=request.num_nans_in_logits,
                    )
                )
            else:
                # Invariant: EngineCore returns no partial prefill outputs.
                assert not prompt_logprobs_tensors

        # Remove the stopped requests from the running and waiting queues.
        if stopped_running_reqs:
            self.running = remove_all(self.running, stopped_running_reqs)
        if stopped_preempted_reqs:
            # This is a rare case and unlikely to impact performance.
            self.waiting.remove_requests(stopped_preempted_reqs)

        if failed_kv_load_req_ids and not self.recompute_kv_load_failures:
            requests = [self.requests[req_id] for req_id in failed_kv_load_req_ids]
            self.finish_requests(failed_kv_load_req_ids, RequestStatus.FINISHED_ERROR)
            for request in requests:
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=request.request_id,
                        new_token_ids=[],
                        finish_reason=request.get_finished_reason(),
                        events=request.take_events(),
                        trace_headers=request.trace_headers,
                        num_cached_tokens=request.num_cached_tokens,
                    )
                )

        # KV Connector: update state for finished KV Transfers.
        if kv_connector_output:
            kv_xfer_finished_t0 = (
                time.perf_counter() if self._hotpath_timing_debug else None
            )
            self._update_from_kv_xfer_finished(kv_connector_output)
            if kv_xfer_finished_t0 is not None:
                self._record_hotpath_total_time_only(
                    "scheduler_update_from_output_kv_xfer_finished",
                    time.perf_counter() - kv_xfer_finished_t0,
                )

        # collect KV cache events from KV cache manager
        events = self.kv_cache_manager.take_events()

        # collect KV cache events from connector
        if self.connector is not None:
            connector_events = self.connector.take_events()
            if connector_events:
                if events is None:
                    events = list(connector_events)
                else:
                    events.extend(connector_events)

        # publish collected KV cache events
        if events:
            batch = KVEventBatch(ts=time.time(), events=events)
            self.kv_event_publisher.publish(batch)

        # Create EngineCoreOutputs for all clients that have requests with
        # outputs in this step.
        engine_core_outputs = {
            client_index: EngineCoreOutputs(outputs=outs)
            for client_index, outs in outputs.items()
        }

        finished_req_ids = self.finished_req_ids_dict
        if finished_req_ids:
            # Include ids of requests that finished since last outputs
            # were sent.
            for client_index, finished_set in finished_req_ids.items():
                # Set finished request set in EngineCoreOutputs for this client.
                if (eco := engine_core_outputs.get(client_index)) is not None:
                    eco.finished_requests = finished_set
                else:
                    engine_core_outputs[client_index] = EngineCoreOutputs(
                        finished_requests=finished_set
                    )
            finished_req_ids.clear()
        self._observe_run_summary_queue_state()

        if (
            stats := self.make_stats(
                spec_decoding_stats, kv_connector_stats, cudagraph_stats, perf_stats
            )
        ) is not None:
            # Return stats to only one of the front-ends.
            if (eco := next(iter(engine_core_outputs.values()), None)) is None:
                # We must return the stats even if there are no request
                # outputs this step.
                engine_core_outputs[0] = eco = EngineCoreOutputs()
            eco.scheduler_stats = stats

        if (
            workload_telemetry := self.make_workload_telemetry_snapshot()
        ) is not None:
            # Return telemetry to only one of the front-ends, matching stats.
            telemetry_client_index = next(iter(engine_core_outputs), 0)
            if (eco := engine_core_outputs.get(telemetry_client_index)) is None:
                eco = EngineCoreOutputs()
                engine_core_outputs[telemetry_client_index] = eco
            telemetry_output_cls = self._workload_telemetry_output_cls
            assert telemetry_output_cls is not None
            telemetry_output = telemetry_output_cls(
                engine_index=eco.engine_index,
                outputs=eco.outputs,
                scheduler_stats=eco.scheduler_stats,
                timestamp=eco.timestamp,
                utility_output=eco.utility_output,
                finished_requests=eco.finished_requests,
                wave_complete=eco.wave_complete,
                start_wave=eco.start_wave,
                workload_telemetry=workload_telemetry,
            )
            engine_core_outputs[telemetry_client_index] = telemetry_output

        if update_t0 is not None:
            self._record_hotpath_time(
                "scheduler_update_from_output",
                time.perf_counter() - update_t0,
            )
        return engine_core_outputs

    def _handle_stopped_request(self, request: Request) -> bool:
        """Return True if finished (can be False for resumable requests)."""
        if not request.resumable:
            return True

        if request.streaming_queue:
            update = request.streaming_queue.popleft()
            if update is None:
                # Streaming request finished.
                return True
            self._update_request_as_session(request, update)
        else:
            request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
            self.num_waiting_for_streaming_input += 1

        self.waiting.add_request(request)
        return False

    def _get_routed_experts(self, request: Request) -> np.ndarray | None:
        if not self.vllm_config.model_config.enable_return_routed_experts:
            return None

        kv_blocks = self.kv_cache_manager.get_blocks(request.request_id)
        block_ids = kv_blocks.get_block_ids()[0]
        num_tokens = request.num_tokens - 1

        # compute slot mapping
        block_ids_array = np.array(block_ids, dtype=np.int32)
        num_blocks = len(block_ids)
        block_size = self.block_size

        # generate block offsets
        block_offsets = np.arange(0, block_size)

        # compute slot mapping: slot = block_id * block_size + offset
        slot_mapping = (
            block_offsets.reshape((1, block_size))
            + block_ids_array.reshape((num_blocks, 1)) * block_size
        ).flatten()[:num_tokens]

        return self.routed_experts_reader.get_routed_experts(indices=slot_mapping)

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int]
    ) -> tuple[list[int], bool]:
        # Append generated tokens and check for stop. Note that if
        # a request is still being prefilled, we expect the model runner
        # to return empty token ids for the request.
        stopped = False
        for num_new, output_token_id in enumerate(new_token_ids, 1):
            request.append_output_token_ids(output_token_id)

            # Check for stop and update request state.
            # This must be called before we make the EngineCoreOutput.
            stopped = check_stop(request, self.max_model_len)
            if stopped:
                del new_token_ids[num_new:]  # Trim new tokens if needed.
                break
        return new_token_ids, stopped

    def _free_encoder_inputs(self, request: Request) -> None:
        cached_encoder_input_ids = self.encoder_cache_manager.get_cached_input_ids(
            request
        )
        # OPTIMIZATION: Avoid list(set) if the set is empty.
        if not cached_encoder_input_ids:
            return

        # Here, we use list(set) to avoid modifying the set while iterating
        # over it.
        for input_id in list(cached_encoder_input_ids):
            mm_feature = request.mm_features[input_id]
            start_pos = mm_feature.mm_position.offset
            num_tokens = mm_feature.mm_position.length
            if self.is_encoder_decoder and request.num_computed_tokens > 0:
                # With Whisper, as soon as we've generated a single token,
                # we know we're done with the encoder input. Cross Attention
                # KVs have been calculated and cached already.
                self.encoder_cache_manager.free_encoder_input(request, input_id)
            elif start_pos + num_tokens <= request.num_computed_tokens:
                # The encoder output is already processed and stored
                # in the decoder's KV cache.
                self.encoder_cache_manager.free_encoder_input(request, input_id)

    def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            # Add newly generated spec token ids to the request.
            if self.structured_output_manager.should_advance(request):
                metadata = request.structured_output_request
                spec_token_ids = metadata.grammar.validate_tokens(spec_token_ids)  # type: ignore[union-attr]
            request.spec_token_ids = spec_token_ids

    def update_draft_token_ids_in_output(
        self, draft_token_ids: DraftTokenIds, scheduler_output: SchedulerOutput
    ) -> None:
        num_invalid_spec_tokens: dict[str, int] = {}

        sched_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            placeholder_spec_tokens = sched_spec_tokens.get(req_id)
            if not placeholder_spec_tokens:
                continue

            orig_num_spec_tokens = len(placeholder_spec_tokens)
            # Trim drafts to scheduled number of spec tokens
            # (needed for chunked prefill case for example).
            del spec_token_ids[orig_num_spec_tokens:]
            # Filter out spec tokens which do not adhere to the grammar.
            if self.structured_output_manager.should_advance(request):
                metadata = request.structured_output_request
                assert metadata is not None and metadata.grammar is not None
                spec_token_ids = metadata.grammar.validate_tokens(spec_token_ids)
            # Pad to original number of spec tokens.
            num_invalid_tokens = orig_num_spec_tokens - len(spec_token_ids)
            if num_invalid_tokens:
                spec_token_ids.extend([-1] * num_invalid_tokens)
                num_invalid_spec_tokens[req_id] = num_invalid_tokens

            sched_spec_tokens[req_id] = spec_token_ids

        scheduler_output.num_invalid_spec_tokens = num_invalid_spec_tokens

    def get_request_counts(self) -> tuple[int, int]:
        """Returns (num_running_reqs, num_waiting_reqs)."""
        return len(self.running), len(self.waiting)

    def add_request(self, request: Request) -> None:
        existing = self.requests.get(request.request_id)
        if existing is not None:
            update = StreamingUpdate.from_request(request)
            if existing.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
                assert existing.streaming_queue is not None, "duplicate request id"
                # Queue next input chunk (or finished sentinel).
                existing.streaming_queue.append(update)
            elif update is not None:
                # Commence next input chunk.
                self._update_request_as_session(existing, update)
            else:
                # Streaming-input session finished.
                self.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        else:
            if request.resumable:
                request.streaming_queue = deque()
            self.waiting.add_request(request)
            self.requests[request.request_id] = request
            if self._per_request_exposure is not None:
                self._per_request_exposure.start(request.request_id)
            self._mark_run_summary_busy()
            if self.log_stats:
                request.record_event(EngineCoreEventType.QUEUED)

    def finish_requests(
        self, request_ids: str | Iterable[str], finished_status: RequestStatus
    ) -> None:
        """Handles the finish signal from outside the scheduler.

        For example, the API server can abort a request when the client
        disconnects.
        """
        assert RequestStatus.is_finished(finished_status)
        if isinstance(request_ids, str):
            request_ids = (request_ids,)
        else:
            request_ids = set(request_ids)

        running_requests_to_remove = set()
        waiting_requests_to_remove = []
        valid_requests = []

        # First pass: collect requests to remove from queues
        for req_id in request_ids:
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # Invalid request ID.
                continue

            valid_requests.append(request)
            if request.status == RequestStatus.RUNNING:
                running_requests_to_remove.add(request)
            else:
                if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                    self.num_waiting_for_streaming_input -= 1
                waiting_requests_to_remove.append(request)

        # Remove all requests from queues at once for better efficiency
        if running_requests_to_remove:
            self.running = remove_all(self.running, running_requests_to_remove)
        if waiting_requests_to_remove:
            self.waiting.remove_requests(waiting_requests_to_remove)

        # Second pass: set status and free requests
        for request in valid_requests:
            request.status = finished_status
            self._free_request(request)
        self._observe_run_summary_queue_state()

    def _free_request(self, request: Request) -> dict[str, Any] | None:
        assert request.is_finished()

        delay_free_blocks, kv_xfer_params = self._connector_finished(request)
        self.encoder_cache_manager.free(request)
        request_id = request.request_id
        self.finished_req_ids.add(request_id)
        if self.finished_req_ids_dict is not None:
            self.finished_req_ids_dict[request.client_index].add(request_id)

        if not delay_free_blocks:
            self._free_blocks(request)

        if self._per_request_exposure is not None:
            self._per_request_exposure.finish(request_id, request.status.name)
        return kv_xfer_params

    def _free_blocks(self, request: Request):
        assert request.is_finished()
        self.kv_cache_manager.free(request)
        del self.requests[request.request_id]

    def get_num_unfinished_requests(self) -> int:
        num_waiting = len(self.waiting) - self.num_waiting_for_streaming_input
        return num_waiting + len(self.running)

    def has_finished_requests(self) -> bool:
        return len(self.finished_req_ids) > 0

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Reset the KV prefix cache.

        If reset_running_requests is True, all the running requests will be
        preempted and moved to the waiting queue.
        Otherwise, this method will only reset the KV prefix cache when there
        is no running requests taking KV cache.
        """
        if reset_running_requests:
            # For logging.
            timestamp = time.monotonic()
            # Invalidate all the current running requests KV's by pushing them to
            # the waiting queue. In this case, we can reduce the ref count of all
            # the kv blocks to 0 and thus we can make sure the reset is successful.
            # Preempt in reverse order so the requests will be added back to the
            # running queue in FIFO order.
            while self.running:
                request = self.running.pop()
                self._preempt_request(request, timestamp)
                # NOTE(zhuohan): For async scheduling, we need to discard the latest
                # output token on the fly to avoid a redundant repetitive output token.
                request.num_output_placeholders = 0
                request.discard_latest_async_tokens = True

            # Clear scheduled request ids cache. Since we are forcing preemption
            # + resumption in the same step, we must act as if these requests were
            # not scheduled in the prior step. They will be flushed from the
            # persistent batch in the model runner.
            self.prev_step_scheduled_req_ids.clear()

        reset_successful = self.kv_cache_manager.reset_prefix_cache()
        if reset_running_requests and not reset_successful:
            raise RuntimeError(
                "Failed to reset KV cache even when all the running requests are "
                "preempted and moved to the waiting queue. This is likely due to "
                "the presence of running requests waiting for remote KV transfer, "
                "which is not supported yet."
            )

        if reset_connector:
            reset_successful = self.reset_connector_cache() and reset_successful

        return reset_successful

    def reset_connector_cache(self) -> bool:
        if self.connector is None:
            logger.warning("reset_connector called but no KV connector is configured.")
            return False

        if self.connector.reset_cache() is False:
            return False

        if self.log_stats:
            assert self.connector_prefix_cache_stats is not None
            self.connector_prefix_cache_stats.reset = True

        return True

    def make_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None = None,
        kv_connector_stats: KVConnectorStats | None = None,
        cudagraph_stats: CUDAGraphStat | None = None,
        perf_stats: PerfStats | None = None,
    ) -> SchedulerStats | None:
        if not self.log_stats:
            return None
        prefix_cache_stats = self.kv_cache_manager.make_prefix_cache_stats()
        assert prefix_cache_stats is not None
        connector_prefix_cache_stats = self._make_connector_prefix_cache_stats()
        eviction_events = (
            self.kv_metrics_collector.drain_events()
            if self.kv_metrics_collector is not None
            else []
        )
        spec_stats = spec_decoding_stats
        connector_stats_payload = (
            kv_connector_stats.data if kv_connector_stats else None
        )
        return SchedulerStats(
            num_running_reqs=len(self.running),
            num_waiting_reqs=len(self.waiting),
            kv_cache_usage=self.kv_cache_manager.usage,
            prefix_cache_stats=prefix_cache_stats,
            connector_prefix_cache_stats=connector_prefix_cache_stats,
            kv_cache_eviction_events=eviction_events,
            spec_decoding_stats=spec_stats,
            kv_connector_stats=connector_stats_payload,
            cudagraph_stats=cudagraph_stats,
            perf_stats=perf_stats,
            native_preempt_count=self._native_preempt_count,
            unique_preempted_requests=len(self._native_preempted_request_ids),
            steps_with_native_preempt=self._steps_with_native_preempt,
            elastic_preempt_avoided_count=self._elastic_preempt_avoided_count,
            free_demotion_before_preempt_success_count=self._free_demotion_before_preempt_success_count,
            exact_ready_requests_scheduled=self._exact_ready_requests_scheduled,
            base_ready_requests_detected=self._base_ready_requests_detected,
            base_ready_requests_scheduled=self._base_ready_requests_scheduled,
            base_ready_pairs_executed=self._base_ready_pairs_executed,
            base_ready_blocks_executed=self._base_ready_blocks_executed,
            free_demotion_successes=self.kv_cache_manager.free_demotion_successes,
            free_demoted_pairs=self.kv_cache_manager.free_demoted_pairs,
            free_demoted_blocks=self.kv_cache_manager.free_demoted_blocks,
            allocate_slots_failures_total=self.kv_cache_manager.allocate_slots_failures_total,
            restore_candidates_checked=self.kv_cache_manager.restore_candidates_checked,
            restore_intents_emitted=self.kv_cache_manager.restore_intents_emitted,
            restore_load_tasks_submitted=self.kv_cache_manager.restore_load_tasks_submitted,
            restore_load_tasks_completed=self.kv_cache_manager.restore_load_tasks_completed,
            restore_load_tasks_failed=self.kv_cache_manager.restore_load_tasks_failed,
            restore_success_pairs=self.kv_cache_manager.restore_success_pairs,
            restore_failed_pairs=self.kv_cache_manager.restore_failed_pairs,
            restore_cow_swaps=self.kv_cache_manager.restore_cow_swaps,
            restore_old_base_blocks_freed=self.kv_cache_manager.restore_old_base_blocks_freed,
            restore_skipped_cpu_not_native_full=self.kv_cache_manager.restore_skipped_cpu_not_native_full,
            restore_skipped_no_gpu_blocks=self.kv_cache_manager.restore_skipped_no_gpu_blocks,
            shortage_estimator_total_time_ms=self._shortage_estimator_total_time_ms,
        )

    def make_workload_telemetry_snapshot(
        self,
    ) -> tuple[int, int, int, int, int] | None:
        if not self._workload_telemetry_enabled:
            return None
        resident_counts = (
            self.kv_cache_manager.get_workload_telemetry_resident_pair_counts()
        )
        assert resident_counts is not None
        return (
            len(self.running),
            len(self.waiting),
            resident_counts[0],
            resident_counts[1],
            self.kv_cache_manager.get_num_free_blocks(),
        )

    def make_spec_decoding_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_invalid_spec_tokens: dict[str, int] | None,
        request_id: str,
    ) -> SpecDecodingStats | None:
        if not self.log_stats or not num_draft_tokens:
            return None
        if spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens)
        if num_invalid_spec_tokens:
            num_draft_tokens -= num_invalid_spec_tokens.get(request_id, 0)
        spec_decoding_stats.observe_draft(
            num_draft_tokens=num_draft_tokens, num_accepted_tokens=num_accepted_tokens
        )
        return spec_decoding_stats

    def shutdown(self) -> None:
        if self._per_request_exposure is not None:
            self._per_request_exposure.close()
        runtime_profile = getattr(self, "_runtime_overhead_profile", None)
        if runtime_profile is not None:
            runtime_profile.native_preemptions = self._native_preempt_count
            summary = runtime_profile.claim_summary(
                source="engine_core",
                tensor_parallel_size=self.parallel_config.tensor_parallel_size,
            )
            if summary is not None:
                logger.info("%s", summary)
        if self.kv_event_publisher:
            self.kv_event_publisher.shutdown()
        if self.connector is not None:
            self.connector.shutdown()

    ########################################################################
    # KV Connector Related Methods
    ########################################################################

    def _update_connector_prefix_cache_stats(self, request: Request) -> None:
        if self.connector_prefix_cache_stats is None:
            return

        self.connector_prefix_cache_stats.record(
            num_tokens=request.num_tokens,
            num_hits=request.num_external_computed_tokens,
            preempted=request.num_preemptions > 0,
        )

    def _make_connector_prefix_cache_stats(self) -> PrefixCacheStats | None:
        if self.connector_prefix_cache_stats is None:
            return None
        stats = self.connector_prefix_cache_stats
        self.connector_prefix_cache_stats = PrefixCacheStats()
        return stats

    def get_kv_connector(self) -> KVConnectorBase_V1 | None:
        return self.connector

    def _connector_finished(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Invoke the KV connector request_finished() method if applicable.

        Returns optional kv transfer parameters to be included with the
        request outputs.
        """
        if self.connector is None:
            return False, None

        # Free any out-of-window prefix blocks before we hand the block table to
        # the connector.
        self.kv_cache_manager.remove_skipped_blocks(
            request_id=request.request_id,
            total_computed_tokens=request.num_tokens,
        )

        block_ids = self.kv_cache_manager.get_block_ids(request.request_id)

        if not isinstance(self.connector, SupportsHMA):
            # NOTE(Kuntai): We should deprecate this code path after we enforce
            # all connectors to support HMA.
            # Hybrid memory allocator should be already turned off for this
            # code path, but let's double-check here.
            assert len(self.kv_cache_config.kv_cache_groups) == 1
            return self.connector.request_finished(request, block_ids[0])

        return self.connector.request_finished_all_groups(request, block_ids)

    def _update_waiting_for_remote_kv(self, request: Request) -> bool:
        """
        KV Connector: check if the request_id is finished_recving.

        The finished_recving_kv_req_ids list is populated
        on the previous steps()'s update_from_output based
        on the worker side connector.

        When the kv transfer is ready, we cache the blocks
        and the request state will be moved back to WAITING from
        WAITING_FOR_REMOTE_KV.
        """
        assert self.connector is not None
        if request.request_id not in self.finished_recving_kv_req_ids:
            return False

        if request.request_id in self.failed_recving_kv_req_ids:
            # Request had KV load failures; num_computed_tokens was already
            # updated in _update_requests_with_invalid_blocks
            if request.num_computed_tokens:
                # Cache any valid computed tokens.
                self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
            else:
                # No valid computed tokens, release allocated blocks.
                # There may be a local cache hit on retry.
                self.kv_cache_manager.free(request)

            self.failed_recving_kv_req_ids.remove(request.request_id)
        else:
            # Now that the blocks are ready, actually cache them.
            (block_ids,) = self.kv_cache_manager.get_block_ids(request.request_id)
            num_computed_tokens = len(block_ids) * self.block_size
            # Handle the case where num request tokens less than one block.
            num_computed_tokens = min(num_computed_tokens, request.num_tokens)
            if num_computed_tokens == request.num_tokens:
                num_computed_tokens -= 1
            # This will cache the blocks iff caching is enabled.
            self.kv_cache_manager.cache_blocks(request, num_computed_tokens)

            # Update the request state for scheduling.
            request.num_computed_tokens = num_computed_tokens

        # Return that we are ready.
        self.finished_recving_kv_req_ids.remove(request.request_id)
        return True

    def _update_from_kv_xfer_finished(self, kv_connector_output: KVConnectorOutput):
        """
        KV Connector: update the scheduler state based on the output.

        The Worker side connectors add finished_recving and
        finished_sending reqs to the output.
        * if finished_sending: free the blocks
        # if finished_recving: add to state so we can
            schedule the request during the next step.
        """

        if kv_connector_output.elastic_restore_debug_snapshot:
            self.kv_cache_manager.observe_restore_worker_debug_snapshot(
                kv_connector_output.elastic_restore_debug_snapshot
            )

        if kv_connector_output.elastic_transition_completed_events:
            self.kv_cache_manager.apply_elastic_transition_events(
                kv_connector_output.elastic_transition_completed_events
            )

        if kv_connector_output.elastic_backup_events:
            elastic_backup_apply_t0 = (
                time.perf_counter() if self._hotpath_timing_debug else None
            )
            self.kv_cache_manager.apply_elastic_cpu_backup_events(
                kv_connector_output.elastic_backup_events
            )
            if elastic_backup_apply_t0 is not None:
                self._record_hotpath_total_time_only(
                    "scheduler_update_from_output_elastic_backup_apply",
                    time.perf_counter() - elastic_backup_apply_t0,
                )

        if kv_connector_output.elastic_restore_completed_events:
            restore_pairs_completed_before = (
                self.kv_cache_manager.restore_success_pairs
            )
            restore_pairs_failed_before = self.kv_cache_manager.restore_failed_pairs
            restore_pairs_missing_backing_before = (
                self.kv_cache_manager.restore_missing_backing
            )
            restore_pairs_dropped_invalid_before = (
                self.kv_cache_manager.restore_events_dropped_invalid
            )
            # OffloadingConnector can delay the scheduler-side KV free while an
            # async store finishes. The worker has already consumed
            # finished_req_ids and removed its request state by then, so a late
            # successful restore must not commit a new canonical mapping or
            # publish a remap for that request. Treat it as a cancelled restore:
            # apply_elastic_restore_events releases the unpublished targets and
            # leaves the old BASE mapping owned by the normal delayed-free path.
            restore_completed_events = [
                replace(
                    event,
                    success=False,
                    error_message="request_finished_before_restore_completion",
                )
                if event.success
                and (request := self.requests.get(event.request_id)) is not None
                and request.is_finished()
                else event
                for event in kv_connector_output.elastic_restore_completed_events
            ]
            block_table_remaps = self.kv_cache_manager.apply_elastic_restore_events(
                restore_completed_events
            )
            if block_table_remaps:
                if not hasattr(self, "_pending_elastic_block_table_remaps"):
                    self._pending_elastic_block_table_remaps = []
                self._pending_elastic_block_table_remaps.extend(block_table_remaps)
            self._run_summary_restore_pairs_completed_sum += max(
                0,
                self.kv_cache_manager.restore_success_pairs
                - restore_pairs_completed_before,
            )
            self._run_summary_restore_pairs_missing_backing_sum += max(
                0,
                self.kv_cache_manager.restore_missing_backing
                - restore_pairs_missing_backing_before,
            )
            self._run_summary_restore_pairs_failed_sum += max(
                0,
                self.kv_cache_manager.restore_failed_pairs
                - restore_pairs_failed_before,
            ) + max(
                0,
                self.kv_cache_manager.restore_events_dropped_invalid
                - restore_pairs_dropped_invalid_before,
            )

        if self.connector is not None:
            self.connector.update_connector_output(kv_connector_output)

        # KV Connector:: update recv and send status from last step.
        for req_id in kv_connector_output.finished_recving or ():
            logger.debug("Finished recving KV transfer for request %s", req_id)
            self.finished_recving_kv_req_ids.add(req_id)
        for req_id in kv_connector_output.finished_sending or ():
            logger.debug("Finished sending KV transfer for request %s", req_id)
            assert req_id in self.requests
            self._free_blocks(self.requests[req_id])

    def _update_requests_with_invalid_blocks(
        self,
        requests: Iterable[Request],
        invalid_block_ids: set[int],
        evict_blocks: bool = True,
    ) -> tuple[set[str], int, set[int]]:
        """
        Identify and update requests affected by invalid KV cache blocks.

        This method scans the given requests, detects those with invalid blocks
        and adjusts their `num_computed_tokens` to the longest valid prefix.
        For observability, it also accumulates the total number of tokens that
        will need to be recomputed across all affected requests.

        Args:
            requests: The set of requests to scan for invalid blocks.
            invalid_block_ids: IDs of invalid blocks.
            evict_blocks: Whether to collect blocks for eviction (False for
                async requests which aren't cached yet).

        Returns:
            tuple:
                - affected_req_ids (set[str]): IDs of requests impacted by
                invalid blocks.
                - total_affected_tokens (int): Total number of tokens that must
                be recomputed across all affected requests.
                - blocks_to_evict (set[int]): Block IDs to evict from cache,
                including invalid blocks and downstream dependent blocks.
        """
        affected_req_ids: set[str] = set()
        total_affected_tokens = 0
        blocks_to_evict: set[int] = set()
        # If a block is invalid and shared by multiple requests in the batch,
        # these requests must be rescheduled, but only the first will recompute
        # it. This set tracks blocks already marked for recomputation.
        marked_invalid_block_ids: set[int] = set()
        for request in requests:
            is_affected = False
            marked_invalid_block = False
            req_id = request.request_id
            # TODO (davidb): add support for hybrid memory allocator
            (req_block_ids,) = self.kv_cache_manager.get_block_ids(req_id)
            # We iterate only over blocks that may contain externally computed
            # tokens
            if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                # Async loading. If num_computed_tokens is set it implies we
                # already processed some block failures for it in a prior step
                req_num_computed_tokens = (
                    request.num_computed_tokens
                    if req_id in self.failed_recving_kv_req_ids
                    else len(req_block_ids) * self.block_size
                )
            else:
                # Sync loading. num_computed_tokens includes new tokens
                req_num_computed_tokens = request.num_cached_tokens

            req_num_computed_blocks = (
                req_num_computed_tokens + self.block_size - 1
            ) // self.block_size
            for idx, block_id in zip(range(req_num_computed_blocks), req_block_ids):
                if block_id not in invalid_block_ids:
                    continue

                is_affected = True

                if block_id in marked_invalid_block_ids:
                    # This invalid block is shared with a previous request
                    # and was already marked for recomputation.
                    # This means this request can still consider this block
                    # as computed when rescheduled.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    continue

                marked_invalid_block_ids.add(block_id)

                if marked_invalid_block:
                    # This request has already marked an invalid block for
                    # recomputation and updated its num_computed_tokens.
                    continue

                marked_invalid_block = True
                # Truncate the computed tokens at the first failed block
                request.num_computed_tokens = idx * self.block_size
                num_affected_tokens = (
                    req_num_computed_tokens - request.num_computed_tokens
                )
                total_affected_tokens += num_affected_tokens
                request.num_external_computed_tokens -= num_affected_tokens
                # collect invalid block and all downstream dependent blocks
                if evict_blocks:
                    blocks_to_evict.update(req_block_ids[idx:])

            if is_affected:
                if not marked_invalid_block:
                    # All invalid blocks of this request are shared with
                    # previous requests and will be recomputed by them.
                    # Revert to considering only cached tokens as computed.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    total_affected_tokens += (
                        request.num_computed_tokens - request.num_cached_tokens
                    )
                    request.num_computed_tokens = request.num_cached_tokens

                affected_req_ids.add(request.request_id)

        return affected_req_ids, total_affected_tokens, blocks_to_evict

    def _handle_invalid_blocks(self, invalid_block_ids: set[int]) -> set[str]:
        """
        Handle requests affected by invalid KV cache blocks.

        Returns:
            Set of affected request IDs to skip in update_from_output main loop.
        """
        should_fail = not self.recompute_kv_load_failures

        # handle async KV loads (not cached yet, evict_blocks=False)
        async_load_reqs = (
            req
            for req in self.waiting
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        )
        async_failed_req_ids, num_failed_tokens, _ = (
            self._update_requests_with_invalid_blocks(
                async_load_reqs, invalid_block_ids, evict_blocks=False
            )
        )

        total_failed_requests = len(async_failed_req_ids)
        total_failed_tokens = num_failed_tokens

        # handle sync loads (may be cached, collect blocks for eviction)
        sync_failed_req_ids, num_failed_tokens, sync_blocks_to_evict = (
            self._update_requests_with_invalid_blocks(
                self.running, invalid_block_ids, evict_blocks=True
            )
        )

        total_failed_requests += len(sync_failed_req_ids)
        total_failed_tokens += num_failed_tokens

        if not total_failed_requests:
            return set()

        # evict invalid blocks and downstream dependent blocks from cache
        # only when not using recompute policy (where blocks will be recomputed
        # and reused by other requests sharing them)
        if sync_blocks_to_evict and not self.recompute_kv_load_failures:
            self.kv_cache_manager.evict_blocks(sync_blocks_to_evict)

        if should_fail:
            all_failed_req_ids = async_failed_req_ids | sync_failed_req_ids
            logger.error(
                "Failing %d request(s) due to KV load failure "
                "(failure_policy=fail, %d tokens affected). Request IDs: %s",
                total_failed_requests,
                total_failed_tokens,
                all_failed_req_ids,
            )
            return all_failed_req_ids

        logger.warning(
            "Recovered from KV load failure: "
            "%d request(s) rescheduled (%d tokens affected).",
            total_failed_requests,
            total_failed_tokens,
        )

        # Mark async requests with KV load failures for retry once loading completes
        self.failed_recving_kv_req_ids |= async_failed_req_ids
        # Return sync affected IDs to skip in update_from_output
        return sync_failed_req_ids
