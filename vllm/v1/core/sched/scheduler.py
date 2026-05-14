# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import os
import time
from collections import defaultdict, deque
from collections.abc import Iterable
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
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.metrics.perf import ModelMetrics, PerfStats
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm.v1.spec_decode.metrics import SpecDecodingStats
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.utils import record_function_or_nullcontext

logger = init_logger(__name__)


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
        self._attention_total_time_ms = 0.0
        self._attention_layer_calls = 0
        self._model_execution_total_time_ms = 0.0
        self._model_execution_calls = 0
        self._elastic_preempt_avoided_count = 0
        self._free_demotion_before_preempt_success_count = 0
        self._base_ready_requests_detected = 0
        self._base_ready_requests_scheduled = 0
        self._exact_ready_requests_scheduled = 0
        self._base_ready_pairs_executed = 0
        self._base_ready_blocks_executed = 0
        self._needs_elastic_decision_requests = 0
        self._unavailable_requests = 0
        self._incomplete_native_tail_blocks_executed = 0
        self._scheduler_steps = 0
        self._skipped_due_to_readiness = 0
        self._skipped_due_to_backend_guard = 0
        self._skipped_due_to_inflight = 0
        self._skipped_due_to_allocation_failure = 0
        self._running_requests_with_elastic_full = 0
        self._gpu_prepare_submitted_on_running_request = 0
        self._gpu_prepare_submitted_on_non_running_request = 0
        self._gpu_prepare_completion_on_running_request = 0
        self._gpu_prepare_completion_on_non_running_request = 0
        self._gpu_prepare_submitted_then_completed_after_request_left_running = 0
        self._gpu_prepare_submit_to_completion_steps_max = 0
        self._gpu_prepare_request_intents_emitted = 0
        self._gpu_prepare_pairs_submitted = 0
        self._gpu_prepare_pairs_per_request_sum = 0
        self._gpu_prepare_pairs_per_request_count = 0
        self._gpu_prepare_pairs_per_request_max = 0
        self._gpu_prepare_first_selected_request_scan_index_sum = 0
        self._gpu_prepare_first_selected_request_scan_index_count = 0
        self._gpu_prepare_first_selected_request_scan_index_max = 0
        self._gpu_prepare_skipped_scheduled_request = 0
        self._gpu_prepare_scan_stopped_at_scheduled_request = 0
        self._gpu_prepare_requests_after_scheduled_stop_not_scanned = 0
        self._gpu_prepare_skipped_not_running = 0
        self._gpu_prepare_skipped_finished_or_finishing = 0
        self._gpu_prepare_skipped_no_eligible_pairs = 0
        self._gpu_prepare_skipped_no_cpu_native_full = 0
        self._gpu_prepare_skipped_inflight = 0
        self._gpu_prepare_skipped_keep_full = 0
        self._gpu_prepare_skipped_pair_budget_full = 0
        self._gpu_prepare_skipped_unknown_reason = 0
        self._gpu_prepare_selected_request_queue_index_sum = 0
        self._gpu_prepare_selected_request_queue_index_count = 0
        self._gpu_prepare_selected_request_queue_index_min: int | None = None
        self._gpu_prepare_selected_request_queue_index_max = 0
        self._gpu_prepare_selected_requests_count = 0
        self._gpu_prepare_selected_requests_near_finish = 0
        self._gpu_prepare_selected_remaining_tokens_sum = 0
        self._gpu_prepare_selected_remaining_tokens_count = 0
        self._gpu_prepare_selected_num_output_tokens_sum = 0
        self._gpu_prepare_selected_max_tokens_sum = 0
        self._gpu_prepare_selected_request_eligible_pairs_sum = 0
        self._gpu_prepare_selected_request_eligible_pairs_count = 0
        self._gpu_prepare_scanned_request_eligible_pairs_sum = 0
        self._gpu_prepare_scanned_request_eligible_pairs_count = 0
        self._gpu_prepare_submitted_on_finished_request = 0
        self._gpu_prepare_submitted_on_finishing_request = 0
        self._gpu_prepare_submitted_remaining_tokens_sum = 0
        self._gpu_prepare_submitted_remaining_tokens_count = 0
        self._gpu_prepare_submitted_remaining_tokens_min: int | None = None
        self._gpu_prepare_submitted_num_output_tokens_sum = 0
        self._gpu_prepare_submitted_num_output_tokens_count = 0
        self._gpu_prepare_submitted_max_tokens_sum = 0
        self._gpu_prepare_submitted_max_tokens_count = 0
        self._gpu_prepare_submitted_finish_reason_present = 0
        self._gpu_prepare_scheduled_exclusion_set_size = 0
        self._gpu_prepare_candidate_running_set_size = 0
        self._gpu_prepare_unique_submitted_request_ids: set[str] = set()
        self._gpu_prepare_unique_completed_request_ids: set[str] = set()
        self._gpu_prepare_success_on_running_request = 0
        self._gpu_prepare_success_on_non_running_request = 0
        self._gpu_prepare_success_then_request_finished = 0
        self._gpu_prepare_success_then_pair_removed = 0
        self._gpu_prepare_success_then_cleanup_same_step = 0
        self._gpu_prepare_success_lifetime_steps_sum = 0
        self._gpu_prepare_success_lifetime_steps_count = 0
        self._gpu_prepare_cleanup_reason_finished = 0
        self._gpu_prepare_cleanup_reason_preempted = 0
        self._gpu_prepare_cleanup_reason_aborted = 0
        self._gpu_prepare_cleanup_reason_removed_unknown = 0
        self._gpu_prepare_submission_running_by_pair_id: dict[int, bool] = {}
        self._gpu_prepare_submission_step_by_pair_id: dict[int, int] = {}
        self._gpu_prepare_completion_step_by_pair_id: dict[int, int] = {}
        self._gpu_prepare_submitted_request_ids: set[str] = set()
        self._closed_loop_debug_enabled = (
            _elastic_closed_loop_debug_enabled_from_env()
        )
        self._closed_loop_debug_interval_sec = (
            _elastic_closed_loop_debug_interval_sec_from_env()
        )
        self._last_closed_loop_debug_log_at: float | None = None

        # Scheduling constraints.
        self.max_num_running_reqs = self.scheduler_config.max_num_seqs
        self.max_num_scheduled_tokens = self.scheduler_config.max_num_batched_tokens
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

        num_gpu_blocks = self.cache_config.num_gpu_blocks
        assert num_gpu_blocks is not None and num_gpu_blocks > 0
        self._elastic_prepare_start_watermark = 0.80
        self._elastic_prepare_high_watermark = 0.95
        self._elastic_demotable_inventory_target_blocks = max(
            32, int(num_gpu_blocks * 0.05)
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

    def _count_demotable_inventory_blocks(self) -> int:
        return sum(
            len(request_entry.demotable_pair_ids)
            for request_entry in self.kv_cache_manager.logical_block_state_table.requests.values()
        )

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

    def _classify_prepare_no_eligible_pairs_reason(self, request: Request) -> str:
        request_entry = self.kv_cache_manager.logical_block_state_table.get_request_entry(
            request.request_id
        )
        if request_entry is None:
            return "unknown"
        saw_keep_full = False
        saw_inflight = False
        saw_no_cpu_native_full = False
        saw_candidate_like_pair = False
        for pair_id in request_entry.pair_ids:
            pair = self.kv_cache_manager.logical_block_state_table.get_pair_by_id(pair_id)
            if pair is None:
                continue
            if not self.kv_cache_manager.logical_block_state_table._pair_is_complete(pair_id):
                continue
            if pair.representation != ElasticBlockRepresentation.NATIVE_FULL:
                continue
            if pair.pair_gpu_block_id1 is None or pair.pair_gpu_block_id2 is None:
                continue
            saw_candidate_like_pair = True
            if pair.keep_full:
                saw_keep_full = True
                continue
            if pair.in_flight:
                saw_inflight = True
                continue
            if pair.cpu_representation != ElasticBlockRepresentation.NATIVE_FULL:
                saw_no_cpu_native_full = True
                continue
            if pair.pair_cpu_block_id1 is None or pair.pair_cpu_block_id2 is None:
                saw_no_cpu_native_full = True
                continue
        if saw_keep_full:
            return "keep_full"
        if saw_inflight:
            return "inflight"
        if saw_no_cpu_native_full:
            return "no_cpu_native_full"
        if saw_candidate_like_pair:
            return "unknown"
        return "no_eligible_pairs"

    def _get_request_base_pair_ids(self, request_id: str) -> list[int]:
        request_entry = self.kv_cache_manager.logical_block_state_table.get_request_entry(
            request_id
        )
        if request_entry is None:
            return []
        pair_ids: list[int] = []
        for pair_id in request_entry.pair_ids:
            pair = self.kv_cache_manager.logical_block_state_table.get_pair_by_id(pair_id)
            if pair is None:
                continue
            if (
                self.kv_cache_manager.logical_block_state_table._pair_is_complete(pair_id)
                and pair.representation.name == "BASE"
            ):
                pair_ids.append(pair_id)
        return pair_ids

    def _count_incomplete_native_tail_blocks(self, request_id: str) -> int:
        request_entry = self.kv_cache_manager.logical_block_state_table.get_request_entry(
            request_id
        )
        if request_entry is None:
            return 0
        count = 0
        for pair_id in request_entry.pair_ids:
            if self.kv_cache_manager.logical_block_state_table._pair_is_complete(pair_id):
                continue
            pair = self.kv_cache_manager.logical_block_state_table.get_pair_by_id(pair_id)
            if pair is None or pair.representation != pair.representation.NATIVE_FULL:
                continue
            count += int(pair.pair_gpu_block_id1 is not None)
            count += int(pair.pair_gpu_block_id2 is not None)
        return count

    def _request_has_unsafe_inflight_transition(self, request_id: str) -> bool:
        request_entry = self.kv_cache_manager.logical_block_state_table.get_request_entry(
            request_id
        )
        if request_entry is None:
            return False
        for pair_id in request_entry.pair_ids:
            pair = self.kv_cache_manager.logical_block_state_table.get_pair_by_id(pair_id)
            if pair is None or not pair.in_flight:
                continue
            if not self.kv_cache_manager.logical_block_state_table._is_safe_cow_restore_in_flight(
                pair
            ):
                return True
        return False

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

    def _format_closed_loop_debug_summary(
        self,
        *,
        scheduled_requests_this_step: int,
        step_exact_ready_requests: int,
        step_base_ready_requests: int,
    ) -> str:
        logical_snapshot = (
            self.kv_cache_manager.logical_block_state_table.get_backup_debug_snapshot()
        )
        pairs_per_request_avg = (
            self._gpu_prepare_pairs_per_request_sum
            / self._gpu_prepare_pairs_per_request_count
            if self._gpu_prepare_pairs_per_request_count
            else 0.0
        )
        submitted_remaining_tokens_avg = (
            self._gpu_prepare_submitted_remaining_tokens_sum
            / self._gpu_prepare_submitted_remaining_tokens_count
            if self._gpu_prepare_submitted_remaining_tokens_count
            else 0.0
        )
        submitted_num_output_tokens_avg = (
            self._gpu_prepare_submitted_num_output_tokens_sum
            / self._gpu_prepare_submitted_num_output_tokens_count
            if self._gpu_prepare_submitted_num_output_tokens_count
            else 0.0
        )
        submitted_max_tokens_avg = (
            self._gpu_prepare_submitted_max_tokens_sum
            / self._gpu_prepare_submitted_max_tokens_count
            if self._gpu_prepare_submitted_max_tokens_count
            else 0.0
        )
        first_selected_request_scan_index_avg = (
            self._gpu_prepare_first_selected_request_scan_index_sum
            / self._gpu_prepare_first_selected_request_scan_index_count
            if self._gpu_prepare_first_selected_request_scan_index_count
            else 0.0
        )
        selected_request_queue_index_avg = (
            self._gpu_prepare_selected_request_queue_index_sum
            / self._gpu_prepare_selected_request_queue_index_count
            if self._gpu_prepare_selected_request_queue_index_count
            else 0.0
        )
        selected_remaining_tokens_avg = (
            self._gpu_prepare_selected_remaining_tokens_sum
            / self._gpu_prepare_selected_remaining_tokens_count
            if self._gpu_prepare_selected_remaining_tokens_count
            else 0.0
        )
        selected_request_eligible_pairs_avg = (
            self._gpu_prepare_selected_request_eligible_pairs_sum
            / self._gpu_prepare_selected_request_eligible_pairs_count
            if self._gpu_prepare_selected_request_eligible_pairs_count
            else 0.0
        )
        scanned_request_eligible_pairs_avg = (
            self._gpu_prepare_scanned_request_eligible_pairs_sum
            / self._gpu_prepare_scanned_request_eligible_pairs_count
            if self._gpu_prepare_scanned_request_eligible_pairs_count
            else 0.0
        )
        return (
            "[ElasticKV][ClosedLoopDebug] scheduler_steps=%d num_waiting=%d "
            "num_running=%d scheduled_requests_this_step=%d "
            "exact_ready_requests=%d base_ready_requests=%d "
            "needs_elastic_decision_requests=%d unavailable_requests=%d "
            "skipped_due_to_readiness=%d skipped_due_to_backend_guard=%d "
            "skipped_due_to_inflight=%d skipped_due_to_allocation_failure=%d "
            "gpu_prepare_intents_emitted=%d free_demotion_attempts=%d "
            "base_ready_requests_scheduled=%d restore_intents_emitted=%d "
            "gpu_prepare_tasks_succeeded=%d gpu_prepare_tasks_failed=%d "
            "gpu_prepare_completion_stale=%d gpu_elastic_full_pairs_current=%d "
            "demotable_pairs_current=%d active_requests_with_elastic_full=%d "
            "running_requests_with_elastic_full=%d allocate_slots_failures_total=%d "
            "elastic_demotion_hook_calls=%d free_demotion_no_demotable_victim=%d "
            "free_demotion_no_elastic_full_pairs=%d "
            "free_demotion_victim_candidates_checked=%d "
            "free_demotion_retry_allocate_successes=%d "
            "free_demotion_retry_allocate_failures=%d "
            "gpu_prepare_submitted_on_running_request=%d "
            "gpu_prepare_submitted_on_non_running_request=%d "
            "gpu_prepare_completion_on_running_request=%d "
            "gpu_prepare_completion_on_non_running_request=%d "
            "gpu_prepare_submitted_then_completed_after_request_left_running=%d "
            "gpu_prepare_submit_to_completion_steps_max=%d "
            "gpu_prepare_request_intents_emitted=%d "
            "gpu_prepare_pairs_submitted=%d "
            "gpu_prepare_pairs_per_request_sum=%d "
            "gpu_prepare_pairs_per_request_count=%d "
            "gpu_prepare_pairs_per_request_avg=%.3f "
            "gpu_prepare_pairs_per_request_max=%d "
            "gpu_prepare_first_selected_request_scan_index_sum=%d "
            "gpu_prepare_first_selected_request_scan_index_count=%d "
            "gpu_prepare_first_selected_request_scan_index_avg=%.3f "
            "gpu_prepare_first_selected_request_scan_index_max=%d "
            "gpu_prepare_skipped_scheduled_request=%d "
            "gpu_prepare_scan_stopped_at_scheduled_request=%d "
            "gpu_prepare_requests_after_scheduled_stop_not_scanned=%d "
            "gpu_prepare_skipped_not_running=%d "
            "gpu_prepare_skipped_finished_or_finishing=%d "
            "gpu_prepare_skipped_no_eligible_pairs=%d "
            "gpu_prepare_skipped_no_cpu_native_full=%d "
            "gpu_prepare_skipped_inflight=%d "
            "gpu_prepare_skipped_keep_full=%d "
            "gpu_prepare_skipped_pair_budget_full=%d "
            "gpu_prepare_skipped_unknown_reason=%d "
            "gpu_prepare_selected_request_queue_index_sum=%d "
            "gpu_prepare_selected_request_queue_index_count=%d "
            "gpu_prepare_selected_request_queue_index_avg=%.3f "
            "gpu_prepare_selected_request_queue_index_min=%d "
            "gpu_prepare_selected_request_queue_index_max=%d "
            "gpu_prepare_selected_requests_count=%d "
            "gpu_prepare_selected_requests_near_finish=%d "
            "gpu_prepare_selected_remaining_tokens_sum=%d "
            "gpu_prepare_selected_remaining_tokens_count=%d "
            "gpu_prepare_selected_remaining_tokens_avg=%.3f "
            "gpu_prepare_selected_num_output_tokens_sum=%d "
            "gpu_prepare_selected_max_tokens_sum=%d "
            "gpu_prepare_selected_request_eligible_pairs_sum=%d "
            "gpu_prepare_selected_request_eligible_pairs_count=%d "
            "gpu_prepare_selected_request_eligible_pairs_avg=%.3f "
            "gpu_prepare_scanned_request_eligible_pairs_sum=%d "
            "gpu_prepare_scanned_request_eligible_pairs_count=%d "
            "gpu_prepare_scanned_request_eligible_pairs_avg=%.3f "
            "gpu_prepare_submitted_on_finished_request=%d "
            "gpu_prepare_submitted_on_finishing_request=%d "
            "gpu_prepare_submitted_remaining_tokens_avg=%.3f "
            "gpu_prepare_submitted_remaining_tokens_min=%d "
            "gpu_prepare_submitted_num_output_tokens_avg=%.3f "
            "gpu_prepare_submitted_max_tokens_avg=%.3f "
            "gpu_prepare_submitted_finish_reason_present=%d "
            "gpu_prepare_scheduled_exclusion_set_size=%d "
            "gpu_prepare_candidate_running_set_size=%d "
            "gpu_prepare_unique_requests_submitted=%d "
            "gpu_prepare_unique_requests_completed=%d "
            "gpu_prepare_success_on_running_request=%d "
            "gpu_prepare_success_on_non_running_request=%d "
            "gpu_prepare_success_then_request_finished=%d "
            "gpu_prepare_success_then_pair_removed=%d "
            "gpu_prepare_success_then_cleanup_same_step=%d "
            "gpu_prepare_success_lifetime_steps_sum=%d "
            "gpu_prepare_success_lifetime_steps_count=%d "
            "gpu_prepare_cleanup_reason_finished=%d "
            "gpu_prepare_cleanup_reason_preempted=%d "
            "gpu_prepare_cleanup_reason_aborted=%d "
            "gpu_prepare_cleanup_reason_removed_unknown=%d "
            "free_demotion_victims_prepared_before=%d "
            "free_demotion_victims_with_elastic_full=%d "
            "free_demotion_victims_without_elastic_full=%d "
            "gpu_elastic_full_pairs_cleared_by_request_cleanup=%d "
            "gpu_elastic_full_pairs_cleared_by_state_transition=%d"
        ) % (
            self._scheduler_steps,
            len(self.waiting),
            len(self.running),
            scheduled_requests_this_step,
            step_exact_ready_requests,
            step_base_ready_requests,
            self._needs_elastic_decision_requests,
            self._unavailable_requests,
            self._skipped_due_to_readiness,
            self._skipped_due_to_backend_guard,
            self._skipped_due_to_inflight,
            self._skipped_due_to_allocation_failure,
            self.kv_cache_manager.gpu_prepare_intents_emitted,
            self.kv_cache_manager.free_demotion_attempts,
            self._base_ready_requests_scheduled,
            self.kv_cache_manager.restore_intents_emitted,
            self.kv_cache_manager.gpu_prepare_tasks_succeeded,
            self.kv_cache_manager.gpu_prepare_tasks_failed,
            self.kv_cache_manager.gpu_prepare_completion_stale,
            logical_snapshot["gpu_elastic_full_pairs_current"],
            logical_snapshot["demotable_pairs_current"],
            logical_snapshot["active_requests_with_elastic_full"],
            self._running_requests_with_elastic_full,
            self.kv_cache_manager.allocate_slots_failures_total,
            self.kv_cache_manager.elastic_demotion_hook_calls,
            self.kv_cache_manager.free_demotion_no_demotable_victim,
            self.kv_cache_manager.free_demotion_no_elastic_full_pairs,
            self.kv_cache_manager.free_demotion_victim_candidates_checked,
            self.kv_cache_manager.free_demotion_retry_allocate_successes,
            self.kv_cache_manager.free_demotion_retry_allocate_failures,
            self._gpu_prepare_submitted_on_running_request,
            self._gpu_prepare_submitted_on_non_running_request,
            self._gpu_prepare_completion_on_running_request,
            self._gpu_prepare_completion_on_non_running_request,
            self._gpu_prepare_submitted_then_completed_after_request_left_running,
            self._gpu_prepare_submit_to_completion_steps_max,
            self._gpu_prepare_request_intents_emitted,
            self._gpu_prepare_pairs_submitted,
            self._gpu_prepare_pairs_per_request_sum,
            self._gpu_prepare_pairs_per_request_count,
            pairs_per_request_avg,
            self._gpu_prepare_pairs_per_request_max,
            self._gpu_prepare_first_selected_request_scan_index_sum,
            self._gpu_prepare_first_selected_request_scan_index_count,
            first_selected_request_scan_index_avg,
            self._gpu_prepare_first_selected_request_scan_index_max,
            self._gpu_prepare_skipped_scheduled_request,
            self._gpu_prepare_scan_stopped_at_scheduled_request,
            self._gpu_prepare_requests_after_scheduled_stop_not_scanned,
            self._gpu_prepare_skipped_not_running,
            self._gpu_prepare_skipped_finished_or_finishing,
            self._gpu_prepare_skipped_no_eligible_pairs,
            self._gpu_prepare_skipped_no_cpu_native_full,
            self._gpu_prepare_skipped_inflight,
            self._gpu_prepare_skipped_keep_full,
            self._gpu_prepare_skipped_pair_budget_full,
            self._gpu_prepare_skipped_unknown_reason,
            self._gpu_prepare_selected_request_queue_index_sum,
            self._gpu_prepare_selected_request_queue_index_count,
            selected_request_queue_index_avg,
            self._gpu_prepare_selected_request_queue_index_min or 0,
            self._gpu_prepare_selected_request_queue_index_max,
            self._gpu_prepare_selected_requests_count,
            self._gpu_prepare_selected_requests_near_finish,
            self._gpu_prepare_selected_remaining_tokens_sum,
            self._gpu_prepare_selected_remaining_tokens_count,
            selected_remaining_tokens_avg,
            self._gpu_prepare_selected_num_output_tokens_sum,
            self._gpu_prepare_selected_max_tokens_sum,
            self._gpu_prepare_selected_request_eligible_pairs_sum,
            self._gpu_prepare_selected_request_eligible_pairs_count,
            selected_request_eligible_pairs_avg,
            self._gpu_prepare_scanned_request_eligible_pairs_sum,
            self._gpu_prepare_scanned_request_eligible_pairs_count,
            scanned_request_eligible_pairs_avg,
            self._gpu_prepare_submitted_on_finished_request,
            self._gpu_prepare_submitted_on_finishing_request,
            submitted_remaining_tokens_avg,
            self._gpu_prepare_submitted_remaining_tokens_min or 0,
            submitted_num_output_tokens_avg,
            submitted_max_tokens_avg,
            self._gpu_prepare_submitted_finish_reason_present,
            self._gpu_prepare_scheduled_exclusion_set_size,
            self._gpu_prepare_candidate_running_set_size,
            len(self._gpu_prepare_unique_submitted_request_ids),
            len(self._gpu_prepare_unique_completed_request_ids),
            self._gpu_prepare_success_on_running_request,
            self._gpu_prepare_success_on_non_running_request,
            self._gpu_prepare_success_then_request_finished,
            self._gpu_prepare_success_then_pair_removed,
            self._gpu_prepare_success_then_cleanup_same_step,
            self._gpu_prepare_success_lifetime_steps_sum,
            self._gpu_prepare_success_lifetime_steps_count,
            self._gpu_prepare_cleanup_reason_finished,
            self._gpu_prepare_cleanup_reason_preempted,
            self._gpu_prepare_cleanup_reason_aborted,
            self._gpu_prepare_cleanup_reason_removed_unknown,
            self.kv_cache_manager.free_demotion_victims_prepared_before,
            self.kv_cache_manager.free_demotion_victims_with_elastic_full,
            self.kv_cache_manager.free_demotion_victims_without_elastic_full,
            self.kv_cache_manager.gpu_elastic_full_pairs_cleared_by_request_cleanup,
            self.kv_cache_manager.gpu_elastic_full_pairs_cleared_by_state_transition,
        )

    def _record_gpu_prepare_cleanup_reason(
        self,
        request: Request,
        *,
        reason: str,
    ) -> None:
        request_entry = self.kv_cache_manager.logical_block_state_table.get_request_entry(
            request.request_id
        )
        if request_entry is None or request_entry.num_elastic_full_pairs <= 0:
            return
        if reason == "finished":
            self._gpu_prepare_cleanup_reason_finished += 1
        elif reason == "preempted":
            self._gpu_prepare_cleanup_reason_preempted += 1
        elif reason == "aborted":
            self._gpu_prepare_cleanup_reason_aborted += 1
        else:
            self._gpu_prepare_cleanup_reason_removed_unknown += 1

    def _record_gpu_prepare_submit_request_debug(
        self,
        request: Request,
        emitted_pairs: int,
    ) -> None:
        remaining_tokens = self._get_prepare_remaining_tokens(request)
        self._gpu_prepare_request_intents_emitted += 1
        self._gpu_prepare_pairs_submitted += emitted_pairs
        self._gpu_prepare_pairs_per_request_sum += emitted_pairs
        self._gpu_prepare_pairs_per_request_count += 1
        self._gpu_prepare_pairs_per_request_max = max(
            self._gpu_prepare_pairs_per_request_max, emitted_pairs
        )
        self._gpu_prepare_submitted_remaining_tokens_sum += remaining_tokens
        self._gpu_prepare_submitted_remaining_tokens_count += 1
        if (
            self._gpu_prepare_submitted_remaining_tokens_min is None
            or remaining_tokens < self._gpu_prepare_submitted_remaining_tokens_min
        ):
            self._gpu_prepare_submitted_remaining_tokens_min = remaining_tokens
        self._gpu_prepare_submitted_num_output_tokens_sum += request.num_output_tokens
        self._gpu_prepare_submitted_num_output_tokens_count += 1
        self._gpu_prepare_submitted_max_tokens_sum += request.max_tokens
        self._gpu_prepare_submitted_max_tokens_count += 1
        if request.is_finished():
            self._gpu_prepare_submitted_on_finished_request += 1
        if remaining_tokens <= 1:
            self._gpu_prepare_submitted_on_finishing_request += 1
        if request.get_finished_reason() is not None:
            self._gpu_prepare_submitted_finish_reason_present += 1

    def _record_gpu_prepare_selected_request_debug(
        self,
        request: Request,
        *,
        queue_index_from_head: int,
        eligible_pair_count: int,
    ) -> None:
        remaining_tokens = self._get_prepare_remaining_tokens(request)
        self._gpu_prepare_selected_requests_count += 1
        if remaining_tokens <= 1:
            self._gpu_prepare_selected_requests_near_finish += 1
        self._gpu_prepare_selected_remaining_tokens_sum += remaining_tokens
        self._gpu_prepare_selected_remaining_tokens_count += 1
        self._gpu_prepare_selected_num_output_tokens_sum += request.num_output_tokens
        self._gpu_prepare_selected_max_tokens_sum += request.max_tokens
        self._gpu_prepare_selected_request_eligible_pairs_sum += eligible_pair_count
        self._gpu_prepare_selected_request_eligible_pairs_count += 1
        self._gpu_prepare_selected_request_queue_index_sum += queue_index_from_head
        self._gpu_prepare_selected_request_queue_index_count += 1
        if (
            self._gpu_prepare_selected_request_queue_index_min is None
            or queue_index_from_head < self._gpu_prepare_selected_request_queue_index_min
        ):
            self._gpu_prepare_selected_request_queue_index_min = queue_index_from_head
        self._gpu_prepare_selected_request_queue_index_max = max(
            self._gpu_prepare_selected_request_queue_index_max,
            queue_index_from_head,
        )

    def _resolve_request_readiness(
        self,
        request: Request,
        elastic_transition_tasks: list[ElasticTransitionTaskIntent],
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
                self._skipped_due_to_backend_guard += 1
                raise RuntimeError(
                    "ElasticKV BASE_READY execution requires "
                    "--attention-backend ELASTIC_TRITON_ATTN"
                )
            return readiness
        if readiness == ElasticRequestReadiness.UNAVAILABLE:
            self._unavailable_requests += 1
            self._skipped_due_to_readiness += 1
            if self._request_has_unsafe_inflight_transition(request.request_id):
                self._skipped_due_to_inflight += 1
            return None

        self._needs_elastic_decision_requests += 1
        request_entry = self.kv_cache_manager.logical_block_state_table.get_request_entry(
            request.request_id
        )
        if request_entry is None:
            return None

        blocked_pair_ids: list[int] = []
        for pair_id in request_entry.pair_ids:
            pair = self.kv_cache_manager.logical_block_state_table.get_pair_by_id(pair_id)
            if (
                pair is None
                or pair.representation != pair.representation.ELASTIC_FULL
                or not self.kv_cache_manager.logical_block_state_table._pair_is_complete(
                    pair_id
                )
            ):
                continue
            freed_blocks = self.kv_cache_manager.free_demote_pair(pair_id)
            if freed_blocks == 0:
                blocked_pair_ids.append(pair_id)
        readiness = self.kv_cache_manager.get_request_readiness(request.request_id)
        if readiness == ElasticRequestReadiness.BASE_READY:
            if not self._elastic_backend_enabled:
                self._skipped_due_to_backend_guard += 1
                raise RuntimeError(
                    "ElasticKV BASE_READY execution requires "
                    "--attention-backend ELASTIC_TRITON_ATTN"
                )
            self._base_ready_requests_detected += 1
            return readiness
        if blocked_pair_ids:
            for pair_id in blocked_pair_ids:
                try:
                    elastic_transition_tasks.append(
                        self.kv_cache_manager.build_elastic_transition_intent(
                            pair_id,
                            "GPU_ELASTIC_TO_NATIVE",
                        )
                    )
                except ValueError:
                    continue
        self._skipped_due_to_readiness += 1
        return None

    def _try_elastic_demotion_before_preempt(
        self,
        request: Request,
        num_new_tokens: int,
        scheduled_req_ids: set[str],
    ) -> KVCacheBlocks | None:
        self.kv_cache_manager.elastic_demotion_hook_calls += 1
        candidate_requests = list(self._iter_prepare_candidate_requests(scheduled_req_ids))
        if request.request_id not in scheduled_req_ids:
            candidate_requests.insert(0, request)
        seen_req_ids: set[str] = set()
        saw_elastic_full_pairs = False
        for victim in candidate_requests:
            if victim.request_id in seen_req_ids:
                continue
            seen_req_ids.add(victim.request_id)
            self.kv_cache_manager.free_demotion_victim_candidates_checked += 1
            if victim.request_id in self._gpu_prepare_submitted_request_ids:
                self.kv_cache_manager.free_demotion_victims_prepared_before += 1
            request_entry = self.kv_cache_manager.logical_block_state_table.get_request_entry(
                victim.request_id
            )
            if request_entry is None:
                continue
            if request_entry.num_elastic_full_pairs > 0:
                saw_elastic_full_pairs = True
                self.kv_cache_manager.free_demotion_victims_with_elastic_full += 1
            else:
                self.kv_cache_manager.free_demotion_victims_without_elastic_full += 1
            if not request_entry.demotable_pair_ids:
                continue
            for pair_id in tuple(sorted(request_entry.demotable_pair_ids)):
                if self.kv_cache_manager.free_demote_pair(pair_id):
                    retry_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )
                    if retry_blocks is not None:
                        self.kv_cache_manager.free_demotion_retry_allocate_successes += 1
                        self._elastic_preempt_avoided_count += 1
                        self._free_demotion_before_preempt_success_count += 1
                        return retry_blocks
                    self.kv_cache_manager.free_demotion_retry_allocate_failures += 1
        if saw_elastic_full_pairs:
            self.kv_cache_manager.free_demotion_no_demotable_victim += 1
        else:
            self.kv_cache_manager.free_demotion_no_elastic_full_pairs += 1
        return None

    def _emit_gpu_prepare_intents(
        self,
        scheduled_req_ids: set[str],
        elastic_transition_tasks: list[ElasticTransitionTaskIntent],
    ) -> None:
        usage = self.kv_cache_manager.usage
        if usage < self._elastic_prepare_start_watermark:
            return
        if self._count_demotable_inventory_blocks() >= self._elastic_demotable_inventory_target_blocks:
            return

        if usage >= self._elastic_prepare_high_watermark:
            max_requests = 4
            max_pairs_per_request = 32
            max_pairs_total = 128
        else:
            max_requests = 2
            max_pairs_per_request = 16
            max_pairs_total = 32

        selected_requests = 0
        selected_pairs = 0
        checked_requests = 0
        running_req_ids = {request.request_id for request in self.running}
        running_queue_index_by_req_id = {
            request.request_id: index for index, request in enumerate(self.running)
        }
        ordered_requests = self._get_prepare_scan_order_requests()
        self._gpu_prepare_scheduled_exclusion_set_size = len(scheduled_req_ids)
        self._gpu_prepare_candidate_running_set_size = sum(
            request.request_id in running_req_ids
            and getattr(getattr(request, "status", None), "value", getattr(request, "status", None))
            == getattr(getattr(RequestStatus, "RUNNING", "running"), "value", getattr(RequestStatus, "RUNNING", "running"))
            for request in self.running
        )
        for scan_index, request in enumerate(ordered_requests, start=1):
            if selected_requests >= max_requests:
                break
            request_status = getattr(request.status, "value", request.status)
            running_status_token = getattr(RequestStatus, "RUNNING", "running")
            running_status = getattr(running_status_token, "value", running_status_token)
            if request.request_id in scheduled_req_ids:
                self._gpu_prepare_skipped_scheduled_request += 1
                self._gpu_prepare_scan_stopped_at_scheduled_request += 1
                self._gpu_prepare_requests_after_scheduled_stop_not_scanned += (
                    len(ordered_requests) - scan_index
                )
                break
            if request_status != running_status:
                self._gpu_prepare_skipped_not_running += 1
                continue
            if RequestStatus.is_finished(request.status):
                self._gpu_prepare_skipped_finished_or_finishing += 1
                continue

            checked_requests += 1
            self.kv_cache_manager.gpu_prepare_candidates_checked += 1
            eligible_pair_ids = self.kv_cache_manager.get_gpu_prepare_eligible_pair_ids(
                request.request_id
            )
            self._gpu_prepare_scanned_request_eligible_pairs_sum += len(eligible_pair_ids)
            self._gpu_prepare_scanned_request_eligible_pairs_count += 1
            if not eligible_pair_ids:
                self._gpu_prepare_skipped_no_eligible_pairs += 1
                skip_reason = self._classify_prepare_no_eligible_pairs_reason(request)
                if skip_reason == "no_cpu_native_full":
                    self._gpu_prepare_skipped_no_cpu_native_full += 1
                elif skip_reason == "inflight":
                    self._gpu_prepare_skipped_inflight += 1
                elif skip_reason == "keep_full":
                    self._gpu_prepare_skipped_keep_full += 1
                elif skip_reason == "unknown":
                    self._gpu_prepare_skipped_unknown_reason += 1
                if checked_requests >= max_requests * 4:
                    break
                continue
            if selected_pairs >= max_pairs_total:
                self._gpu_prepare_skipped_pair_budget_full += 1
                break
            emitted_for_request = 0
            for pair_id in eligible_pair_ids:
                if emitted_for_request >= max_pairs_per_request or selected_pairs >= max_pairs_total:
                    break
                try:
                    intent = self.kv_cache_manager.build_elastic_transition_intent(
                        pair_id,
                        "GPU_NATIVE_TO_ELASTIC",
                    )
                except ValueError:
                    continue
                submitted_from_running = request.request_id in running_req_ids
                intent.submitted_from_running = submitted_from_running
                intent.submission_scheduler_step = self._scheduler_steps
                elastic_transition_tasks.append(intent)
                self.kv_cache_manager.gpu_prepare_intents_emitted += 1
                self._gpu_prepare_submission_running_by_pair_id[pair_id] = (
                    submitted_from_running
                )
                self._gpu_prepare_submission_step_by_pair_id[pair_id] = (
                    self._scheduler_steps
                )
                self._gpu_prepare_submitted_request_ids.add(request.request_id)
                self._gpu_prepare_unique_submitted_request_ids.add(request.request_id)
                if submitted_from_running:
                    self._gpu_prepare_submitted_on_running_request += 1
                else:
                    self._gpu_prepare_submitted_on_non_running_request += 1
                emitted_for_request += 1
                selected_pairs += 1
            if emitted_for_request:
                selected_requests += 1
                if selected_requests == 1:
                    self._gpu_prepare_first_selected_request_scan_index_sum += scan_index
                    self._gpu_prepare_first_selected_request_scan_index_count += 1
                    self._gpu_prepare_first_selected_request_scan_index_max = max(
                        self._gpu_prepare_first_selected_request_scan_index_max,
                        scan_index,
                    )
                queue_index_from_head = running_queue_index_by_req_id.get(
                    request.request_id, -1
                )
                self._record_gpu_prepare_selected_request_debug(
                    request,
                    queue_index_from_head=queue_index_from_head,
                    eligible_pair_count=len(eligible_pair_ids),
                )
                self._record_gpu_prepare_submit_request_debug(
                    request, emitted_for_request
                )
            if checked_requests >= max_requests * 4:
                break

    def _emit_restore_intents(
        self,
        scheduled_req_ids: set[str],
        elastic_restore_tasks: list[ElasticKVRestoreTaskIntent],
    ) -> None:
        if not self._elastic_backend_enabled:
            return
        candidate_request_ids: list[str] = list(scheduled_req_ids)
        candidate_request_ids.extend(
            request_id
            for request_id in self.kv_cache_manager.logical_block_state_table.restore_candidate_request_ids
            if request_id not in scheduled_req_ids
        )
        seen_req_ids: set[str] = set()
        for request_id in candidate_request_ids:
            if request_id in seen_req_ids:
                continue
            seen_req_ids.add(request_id)
            for pair_id in self.kv_cache_manager.get_restore_candidate_pair_ids(request_id):
                restore_intent = self.kv_cache_manager.build_restore_intent(
                    request_id, pair_id
                )
                if restore_intent is None:
                    continue
                elastic_restore_tasks.append(restore_intent)

    def schedule(self) -> SchedulerOutput:
        self._scheduler_steps += 1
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

        # For logging.
        scheduled_timestamp = time.monotonic()

        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]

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

            readiness = self._resolve_request_readiness(
                request, elastic_transition_tasks
            )
            if readiness is None:
                req_index += 1
                continue

            # Schedule newly needed KV blocks for the request.
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break
                    self.kv_cache_manager.allocate_slots_failures_total += 1

                    demoted_retry_blocks = self._try_elastic_demotion_before_preempt(
                        request,
                        num_new_tokens,
                        set(num_scheduled_tokens),
                    )
                    if demoted_retry_blocks is not None:
                        new_blocks = demoted_retry_blocks
                        break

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
                self._skipped_due_to_allocation_failure += 1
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

        # Next, schedule the WAITING requests.
        if not preempted_reqs:
            while self.waiting and token_budget > 0:
                if len(self.running) == self.max_num_running_reqs:
                    break

                request = self.waiting.peek_request()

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
                    request, elastic_transition_tasks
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
                    demoted_retry_blocks = self._try_elastic_demotion_before_preempt(
                        request,
                        num_new_tokens,
                        set(num_scheduled_tokens),
                    )
                    if demoted_retry_blocks is not None:
                        new_blocks = demoted_retry_blocks
                    else:
                        # The request cannot be scheduled.
                        # NOTE: we need to untouch the request from the encode
                        # cache manager.
                        if request.has_encoder_inputs:
                            self.encoder_cache_manager.free(request)
                        self._skipped_due_to_allocation_failure += 1
                        break

                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                if self.connector is not None:
                    self.connector.update_state_after_alloc(
                        request,
                        self.kv_cache_manager.get_blocks(request.request_id),
                        num_external_computed_tokens,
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

        scheduled_req_ids = set(num_scheduled_tokens)
        self._emit_gpu_prepare_intents(scheduled_req_ids, elastic_transition_tasks)

        elastic_attention_request_metadata = {
            req_id: metadata
            for req_id in num_scheduled_tokens
            if (
                metadata := self.kv_cache_manager.get_elastic_attention_request_metadata(
                    req_id
                )
            )
            is not None
        }

        for req_id, readiness in scheduled_req_readiness.items():
            if readiness == ElasticRequestReadiness.EXACT_READY:
                self._exact_ready_requests_scheduled += 1
            elif readiness == ElasticRequestReadiness.BASE_READY:
                self._base_ready_requests_scheduled += 1
                base_pair_ids = self._get_request_base_pair_ids(req_id)
                self._base_ready_pairs_executed += len(base_pair_ids)
                self._base_ready_blocks_executed += len(base_pair_ids) * 2
                self._incomplete_native_tail_blocks_executed += (
                    self._count_incomplete_native_tail_blocks(req_id)
                )
                for pair_id in base_pair_ids:
                    self.kv_cache_manager.mark_base_pair_executed(pair_id)

        self._emit_restore_intents(scheduled_req_ids, elastic_restore_tasks)
        self.kv_cache_manager.maybe_log_backup_debug_summary()
        self._running_requests_with_elastic_full = sum(
            (
                request_entry := self.kv_cache_manager.logical_block_state_table.get_request_entry(
                    req.request_id
                )
            )
            is not None
            and request_entry.num_elastic_full_pairs > 0
            for req in self.running
        )
        self._maybe_log_closed_loop_debug_summary(
            scheduled_requests_this_step=len(num_scheduled_tokens),
            step_exact_ready_requests=sum(
                readiness == ElasticRequestReadiness.EXACT_READY
                for readiness in scheduled_req_readiness.values()
            ),
            step_base_ready_requests=sum(
                readiness == ElasticRequestReadiness.BASE_READY
                for readiness in scheduled_req_readiness.values()
            ),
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
        )

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        if self.connector is not None:
            meta: KVConnectorMetadata = self.connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.kv_connector_metadata = meta

        # Build the connector meta for ECConnector
        if self.ec_connector is not None:
            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        return scheduler_output

    def _preempt_request(self, request: Request, timestamp: float) -> None:
        """Preempt a request and put it back to the waiting queue.

        NOTE: The request should be popped from the running queue outside of this
        method.
        """
        assert request.status == RequestStatus.RUNNING, (
            "Only running requests can be preempted"
        )
        self._record_gpu_prepare_cleanup_reason(request, reason="preempted")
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
        sampled_token_ids = model_runner_output.sampled_token_ids
        logprobs = model_runner_output.logprobs
        prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        pooler_outputs = model_runner_output.pooler_output
        num_nans_in_logits = model_runner_output.num_nans_in_logits
        kv_connector_output = model_runner_output.kv_connector_output
        cudagraph_stats = model_runner_output.cudagraph_stats
        benchmark_stats = model_runner_output.benchmark_stats

        if benchmark_stats and benchmark_stats.attention_stats is not None:
            self._attention_total_time_ms += (
                benchmark_stats.attention_stats.attention_total_time_ms
            )
            self._attention_layer_calls += (
                benchmark_stats.attention_stats.attention_layer_calls
            )
        if benchmark_stats and benchmark_stats.model_execution_stats is not None:
            self._model_execution_total_time_ms += (
                benchmark_stats.model_execution_stats.model_execution_total_time_ms
            )
            self._model_execution_calls += (
                benchmark_stats.model_execution_stats.model_execution_calls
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
            self._update_from_kv_xfer_finished(kv_connector_output)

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

        return kv_xfer_params

    def _free_blocks(self, request: Request):
        assert request.is_finished()
        if request.status == RequestStatus.FINISHED_ABORTED:
            self._record_gpu_prepare_cleanup_reason(request, reason="aborted")
        else:
            self._record_gpu_prepare_cleanup_reason(request, reason="finished")
        request_entry = self.kv_cache_manager.logical_block_state_table.get_request_entry(
            request.request_id
        )
        if request_entry is not None and request_entry.num_elastic_full_pairs > 0:
            self._gpu_prepare_success_then_request_finished += 1
            for pair_id in request_entry.pair_ids:
                pair = self.kv_cache_manager.logical_block_state_table.get_pair_by_id(pair_id)
                if (
                    pair is None
                    or pair.representation
                    != ElasticBlockRepresentation.ELASTIC_FULL
                ):
                    continue
                self._gpu_prepare_success_then_pair_removed += 1
                completion_step = self._gpu_prepare_completion_step_by_pair_id.get(pair_id)
                if completion_step is not None:
                    lifetime_steps = self._scheduler_steps - completion_step
                    self._gpu_prepare_success_lifetime_steps_sum += lifetime_steps
                    self._gpu_prepare_success_lifetime_steps_count += 1
                    if lifetime_steps == 0:
                        self._gpu_prepare_success_then_cleanup_same_step += 1
        if request_entry is not None:
            for pair_id in request_entry.pair_ids:
                self._gpu_prepare_submission_running_by_pair_id.pop(pair_id, None)
                self._gpu_prepare_submission_step_by_pair_id.pop(pair_id, None)
                self._gpu_prepare_completion_step_by_pair_id.pop(pair_id, None)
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
        logical_stats = self.kv_cache_manager.logical_block_state_table.stats()
        logical_snapshot = (
            self.kv_cache_manager.logical_block_state_table.get_backup_debug_snapshot()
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
            attention_total_time_ms=self._attention_total_time_ms,
            attention_layer_calls=self._attention_layer_calls,
            model_execution_total_time_ms=self._model_execution_total_time_ms,
            model_execution_calls=self._model_execution_calls,
            elastic_preempt_avoided_count=self._elastic_preempt_avoided_count,
            free_demotion_before_preempt_success_count=self._free_demotion_before_preempt_success_count,
            exact_ready_requests_scheduled=self._exact_ready_requests_scheduled,
            base_ready_requests_detected=self._base_ready_requests_detected,
            base_ready_requests_scheduled=self._base_ready_requests_scheduled,
            base_ready_pairs_executed=self._base_ready_pairs_executed,
            base_ready_blocks_executed=self._base_ready_blocks_executed,
            needs_elastic_decision_requests=self._needs_elastic_decision_requests,
            unavailable_requests=self._unavailable_requests,
            incomplete_native_tail_blocks_executed=self._incomplete_native_tail_blocks_executed,
            gpu_prepare_candidates_added=logical_snapshot["gpu_prepare_candidates_added_total"],
            gpu_prepare_candidates_checked=self.kv_cache_manager.gpu_prepare_candidates_checked,
            gpu_prepare_intents_emitted=self.kv_cache_manager.gpu_prepare_intents_emitted,
            gpu_prepare_tasks_submitted=self.kv_cache_manager.gpu_prepare_tasks_submitted,
            gpu_prepare_tasks_completed=self.kv_cache_manager.gpu_prepare_tasks_completed,
            gpu_prepare_tasks_succeeded=self.kv_cache_manager.gpu_prepare_tasks_succeeded,
            gpu_prepare_tasks_failed=self.kv_cache_manager.gpu_prepare_tasks_failed,
            gpu_prepare_completion_stale=self.kv_cache_manager.gpu_prepare_completion_stale,
            gpu_elastic_full_pairs=logical_stats.num_elastic_full_pairs,
            demotable_pairs_current=logical_snapshot["demotable_pairs_current"],
            active_requests_with_elastic_full=logical_snapshot["active_requests_with_elastic_full"],
            running_requests_with_elastic_full=self._running_requests_with_elastic_full,
            free_demotion_attempts=self.kv_cache_manager.free_demotion_attempts,
            free_demotion_successes=self.kv_cache_manager.free_demotion_successes,
            free_demoted_pairs=self.kv_cache_manager.free_demoted_pairs,
            free_demoted_blocks=self.kv_cache_manager.free_demoted_blocks,
            allocate_slots_failures_total=self.kv_cache_manager.allocate_slots_failures_total,
            elastic_demotion_hook_calls=self.kv_cache_manager.elastic_demotion_hook_calls,
            free_demotion_no_demotable_victim=self.kv_cache_manager.free_demotion_no_demotable_victim,
            free_demotion_no_elastic_full_pairs=self.kv_cache_manager.free_demotion_no_elastic_full_pairs,
            free_demotion_victim_candidates_checked=self.kv_cache_manager.free_demotion_victim_candidates_checked,
            free_demotion_retry_allocate_successes=self.kv_cache_manager.free_demotion_retry_allocate_successes,
            free_demotion_retry_allocate_failures=self.kv_cache_manager.free_demotion_retry_allocate_failures,
            gpu_prepare_submitted_on_running_request=self._gpu_prepare_submitted_on_running_request,
            gpu_prepare_submitted_on_non_running_request=self._gpu_prepare_submitted_on_non_running_request,
            gpu_prepare_completion_on_running_request=self._gpu_prepare_completion_on_running_request,
            gpu_prepare_completion_on_non_running_request=self._gpu_prepare_completion_on_non_running_request,
            gpu_prepare_submitted_then_completed_after_request_left_running=self._gpu_prepare_submitted_then_completed_after_request_left_running,
            gpu_prepare_submit_to_completion_steps_max=self._gpu_prepare_submit_to_completion_steps_max,
            gpu_prepare_request_intents_emitted=self._gpu_prepare_request_intents_emitted,
            gpu_prepare_pairs_submitted=self._gpu_prepare_pairs_submitted,
            gpu_prepare_pairs_per_request_sum=self._gpu_prepare_pairs_per_request_sum,
            gpu_prepare_pairs_per_request_count=self._gpu_prepare_pairs_per_request_count,
            gpu_prepare_pairs_per_request_max=self._gpu_prepare_pairs_per_request_max,
            gpu_prepare_first_selected_request_scan_index_sum=self._gpu_prepare_first_selected_request_scan_index_sum,
            gpu_prepare_first_selected_request_scan_index_count=self._gpu_prepare_first_selected_request_scan_index_count,
            gpu_prepare_first_selected_request_scan_index_max=self._gpu_prepare_first_selected_request_scan_index_max,
            gpu_prepare_skipped_scheduled_request=self._gpu_prepare_skipped_scheduled_request,
            gpu_prepare_scan_stopped_at_scheduled_request=self._gpu_prepare_scan_stopped_at_scheduled_request,
            gpu_prepare_requests_after_scheduled_stop_not_scanned=self._gpu_prepare_requests_after_scheduled_stop_not_scanned,
            gpu_prepare_skipped_not_running=self._gpu_prepare_skipped_not_running,
            gpu_prepare_skipped_finished_or_finishing=self._gpu_prepare_skipped_finished_or_finishing,
            gpu_prepare_skipped_no_eligible_pairs=self._gpu_prepare_skipped_no_eligible_pairs,
            gpu_prepare_skipped_no_cpu_native_full=self._gpu_prepare_skipped_no_cpu_native_full,
            gpu_prepare_skipped_inflight=self._gpu_prepare_skipped_inflight,
            gpu_prepare_skipped_keep_full=self._gpu_prepare_skipped_keep_full,
            gpu_prepare_skipped_pair_budget_full=self._gpu_prepare_skipped_pair_budget_full,
            gpu_prepare_skipped_unknown_reason=self._gpu_prepare_skipped_unknown_reason,
            gpu_prepare_selected_request_queue_index_sum=self._gpu_prepare_selected_request_queue_index_sum,
            gpu_prepare_selected_request_queue_index_count=self._gpu_prepare_selected_request_queue_index_count,
            gpu_prepare_selected_request_queue_index_min=self._gpu_prepare_selected_request_queue_index_min
            or 0,
            gpu_prepare_selected_request_queue_index_max=self._gpu_prepare_selected_request_queue_index_max,
            gpu_prepare_selected_requests_count=self._gpu_prepare_selected_requests_count,
            gpu_prepare_selected_requests_near_finish=self._gpu_prepare_selected_requests_near_finish,
            gpu_prepare_selected_remaining_tokens_sum=self._gpu_prepare_selected_remaining_tokens_sum,
            gpu_prepare_selected_remaining_tokens_count=self._gpu_prepare_selected_remaining_tokens_count,
            gpu_prepare_selected_num_output_tokens_sum=self._gpu_prepare_selected_num_output_tokens_sum,
            gpu_prepare_selected_max_tokens_sum=self._gpu_prepare_selected_max_tokens_sum,
            gpu_prepare_selected_request_eligible_pairs_sum=self._gpu_prepare_selected_request_eligible_pairs_sum,
            gpu_prepare_selected_request_eligible_pairs_count=self._gpu_prepare_selected_request_eligible_pairs_count,
            gpu_prepare_scanned_request_eligible_pairs_sum=self._gpu_prepare_scanned_request_eligible_pairs_sum,
            gpu_prepare_scanned_request_eligible_pairs_count=self._gpu_prepare_scanned_request_eligible_pairs_count,
            gpu_prepare_submitted_on_finished_request=self._gpu_prepare_submitted_on_finished_request,
            gpu_prepare_submitted_on_finishing_request=self._gpu_prepare_submitted_on_finishing_request,
            gpu_prepare_submitted_remaining_tokens_sum=self._gpu_prepare_submitted_remaining_tokens_sum,
            gpu_prepare_submitted_remaining_tokens_count=self._gpu_prepare_submitted_remaining_tokens_count,
            gpu_prepare_submitted_remaining_tokens_min=self._gpu_prepare_submitted_remaining_tokens_min
            or 0,
            gpu_prepare_submitted_num_output_tokens_sum=self._gpu_prepare_submitted_num_output_tokens_sum,
            gpu_prepare_submitted_num_output_tokens_count=self._gpu_prepare_submitted_num_output_tokens_count,
            gpu_prepare_submitted_max_tokens_sum=self._gpu_prepare_submitted_max_tokens_sum,
            gpu_prepare_submitted_max_tokens_count=self._gpu_prepare_submitted_max_tokens_count,
            gpu_prepare_submitted_finish_reason_present=self._gpu_prepare_submitted_finish_reason_present,
            gpu_prepare_scheduled_exclusion_set_size=self._gpu_prepare_scheduled_exclusion_set_size,
            gpu_prepare_candidate_running_set_size=self._gpu_prepare_candidate_running_set_size,
            gpu_prepare_success_on_running_request=self._gpu_prepare_success_on_running_request,
            gpu_prepare_success_on_non_running_request=self._gpu_prepare_success_on_non_running_request,
            gpu_prepare_success_then_request_finished=self._gpu_prepare_success_then_request_finished,
            gpu_prepare_success_then_pair_removed=self._gpu_prepare_success_then_pair_removed,
            gpu_prepare_success_then_cleanup_same_step=self._gpu_prepare_success_then_cleanup_same_step,
            gpu_prepare_success_lifetime_steps_sum=self._gpu_prepare_success_lifetime_steps_sum,
            gpu_prepare_success_lifetime_steps_count=self._gpu_prepare_success_lifetime_steps_count,
            gpu_prepare_cleanup_reason_finished=self._gpu_prepare_cleanup_reason_finished,
            gpu_prepare_cleanup_reason_preempted=self._gpu_prepare_cleanup_reason_preempted,
            gpu_prepare_cleanup_reason_aborted=self._gpu_prepare_cleanup_reason_aborted,
            gpu_prepare_cleanup_reason_removed_unknown=self._gpu_prepare_cleanup_reason_removed_unknown,
            gpu_elastic_full_pairs_cleared_by_request_cleanup=self.kv_cache_manager.gpu_elastic_full_pairs_cleared_by_request_cleanup,
            gpu_elastic_full_pairs_cleared_by_state_transition=self.kv_cache_manager.gpu_elastic_full_pairs_cleared_by_state_transition,
            free_demotion_victims_prepared_before=self.kv_cache_manager.free_demotion_victims_prepared_before,
            free_demotion_victims_with_elastic_full=self.kv_cache_manager.free_demotion_victims_with_elastic_full,
            free_demotion_victims_without_elastic_full=self.kv_cache_manager.free_demotion_victims_without_elastic_full,
            restore_candidates_added=logical_snapshot["restore_candidates_added_total"],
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
                self._record_gpu_prepare_cleanup_reason(
                    request, reason="removed_unknown"
                )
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

        if kv_connector_output.elastic_transition_completed_events:
            self.kv_cache_manager.apply_elastic_transition_events(
                kv_connector_output.elastic_transition_completed_events
            )
            running_req_ids = {req.request_id for req in self.running}
            for event in kv_connector_output.elastic_transition_completed_events:
                if not getattr(event, "success", False):
                    continue
                task_type_value = getattr(
                    getattr(event, "task_type", None), "value", None
                )
                pair_id = getattr(event, "pair_id", None)
                if task_type_value == "GPU_ELASTIC_TO_NATIVE" and pair_id is not None:
                    self._gpu_prepare_submission_running_by_pair_id.pop(pair_id, None)
                    self._gpu_prepare_submission_step_by_pair_id.pop(pair_id, None)
                    self._gpu_prepare_completion_step_by_pair_id.pop(pair_id, None)
                    continue
                if task_type_value != "GPU_NATIVE_TO_ELASTIC":
                    continue
                request = self.requests.get(getattr(event, "request_id", ""))
                submitted_on_running = (
                    self._gpu_prepare_submission_running_by_pair_id.get(pair_id)
                )
                if request is not None and request.request_id in running_req_ids:
                    self._gpu_prepare_completion_on_running_request += 1
                    self._gpu_prepare_success_on_running_request += 1
                else:
                    self._gpu_prepare_completion_on_non_running_request += 1
                    self._gpu_prepare_success_on_non_running_request += 1
                    if submitted_on_running:
                        self._gpu_prepare_submitted_then_completed_after_request_left_running += 1
                if pair_id is not None:
                    submission_step = self._gpu_prepare_submission_step_by_pair_id.get(pair_id)
                    if submission_step is not None:
                        step_delta = self._scheduler_steps - submission_step
                        self._gpu_prepare_submit_to_completion_steps_max = max(
                            self._gpu_prepare_submit_to_completion_steps_max, step_delta
                        )
                    self._gpu_prepare_completion_step_by_pair_id[pair_id] = (
                        self._scheduler_steps
                    )
                request_id = getattr(event, "request_id", None)
                if request_id is not None:
                    self._gpu_prepare_unique_completed_request_ids.add(request_id)

        if kv_connector_output.elastic_backup_events:
            self.kv_cache_manager.apply_elastic_cpu_backup_events(
                kv_connector_output.elastic_backup_events
            )

        if kv_connector_output.elastic_restore_completed_events:
            self.kv_cache_manager.apply_elastic_restore_events(
                kv_connector_output.elastic_restore_completed_events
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
