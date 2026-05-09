# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_offload.elastic_cpu_backing import (
    ElasticCPUBackingManager,
    ElasticCPUBackingStats,
    ElasticKVBackupCompletedEvent,
    ElasticKVBackupTarget,
    reconstruct_full_block_bytes_from_base_refine,
)
from vllm.v1.kv_offload.mediums import BlockIDsLoadStoreSpec
from vllm.v1.kv_offload.worker.worker import (
    OffloadingHandler,
    TransferResult,
    TransferSpec,
)

logger = init_logger(__name__)


@dataclass(frozen=True)
class ElasticBackupBatchResult:
    completed_targets: list[ElasticKVBackupTarget]
    events: list[ElasticKVBackupCompletedEvent]
    batch_groups: int
    batch_blocks: int
    single_split_fallback_blocks: int
    capacity_skipped_blocks: int


def tensor_to_raw_byte_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Return a flat CPU uint8 tensor containing the tensor's raw bytes.

    This preserves the original dtype bit pattern and performs no dtype
    conversion. It is safe for dtypes such as float16 and bfloat16 where
    `tensor.numpy()` may not be supported directly.
    """
    return tensor.contiguous().view(torch.uint8).reshape(-1).cpu().clone()


def expand_block_ids(
    block_ids: np.ndarray,
    block_size_factor: int,
    output: np.ndarray,
    skip_count: int = 0,
):
    """
    Convert a list of block IDs to a list of matching block ids,
    assuming each block is composed of actual block_size_factor blocks.
    Outputs to output tensor.
    The first skip_count blocks will be skipped.
    Note that skip_count must be less than block_size_factor.

    For example, if block_ids = [0, 1, 3] and block_size_factor =  4,
    then it yields [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]
    since 0 maps to [0, 1, 2, 3]
    1 maps to [4, 5, 6, 7]
    and 3 maps to [12, 13, 14, 15]
    """
    assert skip_count < block_size_factor

    first_range = np.arange(skip_count, block_size_factor)
    full_range = np.arange(0, block_size_factor)

    output_idx = 0
    for i, block_id in enumerate(block_ids):
        base_block_id = block_id * block_size_factor
        indices = first_range if i == 0 else full_range
        output_end_idx = output_idx + len(indices)
        output[output_idx:output_end_idx] = base_block_id + indices
        output_idx = output_end_idx


class SingleDirectionOffloadingHandler(OffloadingHandler):
    """
    SingleDirectionOffloadingHandler handles transfers for a single direction,
    either CPU->GPU or GPU->CPU.
    Transfers are guaranteed to be executed in order of their submission.
    Each transfer uses a unique CUDA stream, and its stream will start
    executing only after the streams of previous transfers have finished.
    """

    def __init__(
        self,
        src_tensors: list[torch.Tensor],
        dst_tensors: list[torch.Tensor],
        src_block_size_factor: int,
        dst_block_size_factor: int,
    ):
        """
        Initialize a SingleDirectionOffloadingHandler.

        Args:
            src_tensors: list of KV cache tensors to copy from.
            dst_tensors: list of KV cache tensors to copy to.
                Order should match src_tensors.
            src_block_size_factor: The number of kernel blocks
                per KV block in a source tensor.
            dst_block_size_factor: The number of kernel blocks
                per KV block in a destination tensor.
        """
        assert len(src_tensors) == len(dst_tensors)

        self.src_tensors: list[torch.Tensor] = src_tensors
        self.dst_tensors: list[torch.Tensor] = dst_tensors
        min_block_size_factor = min(src_block_size_factor, dst_block_size_factor)
        self.src_block_size_factor: int = src_block_size_factor // min_block_size_factor
        self.dst_block_size_factor: int = dst_block_size_factor // min_block_size_factor

        self.block_size_in_bytes = [
            tensor.element_size() * tensor.stride(0) * min_block_size_factor
            for tensor in src_tensors
        ]

        assert len(src_tensors) > 0
        self.gpu_to_cpu: bool = self.src_tensors[0].is_cuda

        # job_id -> event
        self._transfer_events: dict[int, torch.Event] = {}
        # queue of transfers (job_id, stream, event)
        self._transfers: deque[tuple[int, torch.cuda.Stream, torch.Event]] = deque()
        # list of CUDA streams available for re-use
        self._stream_pool: list[torch.cuda.Stream] = []
        # list of CUDA events available for re-use
        self._event_pool: list[torch.Event] = []

    def transfer_async(self, job_id: int, transfer_spec: TransferSpec) -> bool:
        src_spec, dst_spec = transfer_spec
        assert isinstance(src_spec, BlockIDsLoadStoreSpec)
        assert isinstance(dst_spec, BlockIDsLoadStoreSpec)

        src_blocks = src_spec.block_ids
        dst_blocks = dst_spec.block_ids
        assert src_blocks.ndim == 1
        assert dst_blocks.ndim == 1

        src_sub_block_count = src_blocks.size * self.src_block_size_factor
        dst_sub_block_count = dst_blocks.size * self.dst_block_size_factor
        src_sub_blocks_to_skip = -dst_blocks.size % self.src_block_size_factor

        assert dst_sub_block_count == src_sub_block_count - src_sub_blocks_to_skip

        src_to_dst = np.empty((dst_sub_block_count, 2), dtype=np.int64)
        expand_block_ids(
            src_blocks,
            self.src_block_size_factor,
            src_to_dst[:, 0],
            skip_count=src_sub_blocks_to_skip,
        )
        expand_block_ids(dst_blocks, self.dst_block_size_factor, src_to_dst[:, 1])
        src_to_dst_tensor = torch.from_numpy(src_to_dst)

        stream = self._stream_pool.pop() if self._stream_pool else torch.cuda.Stream()
        event = self._event_pool.pop() if self._event_pool else torch.Event()

        if self.gpu_to_cpu:
            # wait for model computation to finish before offloading
            stream.wait_stream(torch.cuda.current_stream())
        if self._transfers:
            _, _, last_event = self._transfers[-1]
            # assure job will start only after the previous one completes
            stream.wait_event(last_event)
        with torch.cuda.stream(stream):
            for src_tensor, dst_tensor, block_size_in_bytes in zip(
                self.src_tensors,
                self.dst_tensors,
                self.block_size_in_bytes,
            ):
                ops.swap_blocks(
                    src_tensor,
                    dst_tensor,
                    block_size_in_bytes,
                    src_to_dst_tensor,
                )
            event.record(stream)

        self._transfer_events[job_id] = event
        self._transfers.append((job_id, stream, event))

        # success
        return True

    def get_finished(self) -> list[TransferResult]:
        results: list[TransferResult] = []
        while self._transfers and self._transfers[0][2].query():
            job_id, stream, event = self._transfers.popleft()
            results.append((job_id, True))
            self._stream_pool.append(stream)
            self._event_pool.append(event)
            del self._transfer_events[job_id]
        return results

    def wait(self, job_ids: set[int]):
        for job_id in job_ids:
            event = self._transfer_events.get(job_id)
            if event is not None:
                event.synchronize()


class CpuGpuOffloadingHandlers:
    def __init__(
        self,
        gpu_block_size: int,
        cpu_block_size: int,
        num_cpu_blocks: int,
        gpu_caches: dict[str, torch.Tensor],
        attn_backends: dict[str, type[AttentionBackend]],
        elastic_cpu_sidecar_capacity_bytes: int | None = None,
    ):
        assert gpu_caches
        assert cpu_block_size % gpu_block_size == 0
        self.gpu_block_size = gpu_block_size
        self.cpu_block_size = cpu_block_size

        # find kernel block size and determine layout per each gpu tensor
        kernel_block_size: int | None = None
        # list of (gpu_tensor, split_k_and_v)
        parsed_gpu_tensors: list[tuple[torch.Tensor, bool]] = []
        for layer_name, gpu_tensor in gpu_caches.items():
            gpu_shape = gpu_tensor.shape
            attn_backend = attn_backends[layer_name]
            test_shape = attn_backend.get_kv_cache_shape(
                num_blocks=1234, block_size=16, num_kv_heads=8, head_size=256
            )

            has_layers_dim = False
            split_k_and_v = False
            if len(gpu_shape) != len(test_shape):
                # cross-layers tensor
                # shape is (num_blocks, ...)
                assert len(gpu_shape) == len(test_shape) + 1
                has_layers_dim = True
                # prepend a dummy num_layers=80 to test_shape
                test_shape = (80,) + test_shape
            elif test_shape[0] != 1234:
                # shape should be (2, num_blocks, ...)
                assert test_shape[0] == 2
                assert test_shape[1] == 1234
                assert gpu_shape[0] == 2
                split_k_and_v = True

            try:
                kv_cache_stride_order = attn_backend.get_kv_cache_stride_order(
                    include_num_layers_dimension=has_layers_dim
                )
                assert len(kv_cache_stride_order) == len(gpu_shape)
            except (AttributeError, NotImplementedError):
                kv_cache_stride_order = tuple(range(len(gpu_shape)))

            # permute test_shape according to stride_order
            test_shape = tuple(test_shape[i] for i in kv_cache_stride_order)

            # find block_size (16) dimension index
            block_size_idx = test_shape.index(16)
            if kernel_block_size is not None:
                assert kernel_block_size == gpu_shape[block_size_idx]
            else:
                kernel_block_size = gpu_shape[block_size_idx]
                assert gpu_block_size % kernel_block_size == 0

            parsed_gpu_tensors.append((gpu_tensor, split_k_and_v))

        assert kernel_block_size is not None
        cpu_block_size_factor = cpu_block_size // kernel_block_size
        gpu_block_size_factor = gpu_block_size // kernel_block_size
        num_cpu_kernel_blocks = num_cpu_blocks * cpu_block_size_factor
        self.kernel_block_size = kernel_block_size
        self.cpu_block_size_factor = cpu_block_size_factor
        self.gpu_block_size_factor = gpu_block_size_factor
        self.elastic_cpu_sidecar_capacity_bytes = elastic_cpu_sidecar_capacity_bytes

        # allocate cpu tensors
        pin_memory = is_pin_memory_available()
        logger.info("Allocating %d CPU tensors...", len(parsed_gpu_tensors))
        gpu_tensors: list[torch.Tensor] = []
        cpu_tensors: list[torch.Tensor] = []
        for gpu_tensor, split_k_and_v in parsed_gpu_tensors:
            cpu_shape = list(gpu_tensor.shape)
            cpu_shape[1 if split_k_and_v else 0] = num_cpu_kernel_blocks

            logger.debug("Allocating CPU tensor of shape %r", cpu_shape)
            cpu_tensor = torch.zeros(
                cpu_shape,
                dtype=gpu_tensor.dtype,
                device="cpu",
                pin_memory=pin_memory,
            )

            gpu_tensors.extend(gpu_tensor.unbind(0) if split_k_and_v else [gpu_tensor])
            cpu_tensors.extend(cpu_tensor.unbind(0) if split_k_and_v else [cpu_tensor])

        self._cpu_tensors = cpu_tensors

        self.gpu_to_cpu_handler = SingleDirectionOffloadingHandler(
            src_tensors=gpu_tensors,
            dst_tensors=cpu_tensors,
            src_block_size_factor=gpu_block_size_factor,
            dst_block_size_factor=cpu_block_size_factor,
        )

        self.cpu_to_gpu_handler = SingleDirectionOffloadingHandler(
            src_tensors=cpu_tensors,
            dst_tensors=gpu_tensors,
            src_block_size_factor=cpu_block_size_factor,
            dst_block_size_factor=gpu_block_size_factor,
        )

        native_block_size_bytes = sum(self.gpu_to_cpu_handler.block_size_in_bytes)
        self.elastic_cpu_backing_manager = ElasticCPUBackingManager(
            native_block_size_bytes=native_block_size_bytes,
            total_capacity_bytes=self.elastic_cpu_sidecar_capacity_bytes,
        )

    def set_elastic_object_id_namespace(self, namespace: int) -> None:
        native_block_size_bytes = self.elastic_cpu_backing_manager.native_block_size_bytes
        self.elastic_cpu_backing_manager = ElasticCPUBackingManager(
            native_block_size_bytes=native_block_size_bytes,
            object_id_namespace=namespace,
            total_capacity_bytes=self.elastic_cpu_sidecar_capacity_bytes,
        )

    def _get_single_cpu_tensor(self) -> torch.Tensor:
        if len(self._cpu_tensors) != 1:
            raise RuntimeError(
                "ElasticKV batch direct CPU split currently supports exactly one CPU "
                "staging tensor."
            )
        return self._cpu_tensors[0]

    def _validate_cpu_block_sub_index(self, cpu_block_sub_index: int) -> None:
        if cpu_block_sub_index < 0:
            raise ValueError("cpu_block_sub_index must be non-negative")
        max_sub_index = self.cpu_block_size // self.gpu_block_size
        if cpu_block_sub_index >= max_sub_index:
            raise ValueError(
                "cpu_block_sub_index out of range: "
                f"{cpu_block_sub_index} >= {max_sub_index}"
            )

    def _get_cpu_kernel_start(
        self,
        cpu_block_id: int,
        cpu_block_sub_index: int = 0,
    ) -> int:
        self._validate_cpu_block_sub_index(cpu_block_sub_index)
        return (
            cpu_block_id * self.cpu_block_size_factor
            + cpu_block_sub_index * self.gpu_block_size_factor
        )

    def _get_cpu_block_slice(
        self,
        cpu_block_id: int,
        cpu_block_sub_index: int = 0,
    ) -> torch.Tensor:
        cpu_kernel_start = self._get_cpu_kernel_start(
            cpu_block_id=cpu_block_id,
            cpu_block_sub_index=cpu_block_sub_index,
        )
        cpu_tensor = self._get_single_cpu_tensor()
        block_slice = cpu_tensor.narrow(0, cpu_kernel_start, self.gpu_block_size_factor)
        if not block_slice.is_contiguous():
            raise RuntimeError(
                "ElasticKV direct CPU split currently requires a contiguous "
                "block slice."
            )
        return block_slice

    def _get_direct_block_raw_byte_view(
        self,
        cpu_block_id: int,
        cpu_block_sub_index: int = 0,
    ) -> torch.Tensor:
        block_slice = self._get_cpu_block_slice(
            cpu_block_id=cpu_block_id,
            cpu_block_sub_index=cpu_block_sub_index,
        )
        return block_slice.view(torch.uint8).reshape(-1)

    def _iter_batchable_target_groups(
        self,
        targets: Sequence[ElasticKVBackupTarget],
    ) -> list[list[ElasticKVBackupTarget]]:
        groups: list[list[ElasticKVBackupTarget]] = []
        current_group: list[ElasticKVBackupTarget] = []
        prev_kernel_start: int | None = None
        kernel_step = self.gpu_block_size_factor

        for target in targets:
            kernel_start = self._get_cpu_kernel_start(
                target.cpu_block_id,
                target.cpu_block_sub_index,
            )
            if (
                not current_group
                or prev_kernel_start is None
                or kernel_start != prev_kernel_start + kernel_step
            ):
                if current_group:
                    groups.append(current_group)
                current_group = [target]
            else:
                current_group.append(target)
            prev_kernel_start = kernel_start

        if current_group:
            groups.append(current_group)
        return groups

    def _backup_target_group_batch_to_elastic_cpu(
        self,
        targets: Sequence[ElasticKVBackupTarget],
    ) -> list[ElasticKVBackupCompletedEvent]:
        if not targets:
            return []
        if len(targets) == 1:
            return [
                self.backup_block_to_elastic_cpu(
                    request_id=targets[0].request_id,
                    logical_block_id_in_req=targets[0].logical_block_id_in_req,
                    native_block_id=targets[0].native_block_id,
                    cpu_block_id=targets[0].cpu_block_id,
                    cpu_block_sub_index=targets[0].cpu_block_sub_index,
                )
            ]

        start_kernel = self._get_cpu_kernel_start(
            targets[0].cpu_block_id,
            targets[0].cpu_block_sub_index,
        )
        cpu_tensor = self._get_single_cpu_tensor()
        block_batch = cpu_tensor.narrow(
            0,
            start_kernel,
            len(targets) * self.gpu_block_size_factor,
        )
        if not block_batch.is_contiguous():
            raise RuntimeError(
                "ElasticKV batch direct CPU split currently requires a contiguous "
                "batch block slice."
            )

        raw_view = block_batch.view(torch.uint8).reshape(
            len(targets),
            self.elastic_cpu_backing_manager.native_block_size_bytes,
        )
        object_ids = self.elastic_cpu_backing_manager.store_split_block_batch_from_raw_byte_view(
            raw_bytes=raw_view,
            request_ids=[target.request_id for target in targets],
            logical_block_ids_in_req=[
                target.logical_block_id_in_req for target in targets
            ],
            source_cpu_block_ids=[target.cpu_block_id for target in targets],
            source_native_block_ids=[target.native_block_id for target in targets],
        )
        return [
            ElasticKVBackupCompletedEvent(
                request_id=target.request_id,
                logical_block_id_in_req=target.logical_block_id_in_req,
                native_block_id=target.native_block_id,
                base_object_id=base_object_id,
                refine_object_id=refine_object_id,
            )
            for target, (base_object_id, refine_object_id) in zip(targets, object_ids)
        ]

    def read_full_block_bytes(
        self,
        cpu_block_id: int,
        cpu_block_sub_index: int = 0,
    ) -> torch.Tensor:
        if cpu_block_sub_index < 0:
            raise ValueError("cpu_block_sub_index must be non-negative")
        max_sub_index = self.cpu_block_size // self.gpu_block_size
        if cpu_block_sub_index >= max_sub_index:
            raise ValueError(
                "cpu_block_sub_index out of range: "
                f"{cpu_block_sub_index} >= {max_sub_index}"
            )

        cpu_kernel_start = (
            cpu_block_id * self.cpu_block_size_factor
            + cpu_block_sub_index * self.gpu_block_size_factor
        )
        full_block_parts: list[torch.Tensor] = []
        for tensor in self._cpu_tensors:
            tensor_slice = tensor.narrow(
                0, cpu_kernel_start, self.gpu_block_size_factor
            ).contiguous()
            raw_bytes = tensor_to_raw_byte_tensor(tensor_slice)
            full_block_parts.append(raw_bytes)

        return torch.cat(full_block_parts, dim=0)

    def backup_block_to_elastic_cpu(
        self,
        request_id: str,
        logical_block_id_in_req: int,
        native_block_id: int,
        cpu_block_id: int,
        cpu_block_sub_index: int = 0,
    ) -> ElasticKVBackupCompletedEvent:
        raw_bytes = self._get_direct_block_raw_byte_view(
            cpu_block_id=cpu_block_id,
            cpu_block_sub_index=cpu_block_sub_index,
        )
        base_object_id, refine_object_id = (
            self.elastic_cpu_backing_manager.store_split_block_from_raw_byte_view(
                raw_bytes=raw_bytes,
                request_id=request_id,
                logical_block_id_in_req=logical_block_id_in_req,
                source_cpu_block_id=cpu_block_id,
                source_native_block_id=native_block_id,
            )
        )
        return ElasticKVBackupCompletedEvent(
            request_id=request_id,
            logical_block_id_in_req=logical_block_id_in_req,
            native_block_id=native_block_id,
            base_object_id=base_object_id,
            refine_object_id=refine_object_id,
        )

    def backup_blocks_to_elastic_cpu(
        self,
        targets: Sequence[ElasticKVBackupTarget],
    ) -> ElasticBackupBatchResult:
        self._get_single_cpu_tensor()
        completed_targets: list[ElasticKVBackupTarget] = []
        events: list[ElasticKVBackupCompletedEvent] = []
        batch_groups = 0
        batch_blocks = 0
        single_split_fallback_blocks = 0
        capacity_skipped_blocks = 0

        for target_group in self._iter_batchable_target_groups(targets):
            if len(target_group) == 1:
                single_split_fallback_blocks += 1
                try:
                    group_events = self._backup_target_group_batch_to_elastic_cpu(
                        target_group
                    )
                except MemoryError:
                    capacity_skipped_blocks += 1
                    continue
                completed_targets.extend(target_group)
                events.extend(group_events)
                continue

            try:
                batch_events = self._backup_target_group_batch_to_elastic_cpu(target_group)
            except MemoryError:
                for target in target_group:
                    single_split_fallback_blocks += 1
                    try:
                        event = self.backup_block_to_elastic_cpu(
                            request_id=target.request_id,
                            logical_block_id_in_req=target.logical_block_id_in_req,
                            native_block_id=target.native_block_id,
                            cpu_block_id=target.cpu_block_id,
                            cpu_block_sub_index=target.cpu_block_sub_index,
                        )
                    except MemoryError:
                        capacity_skipped_blocks += 1
                        continue
                    completed_targets.append(target)
                    events.append(event)
                continue
            except RuntimeError as exc:
                if "contiguous batch block slice" not in str(exc):
                    raise
                for target in target_group:
                    single_split_fallback_blocks += 1
                    try:
                        event = self.backup_block_to_elastic_cpu(
                            request_id=target.request_id,
                            logical_block_id_in_req=target.logical_block_id_in_req,
                            native_block_id=target.native_block_id,
                            cpu_block_id=target.cpu_block_id,
                            cpu_block_sub_index=target.cpu_block_sub_index,
                        )
                    except MemoryError:
                        capacity_skipped_blocks += 1
                        continue
                    completed_targets.append(target)
                    events.append(event)
                continue

            batch_groups += 1
            batch_blocks += len(target_group)
            completed_targets.extend(target_group)
            events.extend(batch_events)

        return ElasticBackupBatchResult(
            completed_targets=completed_targets,
            events=events,
            batch_groups=batch_groups,
            batch_blocks=batch_blocks,
            single_split_fallback_blocks=single_split_fallback_blocks,
            capacity_skipped_blocks=capacity_skipped_blocks,
        )

    def verify_round_trip_for_block(
        self,
        cpu_block_id: int,
        cpu_block_sub_index: int = 0,
    ) -> bool:
        raw_bytes = self.read_full_block_bytes(cpu_block_id, cpu_block_sub_index)
        base_obj, refine_obj = self.elastic_cpu_backing_manager.store_split_block(
            raw_bytes=raw_bytes,
            request_id="__round_trip__",
            logical_block_id_in_req=-1,
            source_cpu_block_id=cpu_block_id,
            source_native_block_id=-1,
        )
        base = self.elastic_cpu_backing_manager.get_object(base_obj)
        refine = self.elastic_cpu_backing_manager.get_object(refine_obj)
        assert base is not None and refine is not None
        reconstructed = reconstruct_full_block_bytes_from_base_refine(
            base.data, refine.data
        )
        self.elastic_cpu_backing_manager.free_object(base_obj)
        self.elastic_cpu_backing_manager.free_object(refine_obj)
        return torch.equal(raw_bytes, reconstructed)

    def get_elastic_cpu_backing_stats(self) -> ElasticCPUBackingStats:
        return self.elastic_cpu_backing_manager.stats()
