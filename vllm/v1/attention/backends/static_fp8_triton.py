# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static E4M3FN paged KV with FP16 Q, including on NVIDIA SM80.

The native CUDA cache writer owns quantization. Attention uses the original
Triton 2D/segmented-3D algorithm with its uint8 E4M3FN specialization; it
never dispatches FlashInfer attention or materializes a dequantized cache.
"""

import math
from typing import ClassVar

import torch

from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadata,
    TritonAttentionMetadataBuilder,
)
from vllm.v1.attention.ops.triton_unified_attention import unified_attention

logger = init_logger(__name__)


def write_static_fp8_kv(
    key, value, kv_cache, slot_mapping, cache_dtype, k_scale, v_scale
):
    """The exact writer call used by FlashInferImpl, with the same NHD views.

    Exposed for byte-for-byte acceptance checks. The caller supplies the same
    FP16 input rows (possibly padded), int64 slot mapping, and FP32 scales.
    No Python float8 cast, additional calibration, or copy is performed.
    """
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        key,
        value,
        kv_cache[:, 0],
        kv_cache[:, 1],
        slot_mapping,
        cache_dtype,
        k_scale,
        v_scale,
    )


class StaticFP8TritonMetadataBuilder(TritonAttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        parallel = vllm_config.parallel_config
        if (
            parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
        ):
            raise NotImplementedError(
                "STATIC_FP8_TRITON does not support context parallel attention"
            )
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)


class StaticFP8TritonBackend(TritonAttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["fp8", "fp8_e4m3"]

    @staticmethod
    def get_name() -> str:
        return "STATIC_FP8_TRITON"

    @staticmethod
    def get_impl_cls():
        return StaticFP8TritonImpl

    @staticmethod
    def get_builder_cls():
        return StaticFP8TritonMetadataBuilder

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in (64, 128, 256)

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability >= DeviceCapability(8, 0)

    @classmethod
    def supports_sink(cls) -> bool:
        return False

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return False

    @classmethod
    def supports_alibi_sqrt(cls) -> bool:
        return False

    @classmethod
    def get_required_kv_cache_layout(cls):
        return "NHD"


class StaticFP8TritonImpl(TritonAttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: int | None = None,
        sinks: torch.Tensor | None = None,
        use_alibi_sqrt: bool = False,
    ) -> None:
        if not current_platform.is_cuda():
            raise NotImplementedError("STATIC_FP8_TRITON requires NVIDIA CUDA")
        if kv_cache_dtype not in ("fp8", "fp8_e4m3"):
            raise ValueError("STATIC_FP8_TRITON requires fp8/fp8_e4m3 E4M3FN KV")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError("STATIC_FP8_TRITON requires decoder attention")
        if alibi_slopes is not None or use_alibi_sqrt or sinks is not None:
            raise NotImplementedError("STATIC_FP8_TRITON has no ALiBi or sinks")
        if logits_soft_cap not in (None, 0, 0.0):
            raise NotImplementedError("STATIC_FP8_TRITON has no logits softcap")
        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError("STATIC_FP8_TRITON has no cross-layer KV sharing")
        if not StaticFP8TritonBackend.supports_head_size(head_size):
            raise ValueError("STATIC_FP8_TRITON head size must be 64, 128, or 256")
        if num_kv_heads <= 0 or num_heads <= 0 or num_heads % num_kv_heads:
            raise ValueError("Query heads must be a positive multiple of KV heads")
        group_size = num_heads // num_kv_heads
        if group_size & (group_size - 1):
            raise NotImplementedError(
                "STATIC_FP8_TRITON requires power-of-two GQA groups"
            )
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Attention scale must be finite and positive")
        if sliding_window is not None and sliding_window <= 0:
            raise ValueError("sliding_window must be positive or None")
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            sinks,
            use_alibi_sqrt,
        )
        # Attention.__init__ reads this AFTER the implementation constructor,
        # before deciding whether to create QuantFP8 for Q. Never enable it.
        self.supports_quant_query_input = False
        logger.info_once(
            "STATIC_FP8_TRITON: FP16 Q/output, uint8 E4M3FN KV, native CUDA "
            "writer, Triton 2D/3D uint8 specialization; source=%s",
            __file__,
        )

    def fused_output_quant_supported(self, quant_key):
        return False

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata | None,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output is None:
            raise ValueError("STATIC_FP8_TRITON requires an output buffer")
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("STATIC_FP8_TRITON has no output quantization")
        if query.dtype != torch.float16 or output.dtype != torch.float16:
            raise ValueError("STATIC_FP8_TRITON requires FP16 Q and output")
        if query.ndim != 3 or query.shape[1:] != (self.num_heads, self.head_size):
            raise ValueError("Query shape must be [tokens, query_heads, head_size]")
        if (
            output.shape != query.shape
            or query.stride(-1) != 1
            or output.stride(-1) != 1
        ):
            raise ValueError(
                "Output must match Q; the head dimension must be contiguous"
            )
        if attn_metadata is None:
            # vLLM's memory-profiling forward has no initialized paged cache.
            return output.fill_(0)
        if attn_metadata.use_cascade or attn_metadata.mm_prefix_range is not None:
            raise NotImplementedError("STATIC_FP8_TRITON has no cascade or PrefixLM")
        if query.device.type != "cuda" or output.device != query.device:
            raise ValueError("Q and output must reside on the same CUDA device")
        if kv_cache.dtype != torch.uint8 or kv_cache.ndim != 5:
            raise ValueError("KV must be a uint8 [blocks, 2, tokens, heads, dim] cache")
        if kv_cache.shape[1] != 2 or kv_cache.shape[3:] != (
            self.num_kv_heads,
            self.head_size,
        ):
            raise ValueError("KV cache shape does not match this attention layer")
        block_size = kv_cache.shape[2]
        span = self.num_kv_heads * self.head_size
        if (
            block_size % 16
            or kv_cache.stride()[1:] != (block_size * span, span, self.head_size, 1)
            or kv_cache.stride(0) < 2 * block_size * span
        ):
            raise ValueError(
                "KV requires native NHD pages and block size multiple of 16"
            )
        if kv_cache.device != query.device:
            raise ValueError("KV cache and Q must be on the same CUDA device")
        if key is None or value is None:
            raise ValueError("K and V inputs are required; KV sharing is unsupported")
        for name, tensor in (("K", key), ("V", value)):
            if (
                tensor.dtype != torch.float16
                or tensor.device != query.device
                or tensor.ndim != 3
                or tensor.shape[1:] != (self.num_kv_heads, self.head_size)
                or tensor.stride()[1:] != (self.head_size, 1)
            ):
                raise ValueError(
                    f"{name} must be FP16 [tokens, kv_heads, dim] with contiguous heads"
                )
        for name, tensor in (("K scale", layer._k_scale), ("V scale", layer._v_scale)):
            if (
                tensor.dtype != torch.float32
                or tensor.numel() != 1
                or tensor.device != query.device
            ):
                raise ValueError(f"{name} must be a single FP32 value on the Q device")
        for name, tensor, dtype, rank in (
            ("block table", attn_metadata.block_table, torch.int32, 2),
            ("sequence lengths", attn_metadata.seq_lens, torch.int32, 1),
            ("query starts", attn_metadata.query_start_loc, torch.int32, 1),
            ("slot mapping", attn_metadata.slot_mapping, torch.int64, 1),
        ):
            if (
                tensor.dtype != dtype
                or tensor.device != query.device
                or tensor.ndim != rank
                or tensor.stride(-1) != 1
            ):
                raise ValueError(f"Invalid {name} dtype/device/stride")
        sequences = attn_metadata.seq_lens.numel()
        if (
            attn_metadata.block_table.shape[0] != sequences
            or attn_metadata.query_start_loc.numel() != sequences + 1
        ):
            raise ValueError("Metadata has inconsistent request counts")
        tokens = attn_metadata.num_actual_tokens
        slots = attn_metadata.slot_mapping.numel()
        if not 0 <= tokens <= query.shape[0] or not tokens <= slots <= min(
            key.shape[0], value.shape[0]
        ):
            raise ValueError("Token counts and slot mapping exceed the input buffers")
        if tokens == 0:
            return output
        write_static_fp8_kv(
            key,
            value,
            kv_cache,
            attn_metadata.slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )
        key_cache, value_cache = kv_cache.unbind(1)
        unified_attention(
            q=query[:tokens],
            k=key_cache,
            v=value_cache,
            out=output[:tokens],
            cu_seqlens_q=attn_metadata.query_start_loc,
            max_seqlen_q=attn_metadata.max_query_len,
            seqused_k=attn_metadata.seq_lens,
            max_seqlen_k=attn_metadata.max_seq_len,
            softmax_scale=self.scale,
            causal=True,
            window_size=self.sliding_window,
            block_table=attn_metadata.block_table,
            softcap=0.0,
            q_descale=None,
            k_descale=layer._k_scale,
            v_descale=layer._v_scale,
            seq_threshold_3D=attn_metadata.seq_threshold_3D,
            num_par_softmax_segments=attn_metadata.num_par_softmax_segments,
            softmax_segm_output=attn_metadata.softmax_segm_output,
            softmax_segm_max=attn_metadata.softmax_segm_max,
            softmax_segm_expsum=attn_metadata.softmax_segm_expsum,
            static_fp8_kv=True,
        )
        return output
