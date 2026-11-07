#!/usr/bin/env python3
"""Future A100 acceptance checks, NOT a CPU test or a performance benchmark.

Requires --run-on-a100 and the source/wheel launcher. No torch/vLLM/FlashInfer
import or device query happens before that explicit opt-in is checked.
"""

import argparse
import json
import os
from types import SimpleNamespace
from unittest.mock import patch


def run_case(torch, case, scales, device):
    from flashinfer import (
        BatchDecodeWithPagedKVCacheWrapper,
        BatchPrefillWithPagedKVCacheWrapper,
    )

    from vllm.v1.attention.backends.flashinfer import FlashInferImpl
    from vllm.v1.attention.backends.static_fp8_triton import (
        StaticFP8TritonImpl,
        write_static_fp8_kv,
    )
    from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata

    # Match native layer._{k,v}_scale_float, which comes from the FP32
    # scale buffers. A Python 0.7 literal has more precision than that buffer.
    scales = tuple(
        torch.tensor(s, dtype=torch.float32, device="cpu").item() for s in scales
    )
    query_lengths, lengths, group, block, window = case
    # GQA cases use Llama-3.1-8B's actual 32 Q heads / 8 KV heads.
    kv_heads, dim, segments = (1 if group == 8 else 8), 128, 16
    heads = kv_heads * group
    page_counts = [(length + block - 1) // block for length in lengths]
    pages = sum(page_counts)
    permutation = torch.randperm(pages, device="cpu").tolist()
    table = torch.full(
        (len(lengths), max(page_counts)), -1, dtype=torch.int32, device="cpu"
    )
    slots, current_rows = [], []
    cursor = row = 0
    for seq, (qlen, length, count) in enumerate(
        zip(query_lengths, lengths, page_counts)
    ):
        physical = permutation[cursor : cursor + count]
        table[seq, :count] = torch.tensor(physical, dtype=torch.int32, device="cpu")
        for position in range(length):
            slots.append(physical[position // block] * block + position % block)
        current_rows.extend(range(row + length - qlen, row + length))
        row += length
        cursor += count
    k = torch.randn(sum(lengths) + 1, kv_heads, dim, dtype=torch.float16, device=device)
    v = torch.randn_like(k)
    # Include a padded row to check the native writer's -1 slot handling.
    full_slots = torch.tensor([*slots, -1], dtype=torch.int64, device=device)
    ks, vs = (torch.tensor(s, dtype=torch.float32, device=device) for s in scales)
    shape = (pages, 2, block, kv_heads, dim)
    reference_cache = torch.zeros(shape, dtype=torch.uint8, device=device)
    actual_cache = torch.zeros_like(reference_cache)
    # Reference is the exact native FlashInferImpl writer operation.
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        k,
        v,
        reference_cache[:, 0],
        reference_cache[:, 1],
        full_slots,
        "fp8",
        ks,
        vs,
    )
    write_static_fp8_kv(k, v, actual_cache, full_slots, "fp8", ks, vs)
    if not torch.equal(reference_cache, actual_cache):
        raise AssertionError("KV cache bytes differ from the native writer")
    starts_cpu = (
        torch.tensor([0, *query_lengths], dtype=torch.int32, device="cpu")
        .cumsum(0)
        .to(torch.int32)
    )
    lengths_gpu, starts = (
        torch.tensor(lengths, dtype=torch.int32, device=device),
        starts_cpu.to(device),
    )
    indices_cpu = torch.tensor(permutation, dtype=torch.int32, device="cpu")
    indptr = (
        torch.tensor([0, *page_counts], dtype=torch.int32, device="cpu")
        .cumsum(0)
        .to(torch.int32)
    )
    last_page = torch.tensor(
        [(n - 1) % block + 1 for n in lengths], dtype=torch.int32, device="cpu"
    )
    q = torch.randn(sum(query_lengths), heads, dim, dtype=torch.float16, device=device)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    common_plan = dict(
        num_qo_heads=heads,
        num_kv_heads=kv_heads,
        page_size=block,
        q_data_type=torch.float16,
        kv_data_type=torch.float8_e4m3fn,
        pos_encoding_mode="NONE",
        sm_scale=dim**-0.5,
        window_left=window - 1 if window else -1,
    )
    if max(query_lengths) == 1:
        wrapper = BatchDecodeWithPagedKVCacheWrapper(
            workspace, "NHD", use_tensor_cores=True
        )
        wrapper.plan(
            indptr, indices_cpu.to(device), last_page, head_dim=dim, **common_plan
        )
    else:
        wrapper = BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
        wrapper.plan(
            starts_cpu,
            indptr,
            indices_cpu.to(device),
            last_page,
            head_dim_qk=dim,
            causal=True,
            **common_plan,
        )
    expected = wrapper.run(
        q,
        reference_cache.view(torch.float8_e4m3fn),
        k_scale=scales[0],
        v_scale=scales[1],
    )
    impl = StaticFP8TritonImpl(
        heads, dim, dim**-0.5, kv_heads, None, window or None, "fp8"
    )
    if impl.supports_quant_query_input:
        raise AssertionError("Query quantization unexpectedly enabled")
    current = torch.tensor(current_rows, dtype=torch.int64, device=device)
    layer = SimpleNamespace(_k_scale=ks, _v_scale=vs)
    reports = []
    for segmented in (False, True) if max(query_lengths) == 1 else (False,):
        metadata = TritonAttentionMetadata(
            num_actual_tokens=q.shape[0],
            max_query_len=max(query_lengths),
            query_start_loc=starts,
            max_seq_len=max(lengths),
            seq_lens=lengths_gpu,
            block_table=table.to(device),
            slot_mapping=torch.tensor(
                [slots[i] for i in current_rows], dtype=torch.int64, device=device
            ),
            seq_threshold_3D=128 if segmented else 0,
            num_par_softmax_segments=segments,
            softmax_segm_output=torch.empty(
                (len(lengths), heads, segments, dim), dtype=torch.float32, device=device
            ),
            softmax_segm_max=torch.empty(
                (len(lengths), heads, segments), dtype=torch.float32, device=device
            ),
            softmax_segm_expsum=torch.empty(
                (len(lengths), heads, segments), dtype=torch.float32, device=device
            ),
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
        )
        actual = torch.empty_like(q)

        # The reference has finished. Any hidden FlashInfer attention call in
        # the custom path must fail, while its native cache writer stays usable.
        def forbidden(*args, **kwargs):
            raise AssertionError("Custom backend called FlashInfer attention")

        with (
            patch.object(BatchDecodeWithPagedKVCacheWrapper, "run", forbidden),
            patch.object(BatchPrefillWithPagedKVCacheWrapper, "run", forbidden),
            patch.object(FlashInferImpl, "forward", forbidden),
        ):
            impl.forward(
                layer, q, k[current], v[current], actual_cache, metadata, output=actual
            )
        torch.cuda.synchronize()
        if not torch.equal(reference_cache, actual_cache):
            raise AssertionError("Backend forward changed native KV bytes")
        difference = (actual.float() - expected.float()).abs()
        relative = difference / expected.float().abs().clamp_min(1e-3)
        reports.append(
            {
                "segmented": segmented,
                "device": str(device),
                "max_abs": difference.max().item(),
                "mean_abs": difference.mean().item(),
                "max_rel_floor_1e-3": relative.max().item(),
                "abs_p50_p90_p99": torch.quantile(
                    difference.flatten(), torch.tensor([0.5, 0.9, 0.99], device=device)
                ).tolist(),
                "q_dtype": str(q.dtype),
                "cache_dtype": str(actual_cache.dtype),
                "cache_bytes_per_element": actual_cache.element_size(),
                "out_dtype": str(actual.dtype),
                "kv_bytes_equal": True,
            }
        )
        print(
            json.dumps({"case": case, "scales": scales, "results": reports[-1]}),
            flush=True,
        )
        # Initial acceptance threshold, not a claim of measured GPU agreement.
        # Investigate failures; never widen this merely to obtain a pass.
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.002)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-on-a100", action="store_true")
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Logical CUDA device within the existing allocation",
    )
    args = parser.parse_args()
    if not args.run_on_a100:
        parser.error("This GPU acceptance tool requires explicit --run-on-a100")
    if os.environ.get("STATIC_FP8_TRITON_RUNTIME") != "1":
        parser.error(
            "Use tools/run_static_fp8_triton.py --allow-gpu-execution "
            "-- --python-script ..."
        )
    import torch

    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None:
        parser.error("--device must be cuda:<logical index>")
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (
        8,
        0,
    ) or "A100" not in torch.cuda.get_device_name(device):
        raise RuntimeError(
            "This acceptance matrix is specifically for NVIDIA A100 SM80"
        )
    torch.manual_seed(309)
    cases = [
        ([1, 17, 65], [1, 17, 65], 4, 16, 0),
        ([3, 8, 1], [19, 65, 513], 4, 16, 0),
        ([1, 1, 1], [1, 17, 513], 4, 16, 0),
        ([1, 1], [35, 513], 4, 16, 5),
        ([5, 1], [65, 513], 8, 32, 0),
    ]
    for case in cases:
        for scales in ((1.0, 1.0), (0.7, 1.3)):
            run_case(torch, case, scales, device)


if __name__ == "__main__":
    main()
