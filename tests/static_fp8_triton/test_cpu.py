"""CPU-only tests; no platform probing, GPU compilation, or CUDA invocation."""

import ast
import hashlib
import math
import unittest
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import Mock, patch

import numpy as np
import torch
from cpu_kernel import ROOT, load_kernels, tensor


def setUpModule():
    # Fail loudly if a future edit accidentally turns this into a GPU test.
    torch.set_num_threads(1)
    for name in ("_lazy_init", "is_available", "device_count", "get_device_capability"):
        guard = patch.object(
            torch.cuda, name, side_effect=AssertionError("GPU call in CPU tests")
        )
        guard.start()
        unittest.addModuleCleanup(guard.stop)


def reference_decode(encoded):
    # Independent reference: PyTorch's CPU float8 conversion, not our bit logic.
    values = torch.from_numpy(np.asarray(encoded).copy()).view(torch.float8_e4m3fn)
    return values.to(torch.float16).numpy()


def fixture(
    query_lengths,
    sequence_lengths,
    kv_heads=2,
    group=4,
    dim=64,
    block=16,
    magnitude_limit=80,
):
    rng = np.random.default_rng(309)
    counts = [(length + block - 1) // block for length in sequence_lengths]
    pages = sum(counts)
    cache = tensor(
        rng.integers(0, magnitude_limit, (pages, 2, block, kv_heads, dim), np.uint8)
    )
    cache |= tensor(rng.integers(0, 2, cache.shape, np.uint8) << 7)
    table = tensor(np.full((len(counts), max(counts)), -1, np.int32))
    shuffled = rng.permutation(pages)
    cursor = 0
    for row, count in enumerate(counts):
        table[row, :count] = shuffled[cursor : cursor + count]
        cursor += count
    starts = tensor(np.cumsum([0, *query_lengths]), np.int32)
    q = tensor(
        rng.normal(0, 0.15, (sum(query_lengths), kv_heads * group, dim)), np.float16
    )
    return q, cache, table, starts, tensor(sequence_lengths, np.int32)


def reference_attention(q, cache, table, starts, lengths, k_scale, v_scale, window):
    outputs = np.zeros(q.shape, np.float16)
    roundoff_budget = np.zeros(q.shape, np.float32)
    decoded = reference_decode(cache)
    block, kv_heads, dim = cache.shape[2:]
    group = q.shape[1] // kv_heads
    for sequence, length in enumerate(lengths):
        begin, end = int(starts[sequence]), int(starts[sequence + 1])
        past = int(length) - (end - begin)
        for local_query, token in enumerate(range(begin, end)):
            absolute = past + local_query
            positions = list(
                range(max(0, absolute - window + 1) if window else 0, absolute + 1)
            )
            for head in range(q.shape[1]):
                kv_head = head // group
                k, v = (
                    torch.from_numpy(
                        np.stack(
                            [
                                decoded[
                                    table[sequence, p // block],
                                    kind,
                                    p % block,
                                    kv_head,
                                ]
                                for p in positions
                            ]
                        )
                    ).float()
                    for kind in (0, 1)
                )
                query = torch.from_numpy(np.asarray(q[token, head]).copy()).float()
                logits = (k @ query) * (dim**-0.5 * k_scale)
                probabilities = torch.softmax(logits, dim=0)
                result = probabilities @ v
                # FlashInfer stores FP16 before its post-attention V scale.
                outputs[token, head] = (result.half().float() * v_scale).half().numpy()
                # A separate stress-test envelope for comparing FP16 PV with an
                # ideal FP32 reference, especially when large V values cancel.
                # RN FP16 error <= 2^-11 * |p| + 2^-25. Online rescaling factors
                # are <= 1 and its final softmax denominator >= 1. Include the
                # output rounding stages and the ordinary FP32 absolute budget.
                pv_rounding = 2**-11 * (probabilities @ v.abs())
                underflow = 2**-25 * v.abs().sum(0)
                output_rounding = 4 * 2**-11 * result.abs()
                roundoff_budget[token, head] = (
                    0.002 + abs(v_scale) * (pv_rounding + underflow + output_rounding)
                ).numpy()
    return outputs, roundoff_budget


class DecoderTests(unittest.TestCase):
    def test_all_256_encodings_against_cpu_pytorch(self):
        namespace, _ = load_kernels()
        encoded = tensor(np.arange(256, dtype=np.uint8))
        actual = namespace["decode_e4m3fn"](encoded)
        expected = reference_decode(encoded)
        finite = ~np.isnan(expected)
        self.assertEqual(actual.dtype, np.dtype(np.float16))
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        np.testing.assert_array_equal(
            actual[finite].view(np.uint16), expected[finite].view(np.uint16)
        )
        self.assertEqual(actual[0].view(np.uint16), 0)
        self.assertEqual(actual[128].view(np.uint16), 0x8000)
        self.assertEqual(float(actual[1]), 2**-9)
        self.assertEqual(float(actual[7]), 7 * 2**-9)
        self.assertEqual(float(actual[126]), 448.0)
        self.assertEqual(float(actual[254]), -448.0)
        self.assertEqual(actual[127].view(np.uint16), 0x7E00)
        self.assertEqual(actual[255].view(np.uint16), 0xFE00)

    def test_decode_preserves_preoptimization_bits(self):
        namespace, _ = load_kernels()
        tl = namespace["tl"]

        # Reference decoder from fd8144f. Keep the separate subnormal path
        # here so the bitwise comparison also works in a shallow checkout.
        def previous_decode(encoded):
            bits = tl.cast(encoded, tl.uint16)
            sign = (bits & 0x80) << 8
            magnitude = bits & 0x7F
            exponent = magnitude >> 3
            mantissa = magnitude & 7
            normal = ((exponent + 8) << 10) | (mantissa << 7)
            subnormal = tl.cast(
                tl.cast(mantissa, tl.float32) * 0.001953125, tl.float16
            )
            subnormal_bits = tl.cast(subnormal, tl.uint16, bitcast=True)
            half_bits = tl.where(exponent == 0, subnormal_bits, normal) | sign
            half_bits = tl.where(magnitude == 0x7F, 0x7E00 | sign, half_bits)
            return tl.cast(tl.cast(half_bits, tl.uint16), tl.float16, bitcast=True)

        encoded = tensor(np.arange(256, dtype=np.uint8))
        actual = namespace["decode_e4m3fn"](encoded)
        expected = previous_decode(encoded)
        np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))

    def test_scale_after_fp16_output_rounding(self):
        namespace, _ = load_kernels()
        values = tensor([0.123456, -1.0007, 447.9, 0.000013], np.float32)
        scale = tensor([0.7], np.float32)
        from cpu_kernel import pointer

        actual = namespace["scale_static_fp8_output"](values, pointer(scale))
        expected = values.astype(np.float16).astype(np.float32) * scale[0]
        np.testing.assert_array_equal(actual, expected)


class AttentionTests(unittest.TestCase):
    def test_native_functions_are_unchanged_when_static_fp8_is_disabled(self):
        relative = "vllm/v1/attention/ops/triton_unified_attention.py"

        # Fingerprints of the native function ASTs before adding Static FP8
        # (b6f3e6c). Ignore locations and empty type_params added in Python 3.12.
        def fields(node):
            if isinstance(node, ast.AST):
                return (
                    type(node).__name__,
                    tuple(
                        (key, fields(value))
                        for key, value in ast.iter_fields(node)
                        if key != "type_params" or value
                    ),
                )
            if isinstance(node, list):
                return tuple(map(fields, node))
            return node

        native_sha256 = {
            "kernel_unified_attention_2d": (
                "68db8dbdb5edcb41608ee8d69726dab5a7e7c87beec59628342f39a4245e6da9"
            ),
            "kernel_unified_attention_3d": (
                "9acb401ef52f528b2f7230cd5e0d48e42263c3b9004a2a6f5c6088b01ef1585e"
            ),
            "reduce_segments": (
                "15fbf603767b8b98a121f1386ac2c3bb2967219f9cb5c1d8fd44db46f86d3ae4"
            ),
            "unified_attention": (
                "5bd3193d233ffc73d68e4816061a73544591f1517203e812b07a538bbfe22187"
            ),
        }
        current = ast.parse((ROOT / relative).read_text())

        class SpecializeNative(ast.NodeTransformer):
            def visit_If(self, node):
                if isinstance(node.test, ast.Name) and node.test.id in (
                    "STATIC_FP8_KV",
                    "static_fp8_kv",
                ):
                    return [self.visit(statement) for statement in node.orelse]
                return self.generic_visit(node)

            def visit_FunctionDef(self, node):
                self.generic_visit(node)
                additions = {"STATIC_FP8_KV", "static_fp8_kv"}
                if node.name == "reduce_segments":
                    additions.add("v_scale")
                while node.args.args and node.args.args[-1].arg in additions:
                    node.args.args.pop()
                    node.args.defaults.pop()
                return node

            def visit_Call(self, node):
                self.generic_visit(node)
                removed = {"STATIC_FP8_KV"}
                if (
                    isinstance(node.func, ast.Subscript)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "reduce_segments"
                ):
                    removed.add("v_scale")
                node.keywords = [kw for kw in node.keywords if kw.arg not in removed]
                return node

        new = {n.name: n for n in current.body if isinstance(n, ast.FunctionDef)}
        for name, expected in native_sha256.items():
            with self.subTest(function=name):
                specialized = SpecializeNative().visit(new[name])
                actual = hashlib.sha256(repr(fields(specialized)).encode()).hexdigest()
                self.assertEqual(actual, expected)

    def run_case(
        self,
        q_lengths,
        lengths,
        *,
        group=4,
        kv_heads=2,
        dim=64,
        block=16,
        segmented=False,
        window=0,
        scales=(0.7, 1.3),
        padding=0,
        magnitude_limit=80,
        check_fp16_roundoff_budget=False,
    ):
        namespace, calls = load_kernels()
        q, cache, table, starts, seq_lens = fixture(
            q_lengths, lengths, kv_heads, group, dim, block, magnitude_limit
        )
        if padding:
            q = tensor(
                np.concatenate([q, np.zeros((padding, *q.shape[1:]), np.float16)])
            )
        output = tensor(np.full(q.shape, np.nan, np.float16))
        segments = 16
        buffers = dict(
            seq_threshold_3D=128 if segmented else 0,
            num_par_softmax_segments=segments,
            softmax_segm_output=tensor(
                np.full((len(lengths), q.shape[1], segments, dim), np.nan, np.float32)
            ),
            softmax_segm_max=tensor(
                np.full((len(lengths), q.shape[1], segments), np.nan, np.float32)
            ),
            softmax_segm_expsum=tensor(
                np.full((len(lengths), q.shape[1], segments), np.nan, np.float32)
            ),
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            namespace["unified_attention"](
                q=q,
                k=cache[:, 0],
                v=cache[:, 1],
                out=output,
                cu_seqlens_q=starts,
                max_seqlen_q=max(q_lengths),
                seqused_k=seq_lens,
                max_seqlen_k=max(lengths),
                softmax_scale=dim**-0.5,
                causal=True,
                window_size=(window - 1, 0) if window else (-1, -1),
                block_table=table,
                softcap=0.0,
                q_descale=None,
                k_descale=tensor([scales[0]], np.float32),
                v_descale=tensor([scales[1]], np.float32),
                static_fp8_kv=True,
                **buffers,
            )
        expected, roundoff_budget = reference_attention(
            q, cache, table, starts, seq_lens, *scales, window
        )
        if check_fp16_roundoff_budget:
            # This only applies to the explicit extreme-range CPU stress test;
            # it does not relax the FlashInfer GPU acceptance threshold.
            np.testing.assert_array_less(
                np.abs(output.astype(np.float32) - expected.astype(np.float32)),
                roundoff_budget,
            )
        else:
            np.testing.assert_allclose(output, expected, atol=0.002, rtol=0.002)
        self.assertTrue(np.isfinite(output).all())
        expected_calls = (
            ["kernel_unified_attention_3d", "reduce_segments"]
            if segmented
            else ["kernel_unified_attention_2d"]
        )
        self.assertEqual([name for name, _ in calls], expected_calls)
        self.assertTrue(all(args["STATIC_FP8_KV"] for _, args in calls))

    def test_prefill_gqa_partial_pages(self):
        self.run_case([1, 17, 33], [1, 17, 33], scales=(1.0, 1.0))

    def test_chunked_prefill_mixed_with_decode(self):
        self.run_case([3, 5, 1], [19, 35, 17])

    def test_decode_2d(self):
        self.run_case([1, 1, 1], [1, 17, 65])

    def test_decode_3d_and_segment_reduction(self):
        self.run_case([1, 1, 1], [1, 17, 65], segmented=True)

    def test_llama_32q_8kv_dim128_2d_nonunit_scales(self):
        self.run_case([3, 1], [35, 65], kv_heads=8, group=4, dim=128, scales=(0.7, 1.3))

    def test_llama_32q_8kv_dim128_3d_nonunit_scales(self):
        self.run_case(
            [1, 1],
            [35, 65],
            kv_heads=8,
            group=4,
            dim=128,
            scales=(0.7, 1.3),
            segmented=True,
        )

    def test_prefill_sliding_window(self):
        self.run_case([3, 1], [35, 65], window=5)

    def test_decode_sliding_window_and_empty_segments(self):
        self.run_case([1, 1], [35, 65], segmented=True, window=5)

    def test_mqa_larger_head_dimension_and_pages(self):
        self.run_case([33, 1], [33, 71], kv_heads=1, group=8, dim=128, block=32)

    def test_large_gqa_group(self):
        self.run_case([1], [17], kv_heads=1, group=32, segmented=True)

    def test_mha_head_dimension_256(self):
        self.run_case([1], [17], group=1, dim=256, block=64)

    def test_cuda_graph_padding_has_no_segment_reads(self):
        self.run_case([1, 1, 0], [17, 65, 0], segmented=True, padding=3)

    def test_full_finite_fp8_range_with_large_logits(self):
        self.run_case(
            [3, 1],
            [35, 129],
            magnitude_limit=127,
            scales=(1.0, 1.0),
            check_fp16_roundoff_budget=True,
        )
        self.run_case(
            [1, 1],
            [35, 129],
            magnitude_limit=127,
            segmented=True,
            check_fp16_roundoff_budget=True,
        )

    def test_default_native_dispatch_still_disables_static_fp8(self):
        namespace, _ = load_kernels()
        recorder = Mock()

        class RecordOnly:
            def __getitem__(self, grid):
                return recorder

        namespace["kernel_unified_attention_2d"] = RecordOnly()
        q, cache, table, starts, lengths = fixture([1], [1])
        namespace["unified_attention"](
            q=q,
            k=cache[:, 0].astype(np.float16),
            v=cache[:, 1].astype(np.float16),
            out=q.copy(),
            cu_seqlens_q=starts,
            max_seqlen_q=1,
            seqused_k=lengths,
            max_seqlen_k=1,
            softmax_scale=0.125,
            causal=True,
            window_size=(-1, -1),
            block_table=table,
            softcap=0.0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
        )
        self.assertFalse(recorder.call_args.kwargs["STATIC_FP8_KV"])


def backend_namespace():
    """Load real class bodies with inert dependencies instead of probing CUDA."""
    namespace = {
        "torch": torch,
        "math": math,
        "ClassVar": ClassVar,
        "CacheDType": str,
        "AttentionType": SimpleNamespace(
            DECODER="decoder", ENCODER="encoder", ENCODER_ONLY="encoder_only"
        ),
        "current_platform": SimpleNamespace(
            is_cuda=lambda: True, fp8_dtype=lambda: torch.float8_e4m3fn
        ),
        "logger": SimpleNamespace(info_once=Mock()),
        "__file__": "static_fp8_triton.py",
        "AttentionBackend": type("AttentionBackend", (), {}),
        "AttentionImpl": type("AttentionImpl", (), {}),
        "QuantKey": object,
        "DeviceCapability": tuple,
        "MultipleOf": type("MultipleOf", (), {}),
        "TritonAttentionMetadata": object,
        "TritonAttentionMetadataBuilder": type(
            "Builder", (), {"__init__": lambda *args: None}
        ),
        "unified_attention": Mock(),
    }
    native = ast.parse((ROOT / "vllm/v1/attention/backends/triton_attn.py").read_text())
    classes = []
    for node in native.body:
        if isinstance(node, ast.ClassDef) and node.name in (
            "TritonAttentionBackend",
            "TritonAttentionImpl",
        ):
            if node.name == "TritonAttentionImpl":
                node.body = [
                    method
                    for method in node.body
                    if isinstance(method, ast.FunctionDef) and method.name == "__init__"
                ]
            classes.append(node)
    exec(
        compile(ast.Module(body=classes, type_ignores=[]), "native_backend", "exec"),
        namespace,
    )
    path = ROOT / "vllm/v1/attention/backends/static_fp8_triton.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    ]
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


class CudaMetadataTensor:
    """CPU storage with mocked device metadata; no CUDA method is executed."""

    device = torch.device("cuda:0")

    def __init__(self, value):
        assert value.device.type == "cpu"
        self.value = value

    def __getattr__(self, name):
        return getattr(self.value, name)

    def __getitem__(self, index):
        return type(self)(self.value[index])

    def unbind(self, dim):
        return tuple(type(self)(part) for part in self.value.unbind(dim))


class BackendTests(unittest.TestCase):
    def test_forward_uses_native_writer_and_uint8_specialization(self):
        namespace = backend_namespace()
        impl = namespace["StaticFP8TritonImpl"](8, 64, 0.125, 2, None, None, "fp8")
        # Noncontiguous token stride matches Q/K/V views of a fused projection.
        projection = torch.zeros(3, 12, 64, dtype=torch.float16, device="cpu")
        q, key, value = (
            CudaMetadataTensor(projection[:, :8]),
            CudaMetadataTensor(projection[:, 8:10]),
            CudaMetadataTensor(projection[:, 10:]),
        )
        out = CudaMetadataTensor(
            torch.empty(3, 8, 64, dtype=torch.float16, device="cpu")
        )
        cache = CudaMetadataTensor(
            torch.zeros(2, 2, 16, 2, 64, dtype=torch.uint8, device="cpu")
        )
        layer = SimpleNamespace(
            **{
                name: CudaMetadataTensor(torch.tensor(1.0, device="cpu"))
                for name in ("_k_scale", "_v_scale")
            }
        )
        metadata = SimpleNamespace(
            use_cascade=False,
            mm_prefix_range=None,
            block_table=CudaMetadataTensor(torch.tensor([[1]], dtype=torch.int32)),
            query_start_loc=CudaMetadataTensor(torch.tensor([0, 2], dtype=torch.int32)),
            seq_lens=CudaMetadataTensor(torch.tensor([2], dtype=torch.int32)),
            slot_mapping=CudaMetadataTensor(
                torch.tensor([16, 17, -1], dtype=torch.int64)
            ),
            num_actual_tokens=2,
            max_query_len=2,
            max_seq_len=2,
            seq_threshold_3D=128,
            num_par_softmax_segments=16,
            softmax_segm_output=None,
            softmax_segm_max=None,
            softmax_segm_expsum=None,
        )
        writer = Mock()
        namespace["write_static_fp8_kv"] = writer
        self.assertIs(
            impl.forward(layer, q, key, value, cache, metadata, output=out), out
        )
        self.assertEqual(
            writer.call_args.args,
            (
                key,
                value,
                cache,
                metadata.slot_mapping,
                "fp8",
                layer._k_scale,
                layer._v_scale,
            ),
        )
        args = namespace["unified_attention"].call_args.kwargs
        self.assertTrue(args["static_fp8_kv"])
        self.assertIsNone(args["q_descale"])
        self.assertIs(args["k_descale"], layer._k_scale)
        self.assertIs(args["v_descale"], layer._v_scale)
        self.assertEqual(args["q"].shape[0], 2)
        self.assertEqual(args["q"].data_ptr(), q.data_ptr())
        self.assertEqual(args["k"].data_ptr(), cache[:, 0].data_ptr())
        self.assertEqual(args["v"].data_ptr(), cache[:, 1].data_ptr())
        self.assertEqual(args["k"].dtype, torch.uint8)
        self.assertEqual(args["k"].element_size(), 1)
        layer._k_scale = CudaMetadataTensor(torch.ones(2, dtype=torch.float32))
        with self.assertRaisesRegex(ValueError, "single FP32"):
            impl.forward(layer, q, key, value, cache, metadata, output=out)
        self.assertEqual(writer.call_count, 1)

    def test_context_parallel_is_rejected_before_builder_allocation(self):
        namespace = backend_namespace()
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=2, decode_context_parallel_size=1
            )
        )
        with self.assertRaisesRegex(NotImplementedError, "context parallel"):
            namespace["StaticFP8TritonMetadataBuilder"](None, [], config, None)

    def test_constructor_keeps_q_fp16_and_disallows_output_quantization(self):
        namespace = backend_namespace()
        impl = namespace["StaticFP8TritonImpl"](
            32, 128, 128**-0.5, 8, None, None, "fp8"
        )
        self.assertFalse(impl.supports_quant_query_input)
        self.assertFalse(impl.fused_output_quant_supported(None))
        q = torch.zeros(2, 32, 128, dtype=torch.float16, device="cpu")
        out = torch.empty_like(q)
        impl.forward(None, q, None, None, None, None, output=out)
        self.assertTrue(torch.equal(out, q))

    def test_unsupported_options_fail_explicitly(self):
        namespace = backend_namespace()
        for override in (
            {"kv_cache_dtype": "fp8_e5m2"},
            {"kv_cache_dtype": "auto"},
            {"alibi_slopes": [1.0] * 32},
            {"sinks": object()},
            {"logits_soft_cap": 30.0},
            {"use_alibi_sqrt": True},
            {"kv_sharing_target_layer_name": "other"},
            {"attn_type": "encoder"},
            {"num_heads": 24},
            {"head_size": 80},
        ):
            args = dict(
                num_heads=32,
                head_size=128,
                scale=0.1,
                num_kv_heads=8,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="fp8",
            )
            with self.subTest(override=override):
                args.update(override)
                with self.assertRaises((ValueError, NotImplementedError)):
                    namespace["StaticFP8TritonImpl"](**args)

    def test_writer_is_the_native_op_with_unchanged_arguments(self):
        namespace = backend_namespace()
        cache = torch.zeros(3, 2, 16, 2, 64, dtype=torch.uint8, device="cpu")
        key = torch.zeros(5, 2, 64, dtype=torch.float16, device="cpu")
        value, slots = key.clone(), torch.arange(5, dtype=torch.int64, device="cpu")
        ks = torch.tensor(0.7, dtype=torch.float32, device="cpu")
        vs = torch.tensor(1.3, dtype=torch.float32, device="cpu")
        with patch.object(
            torch.ops._C_cache_ops, "reshape_and_cache_flash", create=True
        ) as writer:
            namespace["write_static_fp8_kv"](key, value, cache, slots, "fp8", ks, vs)
        args = writer.call_args.args
        self.assertIs(args[0], key)
        self.assertIs(args[1], value)
        self.assertEqual(args[2].data_ptr(), cache[:, 0].data_ptr())
        self.assertEqual(args[3].stride(), cache[:, 1].stride())
        self.assertEqual(args[4:], (slots, "fp8", ks, vs))

    def test_registration_preserves_native_backends(self):
        path = ROOT / "vllm/v1/attention/backends/registry.py"
        enum = next(
            node
            for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.ClassDef) and node.name == "AttentionBackendEnum"
        )
        values = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in enum.body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        }
        self.assertEqual(
            values["STATIC_FP8_TRITON"],
            "vllm.v1.attention.backends.static_fp8_triton.StaticFP8TritonBackend",
        )
        self.assertEqual(
            values["TRITON_ATTN"],
            "vllm.v1.attention.backends.triton_attn.TritonAttentionBackend",
        )
        self.assertEqual(
            values["FLASHINFER"],
            "vllm.v1.attention.backends.flashinfer.FlashInferBackend",
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
