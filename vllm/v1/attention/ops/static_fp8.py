# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""On-chip E4M3FN conversion; never forms a Triton FP8 type or a global cache."""

from vllm.triton_utils import tl, triton


@triton.jit
def decode_e4m3fn(encoded):
    """Decode raw E4M3FN bytes exactly to FP16, including signed zero.

    E4M3FN has bias 7, gradual underflow, and no infinities. Exponent 15
    remains finite except for mantissa 7 (the two signed NaN encodings).
    All finite values, including its subnormals m * 2**-9, fit exactly in
    FP16. Integer bit construction avoids SM89+ fp8e4nv conversions.
    """
    bits = tl.cast(encoded, tl.uint16)
    sign = (bits & 0x80) << 8
    magnitude = bits & 0x7F
    exponent = magnitude >> 3
    mantissa = magnitude & 7
    normal = ((exponent + 8) << 10) | (mantissa << 7)
    subnormal = tl.cast(tl.cast(mantissa, tl.float32) * 0.001953125, tl.float16)
    subnormal_bits = tl.cast(subnormal, tl.uint16, bitcast=True)
    half_bits = tl.where(exponent == 0, subnormal_bits, normal) | sign
    half_bits = tl.where(magnitude == 0x7F, 0x7E00 | sign, half_bits)
    return tl.cast(tl.cast(half_bits, tl.uint16), tl.float16, bitcast=True)


@triton.jit
def scale_static_fp8_output(acc, v_scale):
    # FlashInfer's non-TRTLLM wrappers first store the FP16 attention result,
    # then apply v_scale to that output. Preserve that rounding boundary
    # inside the epilogue instead of scaling/rounding individual V values.
    rounded = tl.cast(tl.cast(acc, tl.float16), tl.float32)
    return rounded * tl.load(v_scale)
