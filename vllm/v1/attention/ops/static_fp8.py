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
    # Keep the exponent unchanged while embedding it into FP16 (bias 15).
    # The resulting value is 2**-8 times the E4M3FN value (bias 7), including
    # exponent-zero values: m * 2**-17 becomes m * 2**-9. The intermediate
    # FP16 subnormals MUST be preserved, without flush-to-zero. Multiplication
    # by an FP16 power of two is exact here; all finite results fit in FP16.
    half_bits = tl.cast((magnitude << 7) | sign, tl.uint16)
    embedded = tl.cast(half_bits, tl.float16, bitcast=True)
    decoded = embedded * tl.cast(256.0, tl.float16)
    # E4M3FN's two NaNs would otherwise map to finite +/-480. Preserve the
    # original signed quiet-NaN bit patterns, as well as both signed zeros.
    nan = tl.cast(tl.cast(0x7E00 | sign, tl.uint16), tl.float16, bitcast=True)
    return tl.where(magnitude == 0x7F, nan, decoded)


@triton.jit
def scale_static_fp8_output(acc, v_scale):
    # FlashInfer's non-TRTLLM wrappers first store the FP16 attention result,
    # then apply v_scale to that output. Preserve that rounding boundary
    # inside the epilogue instead of scaling/rounding individual V values.
    rounded = tl.cast(tl.cast(acc, tl.float16), tl.float32)
    return rounded * tl.load(v_scale)
