# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Group-128 FP8 scales for producers that quantize for a consumer GEMM.

A producer (norm, gate, activation) that hands dynamic group-128 FP8 to a
linear must compute every scale exactly as the linear would have from the
bf16 activation: per_token_group_quant_fp8's scales, rounded up to a power
of two when the linear uses UE8M0 scales (GroupScaleRule, in
vllm/model_executor/layers/fusion/quant_activation.py).
"""

from vllm.triton_utils import tl, triton


@triton.jit
def group_fp8_scales(amax, UE8M0: tl.constexpr):
    """(scale, inv) for groups with fp32 absolute maxima `amax`, as
    per_token_group_quant_fp8 computes them (UE8M0: use_ue8m0=True). The
    caller stores scale and q = clamp(x * inv, -448, 448) as float8_e4m3fn."""
    amax = tl.maximum(amax, 1e-10)
    scale = tl.math.div_rn(amax, 448.0)
    if UE8M0:
        # The next power of two >= scale, by bit math.
        bits = tl.maximum(scale, 1e-10).to(tl.uint32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
        scale = (exp << 23).to(tl.float32, bitcast=True)
    inv = tl.math.div_rn(1.0, scale)
    return scale, inv
