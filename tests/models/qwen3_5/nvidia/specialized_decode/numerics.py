# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What the Qwen3.5/3.6 Hopper kernels add to the shared T2 contract.

A kernel test holds its kernel to `DecodeNumerics`
(`tests/models/common/specialized_decode/numerics.py`): it subclasses it and
overrides the `spec` fixture with a `Qwen35Spec` whose `declare()` walks the
kernel's arithmetic through `bounds.Bounded`. The shared helpers assume E8M0
block scales and CDNA MFMA accumulation; this checkpoint and GPU need:

- `dequant_block_fp8`: E4M3 codes with float32 block scales (the checkpoint's
  `weight_scale_inv`, the activations' per-token-group scales).
- `quantize_tokens`: vLLM's dynamic per-token-group activation quantization,
  emulated, so the reference holds the codes and scales stock computes, bit
  for bit (`test_numerics_quantize.py`).
- `block_fp8_linear`: the declared bound of an SM90 block-FP8 GEMM, each
  128-wide K block accumulated by FP8 WGMMA and promoted to float32 with
  its two scales.
- `_quantize`: that quantization applied to a value already carrying error,
  for kernels that quantize their own intermediates (the MoE block's
  hidden activation, the GDN layer megakernel's normed input and core
  output).
- `MMA_DEPTH_PER_K16`: the roundings a float16 `mma.sync` dot adds per 16
  of K, for `bounds.dot`'s depth.
- `box_norm` and `box_rms_norm`: an L2 norm's or an RMSNorm's input error
  carried over the whole error box rather than to first order. Inputs that
  hold whole bf16 ulps move the row's sum of squares by `2 |x| e + e^2`,
  and the first-order bound (`bounds.rms_norm`) leaves out the `e^2`.

The widths are the captured decode graphs' token counts (requests x q).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from tests.models.common.specialized_decode import bounds as B
from tests.models.common.specialized_decode import reference as R
from tests.models.common.specialized_decode.numerics import Routing

BLOCK = 128
E4M3_MAX = 448.0
BF16_ROUNDOFF = 2.0**-8

# FP8 WGMMA accumulates each 128-K block's products with reduced precision
# (about 14 bits, measured on H800), and the kernels promote each block's
# partial sum to float32 (DeepSeek-V3 technical report, arXiv:2412.19437,
# section 3.3.2, paragraph "Increasing Accumulation Precision"). That
# precision is empirical, not an ISA guarantee, so the constant is our own
# measurement on H200: the worst block-accumulation error of the stock SM90
# block-FP8 GEMMs (DeepGEMM, FlashInfer) and of these kernels, against
# float64, was 11.3 * 2^-14 * sum_k |a_k b_k|, rounded up here to a power of
# two. It came from adversarial blocks: one 448 x 448 product per block, its
# sign alternating between blocks, and 127 products 2^-8 to 2^-17 times
# smaller with random signs. The kernels store bf16, so the measured error
# (store rounding taken out) is a lower bound.
SM90_FP8_BLOCK_ROUNDOFF = 2.0**-10

# A float16 `mma.sync.m16n8k16` with a float32 accumulator: two roundings per
# 16 of K, the products' sum and its add to the accumulator.
MMA_DEPTH_PER_K16 = 2


def dequant_block_fp8(
    codes: torch.Tensor, scales: torch.Tensor, block: tuple[int, int]
) -> torch.Tensor:
    """E4M3 `[..., N, K]` with float32 scales `[..., N / block[0], K /
    block[1]]` (ceil) -> float64 `[..., N, K]`."""
    assert codes.dtype == torch.float8_e4m3fn, codes.dtype
    assert scales.is_floating_point(), scales.dtype
    n, k = codes.shape[-2:]
    full = scales.double().repeat_interleave(block[0], -2)[..., :n, :]
    full = full.repeat_interleave(block[1], -1)[..., :k]
    return codes.double() * full


def _f32(value: float) -> float:
    """`value` rounded to float32, as a kernel argument or a float literal
    with an `f` suffix holds it."""
    return torch.tensor(value, dtype=torch.float32).item()


def _codes(v: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """E4M3 codes (float64) of `v` at float32 `scale`, as vLLM's
    per-token-group quantizer computes them: one correctly rounded float32
    reciprocal per group, a float32 product, then RNE to E4M3, saturating.

    Both float64 steps are float32's own. A bf16, fp16 or float32 `v` times a
    float32 reciprocal is exact in float64, so its one rounding is the
    kernel's. And `1 / s` for a float32 `s` is never within float64 roundoff
    of a float32 rounding midpoint, so rounding the float64 quotient to
    float32 gives the correctly rounded reciprocal."""
    inverse = R.f32_rne(1.0 / scale)
    return R.to_e4m3_rne(R.f32_rne(v * inverse), fnuz=False)


def quantize_tokens(
    x: torch.Tensor, group: int = BLOCK, eps: float = 1e-10
) -> tuple[torch.Tensor, torch.Tensor]:
    """VLLM's dynamic per-token-group FP8 quantization (the checkpoint's
    activation scheme, `per_token_group_quant_fp8`), emulated in float64:
    per group of `group` columns, `scale = max(amax, eps) / 448` in float32
    and the codes of `_codes`, `rne(x * (1 / scale))` with the reciprocal and
    the product each rounded to float32. For bf16, fp16 or float32 `x` these
    are stock's codes and scales bit for bit.

    Returns E4M3 codes `[M, K]` and float32 scales `[M, K / group]`."""
    m, k = x.shape
    grouped = x.double().view(m, k // group, group)
    amax = grouped.abs().amax(-1).clamp(min=_f32(eps))
    scale = R.f32_rne(amax / E4M3_MAX)
    codes = _codes(grouped, scale.unsqueeze(-1))
    return codes.view(m, k).to(torch.float8_e4m3fn), scale.float()


def block_fp8_linear(
    x_codes: torch.Tensor,
    x_scales: torch.Tensor,
    w_codes: torch.Tensor,
    w_scales: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = torch.bfloat16,
) -> B.Bounded:
    """`x w^T` of an SM90 block-FP8 GEMM, declared.

    The operands arrive as codes and scales, so their dequantized values are
    exact (`Bounded.exact`). Error the kernel adds:
    - each K block's FP8 WGMMA accumulation (`SM90_FP8_BLOCK_ROUNDOFF`);
    - the float32 promotion, `acc += partial * sx * sw`: three roundings per
      block on a chain of `K / 128` blocks;
    - the output store, one bf16 rounding (`out_dtype=None`: kept in fp32).
    """
    x = dequant_block_fp8(x_codes, x_scales, (1, BLOCK))
    w = dequant_block_fp8(w_codes, w_scales, (BLOCK, BLOCK))
    value = x @ w.transpose(-1, -2)
    magnitude = x.abs() @ w.abs().transpose(-1, -2)
    blocks = -(-x.shape[-1] // BLOCK)
    error = (SM90_FP8_BLOCK_ROUNDOFF + 3 * blocks * B.F32_ROUNDOFF) * magnitude
    declared = B.Bounded(value, error)
    if out_dtype == torch.bfloat16:
        declared = B.rounded(declared, relative=BF16_ROUNDOFF)
    return declared


# The quantization of a value carrying error. The group maximum's floor, in
# float32 as the kernels apply it:
QUANT_EPS = 1e-10
# Under UE8M0, vLLM floors the scale at this (float32) before rounding it up.
UE8M0_SCALE_FLOOR = 1e-10
# The codes scale by a float32 reciprocal, `f32(x * f32(1 / s))`, which lies
# within 2^-23 (1 + 2^-24) of `x / s`, relative: a value within this of a
# midpoint may land on either side.
CODE_SLACK = 4 * B.F32_ROUNDOFF


def _pow2_ceil(v: torch.Tensor) -> torch.Tensor:
    """The power of two at or above each positive value, exactly."""
    mantissa, exponent = torch.frexp(v.double())
    return torch.ldexp(torch.ones_like(mantissa), exponent - (mantissa == 0.5).long())


def _scale(amax: torch.Tensor, ue8m0: bool) -> torch.Tensor:
    """The group scale the kernel computes from a group maximum: correctly
    rounded `max(amax, eps) / 448`, then (UE8M0) floored at
    `UE8M0_SCALE_FLOOR` and rounded up to a power of two. Monotone in
    `amax`, so it maps an interval of maxima to an interval of scales."""
    scale = R.f32_rne(amax.clamp(min=_f32(QUANT_EPS)) / E4M3_MAX)
    if ue8m0:
        return _pow2_ceil(scale.clamp(min=_f32(UE8M0_SCALE_FLOOR)))
    return scale


def _quantize(h: B.Bounded, ue8m0: bool, group: int = BLOCK) -> B.Bounded:
    """Per-token, per-`group` FP8 quantization of a value carrying error,
    returned dequantized (codes times scale).

    The reference quantizes its own value as vLLM does (`_scale`, `_codes`),
    so with an exact input it holds stock's codes and scales bit for bit,
    with one exception: under UE8M0, stock quantizes float32 input on its
    shared-memory path, whose `exp2f(ceilf(log2f(s)))` can round a scale a
    few ulps above a power of two down to that power. `_scale` rounds up
    exactly, as stock's register path (bf16, fp16) does. A bf16 or fp16 group
    maximum never puts the scale there.
    The kernel quantizes its own value, which differs by up to `h.error`:
    its group maximum moves by at most the group's largest error, which
    moves its scale within `_scale`'s image of that interval, and its code
    is the reference's unless the interval the scaled value can occupy
    crosses a rounding midpoint. Both are charged exactly where they can
    happen."""
    m, k = h.value.shape
    v = h.value.view(m, k // group, group)
    e = h.error.view(m, k // group, group)
    amax = v.abs().amax(-1, keepdim=True)
    amax_err = e.amax(-1, keepdim=True)
    scale = _scale(amax, ue8m0)
    s_low = _scale((amax - amax_err).clamp(min=0), ue8m0)
    s_high = _scale(amax + amax_err, ue8m0)
    ds = torch.maximum(s_high - scale, scale - s_low)
    code = _codes(v, scale)
    ends = torch.stack(
        [(v - e) / s_low, (v - e) / s_high, (v + e) / s_low, (v + e) / s_high]
    )
    low, high = ends.amin(0), ends.amax(0)
    low = low - low.abs() * CODE_SLACK
    high = high + high.abs() * CODE_SLACK
    spread = torch.maximum(
        R.to_e4m3_rne(high, fnuz=False) - code, code - R.to_e4m3_rne(low, fnuz=False)
    )
    error = spread * s_high + code.abs() * ds
    return B.Bounded((code * scale).view(m, k), error.view(m, k))


def box_norm(x: B.Bounded, n: int, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """`x * r` with `r = (sum(x^2) / n + eps)^-1/2` over the last dimension
    (`n` = 1 for an L2 norm, the row length for an RMSNorm), and the input
    error carried through it: `(value, propagated)`. The caller adds the
    rounding its kernel generates.

    The Jacobian is `delta_ij r - x_i x_j r^3 / n`. Each partial derivative is
    taken at its largest over the box `|dx| <= error` (mean value theorem):
    `|x| <= |x| + e`, `r <= r_hi` from `(|x| - e)+`, and the diagonal
    `r (1 - x_i^2 r^2 / n)`, which is non-negative, at most
    `r_hi (1 - (|x_i| - e_i)+^2 r_lo^2 / n)`. With exact inputs this is the
    Jacobian itself."""
    m = (x.value * x.value).sum(-1, keepdim=True) / n + eps
    value = x.value * m.rsqrt()
    lo = (x.value.abs() - x.error).clamp(min=0)
    hi = x.value.abs() + x.error
    r_hi = ((lo * lo).sum(-1, keepdim=True) / n + eps).rsqrt()
    r_lo = ((hi * hi).sum(-1, keepdim=True) / n + eps).rsqrt()
    diagonal = r_hi * (1 - (lo * r_lo) ** 2 / n)
    weighted = hi * x.error
    propagated = diagonal * x.error + hi * r_hi.pow(3) / n * (
        weighted.sum(-1, keepdim=True) - weighted
    )
    return value, propagated


def box_rms_norm(x: B.Bounded, eps: float, *, depth: int | None = None) -> B.Bounded:
    """`bounds.rms_norm` (`x * rsqrt(mean(x^2) + eps)`, its generated
    rounding unchanged) with the input error carried over the box
    (`box_norm`)."""
    n = x.value.shape[-1]
    value, propagated = box_norm(x, n, eps)
    if depth is None:
        depth = n + 1
    generated = (
        value.abs()
        * (depth * B.F32_ROUNDOFF / 2 + B.TRANSCENDENTAL_RELATIVE + B.F32_ROUNDOFF)
        + x.value.abs() * B.TRANSCENDENTAL_FLUSH
    )
    return B.Bounded(value, propagated + generated)


def decode_widths(q: int, requests: Sequence[int]) -> tuple[int, ...]:
    """Token counts of the captured decode graphs: `requests x q`."""
    return tuple(sorted({r * q for r in requests}))


# MRV2's decode graph request counts under the serving recipe (`--max-num-seqs
# 128`): 1, 2, 4, then every even count to 64, then steps of 4 to 128.
CAPTURED_REQUESTS = (1, 2, 4, *range(6, 65, 2), *range(68, 129, 4))


@dataclass
class Qwen35Spec:
    """Defaults for a `DecodeSpec` of this decode. A kernel test subclasses
    it and supplies `build`, `declare` and `run`; `q` is the step's tokens per
    request (4 under MTP3)."""

    q: int = 4
    max_requests: int = 128
    max_undetermined: float = 0.0
    max_excused: float = 0.0

    @property
    def widths(self) -> tuple[int, ...]:
        return decode_widths(self.q, CAPTURED_REQUESTS)

    @property
    def max_width(self) -> int:
        return self.max_requests * self.q

    def supports(self, width: int) -> bool:
        return 1 <= width <= self.max_width

    def vllm(self, inputs: Any) -> torch.Tensor | None:
        return None

    def route(self, inputs: Any) -> Routing | None:
        return None
