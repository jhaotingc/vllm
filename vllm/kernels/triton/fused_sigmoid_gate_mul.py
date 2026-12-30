# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused sigmoid-gate-multiply Triton kernel: `out = x * sigmoid(gate)`."""

import torch

from vllm.kernels.triton.fp8_group_scale import group_fp8_scales
from vllm.model_executor.layers.fusion.quant_activation import GroupScaleRule
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton

_QUANT = {
    None: "none",
    kFp8StaticTensorSym: "fp8",
    kFp8Dynamic128Sym: "fp8_group128",
}


@triton.jit
def _fused_sigmoid_gate_mul_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    scale_ptr,
    unquantized_ptr,
    hidden,
    x_stride_t,
    gate_stride_t,
    out_stride_t,
    scale_stride_g,
    unquantized_stride_t,
    BLOCK: tl.constexpr,
    # "none" | "fp8" | "fp8_group128"
    QUANT: tl.constexpr,
    # "fp8_group128": GroupScaleRule(MIN_ROWS, UE8M0) over the token count
    # (the grid's rows): below MIN_ROWS the unquantized product goes to
    # unquantized_ptr instead.
    MIN_ROWS: tl.constexpr,
    UE8M0: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hidden

    x = tl.load(x_ptr + row * x_stride_t + offs, mask=mask, other=0.0)
    g = tl.load(gate_ptr + row * gate_stride_t + offs, mask=mask, other=0.0)
    out = x.to(tl.float32) * tl.sigmoid(g.to(tl.float32))
    if QUANT != "none":
        # Quantize the rounded product, as in the unfused chain.
        out = out.to(x_ptr.dtype.element_ty).to(tl.float32)
    if QUANT == "fp8":
        scale = tl.load(scale_ptr)
        out = tl.clamp(out * tl.math.div_rn(1.0, scale), -448.0, 448.0)
    if QUANT == "fp8_group128":
        if tl.num_programs(0) < MIN_ROWS:
            tl.store(
                unquantized_ptr + row * unquantized_stride_t + offs,
                out.to(unquantized_ptr.dtype.element_ty),
                mask=mask,
            )
        else:
            q = out.reshape(BLOCK // 128, 128)
            scale, inv = group_fp8_scales(tl.max(tl.abs(q), 1), UE8M0)
            groups = tl.program_id(1) * (BLOCK // 128) + tl.arange(0, BLOCK // 128)
            tl.store(
                scale_ptr + groups * scale_stride_g + row,
                scale,
                mask=groups * 128 < hidden,
            )
            q = tl.clamp((q * inv[:, None]).reshape(BLOCK), -448.0, 448.0)
            tl.store(
                out_ptr + row * out_stride_t + offs,
                q.to(out_ptr.dtype.element_ty),
                mask=mask,
            )
    else:
        tl.store(
            out_ptr + row * out_stride_t + offs,
            out.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


def fused_sigmoid_gate_mul(
    x: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor | None = None,
    key: QuantKey | None = None,
    group_scale_rule: GroupScaleRule | None = None,
    unquantized_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute `x * sigmoid(gate)` in a single Triton kernel.

    Falls back to the eager `x * torch.sigmoid(gate)` sequence unless both
    inputs are same-shape, same-dtype, contiguous 2D CUDA tensors.

    Args:
        x: (num_tokens, hidden) tensor, e.g. attention output.
        gate: (num_tokens, hidden) pre-sigmoid gate.
        scale: static per-tensor FP8 scale, or None for other formats.
        key: static per-tensor FP8, dynamic group-128 FP8, or None.
        group_scale_rule: group-128 FP8 for a consumer with this rule (None:
            per_token_group_quant_fp8 with fp32 scales). With a rule the
            scales' column stride is rounded up to 4 rows (TMA-aligned), and
            below rule.min_rows tokens the kernel writes the unquantized
            product to `unquantized_out` instead of the FP8 output.
        unquantized_out: with a rule whose min_rows > 0: x's dtype,
            (rule.unquantized_rows(num_tokens), hidden), row-contiguous.

    Returns:
        Output and scale: None for unquantized output, the supplied scale for
        static FP8, or column-major FP32 group scales for group-128 FP8.

    """
    quant = _QUANT[key]
    assert (scale is not None) == (quant == "fp8")
    if quant == "fp8_group128":
        assert x.ndim == 2 and x.shape[-1] % 128 == 0
        if group_scale_rule is not None and x.shape == gate.shape:
            x, gate = x.contiguous(), gate.contiguous()
    if (
        x.ndim != 2
        or x.shape != gate.shape
        or x.dtype != gate.dtype
        or not x.is_contiguous()
        or not gate.is_contiguous()
        or not x.is_cuda
        # The FP8 output is hardcoded to e4m3fn; ROCm GEMMs take fnuz.
        or (key is not None and not current_platform.is_cuda())
    ):
        if quant == "fp8_group128":
            from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                per_token_group_quant_fp8,
            )

            # A scale rule depends on the token count; only the kernel
            # follows it.
            assert group_scale_rule is None and unquantized_out is None
            out, _ = fused_sigmoid_gate_mul(x, gate)
            return per_token_group_quant_fp8(
                out, 128, column_major_scales=True, use_ue8m0=False
            )
        out = x * torch.sigmoid(gate)
        if quant == "none":
            return out, None
        # Strided gate view (num_heads == 1 per TP rank): quantize the eager
        # result, matching the unfused chain.
        from vllm import _custom_ops as ops

        return ops.scaled_fp8_quant(out, scale, group_shape=(-1, -1))

    num_tokens, hidden = x.shape
    min_rows = group_scale_rule.min_rows if group_scale_rule is not None else 0
    if min_rows > 0:
        assert quant == "fp8_group128" and unquantized_out is not None
        assert unquantized_out.dtype == x.dtype and unquantized_out.stride(-1) == 1
        assert unquantized_out.shape == (
            group_scale_rule.unquantized_rows(num_tokens),
            hidden,
        )
    out = torch.empty_like(x, dtype=x.dtype if quant == "none" else torch.float8_e4m3fn)
    if quant == "fp8_group128":
        rows = num_tokens if group_scale_rule is None else (num_tokens + 3) // 4 * 4
        scale = torch.empty(
            (hidden // 128, rows), dtype=torch.float32, device=x.device
        )[:, :num_tokens].t()
    if num_tokens == 0 or hidden == 0:
        return out, scale

    if quant == "fp8_group128":
        block = 128 if num_tokens < 32 else 1024
        num_warps = 4
    elif hidden <= 1024:
        block = triton.next_power_of_2(hidden)
        num_warps = 4
    elif hidden <= 4096:
        block = 1024
        num_warps = 4
    else:
        block = 2048
        num_warps = 8

    grid = (num_tokens, triton.cdiv(hidden, block))
    _fused_sigmoid_gate_mul_kernel[grid](
        x,
        gate,
        out,
        scale if scale is not None else x,
        unquantized_out if min_rows > 0 else x,
        hidden,
        x.stride(0),
        gate.stride(0),
        out.stride(0),
        scale.stride(1) if quant == "fp8_group128" else 0,
        unquantized_out.stride(0) if min_rows > 0 else 0,
        BLOCK=block,
        QUANT=quant,
        MIN_ROWS=min_rows,
        UE8M0=bool(group_scale_rule and group_scale_rule.ue8m0),
        num_warps=num_warps,
    )
    return out, scale


@triton.jit
def _row_sigmoid_gate_mul_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    hidden,
    x_stride_t,
    gate_stride_t,
    out_stride_t,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hidden
    # torch.sigmoid: 1 / (1 + exp(-g)) in fp32 with full-precision exp and
    # IEEE division, rounded to the gate's dtype; then the product in fp32,
    # rounded to the output dtype.
    g = tl.load(gate_ptr + row * gate_stride_t).to(tl.float32)
    s = tl.math.div_rn(1.0, 1.0 + tldevice.exp(-g))
    s = s.to(gate_ptr.dtype.element_ty).to(tl.float32)
    x = tl.load(x_ptr + row * x_stride_t + offs, mask=mask, other=0.0)
    tl.store(
        out_ptr + row * out_stride_t + offs,
        (x.to(tl.float32) * s).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def row_sigmoid_gate_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """`torch.sigmoid(gate) * x` for a per-token gate, bit for bit, in one
    kernel (the eager pair is a sigmoid launch plus a broadcast multiply).

    Args:
        x: (num_tokens, hidden), e.g. a shared expert's output.
        gate: (num_tokens, 1) pre-sigmoid gate logits, x's dtype.

    Falls back to the eager expression for other shapes, dtypes or devices.

    """
    if (
        x.ndim != 2
        or gate.shape != (x.shape[0], 1)
        or gate.dtype != x.dtype
        or x.dtype not in (torch.bfloat16, torch.float16)
        or x.stride(-1) != 1
        or not x.is_cuda
        or not current_platform.is_cuda()
    ):
        return torch.sigmoid(gate) * x
    num_tokens, hidden = x.shape
    out = torch.empty((num_tokens, hidden), dtype=x.dtype, device=x.device)
    if num_tokens == 0 or hidden == 0:
        return out
    block = min(1024, triton.next_power_of_2(hidden))
    grid = (num_tokens, triton.cdiv(hidden, block))
    _row_sigmoid_gate_mul_kernel[grid](
        x,
        gate,
        out,
        hidden,
        x.stride(0),
        gate.stride(0),
        out.stride(0),
        BLOCK=block,
        num_warps=4,
    )
    return out
