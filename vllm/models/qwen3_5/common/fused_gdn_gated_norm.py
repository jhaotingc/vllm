# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.kernels.triton.fp8_group_scale import group_fp8_scales
from vllm.model_executor.layers.fusion.quant_activation import GroupScaleRule
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
    calc_rows_per_block,
)
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["M"])
def _fused_gdn_gated_rms_norm_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    out_ptr,
    scale_ptr,
    stride_x_tok,
    stride_z_tok,
    stride_out_tok,
    M,  # number of tokens
    eps,
    N: tl.constexpr,  # head_v_dim
    BLOCK_N: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    ACTIVATION: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    # Dynamic group-128 FP8 (one group per head): scales column-major,
    # (M, num_heads) with strides (1, stride_sf_head), as
    # per_token_group_quant_fp8 computes them (UE8M0: rounded up to a power
    # of two).
    QUANT_GROUP: tl.constexpr,
    stride_sf_head,
    UE8M0: tl.constexpr,
    # With QUANT_GROUP, GroupScaleRule(MIN_ROWS, UE8M0): below MIN_ROWS
    # tokens the x-dtype output goes to unquantized_ptr instead.
    unquantized_ptr,
    stride_unq_tok,
    MIN_ROWS: tl.constexpr,
    # Elements per 16-byte store of x's dtype.
    X_VEC: tl.constexpr,
):
    """FLA-equivalent per-head gated RMS norm with token-strided z."""
    row_start = tl.program_id(0) * ROWS_PER_BLOCK
    head = tl.program_id(1)

    rows = row_start + tl.arange(0, ROWS_PER_BLOCK)
    cols = tl.arange(0, BLOCK_N)
    row_mask = rows[:, None] < M
    col_mask = cols[None, :] < N
    mask = row_mask & col_mask

    x_ptrs = x_ptr + rows[:, None] * stride_x_tok + head * N + cols[None, :]
    z_ptrs = z_ptr + rows[:, None] * stride_z_tok + head * N + cols[None, :]

    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

    if not NORM_BEFORE_GATE:
        z = tl.load(z_ptrs, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == "swish" or ACTIVATION == "silu":
            x *= z * tl.sigmoid(z)
        elif ACTIVATION == "sigmoid":
            x *= tl.sigmoid(z)

    xbar = tl.where(mask, x, 0.0)
    var = tl.sum(xbar * xbar, axis=1) / N
    rstd = tl.rsqrt(var + eps)

    w = tl.load(w_ptr + cols, mask=cols < N, other=0.0).to(tl.float32)
    y = x * rstd[:, None] * w[None, :]

    if NORM_BEFORE_GATE:
        z = tl.load(z_ptrs, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == "swish" or ACTIVATION == "silu":
            y *= z * tl.sigmoid(z)
        elif ACTIVATION == "sigmoid":
            y *= tl.sigmoid(z)

    out_ptrs = out_ptr + rows[:, None] * stride_out_tok + head * N + cols[None, :]
    if QUANT_FP8:
        # Static FP8 from the bf16-rounded output, like scaled_fp8_quant.
        y = y.to(x_ptr.dtype.element_ty).to(tl.float32)
        y = y * tl.math.div_rn(1.0, tl.load(scale_ptr))
        y = tl.clamp(y, -448.0, 448.0)
    if QUANT_GROUP:
        if M < MIN_ROWS:
            # The consumer quantizes this itself.
            unq_ptrs = (
                unquantized_ptr
                + rows[:, None] * stride_unq_tok
                + head * N
                + cols[None, :]
            )
            tl.store(unq_ptrs, y.to(unquantized_ptr.dtype.element_ty), mask=mask)
        else:
            # Quantize the x-dtype-rounded output, as the consumer would.
            yq = tl.where(mask, y.to(x_ptr.dtype.element_ty).to(tl.float32), 0.0)
            group_scale, inv = group_fp8_scales(tl.max(tl.abs(yq), axis=1), UE8M0)
            tl.store(
                scale_ptr + head * stride_sf_head + rows, group_scale, mask=rows < M
            )
            yq = tl.clamp(yq * inv[:, None], -448.0, 448.0)
            # Store no wider than an x-dtype output would: the tile layout,
            # and with it the norm's reduction order, then stays that of the
            # unquantized kernel, so y is bit-identical to its output.
            q_ptrs = out_ptr + tl.max_contiguous(
                rows[:, None] * stride_out_tok + head * N + cols[None, :],
                [1, X_VEC],
            )
            tl.store(q_ptrs, yq.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty), mask=mask)


def fused_gdn_gated_rms_norm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    num_v_heads: int,
    head_v_dim: int,
    norm_before_gate: bool,
    activation: str,
    scale: torch.Tensor | None = None,
    group_scale: torch.Tensor | None = None,
    group_scale_rule: GroupScaleRule | None = None,
    unquantized_out: torch.Tensor | None = None,
) -> None:
    """Gated RMS norm `out = rms_norm(x) * act(z)` for Qwen3.5 GDN.

    Args:
        x: (num_tokens, num_v_heads * head_v_dim), contiguous. May alias out.
        z: (num_tokens, num_v_heads * head_v_dim) gate values, typically a
            strided view into the packed in_proj_qkvz output. Only the last
            dim must be contiguous.
        weight: (head_v_dim,) shared per-head norm weight.
        out: (num_tokens, num_v_heads * head_v_dim), contiguous.
        eps: RMS norm epsilon.
        num_v_heads: number of V heads per TP rank.
        head_v_dim: head_v_dim (per-row norm size).
        norm_before_gate: if True, out = norm(x) * act(z), else
            out = norm(x * act(z)).
        activation: "swish"/"silu" or "sigmoid".
        scale: optional static per-tensor FP8 scale; when given, out is
            float8_e4m3fn and must not alias x.
        group_scale: optional (num_tokens, num_v_heads) fp32 output with
            stride 1 along tokens: dynamic group-128 FP8 quantization (one
            group per head, head_v_dim == 128) with column-major scales.
            out is then float8_e4m3fn and must not alias x. Exclusive with
            scale.
        group_scale_rule: with group_scale, the consumer's rule (None:
            per_token_group_quant_fp8 with fp32 scales). Below
            rule.min_rows tokens the kernel writes the x-dtype output to
            `unquantized_out` instead of out and group_scale.
        unquantized_out: with a rule whose min_rows > 0: x's dtype,
            (rule.unquantized_rows(num_tokens), num_v_heads * head_v_dim),
            row-contiguous.

    """
    assert x.shape == z.shape == out.shape and x.dim() == 2
    assert x.stride(-1) == 1 and z.stride(-1) == 1 and out.stride(-1) == 1
    assert weight.shape == (head_v_dim,) and weight.stride(0) == 1
    assert x.shape[1] == num_v_heads * head_v_dim
    quant_fp8 = scale is not None
    if scale is not None:
        assert out.dtype == torch.float8_e4m3fn and scale.numel() == 1
    quant_group = group_scale is not None
    if quant_group:
        assert not quant_fp8 and head_v_dim == 128
        assert out.dtype == torch.float8_e4m3fn
        assert group_scale.dtype == torch.float32
        assert group_scale.shape == (x.shape[0], num_v_heads)
        assert group_scale.stride(0) == 1
    min_rows = group_scale_rule.min_rows if group_scale_rule is not None else 0
    if min_rows > 0:
        assert quant_group and unquantized_out is not None
        assert unquantized_out.dtype == x.dtype and unquantized_out.stride(-1) == 1
        assert unquantized_out.shape == (
            group_scale_rule.unquantized_rows(x.shape[0]),
            x.shape[1],
        )

    num_tokens = x.shape[0]
    if num_tokens == 0:
        return
    block_n = triton.next_power_of_2(head_v_dim)
    rows_per_block = calc_rows_per_block(num_tokens, x.device)
    grid = (triton.cdiv(num_tokens, rows_per_block), num_v_heads)
    _fused_gdn_gated_rms_norm_kernel[grid](
        x,
        z,
        weight,
        out,
        scale if quant_fp8 else (group_scale if quant_group else weight),
        x.stride(0),
        z.stride(0),
        out.stride(0),
        num_tokens,
        eps,
        N=head_v_dim,
        BLOCK_N=block_n,
        ROWS_PER_BLOCK=rows_per_block,
        NORM_BEFORE_GATE=norm_before_gate,
        ACTIVATION=activation,
        QUANT_FP8=quant_fp8,
        QUANT_GROUP=quant_group,
        stride_sf_head=group_scale.stride(1) if quant_group else 0,
        UE8M0=bool(group_scale_rule and group_scale_rule.ue8m0),
        unquantized_ptr=unquantized_out if min_rows > 0 else weight,
        stride_unq_tok=unquantized_out.stride(0) if min_rows > 0 else 0,
        MIN_ROWS=min_rows,
        X_VEC=16 // x.element_size(),
        num_warps=min(max(block_n // 256, 1), 8),
    )
