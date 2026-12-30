# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The kernels around the decode attention of a Qwen3.5/3.6 gated attention
layer, each one PDL launch:

- `attention_front`: from the `qkv_proj` output, the q/k Gemma RMSNorm, the
  partial (M-)RoPE, the query's static FP8 quantization and the FP8 insert of
  the new K/V rows into the paged cache. It replaces the stock
  `fused_qk_rmsnorm_rope_gate` + query quant + `reshape_and_cache_flash`
  launches; the gate is not copied (`gate_quant` reads it in place).
- `gate_quant`: `attn_out * sigmoid(gate)` with the per-token-group (128)
  FP8 quantization of the product for `o_proj` (fp32 or UE8M0 scales, as the
  consumer reads them), reading the gate from the `qkv_proj` output.

Numerics follow the stock chain: the normed and rotated q/k are rounded to
bf16 before their FP8 conversion, as the stock kernels store them in bf16
between launches; the gated product is rounded to bf16 before it is
quantized.
"""

import torch

from vllm.triton_utils import tl, triton

from ....ops.fused_norm_quant import _ue8m0_round_up

FP8_MAX = tl.constexpr(448.0)


@triton.jit
def _attention_front_kernel(
    qkv_ptr,
    q_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slot_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    pos_ptr,
    q_scale_ptr,
    k_scale_ptr,
    v_scale_ptr,
    n_slots,
    qkv_stride_t,
    q_out_stride_t,
    cache_stride_b,
    cache_stride_n,
    cache_stride_h,
    cos_sin_stride_p,
    pos_stride_m,
    pos_stride_t,
    block_size,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    NORM_BETA: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    MROPE_SECTION_H: tl.constexpr,
    MROPE_SECTION_W: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    is_k = head >= NUM_Q_HEADS
    local = tl.where(is_k, head - NUM_Q_HEADS, head)
    HALF: tl.constexpr = ROTARY_DIM // 2

    d = tl.arange(0, HEAD_DIM)
    rot = d < ROTARY_DIM
    first = d < HALF
    # The rotation partner of each rotary element; the tail maps to itself.
    partner = tl.where(rot, tl.where(first, d + HALF, d - HALF), d)
    freq = tl.where(first, d, d - HALF)

    # Ahead of the wait, only what was written before this step's graph
    # launched: the norm weights, the RoPE table, and the positions and slot
    # mappings the runner staged. The MTP draft-decode graph rewrites positions
    # and slot mappings in-graph, behind a waited edge (README, "PDL ordering").
    if is_k:
        w = tl.load(k_weight_ptr + d).to(tl.float32) + NORM_BETA
        w_partner = tl.load(k_weight_ptr + partner).to(tl.float32) + NORM_BETA
    else:
        w = tl.load(q_weight_ptr + d).to(tl.float32) + NORM_BETA
        w_partner = tl.load(q_weight_ptr + partner).to(tl.float32) + NORM_BETA
    pos = tl.load(pos_ptr + token * pos_stride_t).to(tl.int64)
    if HAS_MROPE:
        pos_h = tl.load(pos_ptr + pos_stride_m + token * pos_stride_t).to(tl.int64)
        pos_w = tl.load(pos_ptr + 2 * pos_stride_m + token * pos_stride_t).to(tl.int64)
        is_h = (freq % 3 == 1) & (freq < 3 * MROPE_SECTION_H)
        is_w = (freq % 3 == 2) & (freq < 3 * MROPE_SECTION_W)
        pos = tl.where(is_h, pos_h, tl.where(is_w, pos_w, pos))
    cs = cos_sin_ptr + pos * cos_sin_stride_p
    cos = tl.load(cs + freq, mask=rot, other=1.0).to(tl.float32)
    sin = tl.load(cs + HALF + freq, mask=rot, other=0.0).to(tl.float32)
    sin = tl.where(first, -sin, sin)
    slot = tl.load(slot_ptr + token, mask=token < n_slots, other=-1).to(tl.int64)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    row = qkv_ptr + token * qkv_stride_t
    # Per q head: [q | gate]; then the k heads, then the v heads.
    if is_k:
        in_base = row + NUM_Q_HEADS * 2 * HEAD_DIM + local * HEAD_DIM
    else:
        in_base = row + local * 2 * HEAD_DIM
    x = tl.load(in_base + d).to(tl.float32)
    x_partner = tl.load(in_base + partner).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps)
    xn = (x * inv_rms * w).to(tl.bfloat16).to(tl.float32)
    xn_partner = (x_partner * inv_rms * w_partner).to(tl.bfloat16).to(tl.float32)
    y = tl.where(rot, xn * cos + xn_partner * sin, xn)
    y = y.to(tl.bfloat16).to(tl.float32)

    if is_k:
        if slot >= 0:
            dst = (
                (slot // block_size) * cache_stride_b
                + (slot % block_size) * cache_stride_n
                + local * cache_stride_h
            )
            # As the FP8 cache insert: divided by the scale.
            k_scale = tl.load(k_scale_ptr)
            k8 = tl.clamp(y / k_scale, -FP8_MAX, FP8_MAX)
            tl.store(k_cache_ptr + dst + d, k8.to(k_cache_ptr.dtype.element_ty))
            v_scale = tl.load(v_scale_ptr)
            v = tl.load(
                row + (NUM_Q_HEADS * 2 + NUM_KV_HEADS) * HEAD_DIM + local * HEAD_DIM + d
            ).to(tl.float32)
            v8 = tl.clamp(v / v_scale, -FP8_MAX, FP8_MAX)
            tl.store(v_cache_ptr + dst + d, v8.to(v_cache_ptr.dtype.element_ty))
    else:
        # As the static per-tensor query quant: times the scale's reciprocal.
        q_scale = tl.load(q_scale_ptr)
        q8 = tl.clamp(y * tl.math.div_rn(1.0, q_scale), -FP8_MAX, FP8_MAX)
        tl.store(
            q_out_ptr + token * q_out_stride_t + local * HEAD_DIM + d,
            q8.to(q_out_ptr.dtype.element_ty),
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def attention_front(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    mrope_section: tuple[int, int, int] | None = None,
    norm_beta: float = 1.0,
    out: torch.Tensor | None = None,
    use_pdl: bool = True,
) -> torch.Tensor:
    """q/k RMSNorm + RoPE, FP8 query, FP8 K/V insert; returns the FP8 query
    `[tokens, num_q_heads, head_dim]`.

    Args:
        qkv: `[tokens, >= (2 * num_q_heads + 2 * num_kv_heads) * head_dim]`
            bf16, per q head `[q | gate]`, then k, then v.
        q_weight: q RMSNorm weight `[head_dim]`.
        k_weight: k RMSNorm weight `[head_dim]`.
        cos_sin_cache: `[max_position, rotary_dim]`, `[cos | sin]` per row.
        positions: `[tokens]`, or `[3, tokens]` with `mrope_section`.
        key_cache: FP8 `[blocks, block_size, num_kv_heads, head_dim]` view
            (any strides, unit last stride).
        value_cache: as `key_cache`, with the same strides.
        slot_mapping: the step's cache slots; rows past its length or with a
            negative slot are not inserted.
        q_scale: the layer's static FP8 query scale (fp32, one element).
        k_scale: the static FP8 key scale.
        v_scale: the static FP8 value scale.
        eps: RMSNorm epsilon.
        num_q_heads: query heads.
        num_kv_heads: KV heads.
        head_dim: head size, a power of two.
        rotary_dim: rotated leading dims of each head (NeoX halves).
        mrope_section: interleaved T/H/W frequency counts for 2D positions.
        norm_beta: added to the RMSNorm weights (1.0: Gemma `1 + w`).
        out: optional FP8 query output `[tokens, num_q_heads, head_dim]`.
        use_pdl: launch with programmatic dependent launch.

    """
    tokens = qkv.shape[0]
    assert qkv.dtype == torch.bfloat16 and qkv.stride(-1) == 1
    assert qkv.shape[1] >= (2 * num_q_heads + 2 * num_kv_heads) * head_dim
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(-1) == 1
    assert head_dim == triton.next_power_of_2(head_dim) and rotary_dim % 2 == 0
    if out is None:
        out = torch.empty(
            (tokens, num_q_heads, head_dim),
            dtype=key_cache.dtype,
            device=qkv.device,
        )
    if tokens == 0:
        return out
    has_mrope = positions.ndim == 2
    if has_mrope:
        assert mrope_section is not None and sum(mrope_section) == rotary_dim // 2
        pos_stride_m, pos_stride_t = positions.stride()
        section_h, section_w = mrope_section[1], mrope_section[2]
    else:
        pos_stride_m, pos_stride_t = 0, positions.stride(0)
        section_h = section_w = 0
    _attention_front_kernel[(tokens, num_q_heads + num_kv_heads)](
        qkv,
        out,
        key_cache,
        value_cache,
        slot_mapping,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        q_scale,
        k_scale,
        v_scale,
        slot_mapping.shape[0],
        qkv.stride(0),
        out.stride(0),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        cos_sin_cache.stride(0),
        pos_stride_m,
        pos_stride_t,
        key_cache.shape[1],
        eps,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_dim,
        NORM_BETA=norm_beta,
        HAS_MROPE=has_mrope,
        MROPE_SECTION_H=section_h,
        MROPE_SECTION_W=section_w,
        USE_PDL=use_pdl,
        # As the stock kernel at head_dim 256: the same row-sum order.
        num_warps=max(1, head_dim // 64),
        launch_pdl=use_pdl,
    )
    return out


@triton.jit
def _gate_quant_kernel(
    x_ptr,
    qkv_ptr,
    out_ptr,
    scale_ptr,
    x_stride_t,
    qkv_stride_t,
    out_stride_t,
    scale_stride_t,
    scale_stride_g,
    HEAD_DIM: tl.constexpr,
    UE8M0: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    d = tl.arange(0, HEAD_DIM)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        # o_proj streams its weights while this runs.
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(x_ptr + token * x_stride_t + head * HEAD_DIM + d).to(tl.float32)
    g = tl.load(qkv_ptr + token * qkv_stride_t + head * 2 * HEAD_DIM + HEAD_DIM + d)
    # As `fused_sigmoid_gate_mul`: the product rounded to bf16, then the
    # per-token-group (128) FP8 quantization.
    y = (x * tl.sigmoid(g.to(tl.float32))).to(tl.bfloat16).to(tl.float32)
    y = y.reshape(HEAD_DIM // 128, 128)
    scale = tl.math.div_rn(tl.maximum(tl.max(tl.abs(y), 1), 1e-10), FP8_MAX)
    if UE8M0:
        scale = _ue8m0_round_up(scale)
    groups = head * (HEAD_DIM // 128) + tl.arange(0, HEAD_DIM // 128)
    tl.store(scale_ptr + token * scale_stride_t + groups * scale_stride_g, scale)
    q = tl.clamp(y * tl.math.div_rn(1.0, scale[:, None]), -FP8_MAX, FP8_MAX)
    tl.store(
        out_ptr + token * out_stride_t + head * HEAD_DIM + d,
        q.reshape(HEAD_DIM).to(out_ptr.dtype.element_ty),
    )


def gate_quant(
    attn_out: torch.Tensor,
    qkv: torch.Tensor,
    *,
    num_q_heads: int,
    head_dim: int,
    use_ue8m0: bool = False,
    use_pdl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`attn_out * sigmoid(gate)` quantized to FP8 per token and group of 128,
    the gate read from `qkv` (per q head `[q | gate]`). Returns the FP8 codes
    `[tokens, num_q_heads * head_dim]` and the fp32 scales `[tokens,
    groups]`, column-major as the block-FP8 GEMMs read them, with the row
    stride rounded up to a multiple of 4 (the TMA-aligned layout of
    `per_token_group_quant_fp8(tma_aligned_scales=True)`); with
    `use_ue8m0` the scales are powers of two, as
    `per_token_group_quant_fp8(use_ue8m0=True)` makes them."""
    tokens = attn_out.shape[0]
    hidden = num_q_heads * head_dim
    assert attn_out.shape[-1] == hidden and attn_out.stride(-1) == 1
    assert head_dim % 128 == 0 and qkv.stride(-1) == 1
    out = torch.empty(
        (tokens, hidden), dtype=torch.float8_e4m3fn, device=attn_out.device
    )
    rows = max(-(-tokens // 4) * 4, 4)
    scales = torch.empty(
        (hidden // 128, rows), dtype=torch.float32, device=attn_out.device
    ).t()[:tokens]
    if tokens == 0:
        return out, scales
    _gate_quant_kernel[(tokens, num_q_heads)](
        attn_out,
        qkv,
        out,
        scales,
        attn_out.stride(0),
        qkv.stride(0),
        out.stride(0),
        scales.stride(0),
        scales.stride(1),
        HEAD_DIM=head_dim,
        UE8M0=use_ue8m0,
        USE_PDL=use_pdl,
        num_warps=2,
        launch_pdl=use_pdl,
    )
    return out, scales
