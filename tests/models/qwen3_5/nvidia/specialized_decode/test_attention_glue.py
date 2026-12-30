# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The glue kernels of the PDL comparison arm against the stock chain they
replace, at the Qwen3.6-35B-A3B geometry (16 q heads, 2 KV heads, head_dim
256, partial interleaved M-RoPE over 64 dims; hidden 2048):

- `attention_front` vs `fused_qk_rmsnorm_rope_gate`, the static FP8 query
  quantization and `reshape_and_cache_flash` into an FP8 cache;
- `gate_quant` vs `fused_sigmoid_gate_mul` with group-128 FP8 output (fp32
  scales), or followed by `per_token_group_quant_fp8` (UE8M0 scales);
- `gemma_add_rms_norm_quant(use_ue8m0=True)` vs its own normed output
  quantized by `per_token_group_quant_fp8(use_ue8m0=True)`.

All are bit-exact at the unit static scales the checkpoint runs with; at
other static scales the K/V insert stays exact and the query differs only
where the two reciprocals round differently.
"""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul
from vllm.model_executor.layers.fused_qk_norm_rope import fused_qk_rmsnorm_rope_gate
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability(90), reason="SM90 kernels"
)

NQ, NKV, HD, ROT = 16, 2, 256, 64
MROPE = (11, 11, 10)
EPS = 1e-6
FP8 = torch.float8_e4m3fn


def _inputs(tokens: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        x = torch.randn(*shape, generator=g, device="cuda", dtype=torch.float32)
        return (x * scale).to(dtype)

    qkv = randn(tokens, (2 * NQ + 2 * NKV) * HD, scale=2.0)
    q_w = randn(HD, scale=0.1)
    k_w = randn(HD, scale=0.1)
    max_pos = 4096
    inv = 1.0 / (1e7 ** (torch.arange(0, ROT, 2, device="cuda") / ROT))
    t = torch.arange(max_pos, device="cuda", dtype=torch.float32)[:, None] * inv
    cos_sin = torch.cat([t.cos(), t.sin()], dim=-1).to(torch.bfloat16)
    pos = torch.randint(0, max_pos, (3, tokens), generator=g, device="cuda")
    return qkv, q_w, k_w, cos_sin, pos


def _cache(blocks: int, block_size: int):
    """The FLASH_ATTN layout `[blocks, kv heads, block_size, 2 * head_dim]`
    (byte storage) and its K and V views `[blocks, block_size, kv heads,
    head_dim]`."""
    raw = torch.zeros(
        (blocks, NKV, block_size, 2 * HD), dtype=torch.uint8, device="cuda"
    )
    k, v = raw.transpose(1, 2).split(HD, dim=-1)
    return raw, k, v


@pytest.mark.parametrize("tokens", [1, 4, 12, 64, 512])
@pytest.mark.parametrize("scales", [(1.0, 1.0, 1.0), (0.5, 0.25, 2.0)])
@pytest.mark.parametrize("mrope", [True, False])
def test_attention_front_matches_stock(tokens, scales, mrope):
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.attention import (
        attention_front,
    )

    qkv, q_w, k_w, cos_sin, pos = _inputs(tokens, seed=tokens)
    positions = pos if mrope else pos[0]
    section = MROPE if mrope else None
    q_scale, k_scale, v_scale = (
        torch.tensor([s], dtype=torch.float32, device="cuda") for s in scales
    )
    block_size = 32
    blocks = (tokens + block_size - 1) // block_size + 2
    # Scattered slots; the last token is padding.
    perm = torch.randperm(blocks * block_size, device="cuda")[:tokens]
    slots = perm.to(torch.int64)
    if tokens > 1:
        slots[-1] = -1

    # The stock chain.
    q_gate, k, v = qkv.split([2 * NQ * HD, NKV * HD, NKV * HD], dim=-1)
    q_ref, k_ref, _ = fused_qk_rmsnorm_rope_gate(
        q_gate, k, q_w, k_w, cos_sin, positions, EPS, NQ, NKV, HD, ROT,
        mrope_section=section, norm_beta=1.0,
    )  # fmt: skip
    q8_ref, _ = ops.scaled_fp8_quant(q_ref, q_scale)
    raw_ref, kc_ref, vc_ref = _cache(blocks, block_size)
    ops.reshape_and_cache_flash(
        k_ref.view(tokens, NKV, HD),
        v.contiguous().view(tokens, NKV, HD),
        kc_ref,
        vc_ref,
        slots,
        "fp8",
        k_scale,
        v_scale,
    )

    raw, kc, vc = _cache(blocks, block_size)
    q8 = attention_front(
        qkv, q_w, k_w, cos_sin, positions, kc.view(FP8), vc.view(FP8), slots,
        q_scale, k_scale, v_scale,
        eps=EPS, num_q_heads=NQ, num_kv_heads=NKV, head_dim=HD, rotary_dim=ROT,
        mrope_section=section,
    )  # fmt: skip
    torch.accelerator.synchronize()

    assert torch.equal(raw, raw_ref), "K/V cache bytes differ"
    got = q8.view(tokens, NQ * HD).view(torch.uint8)
    want = q8_ref.view(torch.uint8)
    if scales[0] == 1.0:
        assert torch.equal(got, want)
    else:
        # At most one FP8 step apart, where the reciprocals round differently.
        diff = (got.to(torch.int16) - want.to(torch.int16)).abs()
        assert int(diff.max()) <= 1 and (diff > 0).float().mean() < 1e-3


@pytest.mark.parametrize("tokens", [1, 4, 12, 64, 512])
@pytest.mark.parametrize("ue8m0", [False, True])
def test_gate_quant_matches_stock(tokens, ue8m0):
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.attention import (
        gate_quant,
    )

    qkv, *_ = _inputs(tokens, seed=100 + tokens)
    g = torch.Generator(device="cuda").manual_seed(7)
    out = torch.randn(
        tokens, NQ * HD, generator=g, device="cuda", dtype=torch.float32
    ).to(torch.bfloat16)
    gate = qkv[:, : 2 * NQ * HD].view(tokens, NQ, 2, HD)[:, :, 1].reshape(tokens, -1)
    if ue8m0:
        gated, _ = fused_sigmoid_gate_mul(out, gate.contiguous())
        codes_ref, scales_ref = per_token_group_quant_fp8(
            gated, 128, column_major_scales=True, use_ue8m0=True
        )
    else:
        codes_ref, scales_ref = fused_sigmoid_gate_mul(
            out, gate.contiguous(), None, kFp8Dynamic128Sym
        )
    codes, scales = gate_quant(out, qkv, num_q_heads=NQ, head_dim=HD, use_ue8m0=ue8m0)
    torch.accelerator.synchronize()
    assert scales.shape == scales_ref.shape
    assert scales.stride() == (1, (tokens + 3) // 4 * 4)  # rows padded to 4 (TMA)
    assert torch.equal(scales, scales_ref)
    assert torch.equal(codes.view(torch.uint8), codes_ref.view(torch.uint8))


@pytest.mark.parametrize("tokens", [1, 4, 32, 512])
@pytest.mark.parametrize("hidden", [2048, 4096])
def test_norm_quant_ue8m0_matches_group_quant(tokens, hidden):
    from vllm.models.qwen3_5.nvidia.ops.fused_norm_quant import (
        gemma_add_rms_norm_quant,
    )

    g = torch.Generator(device="cuda").manual_seed(tokens + hidden)

    def randn(*shape, scale=1.0):
        x = torch.randn(*shape, generator=g, device="cuda", dtype=torch.float32)
        return (x * scale).to(torch.bfloat16)

    x, residual, weight = (
        randn(tokens, hidden, scale=3.0),
        randn(tokens, hidden),
        randn(hidden, scale=0.1),
    )
    codes, scales, y = gemma_add_rms_norm_quant(
        x, residual, weight, EPS, None, kFp8Dynamic128Sym, True, use_ue8m0=True
    )
    codes_ref, scales_ref = per_token_group_quant_fp8(
        y, 128, column_major_scales=True, use_ue8m0=True
    )
    torch.accelerator.synchronize()
    assert torch.equal(scales, scales_ref)
    assert bool((torch.frexp(scales)[0] == 0.5).all()), "scales are not powers of two"
    assert torch.equal(codes.view(torch.uint8), codes_ref.view(torch.uint8))


# (N, K) of the projections the PDL stages run on the decode GEMM: GDN
# in_proj_qkvz, attention qkv_proj (target and MTP drafter), GDN out_proj and
# attention o_proj.
_PROJECTIONS = [(12288, 2048), (9216, 2048), (2048, 4096)]


@pytest.mark.parametrize("sms", [66, 78, 114, 132])
@pytest.mark.parametrize("shape", _PROJECTIONS)
def test_projections_wait_before_they_trigger(shape, sms):
    """A projection that triggered before its own wait would let the kernel
    after it start while the kernel before it still runs: not a waited edge
    (README, "PDL ordering"). So no served projection may: no
    `trigger="prologue"`, and only the kinds whose trigger was checked to follow
    the wait (the grid and persistent kernels; not `qx`)."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.pdl import (
        _measured_dispatch,
    )

    n, k = shape
    for tokens in range(1, 1025):
        kind, config = _measured_dispatch(tokens, n, k, sms)
        assert kind in ("grid", "persistent"), (tokens, kind, config)
        assert getattr(config, "trigger", "end") != "prologue", (tokens, config)


def test_the_drafter_pre_fc_norms_are_a_waited_edge():
    """In the MTP draft-decode graph the speculator rewrites positions and slot
    mappings in-graph; the drafter's pre-fc norms run between those writes and
    the attention front, which reads them before its PDL wait. The norms must
    not let the next kernel launch before their own wait (README, "PDL
    ordering"): launched without PDL, or waiting before they trigger."""
    import inspect

    from vllm.kernels.triton import fused_pre_fc_norms as norms
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import draft

    assert draft.fused_pre_fc_norms is norms.fused_pre_fc_norms
    src = inspect.getsource(norms._fused_pre_fc_norms_kernel.fn)
    trigger = src.find("gdc_launch_dependents")
    assert trigger < 0 or 0 <= src.find("gdc_wait") < trigger
