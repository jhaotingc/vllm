# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized DFlash drafter's kernels against the stock drafter's, at the
Qwen3.6-35B-A3B DFlash geometry (32 q heads, 8 KV heads, head_dim 128, full
NeoX RoPE, theta 1e7; hidden 2048) with an FP8 FLASH_ATTN cache:

- q/k RMSNorm, RoPE and K/V insert: the stock chain (two `rms_norm`,
  `rotary_embedding`, `reshape_and_cache_flash`) vs `fused_qknorm_rope_cache`
  on the FLASH_ATTN cache view, with the drafter's BF16 RoPE table; bit-exact
  query and cache bytes;
- the context K/V store: `PerLayerContextKVWriter` with a slot mapping per
  layer vs the stock one-launch `ContextKVWriter` run once per KV cache group,
  bit-exact cache bytes; and vs the stock unfused chain of
  `DFlashQwen3Model.precompute_and_store_context_kv` (grouped K RMSNorm,
  rotary, one `reshape_and_cache_flash` per layer), V bytes exact and at most
  0.1% of the written K bytes different (the chain's K RMSNorm sums in another
  order, so a K byte can land a few FP8 codes away);
- the BF16 GEMMs: `linears.run` (FlashInfer's warp split-K) vs cuBLAS, both
  against an FP64 reference;
- the fused layer GEMMs (`hopper/draft/warp_gemm.py`: RMSNorm prologue,
  residual-add or SiLU*mul epilogue) vs the stock chain (`rms_norm`, cuBLAS,
  `fused_add_rms_norm`, `silu_and_mul`), both against an FP64 reference, and
  CUDA graph replay against eager, bitwise; at the tactics of
  `linears.TACTICS` and, for the RMSNorm-prologue GEMMs, of the `layer` pass
  (`layer.NORM_TACTICS`);
- the drafter's load-time refusals: they name the specialized decode's
  measured defaults only when those chose the variant.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability(90), reason="SM90 tables and kernels"
)

HQ, HKV, HD, LAYERS = 32, 8, 128, 6
EPS = 1e-6
BLOCKS, BLOCK_SIZE = 32, 64


def _rope_table(dtype, max_pos=8192):
    inv = 1.0 / (1e7 ** (torch.arange(0, HD, 2, device="cuda") / HD))
    t = torch.arange(max_pos, device="cuda", dtype=torch.float32)[:, None] * inv
    return torch.cat([t.cos(), t.sin()], dim=-1).to(dtype)


def _fa_cache(token_major: bool):
    """An FP8 FLASH_ATTN cache as vLLM allocates it (uint8 storage), logical
    `[blocks, heads, block_size, 2 * hd]`."""
    if token_major:
        cache = torch.zeros(BLOCKS, BLOCK_SIZE, HKV, 2 * HD, dtype=torch.uint8)
        return cache.cuda().permute(0, 2, 1, 3)
    return torch.zeros(BLOCKS, HKV, BLOCK_SIZE, 2 * HD, dtype=torch.uint8).cuda()


def _kv_views(cache):
    """The key and value views the FLASH_ATTN backend writes through."""
    return cache.transpose(1, 2).split(HD, dim=-1)


def _slots(g, rows):
    slots = torch.randperm(BLOCKS * BLOCK_SIZE, generator=g, device=g.device)[:rows]
    if rows > 4:
        slots[rows // 2] = -1  # a padded row
    return slots.to(device="cuda", dtype=torch.int64)


def _attn(cache, k_scale, v_scale):
    """The `Attention` fields the context K/V writers read."""
    return SimpleNamespace(
        kv_cache=cache,
        kv_cache_dtype="fp8",
        _k_scale=k_scale,
        _v_scale=v_scale,
        attn_backend=SimpleNamespace(get_name=lambda: "FLASH_ATTN"),
        impl=SimpleNamespace(dcp_world_size=1),
        kv_sharing_target_layer_name=None,
    )


# The share of written K bytes the one-launch store may write differently from
# the unfused chain: the share bound of `assert_fp8_close`
# (tests/kernels/test_minimax_m3_dspark_draft.py:135-147, at least 99.9% of the
# FP8 cache bytes equal) for the same kind of store. Its one-code bound on the
# rest does not apply: where the two K RMSNorm sums round apart, a byte can land
# a few codes away.
_K_OFF_SHARE = 1e-3


# The drafter's RoPE table is BF16: the stock rotary converts its table to the
# activations' dtype on every call, and `_fusable` refuses a table in any other
# dtype (with an FP32 table the fused op and the stock kernel round differently).
@pytest.mark.parametrize("rows", [8, 56, 256])
@pytest.mark.parametrize("token_major", [True, False])
@pytest.mark.parametrize("scale", [1.0, 0.37])
def test_qknorm_rope_kv_insert_fa_cache(rows, token_major, scale):
    from vllm.v1.attention.backends.fa_utils import reshape_and_cache_flash

    g = torch.Generator(device="cuda").manual_seed(rows)
    qkv = torch.randn(rows, (HQ + 2 * HKV) * HD, generator=g, device="cuda") * 2
    qkv = qkv.to(torch.bfloat16)
    q_w = (1 + 0.1 * torch.randn(HD, generator=g, device="cuda")).bfloat16()
    k_w = (1 + 0.1 * torch.randn(HD, generator=g, device="cuda")).bfloat16()
    cos_sin = _rope_table(torch.bfloat16)
    pos = torch.randint(0, 8000, (rows,), generator=g, device="cuda")
    slots = _slots(g, rows)
    k_scale = torch.tensor([scale], device="cuda")
    v_scale = torch.tensor([scale * 0.5], device="cuda")

    # Stock chain.
    ref_cache = _fa_cache(token_major)
    q, k, v = qkv.split([HQ * HD, HKV * HD, HKV * HD], dim=-1)
    qn = torch.empty(rows, HQ, HD, dtype=qkv.dtype, device="cuda")
    kn = torch.empty(rows, HKV, HD, dtype=qkv.dtype, device="cuda")
    ops.rms_norm(qn, q.reshape(rows, HQ, HD), q_w, EPS)
    ops.rms_norm(kn, k.reshape(rows, HKV, HD), k_w, EPS)
    qn, kn = qn.view(rows, -1), kn.view(rows, -1)
    ops.rotary_embedding(pos, qn, kn, HD, cos_sin, True)
    kc, vc = _kv_views(ref_cache)
    reshape_and_cache_flash(
        kn.view(rows, HKV, HD),
        v.reshape(rows, HKV, HD),
        kc,
        vc,
        slots,
        "fp8",
        k_scale,
        v_scale,
    )

    # Fused, as `dflash_qknorm_rope_kv_insert` calls it.
    cache = _fa_cache(token_major)
    kc, vc = _kv_views(cache)
    q_fused, _, _ = ops.fused_qknorm_rope_cache(
        qkv,
        q_w,
        k_w,
        cos_sin,
        pos,
        slots,
        kc,
        vc,
        HQ,
        HKV,
        HD,
        cos_sin.shape[-1],
        EPS,
        kv_cache_dtype="fp8",
        k_scale=k_scale,
        v_scale=v_scale,
    )
    assert torch.equal(q_fused.view(torch.int16), qn.view(torch.int16))
    assert torch.equal(cache, ref_cache)
    assert ref_cache.any()


@pytest.mark.parametrize("rows", [8, 56, 256])
@pytest.mark.parametrize("token_major", [True, False])
@pytest.mark.parametrize("scale", [1.0, 0.37])
def test_per_layer_context_kv_store(rows, token_major, scale):
    from vllm.models.common.ops.draft_context_kv import ContextKVWriter
    from vllm.models.qwen3_5.nvidia.specialized_decode.drafter.context_kv import (
        PerLayerContextKVWriter,
    )
    from vllm.v1.attention.backends.fa_utils import reshape_and_cache_flash

    # Inputs drawn on the CPU: the same values on any SM count (CUDA's
    # generator sizes its grid by the SM count, so its draws are not).
    g = torch.Generator().manual_seed(rows + 1)
    kv = torch.randn(rows, LAYERS, 2, HKV, HD, generator=g) * 2
    kv = kv.to("cuda", torch.bfloat16)
    weight = (1 + 0.1 * torch.randn(LAYERS, HD, generator=g)).to("cuda", torch.bfloat16)
    cos_sin = _rope_table(torch.bfloat16)
    pos = torch.randint(0, 8000, (rows,), generator=g).cuda()
    # Two KV cache groups (five sliding-window layers, one full layer): rows
    # of one buffer, as the speculator's per-group context slot mappings.
    slot_buffer = torch.stack([_slots(g, rows + 8), _slots(g, rows + 8)])
    per_layer = [slot_buffer[0, :rows]] * (LAYERS - 1) + [slot_buffer[1, :rows]]
    scales = [
        (torch.tensor([scale], device="cuda"), torch.tensor([scale / 2], device="cuda"))
        for _ in range(LAYERS)
    ]

    # Stock unfused chain.
    ref = [_fa_cache(token_major) for _ in range(LAYERS)]
    all_k, all_v = kv.permute(2, 1, 0, 3, 4).contiguous()
    k_n = torch.empty_like(all_k)
    ops.rms_norm(k_n, all_k, weight, EPS)
    ops.rotary_embedding(
        pos.repeat(LAYERS), k_n.view(LAYERS * rows, -1), None, HD, cos_sin, True
    )
    for i in range(LAYERS):
        kc, vc = _kv_views(ref[i])
        reshape_and_cache_flash(
            k_n[i], all_v[i], kc, vc, per_layer[i], "fp8", *scales[i]
        )

    caches = [_fa_cache(token_major) for _ in range(LAYERS)]
    attns = [_attn(c, ks, vs) for c, (ks, vs) in zip(caches, scales)]
    PerLayerContextKVWriter()(attns, kv, weight, pos, cos_sin, per_layer, EPS)

    # The stock one-launch writer, once per KV cache group (it needs one slot
    # mapping shared by its layers): the same kernel, so the same bytes.
    stock = [_fa_cache(token_major) for _ in range(LAYERS)]
    groups = ((list(range(LAYERS - 1)), per_layer[0]), ([LAYERS - 1], per_layer[-1]))
    for idx, slots in groups:
        ContextKVWriter()(
            [_attn(stock[i], *scales[i]) for i in idx],
            kv[:, idx].contiguous(),
            weight[idx].contiguous(),
            pos,
            cos_sin,
            slots,
            EPS,
        )
    for i in range(LAYERS):
        assert torch.equal(caches[i], stock[i]), f"layer {i}"

    written = sum(int((s >= 0).sum()) for s in per_layer) * HKV * HD
    k_off = 0
    for i in range(LAYERS):
        k, v = caches[i].split(HD, dim=-1)
        ref_k, ref_v = ref[i].split(HD, dim=-1)
        assert torch.equal(v, ref_v), f"layer {i} V"
        k_off += int((k != ref_k).sum())
    assert k_off <= _K_OFF_SHARE * written, f"{k_off} of {written} K bytes differ"
    assert all(c.any() for c in ref)


@pytest.mark.parametrize(
    "n,k", [(2048, 16384), (12288, 2048), (6144, 2048), (2048, 4096), (2048, 6144)]
)
@pytest.mark.parametrize("rows", [6, 8, 16, 32])
def test_warp_splitk_linears(n, k, rows):
    from vllm.models.qwen3_5.nvidia.specialized_decode.drafter import linears

    plan = linears.plan_for(n, k)
    if plan is None:
        pytest.skip("FlashInfer's warp split-K is not available")
    assert plan is not None
    g = torch.Generator(device="cuda").manual_seed(n + k + rows)
    weight = (torch.randn(n, k, generator=g, device="cuda") / k**0.5).bfloat16()
    x = torch.randn(rows, k, generator=g, device="cuda").bfloat16()
    out = linears.run(x, weight, plan)
    if rows not in plan:
        assert out is None
        return
    assert out is not None and out.shape == (rows, n) and out.dtype == torch.bfloat16
    ref = x.double() @ weight.double().t()
    err = (out.double() - ref).abs().max().item()
    err_cublas = (torch.mm(x, weight.t()).double() - ref).abs().max().item()
    # One BF16 rounding of an FP32 sum: within one BF16 ulp of the largest
    # output, as cuBLAS.
    assert err <= max(1.25 * err_cublas, ref.abs().max().item() * 2**-8)


# (prologue, epilogue, weight rows N, K) of the drafter layer's four fused GEMMs.
_FUSED = {
    "qkv": ("rmsnorm", "store", 6144, 2048),
    "o_proj": ("none", "residual", 2048, 4096),
    "gate_up": ("rmsnorm", "silu_mul", 12288, 2048),
    "down": ("none", "residual", 2048, 6144),
}


@pytest.mark.parametrize("op", list(_FUSED))
@pytest.mark.parametrize("rows", [1, 5, 8, 13, 16])
def test_draft_warp_gemm(op, rows):
    from vllm.models.qwen3_5.nvidia.specialized_decode.drafter import linears

    _, _, n, k = _FUSED[op]
    table = linears.TACTICS[(n, k)]
    _check_draft_warp_gemm(op, rows, table[min(s for s in table if s >= rows)])


@pytest.mark.parametrize("op", ["qkv", "gate_up"])
@pytest.mark.parametrize("rows", [1, 6, 7, 8])
def test_draft_warp_gemm_layer_tactics(op, rows):
    """The RMSNorm-prologue GEMMs at the `layer` pass's own tactics."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.drafter import layer

    _, _, n, k = _FUSED[op]
    table = layer.NORM_TACTICS[(n, k)]
    assert rows <= layer.MAX_ROWS <= max(table)
    _check_draft_warp_gemm(op, rows, table[min(s for s in table if s >= rows)])


def _check_draft_warp_gemm(op, rows, tactic):
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.draft import (
        warp_gemm,
    )

    prologue, epilogue, n, k = _FUSED[op]
    tactic = warp_gemm.Tactic(*tactic)
    g = torch.Generator(device="cuda").manual_seed(n + k + rows)
    weight = (torch.randn(n, k, generator=g, device="cuda") / k**0.5).bfloat16()
    x = torch.randn(rows, k, generator=g, device="cuda").bfloat16()
    gamma = (1 + 0.1 * torch.randn(k, generator=g, device="cuda")).bfloat16()
    hidden = n // 2 if epilogue == "silu_mul" else n
    residual = torch.randn(rows, hidden, generator=g, device="cuda").bfloat16()

    # The stock chain and an FP64 reference.
    xs, xd = x, x.double()
    if prologue == "rmsnorm":
        xs = torch.empty_like(x)
        ops.rms_norm(xs, x, gamma, EPS)
        xd = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + EPS) * gamma.double()
    y, yd = torch.mm(xs, weight.t()), xd @ weight.double().t()
    if epilogue == "silu_mul":
        stock = torch.empty(rows, hidden, dtype=y.dtype, device="cuda")
        torch.ops._C.silu_and_mul(stock, y)
        gate, up = yd.chunk(2, dim=-1)
        ref = gate * torch.sigmoid(gate) * up
    elif epilogue == "residual":
        stock = residual.clone()
        ops.fused_add_rms_norm(y, stock, gamma[:hidden], EPS)
        ref = yd + residual.double()
    else:
        stock, ref = y, yd

    def fused(out):
        return warp_gemm.draft_gemm(
            x,
            weight,
            out,
            tactic,
            prologue,
            epilogue,
            gamma if prologue == "rmsnorm" else None,
            EPS,
        )

    def fresh():
        if epilogue == "residual":
            return residual.clone()
        return torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")

    out = fused(fresh())
    err = (out.double() - ref).abs().max().item()
    err_stock = (stock.double() - ref).abs().max().item()
    assert err <= max(1.25 * err_stock, ref.abs().max().item() * 2**-8), (
        err,
        err_stock,
    )
    assert torch.equal(fused(fresh()), out)

    graph_out = fresh()
    start = graph_out.clone()
    fused(graph_out.clone())  # compiled outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused(graph_out)
    graph_out.copy_(start)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(graph_out, out)


class _Writer:
    """Stands in for `PerLayerContextKVWriter`: supports every layer."""

    supports = staticmethod(lambda attns: [])


@pytest.mark.parametrize("measured", ["dflash with 7 draft tokens", ""])
@pytest.mark.parametrize("stage", ["glue", "layer"])
def test_a_drafter_refusal_names_the_measured_defaults(stage, measured, monkeypatch):
    """The drafter's load-time refusals (its glue, then the `layer` pass) name
    the measured defaults and the `{}` opt-out only when those defaults chose
    the variant (`register`'s `measured`)."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.drafter import model as M

    cls = M.SpecializedDFlashQwen3Model
    monkeypatch.setattr(cls, "variant", "layer")
    monkeypatch.setattr(cls, "measured", measured)
    # The stock model's own part is the stock tests'.
    monkeypatch.setattr(
        M.DFlashQwen3Model, "_build_fused_kv_buffers", lambda self: None
    )
    glue = ["the TRITON_ATTN attention backend"] if stage == "glue" else []
    monkeypatch.setattr(M, "_fusable", lambda attn: glue)
    monkeypatch.setattr(M, "PerLayerContextKVWriter", _Writer)
    layer = SimpleNamespace(build=lambda model: ["a residual epilogue tactic"])
    monkeypatch.setattr(M, "FusedQueryPass", layer)
    model = cls.__new__(cls)
    model._glue, model._gemm, model._layer = True, False, True
    model._head_dim = HD
    model._rope_cos_sin_cache = torch.zeros(1, HD)
    rope = SimpleNamespace(rotary_dim=HD)
    model.layers = [
        SimpleNamespace(self_attn=SimpleNamespace(rotary_emb=rope, attn=None))
    ]
    with pytest.raises(ValueError) as refusal:
        model._build_fused_kv_buffers()
    message = str(refusal.value)
    assert ("the TRITON_ATTN attention backend" in message) == (stage == "glue")
    assert ("a residual epilogue tactic" in message) == (stage == "layer")
    named = "measured defaults for dflash with 7 draft tokens" in message
    assert named == bool(measured)
    assert ('{"policy": {}}' in message) == bool(measured)


def test_register_passes_the_measured_setup(monkeypatch):
    """`register` gives the drafter class the measured setup that chose its
    variant, and an explicit policy's empty one."""
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.models.qwen3_5.nvidia.specialized_decode.drafter import model as M

    cls = M.SpecializedDFlashQwen3Model
    monkeypatch.setattr(cls, "variant", cls.variant)
    monkeypatch.setattr(cls, "measured", cls.measured)
    monkeypatch.setattr(ModelRegistry, "register_model", lambda arch, model: None)
    M.register("layer", "dflash with 7 draft tokens")
    assert (cls.variant, cls.measured) == ("layer", "dflash with 7 draft tokens")
    M.register("fused")
    assert (cls.variant, cls.measured) == ("fused", "")
