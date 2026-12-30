# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused GDN verify kernel of the Hopper specialized decode.

`gdn_verify_cute` does in one launch what the generic ReplaySSM decode does in
three (`causal_conv1d_update`, `gdn_replayssm_verify`,
`fused_gdn_gated_rms_norm`), for the Qwen3.5/3.6 GDN geometry (16 key heads,
32 value heads, head dim 128, conv width 4) with a float16 state. It must:

- agree with the stock sequence on one verify step: the conv state exactly,
  the checkpoint and the rings within float16 roundings, the gated outputs
  within bfloat16 roundings, padded rows zero;
- replay bitwise in a CUDA graph;
- give the same bits whatever the persistent grid (it only assigns items to
  CTAs);
- stay as close to a float64 recurrence as the stock kernels over many verify
  steps, with the tracker transition of `_postprocess_replayssm_kernel`.
"""

import random

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

H, HV, K, V = 16, 32, 128, 128
CONV = 2 * H * K + HV * V
WINDOW = 16
EPS = 1e-6
SCALE = K**-0.5
# Qwen3.6-35B-A3B layer 0's gates (bf16 in the checkpoint). With a ~ N(0, 1),
# 20 of its 32 value heads keep more than 99% of the state per token; fp16
# state roundings accumulate over that memory, so these gates, not synthetic
# ones, set the state error that vllm#69180's precision test reports.
LAYER0_A_LOG = [
    -3.3125, -3.765625, -3.46875, 3.53125, -1.984375, -2.28125, -2.859375,
    -2.671875, -3.984375, -3.984375, -3.1875, 4.28125, -2.234375, -2.78125,
    -3.515625, -3.796875, -2.515625, -2.453125, 3.65625, 4.28125, -2.5,
    -3.03125, 4.21875, -3.734375, -3.078125, -3.09375, -3.390625, -3.34375,
    -3.921875, 4.09375, -3.234375, -3.171875,
]  # fmt: skip
LAYER0_DT_BIAS = [
    -4.03125, -2.84375, -2.765625, 0.82421875, 10.125, 9.375, -5.15625,
    -5.28125, -1.953125, -2.1875, -2.40625, -0.04833984375, -3.921875,
    4.96875, -4.15625, -4.3125, 15.5625, 9.25, 0.89453125, -0.83203125,
    -4.53125, 1.1953125, 1.046875, -5.15625, -4.25, -4.1875, -3.625, -4.4375,
    -3.125, 0.578125, -3.34375, -3.21875,
]  # fmt: skip

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(90),
    reason="SM90 kernels",
)


def _weights(seed=0, layer0_gates=False):
    # drawn on the CPU generator: the CUDA one sizes its grid by the SM count
    g = torch.Generator().manual_seed(seed)
    w = {
        "conv_w": (torch.randn(CONV, 4, generator=g) * 0.4).bfloat16().cuda(),
        "A_log": torch.linspace(-4.0, 1.0, HV, device="cuda"),
        "dt_bias": torch.randn(HV, generator=g).bfloat16().cuda(),
        "norm_w": (1.0 + 0.1 * torch.randn(V, generator=g)).bfloat16().cuda(),
    }
    if layer0_gates:
        w["A_log"] = torch.tensor(LAYER0_A_LOG, device="cuda")
        w["dt_bias"] = torch.tensor(LAYER0_DT_BIAS, device="cuda").bfloat16()
    w["A_log32"] = w["A_log"].float().contiguous()
    w["dt_bias32"] = w["dt_bias"].float().contiguous()
    w["norm_w32"] = w["norm_w"].float().contiguous()
    return w


class _Cache:
    """One GDN ReplaySSM page set: conv state (spec layout), checkpoint, rings
    and the in-page trackers (ring_start, num_committed)."""

    def __init__(self, num_slots, T, state_scale=0.05):
        self.R = WINDOW + T
        dev = "cuda"
        # drawn on the CPU (the same values at any SM count), then moved
        self.conv = (torch.randn(num_slots, T + 2, CONV) * 0.5).bfloat16().to(dev)
        self.state = (torch.randn(num_slots, HV, V, K) * state_scale).half().to(dev)
        self.d = (torch.randn(num_slots, HV, self.R, V) * state_scale).half().to(dev)
        k = F.normalize(torch.randn(num_slots, H, self.R, K), dim=-1)
        self.k = k.half().to(dev)
        self.g = (-(torch.rand(num_slots, HV, self.R) * 2.0)).to(dev)
        self.trk = torch.zeros(num_slots, 6, dtype=torch.int32, device=dev)

    @property
    def rs(self):
        return self.trk[:, 0]

    @property
    def nc(self):
        return self.trk[:, 1]

    def clone(self):
        c = object.__new__(_Cache)
        c.R = self.R
        for n in ("conv", "state", "d", "k", "g", "trk"):
            setattr(c, n, getattr(self, n).clone())
        return c


def _stock(qkvz, ba, w, c, nacc, slots, cu, out, T):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update,
    )
    from vllm.model_executor.layers.mamba.ops.gdn_replayssm import (
        gdn_replayssm_verify,
    )
    from vllm.models.qwen3_5.common.fused_gdn_gated_norm import (
        fused_gdn_gated_rms_norm,
    )

    qkv, z = qkvz[:, :CONV], qkvz[:, CONV:]
    b, a = ba.chunk(2, dim=-1)
    qkv = causal_conv1d_update(
        qkv, c.conv.transpose(-1, -2), w["conv_w"], None, "silu",
        conv_state_indices=slots, num_accepted_tokens=nacc, query_start_loc=cu,
        max_query_len=T, validate_data=False,
    )  # fmt: skip
    core = torch.empty(qkvz.shape[0], HV, V, device="cuda", dtype=torch.bfloat16)
    gdn_replayssm_verify(
        qkv, a, b, w["A_log"], w["dt_bias"], c.state, c.d, c.k, c.g, c.rs, c.nc,
        slots, cu, core, max_query_len=T, logical_window=WINDOW, scale=SCALE,
    )  # fmt: skip
    fused_gdn_gated_rms_norm(
        x=core.view(core.shape[0], -1), z=z, weight=w["norm_w"], out=out, eps=EPS,
        num_v_heads=HV, head_v_dim=V, norm_before_gate=True, activation="silu",
    )  # fmt: skip
    return qkv


def _fused(qkvz, ba, w, c, nacc, slots, cu, out, T):
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gdn.verify_cute import (
        gdn_verify_cute,
    )

    gdn_verify_cute(
        qkvz, ba, w["conv_w"], c.conv, nacc, w["A_log32"], w["dt_bias32"],
        w["norm_w32"], c.state, c.d, c.k, c.g, c.trk, slots, cu, out,
        max_query_len=T, logical_window=WINDOW, scale=SCALE, norm_eps=EPS,
    )  # fmt: skip


def _step_inputs(n_req, T, num_slots, varlen, pad_row=True):
    lens = [random.randint(1, T) if varlen else T for _ in range(n_req)]
    if pad_row:
        lens.append(T)
    cu = torch.tensor(
        [0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device="cuda"
    )
    slots = random.sample(range(1, num_slots), n_req) + (
        [NULL_BLOCK_ID] if pad_row else []
    )
    slots = torch.tensor(slots, dtype=torch.int32, device="cuda")
    nacc = torch.tensor(
        [random.randint(1, T) for _ in lens], dtype=torch.int32, device="cuda"
    )
    n_tok = int(cu[-1])
    qkvz = torch.randn(n_tok, CONV + HV * V).bfloat16().cuda()
    ba = torch.randn(n_tok, 2 * HV).bfloat16().cuda()
    return lens, cu, slots, nacc, qkvz, ba


def _assert_close_in_ulps(name, got, ref, ulp, ulps, row_frac=1 / 256):
    """|got - ref| <= ulps * ulp * (|ref| + row_frac * |row|_max), elementwise:
    `ulp` is the format's relative spacing (2^-7 bfloat16, 2^-10 float16); the
    row term covers entries far below their row's scale, whose error is set by
    the row, not by themselves."""
    got, ref = got.double(), ref.double()
    assert torch.isfinite(got).all(), f"{name}: non-finite values"
    tol = ulps * ulp * (ref.abs() + row_frac * ref.abs().amax(-1, keepdim=True))
    bad = (got - ref).abs() > tol
    assert not bad.any(), (
        f"{name}: {int(bad.sum())} of {bad.numel()} past {ulps} ulps; "
        f"max |d| {(got - ref).abs().max().item():.3e}"
    )


# Odd T gives an odd ring length R = WINDOW + T, whose G-ring pair is not a
# multiple of 16 bytes (DFlash with 2, 4 or 6 draft tokens).
@pytest.mark.parametrize("T", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize(
    ("n_req", "varlen", "committed"),
    [(1, False, "rand"), (3, False, "rand"), (8, True, "rand"), (64, False, "rand"),
     (16, False, "empty"), (16, False, "flush")],
)  # fmt: skip
def test_one_step_matches_the_stock_sequence(T, n_req, varlen, committed):
    random.seed(0)
    torch.manual_seed(0)
    w = _weights()
    num_slots = n_req + 3
    cache = _Cache(num_slots, T)
    cache.trk[:, 0] = torch.randint(0, cache.R, (num_slots,), dtype=torch.int32)
    if committed == "rand":
        cache.trk[:, 1] = torch.randint(0, WINDOW + 1, (num_slots,), dtype=torch.int32)
    elif committed == "flush":
        cache.trk[:, 1] = torch.randint(
            WINDOW - T + 1, WINDOW + 1, (num_slots,), dtype=torch.int32
        )
    lens, cu, slots, nacc, qkvz, ba = _step_inputs(n_req, T, num_slots, varlen)
    stock, fused = cache.clone(), cache.clone()
    out_s = torch.full(
        (qkvz.shape[0], HV * V), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    out_f = torch.full_like(out_s, float("nan"))
    _stock(qkvz.clone(), ba, w, stock, nacc, slots, cu, out_s, T)
    _fused(qkvz, ba, w, fused, nacc, slots, cu, out_f, T)
    torch.accelerator.synchronize()

    pad = int(cu[n_req])
    assert out_f[pad:].eq(0).all(), "padded rows must be zero"
    assert torch.equal(fused.conv, stock.conv), "conv state"
    assert torch.equal(fused.trk, stock.trk), "the kernel must not move the trackers"
    # Reduction orders differ (tensor-core tiles, the forward substitution), so
    # single roundings may land on the neighbouring value.
    _assert_close_in_ulps(
        "out", out_f[:pad].view(-1, HV, V), out_s[:pad].view(-1, HV, V), 2.0**-7, 4
    )
    _assert_close_in_ulps("state", fused.state, stock.state, 2.0**-10, 4)
    # A new D row is beta (v - exp(g) k.h0 - history): it cancels terms of its
    # row's size computed from fp16 operands, so a small entry carries an error
    # of about 2^-12 of the row's scale in either kernel (e.g. both ~7e-6 from
    # fp64 at |D| = 2.4e-4 in a row of scale 0.8).
    _assert_close_in_ulps("d ring", fused.d, stock.d, 2.0**-10, 4, row_frac=1 / 16)
    _assert_close_in_ulps("k ring", fused.k, stock.k, 2.0**-10, 2)
    torch.testing.assert_close(fused.g, stock.g, rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize(("T", "n_req"), [(4, 1), (4, 64), (8, 16)])
def test_cuda_graph_replay_is_bitwise(T, n_req):
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gdn.verify_cute import (
        prepare_state_map,
    )

    random.seed(1)
    torch.manual_seed(1)
    w = _weights()
    num_slots = n_req + 2
    cache = _Cache(num_slots, T)
    cache.trk[:, 0] = torch.randint(0, cache.R, (num_slots,), dtype=torch.int32)
    cache.trk[:, 1] = torch.randint(0, WINDOW + 1, (num_slots,), dtype=torch.int32)
    _, cu, slots, nacc, qkvz, ba = _step_inputs(n_req, T, num_slots, False)
    eager, graphed, warm = cache.clone(), cache.clone(), cache.clone()
    out_e = torch.empty(qkvz.shape[0], HV * V, device="cuda", dtype=torch.bfloat16)
    out_g = torch.empty_like(out_e)
    _fused(qkvz, ba, w, eager, nacc, slots, cu, out_e, T)
    _fused(qkvz, ba, w, warm, nacc, slots, cu, torch.empty_like(out_e), T)
    prepare_state_map(graphed.state)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _fused(qkvz, ba, w, graphed, nacc, slots, cu, out_g, T)
    for name in ("conv", "state", "d", "k", "g", "trk"):
        getattr(graphed, name).copy_(getattr(cache, name))
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out_g, out_e)
    for name in ("conv", "state", "d", "k", "g", "trk"):
        assert torch.equal(getattr(graphed, name), getattr(eager, name)), name


@pytest.mark.parametrize(("T", "n_req"), [(4, 64), (8, 16)])
def test_grid_cap_is_bitwise(T, n_req, monkeypatch):
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gdn import (
        verify_cute as vc,
    )

    random.seed(2)
    torch.manual_seed(2)
    w = _weights()
    num_slots = n_req + 2
    cache = _Cache(num_slots, T)
    cache.trk[:, 0] = torch.randint(0, cache.R, (num_slots,), dtype=torch.int32)
    cache.trk[:, 1] = torch.randint(0, WINDOW + 1, (num_slots,), dtype=torch.int32)
    _, cu, slots, nacc, qkvz, ba = _step_inputs(n_req, T, num_slots, False)
    full, capped = cache.clone(), cache.clone()
    out_f = torch.empty(qkvz.shape[0], HV * V, device="cuda", dtype=torch.bfloat16)
    out_c = torch.empty_like(out_f)
    if vc._grid_max(qkvz.device) == vc.H:
        pytest.skip("this device's grid is already one CTA per key head")
    _fused(qkvz, ba, w, full, nacc, slots, cu, out_f, T)
    # One CTA per key head, each walking all n_req items of its head.
    monkeypatch.setattr(vc, "_grid_max", lambda device: vc.H)
    _fused(qkvz, ba, w, capped, nacc, slots, cu, out_c, T)
    torch.accelerator.synchronize()
    assert torch.equal(out_c, out_f)
    for name in ("conv", "state", "d", "k", "g", "trk"):
        assert torch.equal(getattr(capped, name), getattr(full, name)), name


def _ref_inputs(qkv, ba, w):
    x = qkv.double()
    q, k = x[:, : H * K].view(-1, H, K), x[:, H * K : 2 * H * K].view(-1, H, K)
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * SCALE
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q, k = q.repeat_interleave(HV // H, 1), k.repeat_interleave(HV // H, 1)
    b, a = ba.double().chunk(2, dim=-1)
    g = -torch.exp(w["A_log"].double()) * F.softplus(a + w["dt_bias"].double())
    return q, k, x[:, 2 * H * K :].view(-1, HV, V), g, torch.sigmoid(b)


def _ring_state(c, slot):
    """The checkpoint of `slot` advanced by its committed ring rows, in fp64."""
    S = c.state[slot].double()
    start, committed = int(c.rs[slot]), int(c.nc[slot])
    if committed:
        rows = [(start + j) % c.R for j in range(committed)]
        G = c.g[slot][:, rows].double()
        d = c.d[slot][:, rows].double()
        k = c.k[slot][:, rows].double().repeat_interleave(HV // H, 0)
        S = S * torch.exp(G[:, -1])[:, None, None] + torch.einsum(
            "hc,hcv,hck->hvk", torch.exp(G[:, -1:] - G), d, k
        )
    return S


def _rel(x, ref):
    return ((x.double() - ref).norm() / ref.norm()).item()


def _drift(T, steps, seed, h0_scale, layer0_gates=False):
    """Run 4 requests through `steps` verify steps of T tokens with uniform
    random acceptance, on the stock sequence and on the fused kernel, and
    against an fp64 token-by-token recurrence fed the stock conv output (which
    the fused kernel reproduces exactly). Returns, per kernel, the largest
    state error over requests at the last step and over the whole run: the
    error of checkpoint + committed ring rows against fp64, relative."""
    random.seed(seed)
    torch.manual_seed(seed)
    w = _weights(layer0_gates=layer0_gates)
    n_req, num_slots = 4, 8
    cache = _Cache(num_slots, T, state_scale=h0_scale)
    cache.trk[:, 0] = torch.randint(0, cache.R, (num_slots,), dtype=torch.int32)
    cache.conv.zero_()
    stock, fused = cache.clone(), cache.clone()
    slots = torch.tensor(
        random.sample(range(1, num_slots), n_req), dtype=torch.int32, device="cuda"
    )
    true = {s: cache.state[s].double() for s in slots.tolist()}
    nacc = torch.ones(n_req, dtype=torch.int32, device="cuda")
    cu = torch.arange(0, n_req * T + 1, T, dtype=torch.int32, device="cuda")
    n_tok = n_req * T
    run_max = {"stock": 0.0, "fused": 0.0}
    for _ in range(steps):
        qkvz = torch.randn(n_tok, CONV + HV * V).bfloat16().cuda()
        ba = torch.randn(n_tok, 2 * HV).bfloat16().cuda()
        out = torch.empty(n_tok, HV * V, device="cuda", dtype=torch.bfloat16)
        prev_rs, prev_nc = stock.rs.clone(), stock.nc.clone()
        qkv = _stock(qkvz.clone(), ba, w, stock, nacc, slots, cu, out, T)
        _fused(qkvz, ba, w, fused, nacc, slots, cu, torch.empty_like(out), T)
        q, k, v, g, beta = _ref_inputs(qkv, ba, w)
        accepted_all = []
        for row, slot in enumerate(slots.tolist()):
            accepted = random.randint(1, T)
            accepted_all.append(accepted)
            S = true[slot]
            for j in range(accepted):
                t = row * T + j
                S = S * torch.exp(g[t])[:, None, None]
                d = beta[t][:, None] * (v[t] - torch.einsum("hvk,hk->hv", S, k[t]))
                S = S + d[:, :, None] * k[t][:, None, :]
            true[slot] = S
            # Tracker transition of _postprocess_replayssm_kernel.
            for c in (stock, fused):
                if int(prev_nc[slot]) + T > WINDOW:
                    c.rs[slot] = (prev_rs[slot] + prev_nc[slot]) % c.R
                    c.nc[slot] = accepted
                else:
                    c.nc[slot] = prev_nc[slot] + accepted
        nacc = torch.tensor(accepted_all, dtype=torch.int32, device="cuda")
        last = {"stock": 0.0, "fused": 0.0}
        for s in slots.tolist():
            for name, c in (("stock", stock), ("fused", fused)):
                last[name] = max(last[name], _rel(_ring_state(c, s), true[s]))
        for name in run_max:
            run_max[name] = max(run_max[name], last[name])
    assert torch.equal(fused.conv, stock.conv)
    return last, run_max


@pytest.mark.parametrize("T", [3, 4, 8])
def test_drift_against_fp64_matches_the_stock_kernels(T):
    """300 steps from a zero checkpoint and an empty ring."""
    _, run_max = _drift(T, steps=300, seed=2, h0_scale=0.0)
    err_stock, err_fused = run_max["stock"], run_max["fused"]
    # Same roundings in a different order: within a few percent of the stock
    # kernels' own distance to fp64.
    assert err_fused <= 1.1 * err_stock + 2e-5, (
        f"fused {err_fused:.3e} vs stock {err_stock:.3e}"
    )


# The 2,000-step state-error tests. The fused kernel does the stock kernels'
# arithmetic in another accumulation order, so its fp16 state takes a different
# rounding walk; such a reorder moves the error in proportion to the error itself
# (a lost fp32 accumulation would move it by tens of percent). The tests
# therefore bound the fused error relative to the stock kernels' error in the
# same run (same inputs, same acceptance): at most 2% above it, in every
# setting and at every seed. An absolute bound, vllm#69180's 7.2e-4 for the
# float16 state, applies only where it was measured: its own setting and seed
# (`test_2000_step_state_error_in_the_vllm69180_setting`, seed 0) on a GPU with
# 132 SMs. Elsewhere the stock error itself differs (other seeds draw other
# inputs; that test draws on the CUDA generator, whose values for a seed depend
# on the SM count; the model's conv SiLU and synthetic gates change the memory
# the roundings accumulate over), so only the relative bound holds there. Every
# test prints the stock and fused errors.


@pytest.mark.slow_test
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("layer0_gates", [True, False])
def test_2000_step_state_error_is_no_worse_than_the_stock_kernels(seed, layer0_gates):
    """The full fused kernel (conv and its SiLU included) against the stock
    sequence: 4 requests, a window of 16, T = 4 (MTP with 3 draft tokens),
    uniform random acceptance, the checkpoint starting at 0.1 N(0, 1) in fp16,
    2,000 steps; the state error at the last step, the largest over requests,
    with Qwen3.6 layer 0's gates and with the synthetic gates of the other tests
    (shorter memory, about half the error). Relative bound only (see above)."""
    last, _ = _drift(4, steps=2000, seed=seed, h0_scale=0.1, layer0_gates=layer0_gates)
    print(
        f"seed {seed} layer0_gates {layer0_gates}: "
        f"stock {last['stock']:.4e} fused {last['fused']:.4e}"
    )
    assert last["fused"] <= last["stock"] * 1.02, (
        f"fused {last['fused']:.4e} vs stock {last['stock']:.4e}"
    )


def _drift_vllm69180(seed, steps=2000, T=4, n_req=4, h0_scale=0.1):
    """vllm#69180's precision test, input for input: the post-conv q/k/v rows,
    a, b and z are N(0, 1) in bf16, drawn with the global generator in that
    test's order (h0, then per step q/k/v, a, b, the acceptance, z); layer 0's
    gates; the stock arm is `gdn_replayssm_verify` on those rows, and the fused
    kernel gets the same rows through an identity conv (taps 0, 0, 0, 1, no
    activation), whose output is its input bit for bit. Returns the largest
    state error over requests at the last step, per kernel."""
    from vllm.model_executor.layers.mamba.ops.gdn_replayssm import (
        gdn_replayssm_verify,
    )
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gdn.verify_cute import (
        gdn_verify_cute,
    )

    dev = "cuda"
    A_log = torch.tensor(LAYER0_A_LOG, device=dev)
    dt_bias = torch.tensor(LAYER0_DT_BIAS, device=dev)
    gates = {"A_log": A_log, "dt_bias": dt_bias}
    norm_w = torch.ones(V, device=dev)
    conv_w = torch.zeros(CONV, 4, device=dev, dtype=torch.bfloat16)
    conv_w[:, 3] = 1
    num_slots, R = n_req + 1, WINDOW + T

    def zero_cache():
        c = object.__new__(_Cache)
        c.R = R
        c.conv = torch.zeros(num_slots, T + 2, CONV, device=dev, dtype=torch.bfloat16)
        c.state = torch.zeros(num_slots, HV, V, K, device=dev, dtype=torch.float16)
        c.d = torch.zeros(num_slots, HV, R, V, device=dev, dtype=torch.float16)
        c.k = torch.zeros(num_slots, H, R, K, device=dev, dtype=torch.float16)
        c.g = torch.zeros(num_slots, HV, R, device=dev)
        c.trk = torch.zeros(num_slots, 6, dtype=torch.int32, device=dev)
        return c

    torch.manual_seed(seed)
    h0 = (torch.randn(n_req, HV, V, K, device=dev) * h0_scale).half()
    stock, fused = zero_cache(), zero_cache()
    stock.state[1:] = h0
    fused.state[1:] = h0
    slots = torch.arange(1, n_req + 1, dtype=torch.int32, device=dev)
    cu = torch.arange(0, n_req * T + 1, T, dtype=torch.int32, device=dev)
    true = {s: h0[s - 1].double() for s in slots.tolist()}
    nacc = torch.ones(n_req, dtype=torch.int32, device=dev)
    n_tok = n_req * T
    for _ in range(steps):
        mixed = torch.randn(n_tok, CONV, device=dev).bfloat16()
        a = torch.randn(n_tok, HV, device=dev).bfloat16()
        b = torch.randn(n_tok, HV, device=dev).bfloat16()
        acc = torch.randint(1, T + 1, (n_req,), device=dev)
        z = torch.randn(n_tok, HV, V, device=dev).bfloat16()
        prev_rs, prev_nc = stock.rs.clone(), stock.nc.clone()
        core = torch.empty(n_tok, HV, V, device=dev, dtype=torch.bfloat16)
        gdn_replayssm_verify(
            mixed, a, b, A_log, dt_bias, stock.state, stock.d, stock.k, stock.g,
            stock.rs, stock.nc, slots, cu, core, max_query_len=T,
            logical_window=WINDOW, scale=SCALE,
        )  # fmt: skip
        qkvz = torch.cat([mixed, z.flatten(1)], dim=1)
        ba = torch.cat([b, a], dim=1)
        y = torch.empty(n_tok, HV * V, device=dev, dtype=torch.bfloat16)
        gdn_verify_cute(
            qkvz, ba, conv_w, fused.conv, nacc, A_log, dt_bias, norm_w,
            fused.state, fused.d, fused.k, fused.g, fused.trk, slots, cu, y,
            max_query_len=T, logical_window=WINDOW, scale=SCALE, norm_eps=EPS,
            conv_activation=None,
        )  # fmt: skip
        q, k, v, g, beta = _ref_inputs(mixed, ba, gates)
        for row, slot in enumerate(slots.tolist()):
            accepted = int(acc[row])
            S = true[slot]
            for j in range(accepted):
                t = row * T + j
                S = S * torch.exp(g[t])[:, None, None]
                d = beta[t][:, None] * (v[t] - torch.einsum("hvk,hk->hv", S, k[t]))
                S = S + d[:, :, None] * k[t][:, None, :]
            true[slot] = S
            # Tracker transition of _postprocess_replayssm_kernel.
            for c in (stock, fused):
                if int(prev_nc[slot]) + T > WINDOW:
                    c.rs[slot] = (prev_rs[slot] + prev_nc[slot]) % R
                    c.nc[slot] = accepted
                else:
                    c.nc[slot] = prev_nc[slot] + accepted
        nacc = acc.int()
    return {
        name: max(_rel(_ring_state(c, s), true[s]) for s in slots.tolist())
        for name, c in (("stock", stock), ("fused", fused))
    }


@pytest.mark.slow_test
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_2000_step_state_error_in_the_vllm69180_setting(seed):
    """vllm#69180's float16-state precision test (4 requests, a window of 16,
    T = 4, 2,000 steps, layer 0's gates, its inputs and its order of random
    draws). At seed 0 on a 132-SM GPU, that test's own run, the stock kernels'
    error is the 7.2e-4 it reports, and the fused kernel must stay within it; at
    every seed and SM count, within 2% of the stock kernels' error (see
    above)."""
    last = _drift_vllm69180(seed)
    print(
        f"vllm#69180 setting, seed {seed}: "
        f"stock {last['stock']:.4e} fused {last['fused']:.4e}"
    )
    assert last["fused"] <= last["stock"] * 1.02, (
        f"fused {last['fused']:.4e} vs stock {last['stock']:.4e}"
    )
    # The CUDA generator draws other inputs on another SM count (an MPS or MIG
    # slice, a smaller part), where the stock error is not the measured one.
    sms = torch.cuda.get_device_properties().multi_processor_count
    if seed == 0 and sms == 132:
        assert last["fused"] <= 7.2e-4, f"fused {last['fused']:.4e}"
    elif seed == 0:
        print(f"{sms} SMs: the 7.2e-4 bound (measured with 132) is not applied")
