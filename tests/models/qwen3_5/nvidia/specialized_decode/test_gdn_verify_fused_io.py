# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused-neighbour builds of the GDN verify kernel, as the PDL-chained GDN
layer calls them: b and a computed in the kernel from the layer's normed hidden
rows (`hidden`, `w_ba`, in place of the in_proj_ba linear), and the output
written as out_proj's FP8 input (`out_q`, `out_scale`, `ue8m0`).

Each build runs several verify steps, with the ReplaySSM tracker transition
between them, beside the plain build (bf16 `ba` in, bf16 output) fed the b and a
that the fused build computes: the same fp32 dots, summed in the kernel's order
and rounded to bf16. The builds must agree bitwise:

- conv state, checkpoint, d/k/g rings and trackers;
- a `ba_in` build's bf16 output with the plain build's;
- the FP8 codes and scales with `per_token_group_quant_fp8` of the plain build's
  bf16 output, padding rows included;
- under CUDA-graph replay as in eager.

The kernel's two_cta form (two CTAs per SM, no producer warp; the stages run it
where it gives each CTA one work item) runs the same per-item code, so each
build in that form must match the same build in the one-CTA form bitwise:
caches and outputs, over the same verify steps, with work items that are
padding rows ahead of real ones and several items per CTA. The same holds for
the vsplit form (one work item per (request, value head); the stages run it for
up to 2 requests of 8 tokens), whose pair flags are zero after every launch.

The two stages that launch these builds (`gdn/pdl_fused.py`, `gdn/cute_q.py`)
must launch at each captured token count only a build their warmup compiled,
take b and a from the core exactly where they say, and hand out_proj FP8 codes
and scales in the layout `per_token_group_quant_fp8` gives it.
"""

import random
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

H, HV, K, V = 16, 32, 128, 128
CONV = 2 * H * K + HV * V
HIDDEN = 2048
WINDOW = 16
EPS = 1e-6
SCALE = K**-0.5
STEPS = 6
CACHE_NAMES = ("conv", "state", "d", "k", "g", "trk")
# (ba_in, qout); qout 0: bf16 output, 1: FP8 codes + fp32 scales, 2: FP8 codes +
# UE8M0 scales. The PDL-chained layer runs (True, 1 or 2) up to 64 tokens and
# (False, 1 or 2) above; (True, 0) checks b and a on their own.
BUILDS = [(True, 0), (True, 1), (True, 2), (False, 1), (False, 2)]

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(90),
    reason="SM90 kernels",
)


def _ba_in_order(hidden, w_ba):
    """The b and a that a `ba_in` build computes. Each of the 256 consumer
    threads owns hidden columns 8 * tid .. 8 * tid + 7 and sums their products in
    column order; each warp sums its 32 lanes pairwise across lane bits 16, 8,
    4, 2, 1 (the reduce-scatter); the eight warp sums add in warp order; the
    fp32 total rounds to bf16. A product of two bf16 values is exact in fp32, so
    this order alone sets the bits."""
    p = hidden.float()[:, None, :] * w_ba.float()[None, :, :]
    p = p.view(*p.shape[:2], 8, 32, 8)  # [tokens, 2 * HV, warp, lane, column]
    acc = torch.zeros_like(p[..., 0])
    for c in range(8):
        acc = acc + p[..., c]
    for half in (16, 8, 4, 2, 1):
        acc = acc[..., :half] + acc[..., half : 2 * half]
    acc = acc[..., 0]
    total = torch.zeros_like(acc[..., 0])
    for w in range(8):
        total = total + acc[..., w]
    return total.to(torch.bfloat16)


def _weights(g):
    # drawn on a CPU generator: the CUDA one sizes its grid by the SM count
    return {
        "conv_w": (torch.randn(CONV, 4, generator=g) * 0.4).bfloat16().cuda(),
        "A_log32": torch.linspace(-4.0, 1.0, HV, device="cuda"),
        "dt_bias32": torch.randn(HV, generator=g).bfloat16().float().cuda(),
        "norm_w32": (1.0 + 0.1 * torch.randn(V, generator=g)).bfloat16().float().cuda(),
        "w_ba": (torch.randn(2 * HV, HIDDEN, generator=g) * 0.02).bfloat16().cuda(),
    }


class _Cache:
    """One GDN ReplaySSM page set: conv state (spec layout), checkpoint, rings
    and the in-page trackers (ring_start, num_committed)."""

    def __init__(self, num_slots, T, g):
        self.R = WINDOW + T
        self.conv = (torch.randn(num_slots, T + 2, CONV, generator=g) * 0.5).bfloat16()
        self.state = (torch.randn(num_slots, HV, V, K, generator=g) * 0.05).half()
        self.d = (torch.randn(num_slots, HV, self.R, V, generator=g) * 0.05).half()
        k = F.normalize(torch.randn(num_slots, H, self.R, K, generator=g), dim=-1)
        self.k = k.half()
        self.g = -(torch.rand(num_slots, HV, self.R, generator=g) * 2.0)
        self.trk = torch.zeros(num_slots, 6, dtype=torch.int32)
        self.trk[:, 0] = torch.randint(0, self.R, (num_slots,), generator=g)
        self.trk[:, 1] = torch.randint(0, WINDOW + 1, (num_slots,), generator=g)
        for n in CACHE_NAMES:
            setattr(self, n, getattr(self, n).cuda())

    def clone(self):
        c = object.__new__(_Cache)
        c.R = self.R
        for n in CACHE_NAMES:
            setattr(c, n, getattr(self, n).clone())
        return c


def _outputs(n_tok, qout):
    """Output buffers filled with NaN (bf16 NaN, FP8 code 0x7F), so any element
    the kernel does not write shows up."""
    if qout == 0:
        return (
            torch.full(
                (n_tok, HV * V), float("nan"), dtype=torch.bfloat16, device="cuda"
            ),
        )
    from vllm.utils.deep_gemm import get_tma_aligned_size

    codes = torch.empty(n_tok, HV * V, dtype=torch.float8_e4m3fn, device="cuda")
    codes.view(torch.uint8).fill_(0x7F)
    # the layout the PDL-chained layer allocates for out_proj's scales
    scales = torch.empty_strided(
        (n_tok, HV),
        (1, get_tma_aligned_size(n_tok, 4)),
        dtype=torch.float32,
        device="cuda",
    )
    scales.fill_(float("nan"))
    return codes, scales


def _call(c, w, x, T, ba_in, qout, outs, two_cta=False, vsplit=False):
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gdn.verify_cute import (
        gdn_verify_cute,
    )

    kw = {}
    out = None
    if qout:
        kw.update(out_q=outs[0], out_scale=outs[1], ue8m0=qout == 2)
    else:
        out = outs[0]
    ba = None
    if ba_in:
        kw.update(hidden=x["hidden"], w_ba=w["w_ba"])
    else:
        ba = x["ba"]
    gdn_verify_cute(
        x["qkvz"], ba, w["conv_w"], c.conv, x["nacc"], w["A_log32"], w["dt_bias32"],
        w["norm_w32"], c.state, c.d, c.k, c.g, c.trk, x["slots"], x["cu"], out,
        max_query_len=T, logical_window=WINDOW, scale=SCALE, norm_eps=EPS,
        two_cta=two_cta, vsplit=vsplit, **kw,
    )  # fmt: skip


def _inputs(g, lens, slots, nacc, w_ba):
    n_tok = sum(lens)
    cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32)
    # a normed activation: RMS ~1 per token, an O(1) spread across channels
    spread = 0.5 + torch.rand(HIDDEN, generator=g)
    hidden = (torch.randn(n_tok, HIDDEN, generator=g) * spread).bfloat16().cuda()
    return {
        "qkvz": torch.randn(n_tok, CONV + HV * V, generator=g).bfloat16().cuda(),
        "hidden": hidden,
        "ba": _ba_in_order(hidden, w_ba),
        "cu": cu.cuda(),
        "slots": slots,
        "nacc": torch.tensor(nacc, dtype=torch.int32, device="cuda"),
    }


def _same(a, b):
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def _check(tag, c, outs, qout, plain, plain_out):
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    for n in CACHE_NAMES:
        a, b = getattr(c, n), getattr(plain, n)
        assert _same(a, b), (
            f"{tag}: {n} differs in {int((a != b).sum())} of {a.numel()}"
        )
    if qout == 0:
        a = outs[0]
        assert _same(a, plain_out), (
            f"{tag}: bf16 output differs in {int((a != plain_out).sum())} of "
            f"{a.numel()} (b and a are not the kernel's)"
        )
        return
    q_ref, s_ref = per_token_group_quant_fp8(
        plain_out, 128, column_major_scales=True, tma_aligned_scales=True,
        use_ue8m0=qout == 2,
    )  # fmt: skip
    q, s = outs
    assert _same(s, s_ref), (
        f"{tag}: scales differ in {int((s != s_ref).sum())} of {s.numel()}"
    )
    diff = q.view(torch.uint8) != q_ref.view(torch.uint8)
    assert not diff.any(), (
        f"{tag}: FP8 codes differ in {int(diff.sum())} of {q.numel()}"
    )


def _transition(c, prev, slots, lens, accepted):
    """The tracker transition of `_postprocess_replayssm_kernel`: a step whose
    tokens overflow the window folds the committed rows into the checkpoint."""
    rs, nc = prev
    for slot, n_tok, acc in zip(slots, lens, accepted):
        if int(nc[slot]) + n_tok > WINDOW:
            c.trk[slot, 0] = (rs[slot] + nc[slot]) % c.R
            c.trk[slot, 1] = acc
        else:
            c.trk[slot, 1] = nc[slot] + acc


# (T, requests, varlen); one padding row of T tokens follows the requests. MTP
# with 3 draft tokens verifies T = 4, DFlash up to T = 8; T = 1 is decode without
# drafts. 64 tokens is the largest batch the PDL-chained layer runs with ba_in;
# at 128 tokens (T = 4, 32 requests) every CTA runs several work items.
CASES = [
    (1, 1, False), (1, 63, False), (4, 1, False), (4, 2, False), (4, 15, False),
    (4, 31, False), (8, 1, False), (8, 7, False), (8, 7, True),
]  # fmt: skip


@pytest.mark.parametrize(("T", "n_req", "varlen"), CASES)
def test_fused_builds_match_the_plain_build_bitwise(T, n_req, varlen):
    seed = 100 * T + n_req
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    w = _weights(g)
    num_slots = n_req + 3
    cache = _Cache(num_slots, T, g)
    slots_l = rng.sample(range(1, num_slots), n_req)
    slots = torch.tensor(slots_l + [NULL_BLOCK_ID], dtype=torch.int32, device="cuda")
    plain = cache.clone()
    arms = {b: cache.clone() for b in BUILDS}
    nacc = [rng.randint(1, T) for _ in range(n_req + 1)]
    for step in range(STEPS):
        lens = [rng.randint(1, T) if varlen else T for _ in range(n_req)]
        x = _inputs(g, lens + [T], slots, nacc, w["w_ba"])
        n_tok, pad = sum(lens) + T, sum(lens)
        if step == 0:
            # the kernel's b and a are in_proj_ba's to one bf16 rounding
            hd, wd = x["hidden"].double(), w["w_ba"].double()
            exact = hd @ wd.T
            bound = 2.0**-8 * exact.abs() + 2.0**-16 * (hd.abs() @ wd.abs().T)
            assert ((x["ba"].double() - exact).abs() <= bound).all()
        prev = (plain.trk[:, 0].tolist(), plain.trk[:, 1].tolist())
        plain_out = _outputs(n_tok, 0)[0]
        _call(plain, w, x, T, False, 0, (plain_out,))
        results = {}
        for (ba_in, qout), c in arms.items():
            outs = _outputs(n_tok, qout)
            _call(c, w, x, T, ba_in, qout, outs)
            results[(ba_in, qout)] = outs
        torch.accelerator.synchronize()
        assert plain_out[pad:].eq(0).all(), "padding rows must be zero"
        for (ba_in, qout), outs in results.items():
            tag = f"T{T} n{n_req} step {step} ba_in={ba_in} qout={qout}"
            _check(tag, arms[(ba_in, qout)], outs, qout, plain, plain_out)
        accepted = [rng.randint(1, n) for n in lens]
        for c in (plain, *arms.values()):
            _transition(c, prev, slots_l, lens, accepted)
        nacc = accepted + [T]


# the kernel's forms, as `(two_cta, vsplit)`
FORMS = {"one_cta": (False, False), "two_cta": (True, False), "vsplit": (False, True)}


@pytest.mark.parametrize(("T", "n_req"), [(4, 2), (8, 7)])
@pytest.mark.parametrize("qout", [1, 2])
@pytest.mark.parametrize("form", list(FORMS))
def test_fused_builds_replay_bitwise_in_a_cuda_graph(T, n_req, qout, form):
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gdn.verify_cute import (
        prepare_state_map,
    )

    seed = 7 + 100 * T + n_req
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    w = _weights(g)
    num_slots = n_req + 3
    cache = _Cache(num_slots, T, g)
    slots_l = rng.sample(range(1, num_slots), n_req)
    slots = torch.tensor(slots_l + [NULL_BLOCK_ID], dtype=torch.int32, device="cuda")
    nacc = [rng.randint(1, T) for _ in range(n_req + 1)]
    x = _inputs(g, [T] * (n_req + 1), slots, nacc, w["w_ba"])
    n_tok = (n_req + 1) * T
    eager, graphed, warm = cache.clone(), cache.clone(), cache.clone()
    out_e, out_g = _outputs(n_tok, qout), _outputs(n_tok, qout)
    two_cta, vsplit = FORMS[form]
    _call(eager, w, x, T, True, qout, out_e, two_cta, vsplit)
    _call(warm, w, x, T, True, qout, _outputs(n_tok, qout), two_cta, vsplit)
    prepare_state_map(graphed.state, vsplit=vsplit)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call(graphed, w, x, T, True, qout, out_g, two_cta, vsplit)
    for n in CACHE_NAMES:
        getattr(graphed, n).copy_(getattr(cache, n))
    graph.replay()
    torch.accelerator.synchronize()
    assert _same(out_g[0], out_e[0]), "FP8 codes"
    assert _same(out_g[1], out_e[1]), "scales"
    for n in CACHE_NAMES:
        assert _same(getattr(graphed, n), getattr(eager, n)), n


# (T, requests, padding row first); one padding row of T tokens goes with the
# requests. 16 rows give one work item per CTA in the two_cta form on a 132-SM
# GPU (256 CTAs), 32 and 64 rows several; a padding row ahead of the requests
# puts an empty item before a real one in a CTA's walk.
TWO_CTA_CASES = [
    (4, 15, False), (8, 15, False), (4, 31, False), (4, 31, True), (1, 63, True),
    (8, 2, False),
]  # fmt: skip


def _form_matches_the_one_cta_form(form, seed, T, n_req, pad_first):
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gdn.verify_cute import (
        _pair_flags,
    )

    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    w = _weights(g)
    num_slots = n_req + 3
    cache = _Cache(num_slots, T, g)
    slots_l = rng.sample(range(1, num_slots), n_req)
    rows = [NULL_BLOCK_ID, *slots_l] if pad_first else [*slots_l, NULL_BLOCK_ID]
    slots = torch.tensor(rows, dtype=torch.int32, device="cuda")
    builds = [(False, 0), *BUILDS]
    arms = {(b, f): cache.clone() for b in builds for f in ("one_cta", form)}
    nacc = [rng.randint(1, T) for _ in range(n_req + 1)]
    for step in range(STEPS):
        lens = [rng.randint(1, T) for _ in range(n_req)]
        x = _inputs(g, [T, *lens] if pad_first else [*lens, T], slots, nacc, w["w_ba"])
        n_tok = sum(lens) + T
        ref = arms[(builds[0], "one_cta")]
        prev = (ref.trk[:, 0].tolist(), ref.trk[:, 1].tolist())
        outs = {}
        for (b, f), c in arms.items():
            outs[(b, f)] = _outputs(n_tok, b[1])
            _call(c, w, x, T, *b, outs[(b, f)], *FORMS[f])
        torch.accelerator.synchronize()
        if form == "vsplit":
            flags = _pair_flags(x["qkvz"].device, 0)
            assert not flags.any(), f"step {step}: pair flags left set"
        for b in builds:
            tag = f"T{T} n{n_req} step {step} ba_in={b[0]} qout={b[1]}"
            one_c, form_c = arms[(b, "one_cta")], arms[(b, form)]
            for n in CACHE_NAMES:
                a, r = getattr(form_c, n), getattr(one_c, n)
                assert _same(a, r), (
                    f"{tag}: {n} differs in {int((a != r).sum())} of {a.numel()}"
                )
            for a, r in zip(outs[(b, form)], outs[(b, "one_cta")]):
                assert _same(a, r), f"{tag}: {form} output differs"
        accepted = [rng.randint(1, n) for n in lens]
        for c in arms.values():
            _transition(c, prev, slots_l, lens, accepted)
        nacc = [T, *accepted] if pad_first else [*accepted, T]


@pytest.mark.parametrize(("T", "n_req", "pad_first"), TWO_CTA_CASES)
def test_two_cta_form_matches_the_one_cta_form_bitwise(T, n_req, pad_first):
    seed = 500 + 100 * T + n_req + pad_first
    _form_matches_the_one_cta_form("two_cta", seed, T, n_req, pad_first)


# (T, requests, padding row first) for the vsplit form: the stages' 1 and 2
# requests of 8 tokens, other T, and 8 rows (256 items on at most 128 CTAs,
# several items per CTA).
VSPLIT_CASES = [
    (8, 1, False), (8, 2, False), (8, 2, True), (4, 3, True), (8, 7, False),
    (1, 3, False),
]  # fmt: skip


@pytest.mark.parametrize(("T", "n_req", "pad_first"), VSPLIT_CASES)
def test_vsplit_form_matches_the_one_cta_form_bitwise(T, n_req, pad_first):
    seed = 900 + 100 * T + n_req + pad_first
    _form_matches_the_one_cta_form("vsplit", seed, T, n_req, pad_first)


# ------------------------------------------------------------------ the stages
# Token counts around the stages' switches: out_proj's DeepGEMM rows, the
# core's in_proj_ba limit and the aux-stream overlap limit.
STAGE_TOKENS = (1, 4, 8, 31, 32, 64, 65, 128, 256, 512)


def _scale_layout(tokens, ue8m0):
    """Shape, strides and dtype of the scales `per_token_group_quant_fp8` gives
    out_proj's DeepGEMM path for a `[tokens, 4096]` bf16 input."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    x = torch.zeros(tokens, HV * V, dtype=torch.bfloat16, device="cuda")
    _, s = per_token_group_quant_fp8(
        x, 128, column_major_scales=True, tma_aligned_scales=True, use_ue8m0=ue8m0
    )
    return s.shape, s.stride(), s.dtype


def _check_fp8_out(tokens, fused, ue8m0):
    codes, scales = fused["out_q"], fused["out_scale"]
    assert fused["ue8m0"] == ue8m0, tokens
    assert codes.shape == (tokens, HV * V) and codes.is_contiguous(), tokens
    assert codes.dtype == torch.float8_e4m3fn, tokens
    layout = (scales.shape, scales.stride(), scales.dtype)
    assert layout == _scale_layout(tokens, ue8m0), (tokens, layout)


def _ring_rows(q):
    # only `kv_cache[2].shape[2]` (the ring rows) is read
    return (None, None, torch.empty(0, HV, WINDOW + q, V))


# The token counts at 8 verified tokens per request (DFlash): 1 and 2 requests
# run the vsplit form.
STAGE_TOKENS_Q8 = (8, 16, 24, 32, 64, 72, 128, 512)


@pytest.mark.parametrize("q", [4, 8])
@pytest.mark.parametrize("ue8m0_from", [32, 1 << 20], ids=["ue8m0", "fp32"])
def test_pdl_fused_launches_only_builds_its_warmup_compiled(monkeypatch, ue8m0_from, q):
    """`PdlFusedGdn` at every token count: b and a from the core up to
    `BA_IN_MAX_TOKENS`, the scale format out_proj asks for at that M, a build
    its warmup compiled, and out_proj handed the core's codes and scales."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gdn import (
        pdl_fused as P,
    )

    compiled, launched, handed = set(), [], []

    def compile_(q, rows, window, prof, ba_in, qout, two_cta=False, vsplit=False):
        compiled.add((ba_in, qout, two_cta, vsplit))

    def run_core(core, mixed_qkvz, ba, step, out, **fused):
        launched.append((ba, fused))

    class OutProj:
        def scale_ue8m0(self, tokens):
            return tokens >= ue8m0_from

        def __call__(self, qa):
            handed.append(qa)
            return qa.data

    def in_proj_ba(y):
        return (torch.zeros(y.shape[0], 2 * HV, dtype=y.dtype, device=y.device),)

    monkeypatch.setattr(P.PdlCuteGdn, "warmup", lambda self: None)
    monkeypatch.setattr(P, "_compiled", compile_)
    monkeypatch.setattr(P, "_run_core", run_core)
    monkeypatch.setattr(
        P, "_norm_quant", lambda norm, x, residual, linear, write_y: (x, x, residual)
    )
    attn = SimpleNamespace(
        kv_cache=_ring_rows(q),
        replayssm_buffer_len=WINDOW,
        _ba_stream=None,
        in_proj_ba=in_proj_ba,
    )
    token_counts = STAGE_TOKENS if q == 4 else STAGE_TOKENS_Q8
    stage = object.__new__(P.PdlFusedGdn)
    vars(stage).update(
        decode=SimpleNamespace(q=q),
        layer=SimpleNamespace(input_layernorm=None, linear_attn=attn),
        tokens=token_counts,
        core=None,
        w_ba=torch.zeros(2 * HV, HIDDEN, dtype=torch.bfloat16, device="cuda"),
        qkvz=lambda qa: qa,
        out_proj=OutProj(),
    )
    stage.warmup()
    assert any(b[3] for b in compiled) == (q == 8), compiled
    for tokens in token_counts:
        x = torch.zeros(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
        stage(x, None, None)
        ba, fused = launched[-1]
        ba_in = tokens <= P.PdlFusedGdn.BA_IN_MAX_TOKENS
        ue8m0 = tokens >= ue8m0_from
        assert ("hidden" in fused) == ba_in and (ba is None) == ba_in, tokens
        if ba_in:
            assert fused["hidden"] is x and fused["w_ba"] is stage.w_ba
        build = (ba_in, 2 if ue8m0 else 1, *P.verify_form(tokens // q, q))
        assert build in compiled, (tokens, compiled)
        _check_fp8_out(tokens, fused, ue8m0)
        assert handed[-1].data is fused["out_q"], tokens
        assert handed[-1].scale is fused["out_scale"], tokens


@pytest.mark.parametrize("ue8m0", [True, False], ids=["ue8m0", "fp32"])
def test_cute_q_quantizes_in_the_core_from_deepgemm_rows_on(monkeypatch, ue8m0):
    """`CuteQoutGdn`: below DeepGEMM's rows the stock stage (bf16 into
    out_proj); from them on, a build its warmup compiled, writing the codes and
    scales `fp8_gemm_nt` then reads with out_proj's weights."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gdn import (
        cute_q as Q,
    )

    compiled, launched, gemms, stock = set(), [], [], []

    def compile_(q, rows, window, prof, ba_in, qout, two_cta=False, vsplit=False):
        compiled.add((ba_in, qout, two_cta, vsplit))

    def run_core(core, mixed_qkvz, ba, step, out, **fused):
        launched.append((out, fused))

    def gemm(a, b, out, is_deep_gemm_e8m0_used):
        gemms.append((a, b, out, is_deep_gemm_e8m0_used))

    def stock_call(self, x, residual, step):
        stock.append(x.shape[0])
        return x, residual

    monkeypatch.setattr(Q.CuteGdn, "warmup", lambda self: None)
    monkeypatch.setattr(Q.CuteGdn, "__call__", stock_call)
    monkeypatch.setattr(Q, "_compiled", compile_)
    monkeypatch.setattr(Q, "_run_core", run_core)
    monkeypatch.setattr(Q, "fp8_gemm_nt", gemm)
    weight = torch.empty(HIDDEN, HV * V, dtype=torch.float8_e4m3fn, device="cuda")
    weight_scale = torch.zeros(HIDDEN // 128, HV * V // 128, device="cuda")
    attn = SimpleNamespace(
        kv_cache=_ring_rows(4), replayssm_buffer_len=WINDOW, out_proj=None
    )
    stage = object.__new__(Q.CuteQoutGdn)
    vars(stage).update(
        decode=SimpleNamespace(q=4),
        layer=SimpleNamespace(linear_attn=attn),
        tokens=STAGE_TOKENS,
        deep_gemm=SimpleNamespace(
            get_deep_gemm_warmup_weights=lambda out_proj: (weight, weight_scale)
        ),
        ue8m0=ue8m0,
        min_tokens=Q._DEEPGEMM_MIN_TOKENS,
        _mix=lambda x, residual: (x, None, residual),
    )
    stage.warmup()
    for tokens in STAGE_TOKENS:
        x = torch.zeros(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
        n_launched = len(launched)
        stage(x, None, None)
        if tokens < Q._DEEPGEMM_MIN_TOKENS:
            assert stock[-1] == tokens and len(launched) == n_launched, tokens
            continue
        out, fused = launched[-1]
        build = (False, 2 if ue8m0 else 1, *Q.verify_form(tokens // 4, 4))
        assert out is None and build in compiled, tokens
        _check_fp8_out(tokens, fused, ue8m0)
        (codes, scales), (w, ws), output, e8m0 = gemms[-1]
        assert codes is fused["out_q"] and scales is fused["out_scale"], tokens
        assert w is weight and ws is weight_scale and e8m0 == ue8m0, tokens
        assert output.shape == (tokens, HIDDEN), tokens
        assert output.dtype == torch.bfloat16, tokens


@pytest.mark.parametrize("q", [4, 8])
def test_cute_gdn_warmup_compiles_each_form_and_the_vsplit_map(monkeypatch, q):
    """`CuteGdn.warmup` compiles the form each captured token count runs and,
    when one of them is vsplit, builds that form's TMA map and pair flags
    before any capture."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gdn import stage as S

    compiled, maps = set(), []

    def compile_(q_, rows, window, two_cta=False, vsplit=False):
        compiled.add((two_cta, vsplit))

    def prepare(state, vsplit=False):
        maps.append((state, vsplit))

    monkeypatch.setattr(S, "_compiled", compile_)
    monkeypatch.setattr(S, "prepare_state_map", prepare)
    state = object()
    attn = SimpleNamespace(
        kv_cache=(None, state, torch.empty(0, HV, WINDOW + q, V)),
        replayssm_buffer_len=WINDOW,
    )
    tokens = tuple(q * n for n in range(1, 33))
    stage = object.__new__(S.CuteGdn)
    vars(stage).update(
        decode=SimpleNamespace(q=q),
        layer=SimpleNamespace(linear_attn=attn),
        tokens=tokens,
    )
    stage.warmup()
    forms = {S.verify_form(m // q, q) for m in tokens}
    assert compiled == forms
    vsplit = any(v for _, v in forms)
    assert vsplit == (q == 8), forms
    assert maps == ([(state, True)] if vsplit else []), maps
