# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused attention-layer decode kernel (`hopper/attn/fused.py`) at the
Qwen3.6-35B-A3B geometry (16 q heads, 2 KV heads, head_dim 256, partial
interleaved M-RoPE over 64 dims, FP8 KV cache, gated output):

- held to the shared numerics contract (`DecodeNumerics`) on its bf16
  output, the attention walked through `bounds` from the qkv rows and the FP8
  cache: fp16 query and probabilities (the stock FP8 path rounds both to
  E4M3), fp32 accumulation, exp2, the split combine, the gate and the bf16
  rounding. Here a *width* is a request count; each request verifies `q`
  tokens (4 under MTP3);
- its KV insert against `fused_qk_rmsnorm_rope_gate` +
  `reshape_and_cache_flash`: V byte for byte, K at most one E4M3 code away
  on at most 1e-3 of its bytes;
- its FP8 output against `per_token_group_quant_fp8` (UE8M0 or fp32 scales)
  of its own bf16 output, bit for bit;
- CUDA graph replay against eager, bit for bit; padded requests
  (`seq_len` 0, slot -1) read and write nothing;
- the diagnostic phase timeline (`trace`) leaves the outputs bit for bit
  unchanged and writes one ordered record per CTA;
- a width whose cluster of split CTAs cannot launch on the device (e.g. a
  small MIG slice) is refused by name when the stage is built; cases that
  need such a cluster skip with that reason;
- the fault path (`runtime/fault.py`): built with the step's fault record,
  the kernel gives the plain build's bits and leaves the record empty; a
  launch whose waits' releases are withheld traps, in a child process, with
  the record complete and naming the wait (a withheld-release check, in
  this kernel's form), and never hangs.
"""

import functools
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field

import pytest
import torch

from tests.models.common.specialized_decode import bounds as B
from tests.models.common.specialized_decode.numerics import DecodeNumerics
from tests.models.qwen3_5.nvidia.specialized_decode.numerics import (
    BF16_ROUNDOFF,
    Qwen35Spec,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability(90), reason="SM90 kernels"
)

NQ, NKV, HD, ROT = 16, 2, 256, 64
GQA = NQ // NKV
QKV_N = (2 * NQ + 2 * NKV) * HD
MROPE = (11, 11, 10)
EPS = 1e-6
BLOCK_SIZE = 1408  # the attention page size the server sets for this model
FP8 = torch.float8_e4m3fn
F16_ROUNDOFF = 2.0**-11
F16_SUBNORMAL = 2.0**-25  # half the fp16 subnormal spacing
LOG2E = 1.4426950408889634
MAX_POS = 1 << 16  # positions of the longest test sequence (about 46k)


def _cos_sin(dtype=torch.bfloat16):
    inv = 1.0 / (1e7 ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
    t = torch.arange(MAX_POS, dtype=torch.float32)[:, None] * inv
    return torch.cat([t.cos(), t.sin()], dim=-1).to(dtype).cuda()


@dataclass
class Inputs:
    q: int
    lens: list[int]
    qkv: torch.Tensor
    positions: torch.Tensor
    cos_sin: torch.Tensor
    q_w: torch.Tensor
    k_w: torch.Tensor
    cache: torch.Tensor  # FLASH_ATTN [blocks, kv heads, block_size, 2 * HD], uint8
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    slots: torch.Tensor
    extra: dict = field(default_factory=dict)


def build_inputs(
    requests: int, q: int, seed: int, max_len: int = 1600, mrope=True, lens=None
):
    """`requests` requests of random lengths in [q + 1, max_len] (or `lens`), each
    verifying its last `q` tokens; the cache holds random FP8 history and the
    step's K/V as the stock path writes them."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_qk_norm_rope import (
        fused_qk_rmsnorm_rope_gate,
    )

    # Every draw is on the CPU: CUDA generator draws depend on the device's SM
    # count, and the byte-exact checks against stock must see the same inputs
    # on any GPU (a CI slice included).
    cpu = torch.Generator().manual_seed(seed)
    if lens is None:
        lens = torch.randint(q + 1, max_len + 1, (requests,), generator=cpu).tolist()
    nb = math.ceil(max(lens) / BLOCK_SIZE)
    blocks = requests * nb + 1
    perm = torch.randperm(blocks - 1, generator=cpu)[: requests * nb] + 1
    block_table = perm.view(requests, nb).int().cuda()
    # token-major pages, as the server lays the cache out
    raw = torch.empty(
        (blocks, BLOCK_SIZE, NKV, 2 * HD), dtype=torch.uint8, device="cuda"
    )
    raw.view(FP8).copy_(
        torch.randn(raw.shape, generator=cpu).to(torch.bfloat16).cuda().to(FP8)
    )
    cache = raw.permute(0, 2, 1, 3)
    pos = torch.tensor([n - q + i for n in lens for i in range(q)], dtype=torch.long)
    positions = pos.expand(3, -1).clone()
    if mrope:
        positions[1] += 5
        positions[2] += 11
    positions = positions.cuda()
    bt = block_table.cpu().long()
    slots = torch.tensor(
        [
            int(bt[r, (n - q + i) // BLOCK_SIZE]) * BLOCK_SIZE
            + (n - q + i) % BLOCK_SIZE
            for r, n in enumerate(lens)
            for i in range(q)
        ],
        dtype=torch.long,
    ).cuda()
    tokens = requests * q
    scale = torch.ones(QKV_N, device="cuda")
    scale[: NQ * 2 * HD].view(NQ, 2, HD)[:, 0] = 3.0
    scale[NQ * 2 * HD : NQ * 2 * HD + NKV * HD] = 3.0
    qkv = (torch.randn(tokens, QKV_N, generator=cpu).cuda() * scale).bfloat16()
    q_w = (0.3 * torch.randn(HD, generator=cpu)).bfloat16().cuda()
    k_w = (0.3 * torch.randn(HD, generator=cpu)).bfloat16().cuda()
    cos_sin = _cos_sin()
    # the step's K/V, written by the stock path
    q_gate, k, v = qkv.split([NQ * 2 * HD, NKV * HD, NKV * HD], dim=-1)
    _, k_out, _ = fused_qk_rmsnorm_rope_gate(
        q_gate,
        k,
        q_w,
        k_w,
        cos_sin,
        positions,
        EPS,
        NQ,
        NKV,
        HD,
        ROT,
        mrope_section=MROPE,
        norm_beta=1.0,
    )
    key_cache, value_cache = cache.transpose(1, 2).split(HD, dim=-1)
    one = torch.ones((), device="cuda")
    ops.reshape_and_cache_flash(
        k_out.view(tokens, NKV, HD),
        v.view(tokens, NKV, HD),
        key_cache,
        value_cache,
        slots,
        "fp8",
        one,
        one,
    )
    return Inputs(
        q,
        lens,
        qkv,
        positions,
        cos_sin,
        q_w,
        k_w,
        cache,
        block_table,
        torch.tensor(lens, dtype=torch.int32, device="cuda"),
        slots,
    )


def run_fused(
    x: Inputs,
    *,
    write_kv: bool,
    out_fp8: bool,
    splits=None,
    groups=None,
    prefetch=False,
    loader="bulk",
    stages=4,
    ue8m0=True,
    trace=None,
    layer=-1,
    fault=None,
    fault_inject=False,
):
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.attn import fused
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.attn.stage import (
        cluster_unfit,
        launch_config,
    )

    s, g = launch_config(len(x.lens), x.q)
    splits, groups = splits or s, groups or g
    # The cluster of `splits` CTAs must fit one GPC (not so on every device,
    # e.g. a small MIG slice); the stage refuses such widths at startup.
    reason = cluster_unfit(
        x.q, splits, groups, stages, loader, torch.accelerator.current_device_index()
    )
    if reason:
        pytest.skip(reason)

    tokens = x.qkv.shape[0]
    slots = x.slots if write_kv else torch.full_like(x.slots, -1)
    if out_fp8:
        out = torch.empty((tokens, NQ * HD), dtype=FP8, device="cuda")
        t_pad = max(-(-tokens // 4) * 4, 4)
        scales = torch.empty((NQ * HD // 128, t_pad), device="cuda")
    else:
        out = torch.empty((tokens, NQ * HD), dtype=torch.bfloat16, device="cuda")
        scales = None
    fused.fused_attention_decode(
        x.qkv,
        x.positions,
        x.cos_sin,
        x.q_w.float() + 1.0,
        x.k_w.float() + 1.0,
        x.cache,
        x.block_table,
        x.seq_lens,
        slots,
        out,
        scales,
        q=x.q,
        splits=splits,
        groups=groups,
        sm_scale=HD**-0.5,
        eps=EPS,
        mrope_section=MROPE,
        ue8m0=ue8m0,
        prefetch=prefetch,
        loader=loader,
        stages=stages,
        trace=trace,
        layer=layer,
        fault=fault,
        fault_inject=fault_inject,
    )
    return out, scales


def _slice(x: B.Bounded, sl) -> B.Bounded:
    return B.Bounded(x.value[sl], x.error[sl])


def _neg(x: B.Bounded) -> B.Bounded:
    return B.Bounded(-x.value, x.error)


def declare_layer(x: Inputs) -> B.Bounded:
    """The kernel's bf16 output `[tokens, 4096]`, walked through `bounds`.

    Precision against the stock chain (each step at least as precise):
    - query: fp16 after the norm and RoPE (stock: FP8 E4M3 with q_scale 1.0);
    - K and V: the cache's E4M3 codes upcast exactly to fp16 (stock: E4M3
      operands of an FP8 MMA, the same values);
    - probabilities: fp16 (stock: P x 256 cast to E4M3);
    - accumulation fp32 in both; output: one bf16 rounding of the gated
      product (stock: the attention output rounded to bf16, then the gated
      product rounded to bf16).
    """
    tokens = x.qkv.shape[0]
    q = x.q
    qkv = x.qkv.double()
    cs = x.cos_sin.double()
    j = torch.arange(ROT // 2, device="cuda")
    sel = torch.zeros(ROT // 2, dtype=torch.long, device="cuda")
    sel[(j % 3 == 1) & (j < 3 * MROPE[1])] = 1
    sel[(j % 3 == 2) & (j < 3 * MROPE[2])] = 2
    p = x.positions[sel].t()  # [tokens, 32]
    cos = B.Bounded.exact(cs[p, j[None, :]][:, None, :])
    sin = B.Bounded.exact(cs[p, ROT // 2 + j[None, :]][:, None, :])

    # q: Gemma RMSNorm, NeoX RoPE on the first 64 dims, stored fp16
    qg = qkv[:, : NQ * 2 * HD].view(tokens, NQ, 2 * HD)
    xq = B.rms_norm(B.Bounded.exact(qg[..., :HD]), EPS)
    xq = B.mul(xq, B.Bounded.exact((x.q_w.double() + 1.0).expand_as(xq.value)))
    x1, x2 = (
        _slice(xq, (..., slice(0, ROT // 2))),
        _slice(xq, (..., slice(ROT // 2, ROT))),
    )
    o1 = B.add(B.mul(x1, cos), _neg(B.mul(x2, sin)))
    o2 = B.add(B.mul(x2, cos), B.mul(x1, sin))
    rest = _slice(xq, (..., slice(ROT, HD)))
    qv = torch.cat([o1.value, o2.value, rest.value], -1)
    qe = torch.cat([o1.error, o2.error, rest.error], -1)
    q16 = B.rounded(B.Bounded(qv, qe), relative=F16_ROUNDOFF)
    gate = qg[..., HD:]

    qmul = HD**-0.5 * LOG2E
    values = torch.empty(tokens, NQ, HD, dtype=torch.float64, device="cuda")
    errors = torch.empty_like(values)
    for r, n in enumerate(x.lens):
        nb = math.ceil(n / BLOCK_SIZE)
        pages = x.block_table[r, :nb].long()
        seq = x.cache[pages].permute(1, 0, 2, 3).reshape(NKV, nb * BLOCK_SIZE, 2 * HD)
        seq = seq[:, :n].contiguous().view(FP8).double()
        tiles = -(-n // 64)
        for h in range(NKV):
            K = B.Bounded.exact(seq[h, :, :HD])
            Vt = B.Bounded.exact(seq[h, :, HD:].t().contiguous())
            for i in range(q):
                keep = n - q + i + 1
                rows = slice(r * q + i, r * q + i + 1)
                qi = _slice(q16, (rows, slice(h * GQA, (h + 1) * GQA)))
                qi = B.Bounded(qi.value[0], qi.error[0])  # [8, HD]
                Ki = _slice(K, (slice(0, keep),))
                s = B.dot(qi, Ki)  # [8, keep], fp32 MMA accumulation
                s = B.rounded(
                    B.Bounded(s.value * qmul, s.error * qmul),
                    relative=2 * B.F32_ROUNDOFF,
                )
                m = s.value.amax(-1, keepdim=True)
                e = B.exp2(B.add(s, B.Bounded.exact(-m.expand_as(s.value))))
                # online softmax: each tile's rescale of the running l and O
                e = B.rounded(
                    e, relative=tiles * (B.TRANSCENDENTAL_RELATIVE + 2 * B.F32_ROUNDOFF)
                )
                p16 = B.rounded(e, relative=F16_ROUNDOFF, absolute=F16_SUBNORMAL)
                o = B.dot(p16, _slice(Vt, (slice(None), slice(0, keep))))  # [8, HD]
                l_val = e.value.sum(-1, keepdim=True)
                l_err = e.error.sum(-1, keepdim=True) + keep * B.F32_ROUNDOFF * l_val
                ratio = o.value / l_val
                err = o.error / l_val + ratio.abs() * l_err / l_val
                # split combine (exp2 weights, sums, the final divide and v_scale)
                err = err + ratio.abs() * (
                    8 * B.F32_ROUNDOFF + 2 * B.TRANSCENDENTAL_RELATIVE
                )
                values[r * q + i, h * GQA : (h + 1) * GQA] = ratio
                errors[r * q + i, h * GQA : (h + 1) * GQA] = err
    att = B.Bounded(values, errors)
    sig_v = torch.sigmoid(gate)
    sig = B.Bounded(
        sig_v,
        sig_v * (B.TRANSCENDENTAL_RELATIVE + 4 * B.F32_ROUNDOFF)
        + B.TRANSCENDENTAL_FLUSH,
    )
    y = B.mul(att, sig)
    y = B.rounded(y, relative=BF16_ROUNDOFF)
    return B.Bounded(y.value.reshape(tokens, NQ * HD), y.error.reshape(tokens, NQ * HD))


# The contract's bound test and wrong-answer test each build and declare every
# swept (width, seed) case, and the wrong-answer test reads only the
# declaration. Building is mostly the CPU draws of the cache history (CPU
# draws keep the inputs the same on any GPU), so a case is drawn when first
# read, and each declaration is kept on the host until the other test takes
# it. A test that finds no declaration builds and declares the case itself,
# so neither test depends on the other having run. Keyed (verify_q, max_len,
# width, seed), so cases at different q never share a key. The kept
# declarations are fp64 value + error on the host, at most about 5.7 GB once
# the bound tests have run and falling to 0 as the wrong-answer tests take
# them; that is fine on a job node, and no device memory is held. If the
# wrong-answer test is deselected, they stay until the process exits.
_DECLARED: dict[tuple, B.Bounded] = {}


@dataclass
class _Case:
    """One (width, seed) case of `FusedAttentionSpec`, drawn when first read."""

    key: tuple
    width: int
    verify_q: int
    seed: int
    max_len: int
    _inputs: Inputs | None = None

    @property
    def inputs(self) -> Inputs:
        if self._inputs is None:
            self._inputs = build_inputs(
                self.width, self.verify_q, self.seed, self.max_len
            )
        return self._inputs


@dataclass
class FusedAttentionSpec(Qwen35Spec):
    """Widths are request counts (the kernel takes whole requests)."""

    q: int = 1  # widths = CAPTURED_REQUESTS
    verify_q: int = 4
    max_len: int = 1600

    def build(self, width: int, seed: int):
        key = (self.verify_q, self.max_len, width, seed)
        return _Case(key, width, self.verify_q, seed, self.max_len)

    def declare(self, case: _Case):
        kept = _DECLARED.pop(case.key, None)
        if kept is not None:
            return B.Bounded(kept.value.cuda(), kept.error.cuda())
        declared = declare_layer(case.inputs)
        _DECLARED[case.key] = B.Bounded(declared.value.cpu(), declared.error.cpu())
        return declared

    def run(self, case: _Case):
        out, _ = run_fused(case.inputs, write_kv=False, out_fp8=False)
        return out


class TestFusedAttention(DecodeNumerics):
    package = "vllm/models/qwen3_5/nvidia/specialized_decode"

    @pytest.fixture(params=[4, 8, 1], ids=lambda q: f"q{q}")
    def spec(self, request):
        return FusedAttentionSpec(verify_q=request.param)


@pytest.mark.parametrize("requests,q", [(1, 4), (3, 4), (8, 8), (5, 1), (64, 4)])
def test_kv_insert_matches_stock(requests, q):
    x = build_inputs(requests, q, seed=requests * 10 + q)
    b, o = x.slots // BLOCK_SIZE, x.slots % BLOCK_SIZE
    stock = x.cache[b, :, o, :].clone()
    x.cache[b, :, o, :] = 0
    run_fused(x, write_kv=True, out_fp8=True)
    ours = x.cache[b, :, o, :]
    # Later steps and the generic path read this cache. V is the stock bytes.
    # K goes through the k RMSNorm and RoPE, whose fp32 arithmetic the kernel
    # orders differently from fused_qk_rmsnorm_rope_gate (accumulation order),
    # so a value within that rounding of an E4M3 boundary can land one code
    # away: 5 of about 1.1e7 K bytes over 32 seeds, at unit scale too.
    assert torch.equal(ours[..., HD:], stock[..., HD:]), "inserted V bytes differ"
    steps = (ours[..., :HD].to(torch.int16) - stock[..., :HD].to(torch.int16)).abs()
    frac = (steps > 0).double().mean().item()
    assert int(steps.max()) <= 1 and frac <= 1e-3, (
        f"{frac:.3%} of the inserted K bytes differ, by up to {int(steps.max())} codes"
    )


@pytest.mark.parametrize("ue8m0", [True, False], ids=["ue8m0", "fp32"])
@pytest.mark.parametrize("requests,q", [(1, 4), (7, 4), (2, 8), (128, 4)])
def test_fp8_output_is_the_stock_quantization_of_the_bf16_output(requests, q, ue8m0):
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    x = build_inputs(requests, q, seed=requests + 100 * q)
    y, _ = run_fused(x, write_kv=False, out_fp8=False)
    codes, scales = run_fused(x, write_kv=False, out_fp8=True, ue8m0=ue8m0)
    ref_codes, ref_scales = per_token_group_quant_fp8(
        y, 128, column_major_scales=True, use_ue8m0=ue8m0
    )
    tokens = y.shape[0]
    assert torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(scales[:, :tokens].t(), ref_scales[:tokens])


@pytest.mark.parametrize("requests,q", [(1, 4), (16, 4), (4, 8)])
def test_cuda_graph_replay_is_bitwise(requests, q):
    x = build_inputs(requests, q, seed=requests + q)
    eager, eager_scales = run_fused(x, write_kv=True, out_fp8=True)
    eager_kv = x.cache.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, scales = run_fused(x, write_kv=True, out_fp8=True)
    b, o = x.slots // BLOCK_SIZE, x.slots % BLOCK_SIZE
    x.cache[b, :, o, :] = 0
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out.view(torch.uint8), eager.view(torch.uint8))
    tokens = out.shape[0]
    assert torch.equal(scales[:, :tokens], eager_scales[:, :tokens])
    assert torch.equal(x.cache, eager_kv)


def test_padded_requests_read_and_write_nothing():
    x = build_inputs(4, 4, seed=7)
    x.seq_lens[2:] = 0
    x.slots[8:] = -1
    before = x.cache.clone()
    out, _ = run_fused(x, write_kv=True, out_fp8=False)
    b, o = x.slots[:8] // BLOCK_SIZE, x.slots[:8] % BLOCK_SIZE
    changed = (x.cache != before).any(-1)
    changed[b, :, o] = False
    assert not changed.any(), "the kernel wrote outside the real requests' slots"
    assert torch.all(out[8:] == 0)
    assert torch.isfinite(out[:8].float()).all()


@pytest.mark.parametrize("requests,q,groups", [(1, 4, 4), (3, 8, 2), (2, 8, 8)])
def test_row_groups_are_bitwise_equal(requests, q, groups):
    # Each query row's math is the same whichever CTA holds it.
    x = build_inputs(requests, q, seed=requests + 7 * q)
    one, one_scales = run_fused(x, write_kv=False, out_fp8=True, splits=4, groups=1)
    split, split_scales = run_fused(
        x, write_kv=False, out_fp8=True, splits=4, groups=groups
    )
    tokens = one.shape[0]
    assert torch.equal(split.view(torch.uint8), one.view(torch.uint8))
    assert torch.equal(split_scales[:, :tokens], one_scales[:, :tokens])


@pytest.mark.parametrize(
    "requests,q,loader",
    [(3, 4, "tmap"), (2, 8, "tmap"), (5, 1, "tmap"), (3, 4, "cpasync")],
)
def test_loaders_are_bitwise_equal(requests, q, loader):
    # The same bytes reach shared memory whichever way they are loaded.
    x = build_inputs(requests, q, seed=requests * 3 + q)
    ref, ref_scales = run_fused(x, write_kv=False, out_fp8=True)
    got, got_scales = run_fused(x, write_kv=False, out_fp8=True, loader=loader)
    tokens = ref.shape[0]
    assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
    assert torch.equal(got_scales[:, :tokens], ref_scales[:, :tokens])


@pytest.mark.parametrize(
    "requests,q,splits,groups,prefetch", [(1, 4, 8, 4, True), (3, 1, 1, 1, False)]
)
def test_trace_leaves_outputs_unchanged_and_orders_its_stamps(
    requests, q, splits, groups, prefetch
):
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.attn import fused

    x = build_inputs(requests, q, seed=requests * 5 + q)
    ref, ref_scales = run_fused(
        x, write_kv=True, out_fp8=True, splits=splits, groups=groups, loader="tmap"
    )
    ref_kv = x.cache.clone()
    b, o = x.slots // BLOCK_SIZE, x.slots % BLOCK_SIZE
    x.cache[b, :, o, :] = 0
    ctas = requests * NKV * groups * splits
    trace = torch.zeros(
        fused.TRACE_HEADER // 8 + 2 * ctas * fused.TRACE_SLOTS,
        dtype=torch.int64,
        device="cuda",
    )
    got, got_scales = run_fused(
        x,
        write_kv=True,
        out_fp8=True,
        splits=splits,
        groups=groups,
        loader="tmap",
        trace=trace,
        prefetch=prefetch,
    )
    torch.accelerator.synchronize()
    tokens = ref.shape[0]
    assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
    assert torch.equal(got_scales[:, :tokens], ref_scales[:, :tokens])
    assert torch.equal(x.cache, ref_kv)
    assert int(trace[0]) & 0xFFFFFFFF == ctas
    rec = trace[fused.TRACE_HEADER // 8 :].view(-1, fused.TRACE_SLOTS)[:ctas].cpu()
    tiles = rec[:, 7] & 0xFFFFFFFF
    assert sorted((rec[:, 6] & 0xFFFFFFFF).tolist()) == list(range(ctas))
    assert set((rec[:, 7] >> 32).tolist()) <= set(range(splits))
    for row, n in zip(rec.tolist(), tiles.tolist()):
        stamps = [row[0], row[1]] + ([row[2]] if n else []) + row[3:6]
        assert all(t > 0 for t in stamps) and stamps == sorted(stamps), row


def _core_fault():
    """The attention core's `FaultAddresses` on this process's record."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import fault as F
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime.stages import Shared

    return F.fault_addresses(Shared(), "attention core")


@pytest.fixture
def fault_record():
    """This process's fault record, empty. One record per process, so every
    fault build of the module shares its addresses (and its compile)."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import fault as F

    record = F.FaultRecord.process()
    record.reset()
    return record


@pytest.mark.parametrize(
    "requests,q,loader,stages,inject",
    [
        (1, 8, "tmap", 2, False),
        (16, 8, "tmap", 2, False),
        (3, 4, "bulk", 4, False),
        (3, 4, "cpasync", 4, False),
        (2, 8, "tmap", 2, True),
    ],
)
def test_the_fault_build_gives_the_plain_bits(
    fault_record, requests, q, loader, stages, inject
):
    # Bounded waits change no output or cache byte, and a launch whose waits
    # all complete leaves the record empty: the test build too, while its
    # inject word is zero.
    x = build_inputs(requests, q, seed=requests * 11 + q)
    kw = dict(write_kv=True, out_fp8=True, loader=loader, stages=stages)
    ref, ref_scales = run_fused(x, **kw)
    ref_kv = x.cache.clone()
    b, o = x.slots // BLOCK_SIZE, x.slots % BLOCK_SIZE
    x.cache[b, :, o, :] = 0
    got, got_scales = run_fused(
        x, **kw, layer=3, fault=_core_fault(), fault_inject=inject
    )
    torch.accelerator.synchronize()
    tokens = ref.shape[0]
    assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
    assert torch.equal(got_scales[:, :tokens], ref_scales[:, :tokens])
    assert torch.equal(x.cache, ref_kv)
    assert fault_record.read() is None
    assert int(fault_record.claim.item()) == 0


def test_the_stage_passes_its_layer_and_the_decode_record(monkeypatch):
    # The served stage launches the fault build: the decode's record (one per
    # process) and the decoder layer's index, taken at the first launch.
    from types import SimpleNamespace

    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.attn import fused, stage
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime.stages import Shared

    seen = {}
    monkeypatch.setattr(
        fused, "fused_attention_decode", lambda *args, **kw: seen.update(kw)
    )
    inner = SimpleNamespace(
        impl=SimpleNamespace(scale=HD**-0.5), _k_scale_float=1.0, _v_scale_float=1.0
    )
    attn = SimpleNamespace(
        attn=inner,
        rotary_emb=SimpleNamespace(cos_sin_cache=None, mrope_section=None),
        q_norm=SimpleNamespace(variance_epsilon=EPS),
    )
    # The stage's state as `__init__` sets it, without the projections.
    built = stage.FusedAttention.__new__(stage.FusedAttention)
    built.decode = SimpleNamespace(shared=Shared())
    built.layer = SimpleNamespace(self_attn=attn)
    built.layer_idx, built._fault = 7, None
    built.qw1 = built.kw1 = None
    built.prefetch = False
    built.o_proj = SimpleNamespace(ue8m0=False)
    qkv = torch.empty(16, 1, device="cuda")
    positions = torch.zeros(16, dtype=torch.long, device="cuda")
    md = SimpleNamespace(block_table=None, seq_lens=None)
    built._launch(qkv, positions, None, md, None, 8, None, None)
    assert seen["fault"] == _core_fault()
    assert seen["layer"] == 7
    assert not seen.get("fault_inject", False)


STUCK_LAYER = 5
STUCK_STAGES = 2


def stuck_launch():
    """The withheld-release launch, for a child process (a trap ends the CUDA
    context): the test build, with the inject word set, so every wait's
    release is withheld, at 4 requests of 8 tokens and the served loader.
    Returns this process's fault record without synchronizing."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import fault as F

    record = F.FaultRecord.process()
    x = build_inputs(4, 8, seed=23)
    fault = _core_fault()
    record.inject.fill_(1)
    run_fused(
        x,
        write_kv=True,
        out_fp8=True,
        loader="tmap",
        stages=STUCK_STAGES,
        layer=STUCK_LAYER,
        fault=fault,
        fault_inject=True,
    )
    return record


# The child process (`_STUCK_CHILD`): it launches, waits, and
# prints the fault record from pinned host memory either way (after a trap no
# CUDA call works, but host memory can still be read).
_STUCK_CHILD = """\
import importlib, json, sys, torch
module, function = sys.argv[1].split(":")
record = getattr(importlib.import_module(module), function)()
print("launched", flush=True)
def show():
    print("record", json.dumps(None if record is None else record.read()), flush=True)
try:
    torch.accelerator.synchronize()
except Exception:
    show()
    raise
print("returned", flush=True)
show()
"""


def test_a_withheld_release_traps_with_the_record_complete():
    # The kernel issues no wgmma, so its fault form is a trap (step 3 of
    # `runtime/fault.py`): the launch is issued, its synchronize raises, the
    # record is complete and names the wait, and the launch never returns or
    # hangs. In a child process: a trap ends the CUDA context.
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.attn import fused
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.attn.stage import (
        launch_config,
    )
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import fault as F

    path = os.pathsep.join(p for p in sys.path if p)
    try:
        done = subprocess.run(
            [sys.executable, "-c", _STUCK_CHILD, f"{__name__}:stuck_launch"],
            capture_output=True,
            text=True,
            timeout=600,
            env={**os.environ, "PYTHONPATH": path},
        )
    except subprocess.TimeoutExpired:
        pytest.fail("the launch with withheld releases hung past 600 s")
    words = done.stdout.split()
    assert "launched" in words, "the launch was never issued:\n" + done.stderr[-3000:]
    assert done.returncode != 0 and "returned" not in words, (
        "a launch with withheld releases completed:\n" + done.stdout[-2000:]
    )
    records = [
        json.loads(line[len("record ") :])
        for line in done.stdout.splitlines()
        if line.startswith("record ")
    ]
    assert records and records[-1], (
        "the fault record is not complete:\n" + done.stderr[-3000:]
    )
    rec = records[-1]
    splits, groups = launch_config(4, 8)
    ctas = 4 * NKV * groups * splits
    assert rec["kernel"] == F.KERNELS["attention core"], rec
    assert rec["layer"] == STUCK_LAYER, rec
    assert rec["edge"] in (fused.EDGE_STAGE_FREE, fused.EDGE_TILE_LANDED), rec
    assert 0 <= rec["row"] < STUCK_STAGES, rec  # the stage
    assert rec["word"] in (0, 1), rec  # the parity waited for
    assert rec["value"] >= 0, rec  # the tile
    assert 0 <= rec["cta"] < ctas, rec
    assert rec["epoch"] == 0, rec


@pytest.mark.parametrize("loader", ["bulk", "cpasync", "tmap"])
def test_cache_bytes_past_the_sequence_are_ignored(loader):
    # The last page of each request holds other bytes past its length (here
    # NaN codes): masked keys, and values that must not reach the output.
    x = build_inputs(3, 4, seed=5, lens=[700, 1408 + 37, 64 * 9])
    clean, _ = run_fused(x, write_kv=False, out_fp8=False, loader=loader)
    raw = x.cache.permute(0, 2, 1, 3)  # the physical token-major pages
    for r, n in enumerate(x.lens):
        page = int(x.block_table[r, (n - 1) // BLOCK_SIZE])
        raw[page, (n - 1) % BLOCK_SIZE + 1 :] = 0x7F  # E4M3 NaN
    poisoned, _ = run_fused(x, write_kv=False, out_fp8=False, loader=loader)
    assert torch.isfinite(poisoned.float()).all()
    assert torch.equal(poisoned, clean)


@pytest.mark.parametrize("loader", ["bulk", "cpasync", "tmap"])
def test_one_split_reads_pages_past_its_block_table_window(loader):
    # A split takes its first 32 pages from a block-table window held in
    # registers and loads any later page from the table: here one split reads
    # 34 pages.
    x = build_inputs(1, 4, seed=17, lens=[33 * BLOCK_SIZE + 100])
    out, _ = run_fused(
        x, write_kv=False, out_fp8=False, splits=1, groups=1, loader=loader
    )
    declared = declare_layer(x)
    assert torch.isfinite(out.float()).all()
    gap = (out.double() - declared.value).abs()
    over = gap > declared.error
    assert not over.any(), (
        f"{int(over.sum())} of {over.numel()} elements outside the bound"
    )


@pytest.mark.parametrize("splits,groups", [(16, 1), (16, 2)])
def test_sixteen_cta_clusters_land_within_the_bound(splits, groups):
    # Clusters of 16 CTAs are past the portable cluster size; the combine
    # reads 16 ranks' partial rows.
    x = build_inputs(2, 4, seed=19, lens=[2414, 1500])
    out, _ = run_fused(x, write_kv=False, out_fp8=False, splits=splits, groups=groups)
    declared = declare_layer(x)
    assert torch.isfinite(out.float()).all()
    gap = (out.double() - declared.value).abs()
    over = gap > declared.error
    assert not over.any(), (
        f"{int(over.sum())} of {over.numel()} elements outside the bound"
    )


@functools.cache
def _late_writer():
    """A PDL kernel that lets its dependents launch at once, sleeps, then
    copies `words` 8-byte words: an earlier kernel of the same step writing
    older KV while the fused kernel may already be running."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    from cutlass.cute.runtime import make_fake_stream

    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.attn import fused as F

    @F.asm()
    def nanosleep(ns):
        return "nanosleep.u32 $0;", "r", [ns]

    class LateWriter:
        @cute.jit
        def __call__(
            self,
            src: Int64,
            dst: Int64,
            words: Int32,
            sleeps: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(src, dst, words, sleeps).launch(
                grid=(1, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True
            )

        @cute.kernel
        def kernel(self, src: Int64, dst: Int64, words: Int32, sleeps: Int32):
            tid, _, _ = cute.arch.thread_idx()
            cute.arch.griddepcontrol_launch_dependents()
            for _ in cutlass.range(sleeps, unroll=1):
                nanosleep(1000)
            for i in cutlass.range((words + 127 - tid) // 128, unroll=1):
                w = Int64(tid + 128 * i) * 8
                a, b = F.ld_v2(src + w)
                F.st_v2(dst + w, a, b)

    z64, z32 = Int64(0), Int32(0)
    return cute.compile(LateWriter(), z64, z64, z32, z32, make_fake_stream())


def late_write_case(prefetch: bool, sleeps: int = 40):
    """An earlier PDL kernel rewrites older KV of request 0 while the fused
    kernel can already run. Returns (output, output computed on the rewritten
    cache)."""
    import cuda.bindings.driver as cuda

    x = build_inputs(1, 4, seed=11, lens=[1400])
    page = int(x.block_table[0, 0])
    n_tok = 512  # tokens [0, 512): older than this step's
    raw = x.cache.permute(0, 2, 1, 3)  # the physical token-major pages
    old = raw[page, :n_tok].clone()
    new = torch.randn(old.shape, device="cuda", dtype=torch.bfloat16).to(FP8)
    new = new.view(torch.uint8)
    raw[page, :n_tok] = new
    want, _ = run_fused(x, write_kv=False, out_fp8=False)
    writer = _late_writer()
    run_fused(x, write_kv=False, out_fp8=False, prefetch=prefetch)  # compile first
    raw[page, :n_tok] = old
    torch.accelerator.synchronize()
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    writer(new.data_ptr(), raw[page].data_ptr(), new.numel() // 8, sleeps, stream)
    got, _ = run_fused(x, write_kv=False, out_fp8=False, prefetch=prefetch)
    torch.accelerator.synchronize()
    assert torch.equal(raw[page, :n_tok], new)
    return got, want


def test_default_loads_kv_after_the_pdl_wait():
    # An earlier kernel of the same step may still be writing older KV when
    # the fused kernel starts (PDL); by default every tile is loaded after the
    # wait, so the output sees the rewritten cache. (Prefetching older tiles
    # before the wait, which only target layers opt into, would not.)
    got, want = late_write_case(prefetch=False)
    assert torch.equal(got, want)


def _stub_layer():
    from types import SimpleNamespace

    weight = torch.empty(1, device="cuda")
    qkv_proj = SimpleNamespace(weight=weight)
    return SimpleNamespace(self_attn=SimpleNamespace(qkv_proj=qkv_proj))


def test_unlaunchable_cluster_is_refused_by_name(monkeypatch):
    # With no room for a cluster (as on a small MIG slice), every width whose
    # launch splits the KV over a cluster is named, per q, in the reasons
    # `prepare_kv` returns for the decode's grouped refusal; a width whose
    # launch has one CTA per (request, KV head) is not. `warmup` refuses the
    # same launches if `prepare_kv` was skipped.
    from types import SimpleNamespace

    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.attn import stage

    def policy(requests, q, device_index=None):
        return (8, 1) if requests <= 2 else (1, 1)

    monkeypatch.setattr(stage, "launch_config", policy)
    monkeypatch.setattr(stage, "_resident_clusters", lambda device, ctas: 0)
    # The projections' reasons are PdlAttention's (its own tests); a stub layer
    # has no projections to check.
    monkeypatch.setattr(stage.PdlAttention, "prepare_kv", lambda self: [])
    layer = _stub_layer()
    # The stage's state as `Stage.__init__` sets it, without building the
    # projections a stub layer lacks.
    built = stage.FusedAttention.__new__(stage.FusedAttention)
    built.decode = SimpleNamespace(q=4, draft=False)
    built.layer = layer
    built.tokens = (1, 4, 8, 16)
    reasons = built.prepare_kv()
    assert len(reasons) == 2, reasons
    assert reasons[0].startswith("fused attention at 1 tokens, q=1: "), reasons
    assert reasons[1].startswith("fused attention at 4..8 (2 widths) tokens, q=4: ")
    assert all("a cluster of 8 CTAs x " in r for r in reasons), reasons
    with pytest.raises(ValueError, match="does not fit this device"):
        built.warmup()
    built.tokens = (16, 32)
    assert built.prepare_kv() == []


def test_default_policy_launches_here():
    # On the device under test, every launch the stage makes over the widths
    # of up to 128 requests at q 4 or 8 (its q-1 launches included) has a
    # cluster that fits; on a device where some cannot, this names them and
    # skips.
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.attn import stage

    layer = _stub_layer()
    reasons = []
    for q in (4, 8):
        widths = range(1, 128 * q + 1)
        reasons += stage.FusedAttention.launch_reasons(layer, widths, q)
    if reasons:
        pytest.skip("; ".join(dict.fromkeys(reasons)))
