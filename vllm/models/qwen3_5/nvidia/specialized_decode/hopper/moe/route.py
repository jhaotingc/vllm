# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The front of the Qwen3.5/3.6 decode MoE block on SM90: what the MoE block
kernel (`mk1.Sm90MoEMk1`, which subclasses `Sm90MoERouter`) runs before routing is
known, for up to `max_tokens` tokens. One CTA per SM, 8 warps.

R. rows (token t's team of `r_warps` warps, 2048 / (32 r_warps) columns a lane):
   with `norm`, s = x + residual in float32, the residual <- bf16(s), and the Gemma
   RMSNorm h = bf16((s * rsqrt(mean(s^2) + eps)) * (1 + w)), vLLM's native
   `fused_add_rms_norm` (the sum of squares in another order), stored for the
   router GEMM. Then the shared expert gate's logit (float32 dot, rounded to bf16
   as the stock bf16 linear's output) and its sigmoid, and h's FP8 codes with
   vLLM's per-token-group scales (`per_token_group_quant_fp8`, group 128, float32
   scales), row-major (T, 16). Sums over a team: lane order, the warp butterfly,
   then the team's warps in order. The lane's (1 + w) and shared-gate columns are
   in registers before griddepcontrol.wait (static weights).
G. the router GEMM with `g_whole`: 128 CTAs each take two experts over the whole
   K. A thread holds 16 router columns in registers from before the wait, issues
   every token's 16 columns of h at once, and sums its products in column order,
   then the warp butterfly, then the expert's four warps in order (float32, one
   partial a token and expert). The units wait for every token's h (one counter).

The block kernel ranks the tokens (top-8) and runs the experts. Divisions take
`div_rn_nc`, equal to div.rn.f32 bit for bit on every operand they can see.
"""

from __future__ import annotations

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32

from vllm.models.glm5next.nvidia.specialized_decode.cutedsl.primitives import (
    add_rn,
    asm,
    bits_float,
    float_bits,
    fma,
    load_bf16x8,
    load_words,
    pack_fp8,
    pack_pair,
    store_words,
    warp_sum,
)

HIDDEN = 2048
EXPERTS = 256
TOP_K = 8
GROUP = 128
GROUPS = HIDDEN // GROUP
FP8_MAX = 448.0
QUANT_EPS = 1e-10
THREADS = 256
WARPS = THREADS // 32
ET = 64  # experts a GEMM unit
E_TILES = EXPERTS // ET
LOGIT_COLS = 264  # (dump) 256 logits, the shared gate's, padding
HIST = 288  # shared counts and offsets, >= positions + 1
MAX_TILES = 32  # token tiles
NKS_MAX = HIDDEN // 64  # K slices at the smallest k_slice
WAIT_LIMIT_NS = 200_000_000

SYNC_GEMM = 0  # [0, MAX_TILES): per token tile, units stored
SYNC_ROWS = MAX_TILES  # CTAs whose rows (norm) are stored
SYNC_RANK = MAX_TILES + 1  # CTAs whose tokens are ranked
SYNC_EXIT = MAX_TILES + 2  # CTAs out
SYNC_WORDS = 64
TRACE_FIELDS = 8


# ---------------------------------------------------------------- primitives
@asm(Float32, pure=True)
def div_rn_nc(a, b):
    """The quotient a / b as div.rn.f32, without its slow-path call (a call makes
    ptxas serialize every wgmma in the kernel): div.rn's fast path inline,
    r = rcp.approx(b), r1 = r + r (1 - b r), q = a r1, then two remainder
    corrections q += r1 (a - b q). b >= 2^64 is scaled by 2^-64 with a, exactly;
    a = +-0, or a non-finite a or b, take a * rcp.approx(b). Equal to div.rn.f32
    bit for bit (NaN as NaN) wherever b is not +-0 or subnormal and a / b is
    normal or a = +-0 or a or b is not finite: every division here, checked on
    every float32 input of each one."""
    code = (
        "{ .reg .f32 s,a1,b1,nb,r,e,r1,q,m,q1,m2,q2,fb; .reg .pred pb,pa; "
        "setp.ge.f32 pb,$2,0f5F800000; selp.f32 s,0f1F800000,0f3F800000,pb; "
        "mul.rn.f32 a1,$1,s; mul.rn.f32 b1,$2,s; "
        "rcp.approx.ftz.f32 r,b1; neg.f32 nb,b1; "
        "fma.rn.f32 e,nb,r,0f3F800000; fma.rn.f32 r1,r,e,r; "
        "mul.rn.f32 q,a1,r1; fma.rn.f32 m,nb,q,a1; fma.rn.f32 q1,m,r1,q; "
        "fma.rn.f32 m2,nb,q1,a1; fma.rn.f32 q2,m2,r1,q1; "
        "mul.rn.f32 fb,a1,r; "
        "testp.finite.f32 pa,$1; testp.finite.f32 pb,$2; and.pred pa,pa,pb; "
        "setp.ne.and.f32 pa,$1,0f00000000,pa; "
        "selp.f32 $0,q2,fb,pa; }"
    )
    return code, "=f,f,f", (a, b)


@asm(Uint32)
def _ld_acquire(address):
    return "ld.acquire.gpu.global.u32 $0,[$1];", "=r,l,~{memory}", (address,)


@asm(Uint32)
def _atom_add_acq_rel(address, value):
    code = "atom.acq_rel.gpu.global.add.u32 $0,[$1],$2;"
    return code, "=r,l,r,~{memory}", (address, Uint32(value))


@asm()
def _st_relaxed(address, value):
    code = "st.relaxed.gpu.global.u32 [$0],$1;"
    return code, "l,r,~{memory}", (address, Uint32(value))


@asm()
def _fence_gpu():
    return "fence.acq_rel.gpu;", "~{memory}", ()


@asm(Int64)
def _globaltimer():
    return "mov.u64 $0,%globaltimer;", "=l,~{memory}", ()


@asm()
def _trap():
    return "trap;", "~{memory}", ()


@asm()
def _sync_warp():
    return "bar.warp.sync 0xffffffff;", "~{memory}", ()


@asm(Uint32)
def _redux_max_u32(value):
    return "redux.sync.max.u32 $0,$1,0xffffffff;", "=r,r", (Uint32(value),)


@asm(Uint32)
def _redux_min_u32(value):
    return "redux.sync.min.u32 $0,$1,0xffffffff;", "=r,r", (Uint32(value),)


@asm(Uint32)
def _ballot(flag):
    code = "{ .reg .pred p; setp.ne.u32 p,$1,0; vote.sync.ballot.b32 $0,p,0xffffffff; }"
    return code, "=r,r", (Uint32(flag),)


@asm(Uint32, pure=True)
def _lanemask_lt():
    return "mov.u32 $0,%lanemask_lt;", "=r", ()


@asm(Uint32, pure=True)
def _popc(value):
    return "popc.b32 $0,$1;", "=r,r", (Uint32(value),)


@asm(Float32, pure=True)
def _mul_rn(a, b):
    return "mul.rn.f32 $0,$1,$2;", "=f,f,f", (Float32(a), Float32(b))


@asm(Float32, pure=True)
def _rsqrt_approx(value):
    return "rsqrt.approx.ftz.f32 $0,$1;", "=f,f", (Float32(value),)


@cute.jit
def _round_bf16(value):
    """`value` rounded to the nearest bf16 (ties to even), as float32."""
    bits = Uint32(float_bits(value))
    bits = (bits + Uint32(0x7FFF) + ((bits >> 16) & Uint32(1))) & Uint32(0xFFFF0000)
    return bits_float(bits)


@cute.jit
def _group_scale(amax, ue8m0: cutlass.Constexpr[bool]):
    """The per-token-group scale of vLLM: max(amax, eps) / 448, then (UE8M0) the
    power of two at or above it, from the bits."""
    scale = div_rn_nc(cute.arch.fmax(amax, Float32(QUANT_EPS)), Float32(FP8_MAX))
    if cutlass.const_expr(ue8m0):
        bits = Uint32(float_bits(scale))
        top = bits & Uint32(0x7F800000)
        if (bits & Uint32(0x007FFFFF)) != Uint32(0):
            top = top + Uint32(0x00800000)
        scale = bits_float(top)
    return scale


@cute.jit
def _wait_count(address, target):
    """Spin (acquire) until the counter at `address` reaches `target`; trap after
    WAIT_LIMIT_NS (its writers are other CTAs of this grid)."""
    seen = Int32(_ld_acquire(address))
    if seen < target:
        since = _globaltimer()
        while seen < target:
            seen = Int32(_ld_acquire(address))
            if _globaltimer() - since > Int64(WAIT_LIMIT_NS):
                _trap()


# -------------------------------------------------------------------- config
@dataclass(frozen=True)
class RouterConfig:
    ntok: int = 64  # moe_align's block size
    k_slice: int = 128  # GEMM K slice (64, 128 or 256)
    token_tile: int = 64  # GEMM token tile (32, 64 or 128)
    fse: bool = False  # the shared expert as expert 256 in slot 8 of every token
    shared_first: bool = False  # (fse) its rows before the routed experts'
    norm: bool = False  # the post-attention residual add and Gemma RMSNorm first
    ue8m0: bool = False  # UE8M0 activation scales (the engine's rule from 32 rows)
    renormalize: bool = True
    rank_all: bool = False  # (T <= 8) every CTA ranks every token: no grid-wide wait
    r_warps: int = 8  # R: warps a token (8, 4, 2 or 1); T <= (8 / r_warps) * grid
    g_whole: bool = False  # (T <= 8) G: two whole-K experts a CTA, no K slices
    use_pdl: bool = True
    trigger_entry: bool = True  # dependents may launch once every CTA has started

    def validate(self) -> None:
        assert self.ntok in (8, 16, 32, 64, 128), self
        assert self.k_slice in (64, 128, 256), self
        assert self.token_tile in (32, 64, 128), self
        assert self.fse or not self.shared_first, self
        assert self.r_warps in (1, 2, 4, 8), self
        assert self.rank_all or not self.g_whole, self


def sorted_capacity(max_tokens: int, ntok: int, fse: bool) -> int:
    """Rows of `moe_align_block_size`'s worst case: every position's count padded."""
    return max_tokens * (TOP_K + int(fse)) + (EXPERTS + int(fse)) * (ntok - 1)


# -------------------------------------------------------------------- kernel
class Sm90MoERouter:
    """The MoE front (R and G) for one `RouterConfig` and one token capacity."""

    def __init__(self, config: RouterConfig, max_tokens: int, sms: int):
        config.validate()
        self.cfg = config
        self.max_tokens = max_tokens
        self.grid = sms
        self.topk = TOP_K + int(config.fse)
        self.positions = EXPERTS + int(config.fse)
        self.nks = HIDDEN // config.k_slice
        self.rw = config.r_warps
        self.cols = HIDDEN // (32 * self.rw)  # R columns a lane
        self.pre_statics = self.cols <= 16  # R's (1 + w) and gate row before the wait
        if config.g_whole:
            assert sms >= EXPERTS // 2, sms
            self.g_ctas = EXPERTS // 2
            self.rank_nks = 1
            self.g_target = EXPERTS // 2
        else:
            self.g_ctas = 0
            self.rank_nks = self.nks
            self.g_target = E_TILES * self.nks
        self.own = -(-self.positions // sms)
        self.slot_cap = max_tokens * self.topk
        assert max_tokens <= WARPS * sms, (max_tokens, sms)
        assert -(-max_tokens // config.token_tile) <= MAX_TILES, max_tokens
        assert self.positions + 1 <= HIST

    # ------------------------------------------------------------ positions

    # ------------------------------------------------------------------- R
    @cute.jit
    def _statics(self, gw, sgr, gv, sv, wt, lane):
        """This lane's R columns of (1 + w) (float32) and of the shared gate's row
        (bf16, exact in float32), into registers. Side-effecting loads, so that
        they stay ahead of griddepcontrol.wait when issued before it."""
        C = self.cols
        col0 = (wt * 32 + lane) * C
        if cutlass.const_expr(self.cfg.norm):
            for q in cutlass.range_constexpr(C // 4):
                g4 = load_words(
                    gw.iterator + col0 + 4 * q,
                    count=4,
                    word_type="f32",
                    result_type=Float32,
                    mutable=True,
                )
                for i in cutlass.range_constexpr(4):
                    gv[4 * q + i] = g4[i]
        for j in cutlass.range_constexpr(C // 8):
            g8 = load_bf16x8(sgr.iterator + col0 + 8 * j, mutable=True)
            for i in cutlass.range_constexpr(8):
                sv[8 * j + i] = g8[i]

    @cute.jit
    def _rows(
        self,
        x,
        res,
        gw,
        sgr,
        hn,
        xq,
        xs,
        lg,
        ids,
        tw,
        sgw,
        red,
        gv,
        sv,
        t,
        valid,
        warp,
        lane,
        eps,
        flags,
    ):
        """Token t's R (see the module docstring) by a team of `r_warps` warps
        (this warp is number warp % r_warps of it), `cols` columns a lane: h, the
        shared gate's sigmoid (to slot 8 with `fse`, else `sgw`) and the FP8 codes
        and scales. Every thread of the CTA calls this (CTA barriers inside);
        `valid` is t < T. Sums over the team: lane order, then the warp butterfly,
        then the team's warps in order."""
        cfg = self.cfg
        C = self.cols
        RW = self.rw
        GL = GROUP // C  # lanes a quant group
        wt = warp % RW
        team0 = warp - wt
        sub = wt * 32 + lane
        col0 = sub * C
        if cutlass.const_expr(not self.pre_statics):
            self._statics(gw, sgr, gv, sv, wt, lane)
        v = cute.make_rmem_tensor((C,), Float32)
        for k in cutlass.range_constexpr(C):
            v[k] = Float32(0)
        if valid:
            src = x.iterator + t * HIDDEN + col0
            for j in cutlass.range_constexpr(C // 8):
                w8 = load_bf16x8(src + 8 * j, mutable=True)
                for i in cutlass.range_constexpr(8):
                    v[8 * j + i] = w8[i]
        if cutlass.const_expr(cfg.norm):
            acc = Float32(0)
            if valid:
                rp = res.iterator + t * HIDDEN + col0
                rv = cute.make_rmem_tensor((C,), Float32)
                for j in cutlass.range_constexpr(C // 8):
                    r8 = load_bf16x8(rp + 8 * j, mutable=True)
                    for i in cutlass.range_constexpr(8):
                        rv[8 * j + i] = r8[i]
                for k in cutlass.range_constexpr(C):
                    sk = add_rn(v[k], rv[k])
                    v[k] = sk
                    acc = fma(sk, sk, acc)
                rwords = cute.make_rmem_tensor((C // 2,), Uint32)
                for q in cutlass.range_constexpr(C // 2):
                    rwords[q] = pack_pair(v[2 * q], v[2 * q + 1], policy=None)
                for q in cutlass.range_constexpr(C // 8):
                    store_words(
                        rp + 8 * q,
                        (
                            rwords[4 * q],
                            rwords[4 * q + 1],
                            rwords[4 * q + 2],
                            rwords[4 * q + 3],
                        ),
                    )
            ssq = warp_sum(acc)
            if lane == 0:
                red[warp] = ssq
            cute.arch.sync_threads()
            total = red[team0]
            for j in cutlass.range_constexpr(1, RW):
                total = add_rn(total, red[team0 + j])
            # The mean is exact (a power-of-two divisor).
            rcp = _rsqrt_approx(add_rn(_mul_rn(total, Float32(1.0 / HIDDEN)), eps))
            if valid:
                for k in cutlass.range_constexpr(C):
                    v[k] = _round_bf16(_mul_rn(_mul_rn(v[k], rcp), gv[k]))
                hw = cute.make_rmem_tensor((C // 2,), Uint32)
                for q in cutlass.range_constexpr(C // 2):
                    hw[q] = pack_pair(v[2 * q], v[2 * q + 1], policy=None)
                hp = hn.iterator + t * HIDDEN + col0
                for q in cutlass.range_constexpr(C // 8):
                    store_words(
                        hp + 8 * q,
                        (hw[4 * q], hw[4 * q + 1], hw[4 * q + 2], hw[4 * q + 3]),
                    )
        # the shared expert's gate
        gpart = Float32(0)
        for k in cutlass.range_constexpr(C):
            gpart = fma(sv[k], v[k], gpart)
        gsum = warp_sum(gpart)
        if lane == 0:
            red[WARPS + warp] = gsum
        cute.arch.sync_threads()
        gtot = red[WARPS + team0]
        for j in cutlass.range_constexpr(1, RW):
            gtot = add_rn(gtot, red[WARPS + team0 + j])
        gate = _round_bf16(gtot)
        sig = div_rn_nc(Float32(1), Float32(1) + cute.math.exp(-gate, fastmath=False))
        # FP8 codes: a group is GL lanes
        top = abs(v[0])
        for k in cutlass.range_constexpr(1, C):
            top = cute.arch.fmax(top, abs(v[k]))
        for sh in cutlass.range_constexpr(GL.bit_length() - 1):
            top = cute.arch.fmax(top, cute.arch.shuffle_sync_bfly(top, offset=1 << sh))
        scale = _group_scale(top, cfg.ue8m0)
        inv = div_rn_nc(Float32(1), scale)
        if valid:
            if (flags & 1) != 0:  # noqa: SIM102
                if sub == 0:
                    lg[t * LOGIT_COLS + EXPERTS] = gate
            codes = cute.make_rmem_tensor((C // 4,), Uint32)
            for q in cutlass.range_constexpr(C // 4):
                codes[q] = pack_fp8(
                    (
                        v[4 * q] * inv,
                        v[4 * q + 1] * inv,
                        v[4 * q + 2] * inv,
                        v[4 * q + 3] * inv,
                    )
                )
            qp = xq.iterator + t * HIDDEN + col0
            if cutlass.const_expr(C >= 16):
                for q in cutlass.range_constexpr(C // 16):
                    store_words(
                        qp + 16 * q,
                        (
                            codes[4 * q],
                            codes[4 * q + 1],
                            codes[4 * q + 2],
                            codes[4 * q + 3],
                        ),
                    )
            else:
                store_words(qp, (codes[0], codes[1]))
            if lane % GL == 0:
                xs[t * GROUPS + col0 // GROUP] = scale
            if cutlass.const_expr(cfg.fse):
                if sub == 0:
                    ids[t * self.topk + TOP_K] = Int32(EXPERTS)
                    tw[t * self.topk + TOP_K] = sig
            else:
                if sub == 0:
                    sgw[t] = sig

    # ------------------------------------------------------------------- G

    @cute.jit
    def _load_wr(self, rw, wr, cta, tid):
        """(g_whole) This thread's 16 router columns: expert 2 cta + tid // 128,
        columns 16 (tid % 128) ... Side-effecting loads: issued before the wait."""
        wp = rw.iterator + (2 * cta + tid // 128) * HIDDEN + (tid % 128) * 16
        w0 = load_bf16x8(wp, mutable=True)
        w1 = load_bf16x8(wp + 8, mutable=True)
        for i in cutlass.range_constexpr(8):
            wr[i] = w0[i]
            wr[8 + i] = w1[i]

    @cute.jit
    def _load_row16(self, rows, tq, k0, hv):
        """(g_whole) Columns k0 .. k0 + 15 of row tq to hv[16 tq ..]."""
        hp = rows.iterator + tq * HIDDEN + k0
        h0 = load_bf16x8(hp, mutable=True)
        h1 = load_bf16x8(hp + 8, mutable=True)
        for i in cutlass.range_constexpr(8):
            hv[16 * tq + i] = h0[i]
            hv[16 * tq + 8 + i] = h1[i]

    @cute.jit
    def _g_whole(self, wr, rows, part, red, sync, T, cta, warp, lane, tid):
        """(g_whole) Experts 2 cta and 2 cta + 1 over the whole K. Thread tid holds 16
        columns of expert 2 cta + tid // 128 in `wr` (loaded before the wait). Every
        token's row loads are issued before the first product. Per token: 16
        products in column order, the warp butterfly, then the expert's 4 warps in
        order; the float32 sum goes to part[t * 256 + e] (T rounds it to bf16, as
        for one K slice). Every thread of the CTA calls this."""
        k0 = (tid % 128) * 16
        hv = cute.make_rmem_tensor((16 * WARPS,), Float32)
        for q in cutlass.range_constexpr(16 * WARPS):
            hv[q] = Float32(0)
        for tq in cutlass.range_constexpr(WARPS):
            if tq < T:
                self._load_row16(rows, tq, k0, hv)
        dots = cute.make_rmem_tensor((WARPS,), Float32)
        for tq in cutlass.range_constexpr(WARPS):
            dq = Float32(0)
            for i in cutlass.range_constexpr(16):
                dq = fma(hv[16 * tq + i], wr[i], dq)
            dots[tq] = warp_sum(dq)
        if lane == 0:
            for tq in cutlass.range_constexpr(WARPS):
                red[2 * WARPS + warp * WARPS + tq] = dots[tq]
        cute.arch.sync_threads()
        if tid < 2 * WARPS:
            ge = tid // WARPS
            gt = tid % WARPS
            if gt < T:
                gs = red[2 * WARPS + (4 * ge) * WARPS + gt]
                for j in cutlass.range_constexpr(1, 4):
                    gs = add_rn(gs, red[2 * WARPS + (4 * ge + j) * WARPS + gt])
                part[gt * EXPERTS + 2 * cta + ge] = gs
        cute.arch.sync_threads()
        if tid == 0:
            _fence_gpu()
            _atom_add_acq_rel(sync.iterator + SYNC_GEMM, 1)

    # ------------------------------------------------------------------- T

    # ------------------------------------------------------------------- A

    # ------------------------------------------------------------------ host


# ---------------------------------------------------------------------- host
class RouterWorkspace:
    """The kernel's scratch: K-slice partials, dumped logits, counters (zero
    between calls) and the trace."""

    def __init__(self, max_tokens: int, device):
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        f32 = torch.float32
        self.max_tokens = max_tokens
        self.part = torch.zeros(
            NKS_MAX * max_tokens * EXPERTS, dtype=f32, device=device
        )
        self.lg = torch.zeros(max_tokens * LOGIT_COLS, dtype=f32, device=device)
        self.sync = torch.zeros(SYNC_WORDS, dtype=torch.int32, device=device)
        self.trace = torch.zeros(sms, TRACE_FIELDS, dtype=torch.int64, device=device)


class RouterOutputs:
    """What the expert kernels read: ids and weights token-major (topk 9 with the
    shared expert as expert 256), the shared gate's sigmoid (without), the sorted
    rows, their blocks' expert ids, the padded total, the FP8 activations with
    row-major float32 scales, and (norm) h in bf16 for a shared expert run outside
    the grouped GEMM."""

    def __init__(self, max_tokens: int, device, max_ntok: int = 128):
        i32, f32 = torch.int32, torch.float32
        self.max_tokens = max_tokens
        self.max_ntok = max_ntok
        cap = sorted_capacity(max_tokens, max_ntok, True)
        self.ids = torch.zeros(max_tokens * (TOP_K + 1), dtype=i32, device=device)
        self.tw = torch.zeros(max_tokens * (TOP_K + 1), dtype=f32, device=device)
        self.sgw = torch.zeros(max_tokens, dtype=f32, device=device)
        self.srt = torch.zeros(cap, dtype=i32, device=device)
        self.eid = torch.zeros(cap, dtype=i32, device=device)
        self.npost = torch.zeros(4, dtype=i32, device=device)
        self.xq = torch.zeros(max_tokens, HIDDEN, dtype=torch.uint8, device=device)
        self.xs = torch.zeros(max_tokens * GROUPS, dtype=f32, device=device)
        self.hn = torch.zeros(max_tokens, HIDDEN, dtype=torch.bfloat16, device=device)


__all__ = [
    "RouterConfig",
    "RouterOutputs",
    "RouterWorkspace",
    "Sm90MoERouter",
    "sorted_capacity",
]
