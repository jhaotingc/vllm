# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""The planes head: exact top-k of round_bf16(x @ w^T) from an 8-bit prefilter.

An exact global threshold between the phases (`edge`), interleaved vocab tiles (`interleave`),
the phase-2 gather by 16-byte `cp.async` from warpgroup 1 (`gather` 1), no candidate cap, and
the wgmma A fragments pinned before each `wgmma.fence` (`a_fence`).

One launch, grid (G, 1), 288 threads (two MMA warpgroups and a producer warp); with `interleave`,
CTA g owns the vocab tiles g, g + G, g + 2 G, ... of 128 rows (else [g NT / G, (g + 1) NT / G), as
`Sm90LmHeadTopK` does). Local ids (positions in the CTA's slice) keep the global order, so the
merge's id tie-break is unchanged; the merge maps them back (`HeadConfig.interleave`).

Prologue (MMA warps, after the PDL wait): per token row m, x_hat = f16(x / sx_m) with
sx_m = 2^max(0, floor(log2 max |x_m|) - 14) into shared memory for the whole K (the wgmma B operand,
128-byte swizzle, resident), the 16 block norms ||x_mb|| of 128-wide K blocks and
(g (||x_m|| + dx_m) + dx_m), dx_m = ||x_m - x_hat_m sx_m||, g = (K + 2) 2^-22, all rounded up.

Phase 1 (the producer streams the 8-bit e4m3 code of `planes8.py`, 8 KB per stage, before the PDL wait):
per 128-row vocab tile, f16 register-A wgmma of the decoded code against x_hat, fp32 accumulation;
z = acc s_v sx_m; the bound
    B = (1 + 2^-14) (sum_b ||x_mb|| e_vb + (g (||x_m|| + dx_m) + dx_m) acct_v),   B += 2^-8 (|z| + B)
holds |round_bf16(x . w_v) - z| for the logits the bf16 head computes (any fp32 accumulation order
within g's model). Lower bounds round_down_bf16(z - B) are folded into each row's top-k list (shared
threshold as in the bf16 head); upper bounds round_up_bf16(z + B) stay in shared memory (ord16).

Edge (`edge`): each CTA stores its top-32 lower bounds per row (ord16) and arrives on a grid counter
(grows by G per call); after all G arrivals every CTA copies the G lists of each row into its ring
and takes tau_m = the row's k-th largest lower bound over the grid (k extractions over the sorted
lists, one warp per row). The union of the CTAs' top-k lists holds the grid's top-k lower bounds
(a bound under the published threshold is never in the grid's top k), so tau_m is exact. A CTA
still waiting at the edge after 100 ms traps: an arrival is missing, and the launch fails. Without
`edge`: tau_m = max(the CTA's k-th lower bound, the published threshold).

Scan: a local vocab row is a candidate when its upper bound reaches tau_m for any token row (the
union). A token outside the candidates cannot be in its row's top-k: k tokens have values at or
above tau_m.

Phase 2 (warpgroup 0 runs the wgmmas; warpgroup 1 gathers the candidates' rows of the checkpoint's
bf16 lm_head, 128 bytes per row and K stage, by 16-byte cp.async into 144-byte padded rows, arriving
with `cp.async.mbarrier.arrive.noinc`; `gather` 0: the producer's bulk copies; the producer
loads the bf16 x stages by TMA): the exact bf16 logits of the candidates (the bf16 head's wgmma, same
K order: the same bits), folded into fresh per-row lists; local ids are positions in the CTA's slice.
The candidate list holds the whole slice, so there is no overflow path; `force_full` makes every row
of the slice a candidate (phase 2's own exactness check).

The partial lists then go to the bf16 head's merge (`Sm90TopKMerge`), which maps the interleaved
local ids back to vocab ids (`HeadConfig.interleave`).
"""

import dataclasses
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cuda.bindings.driver import CUstream
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from . import lm_head_topk as L
from .lm_head_topk import (
    BLOCK_K,
    INT32_MIN,
    LIST,
    MAX_STOP,
    ORD_NEG_INF,
    ORD_NONE,
    SMEM_BYTES,
    STAGE_PAD,
    THR_STRIDE,
    WG_ROWS,
    _asm,
    _bulk_g2s,
    _fence_acc,
    _fold,
    _imax,
    _ir,
    _lds_u32,
    _lowest_lane,
    _ord16,
    _ord16_value,
    _prmt,
    _select,
)
from .planes8 import CHUNK

GATHER_ROW = 144  # shared bytes per gathered weight row (128 data + 16 pad: conflict-free fragment loads)
P2_ROWS = 64  # gathered rows per phase-2 pass (warpgroup 0's wgmma M)
BOUND_BLOCKS = 16  # 128-wide K blocks of the bound
HN_STRIDE = (
    BOUND_BLOCKS + 1
)  # per row in shared memory: the block norms, then the accumulation term
HAND_BAR = 3  # named barrier: MMA warps hand the candidate list to the producer (all 288 threads)
UB_NONE = 32768  # above every ord16: no candidates for a row past the batch
EDGE_LIMIT_NS = 100_000_000  # a CTA still waiting at the edge after 100 ms traps
EDGE_NONE = -32768  # ord16 of an empty list entry (INT32_MIN >> 16)
E4M3_MASK = 0xBF80BF80 - (
    1 << 32
)  # prmt decode: sign and the 7 shifted bits of each f16 half


@dataclass(frozen=True)
class PlanesConfig:
    """One compiled variant of the planes head.

    stages / p2_stages: depths of the phase-1 code ring (8 KB per stage) and of the phase-2 gather
    ring (64 rows of 144 B plus a bf16 x stage), which reuses the phase-1 ring's bytes.
    interleave: CTA g owns vocab tiles g, g + G, ... (else a contiguous range).
    edge: the exact global threshold between the phases (else a CTA-local one).
    gather: phase 2's row gather: 1 = 16-byte cp.async from warpgroup 1, 0 = bulk copies from the
        producer warp.
    a_fence: pin the wgmma A fragments after they are written and before `wgmma.fence` (no
        definition of an A register inside a wgmma stage).
    code: the decode of the e4m3 bytes, as `planes8.Planes8.code`: 1 `cvt.rn.f16x2.e4m3x2`, 2 `prmt` with
        sign replication, a shift and a mask (the value times 2^-8; the row scale carries the 256).
    force_full: every row of the slice is a candidate (the exactness check of phase 2 itself).
    dump: write bf16(z) of phase 1 ([M, V], debug only).
    trace: globaltimer stamps per CTA and candidate counts (`trace_fields`)."""

    block_t: int = 8
    num_ctas: int = 132
    stages: int = 15
    p2_stages: int = 12
    interleave: bool = True
    edge: bool = True
    gather: int = 1
    a_fence: bool = True
    code: int = 1
    use_pdl: bool = True
    batch_min: int = 4
    share_thr: bool = True
    prefilter: bool = True
    acc_fence: bool = True
    force_full: bool = False
    dump: bool = False
    trace: bool = False

    row_wgs = 2

    @property
    def block_v(self) -> int:
        return WG_ROWS * self.row_wgs

    def max_tiles(self, vocab: int) -> int:
        nt = vocab // self.block_v
        return -(-nt // self.num_ctas)

    def smem_bytes(self, vocab: int, hidden: int) -> int:
        kt = hidden // BLOCK_K
        bT = self.block_t
        ring = max(
            self.stages * self.row_wgs * CHUNK, self.p2_stages * P2_ROWS * GATHER_ROW
        )
        xh = bT * BLOCK_K * kt * 2
        x2 = bT * BLOCK_K * self.p2_stages * 2
        stage = bT * (self.block_v + STAGE_PAD) * 2
        ub = self.max_tiles(vocab) * self.block_v * bT * 2
        bits = self.max_tiles(vocab) * self.block_v // 32 * 4
        small = (
            bT * HN_STRIDE * 4 + bT * 8 + self.max_tiles(vocab) * self.block_v * 4 + 16
        )
        bars = (self.stages + self.p2_stages) * 16
        return ring + xh + x2 + stage + ub + bits + small + bars + 3 * 1024 + 512

    def validate(self, vocab: int, hidden: int) -> None:
        assert self.block_t == 8, self  # the scan reads 8 rows' bounds per 16-byte load
        assert hidden % BLOCK_K == 0 and (hidden // BLOCK_K) % 2 == 0, hidden
        assert hidden == BOUND_BLOCKS * 128, hidden
        assert vocab % self.block_v == 0, vocab
        assert self.code in (1, 2), self
        assert self.stages >= 2 and self.p2_stages >= 2, self
        assert self.gather in (0, 1), self
        assert self.max_tiles(vocab) * self.block_v <= 0xFFFF, self
        assert self.max_tiles(vocab) * self.block_v % 32 == 0, self
        assert self.max_tiles(vocab) * self.block_v // 32 <= 64, (
            self
        )  # the scan's two bitmap words per lane
        assert self.num_ctas <= 255, self  # the edge packs a CTA index into 8 bits
        ring = max(
            self.stages * self.row_wgs * CHUNK, self.p2_stages * P2_ROWS * GATHER_ROW
        )
        assert self.block_t * self.num_ctas * LIST * 2 <= ring, (
            self
        )  # the edge's lists in the ring
        assert 1 <= self.batch_min <= 33, self
        assert self.smem_bytes(vocab, hidden) <= SMEM_BYTES, (
            self,
            self.smem_bytes(vocab, hidden),
        )


# Trace (G, TRACE_SLOTS, 4) int64 per CTA: slot 0 globaltimer at start / prologue end / phase-1 end /
# hand-over; slot 1 phase-2 end / partial lists stored / end / edge (all CTAs arrived); slot 2
# candidates (union), overflow (always 0), phase-2 passes, tau known.
TRACE_FIELDS = (
    ("t_start", 0, 0),
    ("t_prologue", 0, 1),
    ("t_phase1", 0, 2),
    ("t_scan", 0, 3),
    ("t_phase2", 1, 0),
    ("t_part", 1, 1),
    ("t_end", 1, 2),
    ("t_edge", 1, 3),
    ("cand", 2, 0),
    ("overflow", 2, 1),
    ("passes", 2, 2),
    ("t_tau", 2, 3),
)


# ----------------------------------------------------------------- PTX helpers


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.gpu;", "~{memory}", True, loc, ip)


@dsl_user_op
def _trap(*, loc=None, ip=None):
    """End the launch with an error (the step fails; nothing is returned)."""
    _asm(None, [], "trap;", "~{memory}", True, loc, ip)


@dsl_user_op
def _atom_add_u64(address: Int64, value: Int64, *, loc=None, ip=None) -> Int64:
    """`atom.acq_rel.gpu.global.add.u64`: the old value."""
    ops = _ir([Int64(address), Int64(value)], loc, ip)
    text = "atom.acq_rel.gpu.global.add.u64 $0, [$1], $2;"
    return Int64(_asm(T.i64(), ops, text, "=l,l,l,~{memory}", True, loc, ip))


@dsl_user_op
def _cvt_e4m3x2(a: Int32, high: cutlass.Constexpr[int], *, loc=None, ip=None) -> Int32:
    """f16x2 of the two e4m3 bytes in the low (high=0) or high 16 bits of a (byte order kept)."""
    pick = "h" if high else "l"
    text = (
        f"{{ .reg .b16 l, h; mov.b32 {{l, h}}, $1; cvt.rn.f16x2.e4m3x2 $0, {pick}; }}"
    )
    return Int32(_asm(T.i32(), _ir([Int32(a)], loc, ip), text, "=r,r", False, loc, ip))


@dsl_user_op
def _f2i(x: Float32, *, loc=None, ip=None) -> Int32:
    ops = _ir([Float32(x)], loc, ip)
    return Int32(_asm(T.i32(), ops, "mov.b32 $0, $1;", "=r,f", False, loc, ip))


@dsl_user_op
def _pack_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    ops = _ir([Float32(hi), Float32(lo)], loc, ip)
    return Int32(
        _asm(T.i32(), ops, "cvt.rn.f16x2.f32 $0, $1, $2;", "=r,f,f", False, loc, ip)
    )


@dsl_user_op
def _f16x2_lo(w: Int32, *, loc=None, ip=None) -> Float32:
    text = "{ .reg .b16 l, h; mov.b32 {l, h}, $1; cvt.f32.f16 $0, l; }"
    return Float32(
        _asm(T.f32(), _ir([Int32(w)], loc, ip), text, "=f,r", False, loc, ip)
    )


@dsl_user_op
def _f16x2_hi(w: Int32, *, loc=None, ip=None) -> Float32:
    text = "{ .reg .b16 l, h; mov.b32 {l, h}, $1; cvt.f32.f16 $0, h; }"
    return Float32(
        _asm(T.f32(), _ir([Int32(w)], loc, ip), text, "=f,r", False, loc, ip)
    )


def _v4(text, constraints, operands, loc, ip):
    result = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        operands,
        text,
        constraints,
        True,
        loc,
        ip,
    )
    return [
        Int32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4)
    ]


@dsl_user_op
def _lds_v4(address: Int32, *, loc=None, ip=None):
    return _v4(
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        _ir([Int32(address)], loc, ip),
        loc,
        ip,
    )


@dsl_user_op
def _ldg_v4(address: Int64, *, loc=None, ip=None):
    return _v4(
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        _ir([Int64(address)], loc, ip),
        loc,
        ip,
    )


@dsl_user_op
def _sts_v4(
    address: Int32, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None
):
    _asm(
        None,
        _ir([Int32(address), Int32(w0), Int32(w1), Int32(w2), Int32(w3)], loc, ip),
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _sts_u16(address: Int32, value: Int32, *, loc=None, ip=None):
    _asm(
        None,
        _ir([Int32(address), Int32(value)], loc, ip),
        "{ .reg .b16 t; cvt.u16.u32 t, $1; st.shared.b16 [$0], t; }",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _expect_tx(bar: Int32, nbytes: Int32, *, loc=None, ip=None):
    """Raise the expected transaction bytes of the current phase of an mbarrier."""
    _asm(
        None,
        _ir([Int32(bar), Int32(nbytes)], loc, ip),
        "mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [$0], $1;",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _fence_async_smem(*, loc=None, ip=None):
    """Generic-proxy shared writes before async-proxy (wgmma) reads."""
    _asm(None, [], "fence.proxy.async.shared::cta;", "~{memory}", True, loc, ip)


@dsl_user_op
def _pin_i32(a: Int32, *, loc=None, ip=None) -> Int32:
    """A register copy the compiler may not move across other side effects."""
    ops = _ir([Int32(a)], loc, ip)
    return Int32(_asm(T.i32(), ops, "mov.b32 $0, $1;", "=r,r", True, loc, ip))


@cute.jit
def _fence_frag(buf: cute.Tensor):
    """Pin every 32-bit word of a wgmma A fragment: all its writes come before the next side effect
    (the `wgmma.fence` that follows), none inside a wgmma stage."""
    words = cute.recast_tensor(buf, Int32)
    for i in cutlass.range_constexpr(cute.size(words)):
        words[i] = _pin_i32(words[i])


@dsl_user_op
def _cp_async16(dst: Int32, src: Int64, *, loc=None, ip=None):
    """16 bytes global -> shared (`cp.async.cg`: L2 only, no L1 allocation)."""
    _asm(
        None,
        _ir([Int32(dst), Int64(src)], loc, ip),
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _cp_async_arrive_noinc(bar: Int32, *, loc=None, ip=None):
    """Arrive on `bar` once this thread's earlier cp.async copies are done (counted in its init)."""
    _asm(
        None,
        _ir([Int32(bar)], loc, ip),
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _cp_async_wait_all(*, loc=None, ip=None):
    _asm(None, [], "cp.async.wait_all;", "~{memory}", True, loc, ip)


@dsl_user_op
def _mbar_wait(bar: Int32, phase: Int32, *, loc=None, ip=None):
    """Spin until the mbarrier phase with parity `phase` has completed."""
    _asm(
        None,
        _ir([Int32(bar), Int32(phase)], loc, ip),
        "{ .reg .pred p;\n"
        "MBAR_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1;\n"
        "@!p bra MBAR_WAIT;\n"
        "}",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _redux_max(v: Int32, *, loc=None, ip=None) -> Int32:
    ops = _ir([Int32(v)], loc, ip)
    return Int32(
        _asm(
            T.i32(),
            ops,
            "redux.sync.max.s32 $0, $1, 0xffffffff;",
            "=r,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _lds_s16(address: Int32, *, loc=None, ip=None) -> Int32:
    ops = _ir([Int32(address)], loc, ip)
    return Int32(_asm(T.i32(), ops, "ld.shared.s16 $0, [$1];", "=r,r", True, loc, ip))


@dsl_user_op
def _stg_u16(address: Int64, value: Int32, *, loc=None, ip=None):
    _asm(
        None,
        _ir([Int64(address), Int32(value)], loc, ip),
        "{ .reg .b16 t; cvt.u16.u32 t, $1; st.global.b16 [$0], t; }",
        "l,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _wait_count_late(
    address: Int64, base: Int64, count: Int64, limit_ns: Int64, *, loc=None, ip=None
) -> Int32:
    """Spin until the counter at `address` reaches `base + count` (acquire); 1 if it gave up after
    `limit_ns` (the caller traps), else 0."""
    ops = _ir([Int64(address), Int64(base), Int64(count), Int64(limit_ns)], loc, ip)
    text = (
        "{ .reg .pred p, q; .reg .u64 c, d, t0, t1;\n"
        "mov.u64 t0, %globaltimer;\n"
        "mov.u32 $0, 0;\n"
        "EDGE_SPIN:\n"
        "ld.acquire.gpu.global.u64 c, [$1];\n"
        "sub.u64 d, c, $2;\n"
        "setp.lt.u64 p, d, $3;\n"
        "@!p bra EDGE_DONE;\n"
        "mov.u64 t1, %globaltimer;\n"
        "sub.u64 t1, t1, t0;\n"
        "setp.gt.u64 q, t1, $4;\n"
        "@q bra EDGE_LATE;\n"
        "nanosleep.u32 32;\n"
        "bra EDGE_SPIN;\n"
        "EDGE_LATE:\n"
        "mov.u32 $0, 1;\n"
        "EDGE_DONE:\n"
        "}"
    )
    return Int32(_asm(T.i32(), ops, text, "=r,l,l,l,l,~{memory}", True, loc, ip))


@cute.jit
def _bf16_dir(x: Float32, up: cutlass.Constexpr[int]) -> Float32:
    """The bf16 of x rounded toward +inf (up) or -inf, as fp32. NaN stays NaN."""
    u = _f2i(x)
    t = u & Int32(-65536)
    inexact = _select((u & Int32(0xFFFF)) != Int32(0), Int32(1), Int32(0))
    neg = (u >> Int32(31)) & Int32(1)
    if const_expr(up):  # noqa: SIM108
        bump = inexact & (Int32(1) - neg)
    else:
        bump = inexact & neg
    t = t + (bump << Int32(16))
    t = _select((u & Int32(0x7FFFFFFF)) > Int32(0x7F800000), Int32(0x7FC00000), t)
    return t.bitcast(Float32)


@cute.jit
def _bf_lo(w: Int32) -> Float32:
    return (w << Int32(16)).bitcast(Float32)


@cute.jit
def _bf_hi(w: Int32) -> Float32:
    return (w & Int32(-65536)).bitcast(Float32)


@cute.jit
def _warp_sum(v: Float32) -> Float32:
    for d in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=1 << d)
    return v


@cute.jit
def _warp_max(v: Float32) -> Float32:
    for d in cutlass.range_constexpr(5):
        v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, offset=1 << d))
    return v


@cute.jit
def _half_sum(v: Float32) -> Float32:
    """Sum over the 16 lanes of this lane's half-warp."""
    for d in cutlass.range_constexpr(4):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=1 << d)
    return v


@cute.jit
def _scan_incl(c: Int32, lane: Int32) -> Int32:
    for d in cutlass.range_constexpr(5):
        o = cute.arch.shuffle_sync_up(c, offset=1 << d, mask_and_clamp=0)
        c = c + _select(lane >= Int32(1 << d), o, Int32(0))
    return c


# ------------------------------------------------------------------- the head


class Sm90PlanesHead(L.Sm90LmHeadTopK):
    """Per vocab partition: the exact top-k list of round_bf16(x @ w^T) via the 8-bit prefilter."""

    def __init__(self, config: PlanesConfig, vocab: int, hidden: int) -> None:
        config.validate(vocab, hidden)
        self.config = config
        self.vocab = vocab
        self.hidden = hidden
        self.block_v = config.block_v
        self.block_t = config.block_t
        self.k_tiles = hidden // BLOCK_K
        self.stages = config.stages
        self.p2_stages = config.p2_stages
        self.num_tiles = vocab // self.block_v
        self.num_ctas = config.num_ctas
        self.num_mma_threads = 128 * config.row_wgs
        self.num_mma_warps = 4 * config.row_wgs
        self.producer_warp = self.num_mma_warps
        self.threads = self.num_mma_threads + 32
        self.rows_per_warp = self.block_t // self.num_mma_warps
        self.stage_row = self.block_v + STAGE_PAD
        self.num_groups = vocab // WG_ROWS
        self.max_tiles = config.max_tiles(vocab)
        self.slot1 = config.row_wgs * CHUNK
        self.slot2 = P2_ROWS * GATHER_ROW
        self.ring_bytes = max(self.stages * self.slot1, self.p2_stages * self.slot2)
        self.max_cand_buf = (
            self.max_tiles * self.block_v
        )  # the whole slice: no overflow path
        self.interleave = config.interleave

    @cute.jit
    def __call__(
        self,
        mPl: cute.Tensor,  # flat uint8: the 8-bit code chunks [KT, V / 64, 4096]
        mWb: cute.Tensor,  # (V, K) bf16: the checkpoint's lm_head (phase 2 gathers rows)
        mX: cute.Tensor,  # (M, K) bf16 (phase-2 TMA)
        mXp: cute.Tensor,  # (M, K / 2) int32: x as a plain tensor (prologue)
        mSv: cute.Tensor,  # (V,) f32: row scales
        mE: cute.Tensor,  # (V, 8) int32 = (V, 16) bf16 block error norms
        mAccT: cute.Tensor,  # (V,) f32: 2 ||w_v|| + sum_b e_vb
        mK: cute.Tensor,  # (M,) int32
        mStop: cute.Tensor,  # (M, MAX_STOP) int32
        mPart: cute.Tensor,  # (M, G, 32) int32
        mThr: cute.Tensor,  # (M, THR_STRIDE) int32
        mLB: cute.Tensor,  # (M', G, 32) int16: the edge's lists (M' >= M)
        mEdge: cute.Tensor,  # (1,) int64: the edge counter (grows by G per call)
        mDump: cute.Tensor,  # (M, V) bf16 when config.dump
        mTrace: cute.Tensor,  # (G, TRACE_SLOTS, 4) int64
        stream: CUstream,
    ):
        bV, bT, bK = self.block_v, self.block_t, BLOCK_K
        KT, S2 = self.k_tiles, self.p2_stages
        tiled_mma1 = sm90_utils.make_trivial_tiled_mma(
            Float16,
            Float16,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.K,
            cutlass.Float32,
            (self.config.row_wgs, 1, 1),
            (WG_ROWS, bT),
            warpgroup.OperandSource.RMEM,
        )
        tiled_mma2 = sm90_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.K,
            cutlass.Float32,
            (1, 1, 1),
            (WG_ROWS, bT),
            warpgroup.OperandSource.RMEM,
        )
        xh_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR, (bV, bT, bK), Float16, KT
        )
        x2_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR, (P2_ROWS, bT, bK), BFloat16, S2
        )
        tma_x, mX_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mX,
            cute.slice_(x2_layout, (None, None, 0)),
            (bT, bK),
        )
        n_ub = self.max_tiles * bV * bT
        n_bits = self.max_tiles * bV // 32
        n_ids = self.max_cand_buf
        ring = self.ring_bytes

        # Sizes are expressions computed above: an `if` in the class body becomes a region and its
        # fields never reach the struct.
        @cute.struct
        class SharedStorage:
            mbar1: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            mbar2: cute.struct.MemRange[cutlass.Int64, S2 * 2]
            sW: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, ring], 1024]
            sXh: cute.struct.Align[
                cute.struct.MemRange[Float16, cute.cosize(xh_layout)], 1024
            ]
            sX2: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(x2_layout)], 1024
            ]
            sStage: cute.struct.Align[
                cute.struct.MemRange[BFloat16, bT * self.stage_row], 128
            ]
            sUB: cute.struct.Align[cute.struct.MemRange[cutlass.Int16, n_ub], 16]
            sHn: cute.struct.Align[cute.struct.MemRange[Float32, bT * HN_STRIDE], 16]
            sSx: cute.struct.Align[cute.struct.MemRange[Float32, bT], 16]
            sTau: cute.struct.Align[cute.struct.MemRange[Int32, bT], 16]
            sBits: cute.struct.Align[cute.struct.MemRange[Uint32, n_bits], 16]
            sIds: cute.struct.Align[cute.struct.MemRange[Int32, n_ids], 16]
            sMeta: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            mPl,
            mWb,
            tma_x,
            mX_tma,
            mXp,
            mSv,
            mE,
            mAccT,
            mK,
            mStop,
            mPart,
            mThr,
            mLB,
            mEdge,
            mDump,
            mTrace,
            tiled_mma1,
            tiled_mma2,
            xh_layout,
            x2_layout,
        ).launch(
            grid=[self.num_ctas, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.config.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mPl: cute.Tensor,
        mWb: cute.Tensor,
        tma_x: cute.CopyAtom,
        mX: cute.Tensor,
        mXp: cute.Tensor,
        mSv: cute.Tensor,
        mE: cute.Tensor,
        mAccT: cute.Tensor,
        mK: cute.Tensor,
        mStop: cute.Tensor,
        mPart: cute.Tensor,
        mThr: cute.Tensor,
        mLB: cute.Tensor,
        mEdge: cute.Tensor,
        mDump: cute.Tensor,
        mTrace: cute.Tensor,
        tiled_mma1: cute.TiledMma,
        tiled_mma2: cute.TiledMma,
        xh_layout: cute.ComposedLayout,
        x2_layout: cute.ComposedLayout,
    ):
        bV, bT, bK = self.block_v, self.block_t, BLOCK_K
        S1, S2, KT = self.stages, self.p2_stages, self.k_tiles
        G, NT = self.num_ctas, self.num_tiles
        NW, RPW = self.num_mma_warps, self.rows_per_warp
        MAXC = self.max_cand_buf
        cfg = self.config
        tidx, _, _ = cute.arch.thread_idx()
        bid_g, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        x2_bytes = cute.size_in_bytes(BFloat16, cute.slice_(x2_layout, (None, None, 0)))
        p1 = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar1.data_ptr(),
            num_stages=S1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, NW),
            tx_count=self.slot1,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        # gather 1: a stage is full after the producer's x arrival (with its bytes) and one
        # cp.async.mbarrier.arrive.noinc from each of warpgroup 1's 128 threads.
        p2 = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar2.data_ptr(),
            num_stages=S2,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 1 + (128 if cfg.gather == 1 else 0)
            ),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
            tx_count=x2_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sX2 = storage.sX2.get_tensor(x2_layout.outer, swizzle=x2_layout.inner)
        sXh = storage.sXh.get_tensor(xh_layout.outer, swizzle=xh_layout.inner)
        gX = cute.local_tile(mX, (bT, bK), (0, None))  # (bT, bK, KT)
        tXsX, tXgX = cpasync.tma_partition(
            tma_x,
            0,
            cute.make_layout(1),
            cute.group_modes(sX2, 0, 2),
            cute.group_modes(gX, 0, 2),
        )
        sE = Int32(storage.sW.data_ptr().toint())  # the ring (both phases)
        sXh_base = Int32(storage.sXh.data_ptr().toint())
        sUB_base = Int32(storage.sUB.data_ptr().toint())
        sHn = storage.sHn.get_tensor(cute.make_layout(bT * HN_STRIDE))
        sSx = storage.sSx.get_tensor(cute.make_layout(bT))
        sTau = storage.sTau.get_tensor(cute.make_layout(bT))
        sBits = storage.sBits.get_tensor(cute.make_layout(self.max_tiles * bV // 32))
        sIds = storage.sIds.get_tensor(cute.make_layout(self.max_cand_buf))
        sMeta = storage.sMeta.get_tensor(cute.make_layout(4))
        # This CTA's vocab tiles: tile0 + lt * tstride for lt < n_tiles.
        if const_expr(self.interleave):
            tile0 = bid_g
            tstride = Int32(G)
            n_tiles = (Int32(NT) - bid_g + Int32(G - 1)) // Int32(G)
        else:
            tile0 = bid_g * NT // G
            tstride = Int32(1)
            n_tiles = (bid_g + 1) * NT // G - tile0
        n_local = n_tiles * bV
        pipeline_init_wait(cluster_shape_mn=(1, 1))

        tracing = Int32(0)
        if const_expr(cfg.trace):  # noqa: SIM102
            if tidx == 0:
                tracing = Int32(1)
                mTrace[bid_g, 0, 0] = cute.arch.globaltimer()

        # ---------------------------------------------------------------- producer
        # Names in this branch are its own (pr_*): a name the MMA branch also binds, with another type, fails
        # the DSL's region join (TYPE_UNSTABLE_JOIN).
        if warp_idx == self.producer_warp:
            # Phase 1: the code does not depend on the previous kernel (no PDL wait).
            pr_state1 = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, S1
            )
            for pr_s in range(n_tiles * KT):
                pr_tile = tile0 + (pr_s // KT) * tstride
                pr_kt = pr_s % KT
                p1.producer_acquire(pr_state1)
                self._load_chunks8(
                    mPl,
                    sE + pr_state1.index * self.slot1,
                    p1.producer_get_barrier(pr_state1),
                    pr_tile,
                    pr_kt,
                )
                p1.producer_commit(pr_state1)
                pr_state1.advance()
            cute.arch.griddepcontrol_launch_dependents()
            p1.producer_tail(pr_state1)
            # Phase 2: the candidate list from the MMA warps.
            cute.arch.barrier(barrier_id=HAND_BAR, number_of_threads=self.threads)
            cute.arch.griddepcontrol_wait()  # x (phase-2 TMA) comes from the previous kernel
            pr_n2 = sMeta[0]
            if pr_n2 > Int32(0):
                cpasync.prefetch_descriptor(tma_x)
                pr_wb = Int64(mWb.iterator.toint())
                pr_state2 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, S2
                )
                for pr_p in range((pr_n2 + Int32(P2_ROWS - 1)) // Int32(P2_ROWS)):
                    pr_rows = pr_n2 - pr_p * Int32(P2_ROWS)
                    pr_rows = _select(pr_rows > Int32(P2_ROWS), Int32(P2_ROWS), pr_rows)
                    for pr_k in range(KT):
                        p2.producer_acquire(pr_state2)
                        pr_bar = p2.producer_get_barrier(pr_state2)
                        if const_expr(cfg.gather == 0):
                            pr_bar_i = Int32(pr_bar.toint())
                            if lane == 0:
                                # Before any copy of this stage is issued: the stage cannot complete early.
                                _expect_tx(pr_bar_i, pr_rows * Int32(BLOCK_K * 2))
                            cute.arch.sync_warp()
                            pr_dst = sE + pr_state2.index * self.slot2
                            for pr_j in cutlass.range_constexpr(P2_ROWS // 32):
                                pr_r = lane + Int32(32 * pr_j)
                                if pr_r < pr_rows:
                                    pr_lid = sIds[pr_p * Int32(P2_ROWS) + pr_r]
                                    pr_src = pr_wb + (
                                        Int64(self._grow(pr_lid, bid_g, tile0))
                                        * Int64(self.hidden)
                                        + Int64(pr_k * BLOCK_K)
                                    ) * Int64(2)
                                    _bulk_g2s(
                                        pr_dst + pr_r * Int32(GATHER_ROW),
                                        pr_src,
                                        pr_bar_i,
                                        Int32(BLOCK_K * 2),
                                    )
                        cute.copy(
                            tma_x,
                            tXgX[(None, pr_k)],
                            tXsX[(None, pr_state2.index)],
                            tma_bar_ptr=pr_bar,
                        )
                        p2.producer_commit(pr_state2)
                        pr_state2.advance()
                p2.producer_tail(pr_state2)

        # --------------------------------------------------------------- MMA warps
        if warp_idx < self.producer_warp:
            cute.arch.griddepcontrol_wait()
            num_rows = mK.shape[0]
            self._prologue(mXp, sXh_base, sHn, sSx, num_rows, warp_idx, lane)
            if const_expr(cfg.trace):  # noqa: SIM102
                if tracing != Int32(0):
                    mTrace[bid_g, 0, 1] = cute.arch.globaltimer()

            lists = cute.make_rmem_tensor((RPW,), Int32)
            thrs = cute.make_rmem_tensor((RPW,), Int32)
            gths = cute.make_rmem_tensor((RPW,), Int32)
            glds = cute.make_rmem_tensor((RPW,), Int32)
            pubs = cute.make_rmem_tensor((RPW,), Int32)
            ks = cute.make_rmem_tensor((RPW,), Int32)
            stops = cute.make_rmem_tensor((RPW,), Int32)
            hss = cute.make_rmem_tensor((RPW,), Int32)
            for r in cutlass.range_constexpr(RPW):
                row = warp_idx + NW * r
                lists[r] = Int32(INT32_MIN)
                thrs[r] = Int32(INT32_MIN)
                gths[r] = Int32(INT32_MIN)
                glds[r] = Int32(INT32_MIN)
                pubs[r] = Int32(ORD_NONE)
                ks[r] = Int32(1)
                stops[r] = Int32(-1)
                if row < num_rows:
                    ks[r] = mK[row]
                    if lane < MAX_STOP:
                        stops[r] = mStop[row, lane]
                # Excluded ids as local ids of this slice (-1 elsewhere): the folds compare local ids.
                st_loc, inside = self._local_stop(stops[r], bid_g, tile0, n_local)
                stops[r] = st_loc
                hss[r] = _select(
                    Uint32(cute.arch.vote_ballot_sync(inside != Int32(0))) != Uint32(0),
                    Int32(1),
                    Int32(0),
                )

            # Phase-1 fragments: x_hat resident (B by K stage), the code decoded into A registers.
            thr_mma = tiled_mma1.get_slice(tidx)
            tCrX = tiled_mma1.make_fragment_B(thr_mma.partition_B(sXh))
            tCcAcc = thr_mma.partition_C(cute.make_identity_tensor((bV, bT)))
            acc = cute.make_rmem_tensor(tCcAcc.shape, cutlass.Float32)
            tAc = thr_mma.partition_A(cute.make_identity_tensor((bV, bK)))
            buf0 = cute.make_rmem_tensor(tAc.shape, Float16)
            buf1 = cute.make_rmem_tensor(tAc.shape, Float16)
            num_kb = cute.size(tAc, mode=[2])
            r0 = (tidx % 128) // 32 * 16 + lane // 4
            tq = lane % 4
            my_chunk = sE + (tidx // 128) * CHUNK
            wrow0 = (tidx // 128) * WG_ROWS + r0
            ew0 = cute.make_rmem_tensor((BOUND_BLOCKS // 2,), Int32)
            ew1 = cute.make_rmem_tensor((BOUND_BLOCKS // 2,), Int32)
            sStage = cute.make_tensor(
                storage.sStage.data_ptr(),
                cute.make_layout((bV, bT), stride=(1, self.stage_row)),
            )
            tCsS = thr_mma.partition_C(sStage)
            sWords = cute.make_tensor(
                cute.recast_ptr(storage.sStage.data_ptr(), None, Int32),
                cute.make_layout(
                    (bT, self.stage_row // 2), stride=(self.stage_row // 2, 1)
                ),
            )
            tiled_mma1.set(warpgroup.Field.ACCUMULATE, True)
            gbase = Int32(0)  # the folds see local ids (stops too)

            read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, S1
            )
            release_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, S1
            )
            for lt in range(n_tiles):
                tile = tile0 + lt * tstride
                if const_expr(cfg.share_thr):
                    for r in cutlass.range_constexpr(RPW):
                        row = warp_idx + NW * r
                        if row < num_rows:
                            glds[r] = cute.arch.load(
                                mThr.iterator + row * THR_STRIDE,
                                Int32,
                                sem="relaxed",
                                scope="gpu",
                            )
                acc.fill(0.0)
                if const_expr(cfg.acc_fence):
                    _fence_acc(acc)
                # The bound tables and scales of this thread's two vocab rows (used after the mainloop).
                v0 = tile * bV + wrow0
                for b in cutlass.range_constexpr(BOUND_BLOCKS // 2):
                    ew0[b] = mE[v0, b]
                    ew1[b] = mE[v0 + 8, b]
                at0 = mAccT[v0]
                at1 = mAccT[v0 + 8]
                sv0 = mSv[v0]
                sv1 = mSv[v0 + 8]
                # Stage 0 into buf0, then pairs (buf1, buf0), then the last stage into buf1 (KT is even).
                p1.consumer_wait(read_state)
                self._decode8(my_chunk + read_state.index * self.slot1, buf0, r0, tq)
                if const_expr(cfg.a_fence):
                    _fence_frag(buf0)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(num_kb):
                    cute.gemm(
                        tiled_mma1,
                        acc,
                        buf0[(None, None, kb)],
                        tCrX[(None, None, kb, 0)],
                        acc,
                    )
                warpgroup.commit_group()
                read_state.advance()
                for ip in range(KT // 2 - 1):
                    kt_a = 2 * ip + 1
                    p1.consumer_wait(read_state)
                    self._decode8(
                        my_chunk + read_state.index * self.slot1, buf1, r0, tq
                    )
                    if const_expr(cfg.a_fence):
                        _fence_frag(buf1)
                    warpgroup.fence()
                    for kb in cutlass.range_constexpr(num_kb):
                        cute.gemm(
                            tiled_mma1,
                            acc,
                            buf1[(None, None, kb)],
                            tCrX[(None, None, kb, kt_a)],
                            acc,
                        )
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    p1.consumer_release(release_state)
                    release_state.advance()
                    read_state.advance()
                    p1.consumer_wait(read_state)
                    self._decode8(
                        my_chunk + read_state.index * self.slot1, buf0, r0, tq
                    )
                    if const_expr(cfg.a_fence):
                        _fence_frag(buf0)
                    warpgroup.fence()
                    for kb in cutlass.range_constexpr(num_kb):
                        cute.gemm(
                            tiled_mma1,
                            acc,
                            buf0[(None, None, kb)],
                            tCrX[(None, None, kb, kt_a + 1)],
                            acc,
                        )
                    warpgroup.commit_group()
                    warpgroup.wait_group(0)  # drained at the back edge (ptxas C7513)
                    p1.consumer_release(release_state)
                    release_state.advance()
                    read_state.advance()
                p1.consumer_wait(read_state)
                self._decode8(my_chunk + read_state.index * self.slot1, buf1, r0, tq)
                if const_expr(cfg.a_fence):
                    _fence_frag(buf1)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(num_kb):
                    cute.gemm(
                        tiled_mma1,
                        acc,
                        buf1[(None, None, kb)],
                        tCrX[(None, None, kb, KT - 1)],
                        acc,
                    )
                warpgroup.commit_group()
                warpgroup.wait_group(1)
                p1.consumer_release(release_state)
                release_state.advance()
                read_state.advance()
                warpgroup.wait_group(0)
                if const_expr(cfg.acc_fence):
                    _fence_acc(acc)
                p1.consumer_release(release_state)
                release_state.advance()

                # The bound: lower bounds to the staging (folded below), upper bounds kept (ord16).
                cute.arch.barrier(barrier_id=1, number_of_threads=self.num_mma_threads)
                ub_tile = sUB_base + lt * Int32(bV * bT * 2)
                for i in cutlass.range_constexpr(cute.size(acc)):
                    c = tCcAcc[i]
                    vl = c[0]
                    ml = c[1]
                    sel = (vl - wrow0) != Int32(0)
                    hb = ml * HN_STRIDE
                    sb = sHn[hb + BOUND_BLOCKS] * _select(sel, at1, at0)
                    for w in cutlass.range_constexpr(BOUND_BLOCKS // 2):
                        ew = _select(sel, ew1[w], ew0[w])
                        sb = sb + sHn[hb + 2 * w] * _bf_lo(ew)
                        sb = sb + sHn[hb + 2 * w + 1] * _bf_hi(ew)
                    z = acc[i] * _select(sel, sv1, sv0) * sSx[ml]
                    bnd = sb * Float32(1.0 + 2.0**-14)
                    az = cute.arch.fmax(z, Float32(0.0) - z)
                    bnd = bnd + (az + bnd) * Float32(2.0**-8)
                    tCsS[i] = BFloat16(_bf16_dir(z - bnd, 0))
                    ub_o = _ord16(_f2i(_bf16_dir(z + bnd, 1)), 1)
                    _sts_u16(ub_tile + (vl * Int32(bT) + ml) * Int32(2), ub_o)
                    if const_expr(cfg.dump):  # noqa: SIM102
                        if ml < num_rows:
                            mDump[ml, tile * bV + vl] = BFloat16(z)
                cute.arch.barrier(barrier_id=1, number_of_threads=self.num_mma_threads)

                lbase = lt * bV
                for r in cutlass.range_constexpr(RPW):
                    t = warp_idx + NW * r
                    if t < num_rows:
                        my, thr, gthr = self._fold_tile(
                            sWords,
                            t,
                            lists[r],
                            thrs[r],
                            gths[r],
                            glds[r],
                            ks[r],
                            stops[r],
                            hss[r],
                            gbase,
                            lane,
                            bV // 64,
                            0,
                            lbase,
                            Int32(0),
                            Int32(0),
                            Int32(1),
                            sIds,
                        )
                        lists[r] = my
                        thrs[r] = thr
                        gths[r] = gthr
                        if const_expr(cfg.share_thr):
                            pubs[r] = self._publish(
                                mThr, t, my, ks[r], pubs[r], glds[r], lane
                            )

            if const_expr(cfg.trace):  # noqa: SIM102
                if tracing != Int32(0):
                    mTrace[bid_g, 0, 2] = cute.arch.globaltimer()

            # ------------------------------------------------------------ tau, the scan
            if const_expr(cfg.edge):
                self._edge(
                    mLB,
                    mEdge,
                    mTrace,
                    tracing,
                    lists,
                    ks,
                    sTau,
                    sE,
                    num_rows,
                    bid_g,
                    tidx,
                    warp_idx,
                    lane,
                )
            else:
                for r in cutlass.range_constexpr(RPW):
                    t = warp_idx + NW * r
                    tau = Int32(UB_NONE)
                    if t < num_rows:
                        kth = cute.arch.shuffle_sync(lists[r], ks[r] - Int32(1))
                        g_o = cute.arch.load(
                            mThr.iterator + t * THR_STRIDE,
                            Int32,
                            sem="relaxed",
                            scope="gpu",
                        )
                        tau = _imax(kth >> Int32(16), g_o)
                    if lane == 0:
                        sTau[t] = tau
            cute.arch.barrier(barrier_id=1, number_of_threads=self.num_mma_threads)
            if const_expr(cfg.trace):  # noqa: SIM102
                if tracing != Int32(0):
                    mTrace[bid_g, 2, 3] = cute.arch.globaltimer()
            taus = cute.make_rmem_tensor((bT,), Int32)
            for m in cutlass.range_constexpr(bT):
                taus[m] = sTau[m]
            nwords = n_local // Int32(32)
            for q0 in range(0, nwords, NW):
                q = q0 + warp_idx
                if q < nwords:
                    v = q * Int32(32) + lane
                    u = _lds_v4(sUB_base + v * Int32(bT * 2))
                    hit = Int32(0)
                    for j in cutlass.range_constexpr(4):
                        lo = (u[j] << Int32(16)) >> Int32(16)
                        hi = u[j] >> Int32(16)
                        hit = hit | _select(lo >= taus[2 * j], Int32(1), Int32(0))
                        hit = hit | _select(hi >= taus[2 * j + 1], Int32(1), Int32(0))
                    if const_expr(cfg.force_full):
                        hit = Int32(1)
                    mask = Uint32(cute.arch.vote_ballot_sync(hit != Int32(0)))
                    if lane == 0:
                        sBits[q] = mask
            cute.arch.barrier(barrier_id=1, number_of_threads=self.num_mma_threads)
            if warp_idx == 0:
                b0 = Uint32(0)
                b1 = Uint32(0)
                if lane < nwords:
                    b0 = sBits[lane]
                if lane + Int32(32) < nwords:
                    b1 = sBits[lane + Int32(32)]
                c0 = Int32(cute.arch.popc(b0))
                c1 = Int32(cute.arch.popc(b1))
                s0 = _scan_incl(c0, lane)
                s1 = _scan_incl(c1, lane)
                tot0 = cute.arch.shuffle_sync(s0, Int32(31))
                total = tot0 + cute.arch.shuffle_sync(s1, Int32(31))
                self._emit_ids(sIds, b0, s0 - c0, c0, lane * Int32(32), MAXC)
                self._emit_ids(
                    sIds, b1, tot0 + s1 - c1, c1, (lane + Int32(32)) * Int32(32), MAXC
                )
                if lane == 0:
                    sMeta[0] = (
                        total  # <= n_local <= MAXC: the list holds the whole slice
                    )
                    sMeta[1] = Int32(0)
            # Generic-proxy writes of the ring (the edge's lists) before any async-proxy write of it.
            _fence_async_smem()
            # Hand the list to the producer (it also waits for the last phase-1 reads of the ring).
            cute.arch.barrier(barrier_id=HAND_BAR, number_of_threads=self.threads)
            n_c = sMeta[0]
            ovf = Int32(0)
            n2 = n_c
            passes = (n2 + Int32(P2_ROWS - 1)) // Int32(P2_ROWS)
            if const_expr(cfg.trace):  # noqa: SIM102
                if tracing != Int32(0):
                    mTrace[bid_g, 0, 3] = cute.arch.globaltimer()
                    mTrace[bid_g, 2, 0] = Int64(n_c)
                    mTrace[bid_g, 2, 1] = Int64(ovf)
                    mTrace[bid_g, 2, 2] = Int64(passes)

            # ---------------------------------------------------------- phase 2
            thr2 = tiled_mma2.get_slice(tidx % 128)
            tCrX2 = tiled_mma2.make_fragment_B(thr2.partition_B(sX2))
            tCc2 = thr2.partition_C(cute.make_identity_tensor((P2_ROWS, bT)))
            acc2 = cute.make_rmem_tensor(tCc2.shape, cutlass.Float32)
            tAc2 = thr2.partition_A(cute.make_identity_tensor((P2_ROWS, bK)))
            gb0 = cute.make_rmem_tensor(tAc2.shape, BFloat16)
            gb1 = cute.make_rmem_tensor(tAc2.shape, BFloat16)
            num_kb2 = cute.size(tAc2, mode=[2])
            sStage2 = cute.make_tensor(
                storage.sStage.data_ptr(),
                cute.make_layout((P2_ROWS, bT), stride=(1, self.stage_row)),
            )
            tCsS2 = thr2.partition_C(sStage2)
            tiled_mma2.set(warpgroup.Field.ACCUMULATE, True)
            lists2 = cute.make_rmem_tensor((RPW,), Int32)
            thrs2 = cute.make_rmem_tensor((RPW,), Int32)
            gths2 = cute.make_rmem_tensor((RPW,), Int32)
            for r in cutlass.range_constexpr(RPW):
                lists2[r] = Int32(INT32_MIN)
                thrs2[r] = Int32(INT32_MIN)
                gths2[r] = Int32(INT32_MIN)
            r2 = (tidx % 128) // 32 * 16 + lane // 4
            # Warpgroup 0 runs the wgmmas and stages the logits; both warpgroups fold. The pipeline states
            # live inside warpgroup 0's branch only; both branches meet the same two barriers per pass.
            if warp_idx < 4:
                rd2 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, S2
                )
                rl2 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, S2
                )
                for p in range(passes):
                    self._load_glds(mThr, glds, warp_idx, num_rows)
                    acc2.fill(0.0)
                    if const_expr(cfg.acc_fence):
                        _fence_acc(acc2)
                    p2.consumer_wait(rd2)
                    self._gather_frag(sE + rd2.index * self.slot2, gb0, r2, tq)
                    if const_expr(cfg.a_fence):
                        _fence_frag(gb0)
                    warpgroup.fence()
                    for kb in cutlass.range_constexpr(num_kb2):
                        cute.gemm(
                            tiled_mma2,
                            acc2,
                            gb0[(None, None, kb)],
                            tCrX2[(None, None, kb, rd2.index)],
                            acc2,
                        )
                    warpgroup.commit_group()
                    rd2.advance()
                    for _ in range(KT // 2 - 1):
                        p2.consumer_wait(rd2)
                        self._gather_frag(sE + rd2.index * self.slot2, gb1, r2, tq)
                        if const_expr(cfg.a_fence):
                            _fence_frag(gb1)
                        warpgroup.fence()
                        for kb in cutlass.range_constexpr(num_kb2):
                            cute.gemm(
                                tiled_mma2,
                                acc2,
                                gb1[(None, None, kb)],
                                tCrX2[(None, None, kb, rd2.index)],
                                acc2,
                            )
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        p2.consumer_release(rl2)
                        rl2.advance()
                        rd2.advance()
                        p2.consumer_wait(rd2)
                        self._gather_frag(sE + rd2.index * self.slot2, gb0, r2, tq)
                        if const_expr(cfg.a_fence):
                            _fence_frag(gb0)
                        warpgroup.fence()
                        for kb in cutlass.range_constexpr(num_kb2):
                            cute.gemm(
                                tiled_mma2,
                                acc2,
                                gb0[(None, None, kb)],
                                tCrX2[(None, None, kb, rd2.index)],
                                acc2,
                            )
                        warpgroup.commit_group()
                        warpgroup.wait_group(0)  # drained at the back edge (C7513)
                        p2.consumer_release(rl2)
                        rl2.advance()
                        rd2.advance()
                    p2.consumer_wait(rd2)
                    self._gather_frag(sE + rd2.index * self.slot2, gb1, r2, tq)
                    if const_expr(cfg.a_fence):
                        _fence_frag(gb1)
                    warpgroup.fence()
                    for kb in cutlass.range_constexpr(num_kb2):
                        cute.gemm(
                            tiled_mma2,
                            acc2,
                            gb1[(None, None, kb)],
                            tCrX2[(None, None, kb, rd2.index)],
                            acc2,
                        )
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    p2.consumer_release(rl2)
                    rl2.advance()
                    rd2.advance()
                    warpgroup.wait_group(0)
                    if const_expr(cfg.acc_fence):
                        _fence_acc(acc2)
                    p2.consumer_release(rl2)
                    rl2.advance()
                    # Every warp is done reading the previous pass's logits.
                    cute.arch.barrier(
                        barrier_id=1, number_of_threads=self.num_mma_threads
                    )
                    for i in cutlass.range_constexpr(cute.size(acc2)):
                        tCsS2[i] = BFloat16(acc2[i])
                    cute.arch.barrier(
                        barrier_id=1, number_of_threads=self.num_mma_threads
                    )
                    self._fold_pass(
                        sWords,
                        mThr,
                        lists2,
                        thrs2,
                        gths2,
                        glds,
                        pubs,
                        ks,
                        stops,
                        hss,
                        gbase,
                        lane,
                        warp_idx,
                        num_rows,
                        p * Int32(P2_ROWS),
                        n2,
                        ovf,
                        sIds,
                    )
            else:
                # gather 1: warpgroup 1 copies each pass's rows into the ring, 16 bytes per thread and copy
                # (thread t: row t // 8 + 16 i, bytes 16 (t % 8) of each 128-byte K stage), then arrives
                # on the stage's full barrier; the stage's empty barrier is warpgroup 0's release.
                g_t = tidx - Int32(128)
                g_r0 = g_t // Int32(8)
                g_c = g_t % Int32(8)
                g_stage = Int32(0)
                g_wb = Int64(mWb.iterator.toint())
                g_full = Int32(storage.mbar2.data_ptr().toint())
                g_src = cute.make_rmem_tensor((P2_ROWS // 16,), Int64)
                g_ok = cute.make_rmem_tensor((P2_ROWS // 16,), Int32)
                for p in range(passes):
                    if const_expr(cfg.gather == 1):
                        g_rows = n2 - p * Int32(P2_ROWS)
                        for i in cutlass.range_constexpr(P2_ROWS // 16):
                            g_row = g_r0 + Int32(16 * i)
                            g_ok[i] = _select(g_row < g_rows, Int32(1), Int32(0))
                            g_lid = sIds[
                                _select(
                                    g_row < g_rows, p * Int32(P2_ROWS) + g_row, Int32(0)
                                )
                            ]
                            g_src[i] = (
                                g_wb
                                + Int64(self._grow(g_lid, bid_g, tile0))
                                * Int64(self.hidden * 2)
                                + Int64(g_c * Int32(16))
                            )
                        for g_k in range(KT):
                            g_s = g_stage % Int32(S2)
                            # Producer phase: the first pass over the ring waits on parity 1 (free).
                            _mbar_wait(
                                g_full + Int32(8 * S2) + g_s * Int32(8),
                                ((g_stage // Int32(S2)) & Int32(1)) ^ Int32(1),
                            )
                            g_dst = (
                                sE
                                + g_s * Int32(self.slot2)
                                + g_r0 * Int32(GATHER_ROW)
                                + g_c * Int32(16)
                            )
                            for i in cutlass.range_constexpr(P2_ROWS // 16):
                                if g_ok[i] != Int32(0):
                                    _cp_async16(
                                        g_dst + Int32(16 * GATHER_ROW * i),
                                        g_src[i] + Int64(g_k * Int32(BLOCK_K * 2)),
                                    )
                            _cp_async_arrive_noinc(g_full + g_s * Int32(8))
                            g_stage = g_stage + Int32(1)
                    self._load_glds(mThr, glds, warp_idx, num_rows)
                    cute.arch.barrier(
                        barrier_id=1, number_of_threads=self.num_mma_threads
                    )
                    cute.arch.barrier(
                        barrier_id=1, number_of_threads=self.num_mma_threads
                    )
                    self._fold_pass(
                        sWords,
                        mThr,
                        lists2,
                        thrs2,
                        gths2,
                        glds,
                        pubs,
                        ks,
                        stops,
                        hss,
                        gbase,
                        lane,
                        warp_idx,
                        num_rows,
                        p * Int32(P2_ROWS),
                        n2,
                        ovf,
                        sIds,
                    )
            if const_expr(cfg.trace):  # noqa: SIM102
                if tracing != Int32(0):
                    mTrace[bid_g, 1, 0] = cute.arch.globaltimer()

            for r in cutlass.range_constexpr(RPW):
                row = warp_idx + NW * r
                if row < num_rows:
                    mPart[row, bid_g, lane] = lists2[r]
            if const_expr(cfg.trace):  # noqa: SIM102
                if tracing != Int32(0):
                    mTrace[bid_g, 1, 1] = cute.arch.globaltimer()
            if const_expr(cfg.trace):  # noqa: SIM102
                if tracing != Int32(0):
                    mTrace[bid_g, 1, 2] = cute.arch.globaltimer()

    # ------------------------------------------------------------------ pieces

    @cute.jit
    def _grow(self, lid: Int32, bid: Int32, tile0: Int32) -> Int32:
        """Vocab row of local id `lid` (as `lm_head_topk._vocab_id`)."""
        bV = self.block_v
        g = tile0 * Int32(bV) + lid
        if const_expr(self.interleave):
            g = ((lid // Int32(bV)) * Int32(self.num_ctas) + bid) * Int32(
                bV
            ) + lid % Int32(bV)
        return g

    @cute.jit
    def _local_stop(self, st: Int32, bid: Int32, tile0: Int32, n_local: Int32):
        """(local id of excluded vocab id `st` in this CTA's slice or -1, 1 if it is in the slice)."""
        bV, G = self.block_v, self.num_ctas
        pos = _select(st >= Int32(0), st, Int32(0))
        if const_expr(self.interleave):
            t = pos // Int32(bV)
            loc = (t // Int32(G)) * Int32(bV) + pos % Int32(bV)
            mine = (st >= Int32(0)) & (st < Int32(self.vocab)) & ((t % Int32(G)) == bid)
        else:
            loc = pos - tile0 * Int32(bV)
            mine = (st >= Int32(0)) & (loc >= Int32(0)) & (loc < n_local)
        return _select(mine, loc, Int32(-1)), _select(mine, Int32(1), Int32(0))

    @cute.jit
    def _edge(
        self,
        mLB: cute.Tensor,
        mEdge: cute.Tensor,
        mTrace: cute.Tensor,
        tracing: Int32,
        lists: cute.Tensor,
        ks: cute.Tensor,
        sTau: cute.Tensor,
        ring: Int32,
        num_rows,
        bid: Int32,
        tidx: Int32,
        warp_idx: Int32,
        lane: Int32,
    ):
        """The exact global threshold: sTau[m] = row m's k-th largest lower bound over all G CTAs
        (UB_NONE past the batch). All MMA threads call this after phase 1; the ring is free."""
        G, NW, RPW = self.num_ctas, self.num_mma_warps, self.rows_per_warp
        nthr = self.num_mma_threads
        NJ = -(-G // 32)
        row_bytes = G * LIST * 2
        lb = Int64(mLB.iterator.toint())
        ctr = Int64(mEdge.iterator.toint())
        # 1. This CTA's sorted top-32 lower bounds of each row (ord16; EDGE_NONE when empty).
        for r in cutlass.range_constexpr(RPW):
            t = warp_idx + NW * r
            if t < num_rows:
                _stg_u16(
                    lb + (Int64(t * G + bid) * Int64(LIST) + Int64(lane)) * Int64(2),
                    lists[r] >> Int32(16),
                )
        # 2. Arrive (release), then wait for all G arrivals of this call (acquire).
        _fence_acq_rel_gpu()
        cute.arch.barrier(barrier_id=1, number_of_threads=nthr)
        if tidx == 0:
            tk = _atom_add_u64(ctr, Int64(1))
            late = _wait_count_late(
                ctr, tk - tk % Int64(G), Int64(G), Int64(EDGE_LIMIT_NS)
            )
            if late != Int32(0):
                _trap()  # an arrival is missing: fail, never return other keys
            if const_expr(self.config.trace):  # noqa: SIM102
                if tracing != Int32(0):
                    mTrace[bid, 1, 3] = cute.arch.globaltimer()
        cute.arch.barrier(barrier_id=1, number_of_threads=nthr)
        _fence_acq_rel_gpu()
        # 3. The rows' G lists into the ring, [row][cta][32] ord16 (16-byte cp.async from L2).
        n16 = num_rows * Int32(row_bytes // 16)
        for i in range(tidx, n16, nthr):
            _cp_async16(ring + i * Int32(16), lb + Int64(i) * Int64(16))
        _cp_async_wait_all()
        cute.arch.barrier(barrier_id=1, number_of_threads=nthr)
        # 4. One warp per row: k extractions of the largest head over the G sorted lists. Lane l holds
        #    the heads of lists l + 32 j as keys ord16 << 8 | list (unique per list); a redux picks the
        #    largest, its owner advances that list.
        ptr = cute.make_rmem_tensor((NJ,), Int32)
        key = cute.make_rmem_tensor((NJ,), Int32)
        for r in cutlass.range_constexpr(RPW):
            t = warp_idx + NW * r
            tau = Int32(UB_NONE)
            if t < num_rows:
                rb = ring + t * Int32(row_bytes)
                for j in cutlass.range_constexpr(NJ):
                    q = lane + Int32(32 * j)
                    ptr[j] = Int32(0)
                    key[j] = Int32(EDGE_NONE * 256)
                    if q < Int32(G):
                        key[j] = (_lds_s16(rb + q * Int32(LIST * 2)) << Int32(8)) | q
                best = Int32(EDGE_NONE * 256)
                for _ in range(ks[r]):
                    m = key[0]
                    for j in cutlass.range_constexpr(1, NJ):
                        m = _imax(m, key[j])
                    best = _redux_max(m)
                    bq = best & Int32(255)
                    if lane == (bq & Int32(31)):
                        for j in cutlass.range_constexpr(NJ):
                            if (bq >> Int32(5)) == Int32(j):
                                nx = ptr[j] + Int32(1)
                                ptr[j] = nx
                                h = Int32(EDGE_NONE)
                                if nx < Int32(LIST):
                                    h = _lds_s16(
                                        rb + bq * Int32(LIST * 2) + nx * Int32(2)
                                    )
                                key[j] = (h << Int32(8)) | bq
                tau = best >> Int32(8)
            if lane == 0:
                sTau[t] = tau

    @cute.jit
    def _fold_tile(
        self,
        sWords: cute.Tensor,
        t: Int32,
        my: Int32,
        thr: Int32,
        gthr: Int32,
        g_o: Int32,
        k: Int32,
        stop: Int32,
        has_stop: Int32,
        gbase: Int32,
        lane: Int32,
        halves: cutlass.Constexpr[int],
        phase2: cutlass.Constexpr[int],
        lbase: Int32,
        pbase: Int32,
        count: Int32,
        ovf: Int32,
        sIds: cute.Tensor,
    ):
        """Fold row t's staged values into its list.

        Phase 1: `halves` 64-value groups of one tile; local id lbase + position.
        Phase 2: one 64-value pass; position pbase + j of the candidate list, the local id from sIds
        (or the position itself when ovf: the whole slice); positions at or past `count` fold nothing."""
        if const_expr(self.config.share_thr):
            gthr = _imax(
                gthr,
                _select(
                    g_o > Int32(ORD_NONE),
                    (g_o << Int32(16)) - Int32(1),
                    Int32(INT32_MIN),
                ),
            )
            thr = _imax(thr, gthr)
        need = Int32(1)
        if const_expr(self.config.prefilter):
            fm = Float32(-float("inf"))
            for h in cutlass.range_constexpr(halves):
                w = sWords[t, h * 32 + lane]
                fm = cute.arch.fmax(fm, cute.arch.fmax(_bf_lo(w), _bf_hi(w)))
            o_t = thr >> Int32(16)
            pas = _select(fm >= _ord16_value(o_t), Int32(1), Int32(0))
            vote = Uint32(cute.arch.vote_ballot_sync(pas != Int32(0)))
            need = _select(vote != Uint32(0), Int32(1), Int32(0))
            need = _select(o_t <= Int32(ORD_NEG_INF), Int32(1), need)
        events = Int32(0)
        if need != Int32(0):
            for h in cutlass.range_constexpr(halves):
                word = sWords[t, h * 32 + lane]
                for half in cutlass.range_constexpr(2):
                    j = h * 64 + 2 * lane + half
                    o = _ord16(word, half)
                    if const_expr(phase2):
                        pos = pbase + j
                        live = pos < count
                        idx = _select(live & (ovf == Int32(0)), pos, Int32(0))
                        lid = _select(ovf == Int32(0), sIds[idx], pos)
                        key = _select(
                            live,
                            (o << Int32(16)) | (Int32(0xFFFF) - lid),
                            Int32(INT32_MIN),
                        )
                    else:
                        key = (o << Int32(16)) | (Int32(0xFFFF) - (lbase + j))
                    my, thr, ev = _fold(
                        my,
                        thr,
                        gthr,
                        key,
                        k,
                        stop,
                        has_stop,
                        gbase,
                        lane,
                        self.config.batch_min,
                    )
                    events = events + ev
        return my, thr, gthr

    @cute.jit
    def _fold_pass(
        self,
        sWords: cute.Tensor,
        mThr: cute.Tensor,
        lists2: cute.Tensor,
        thrs2: cute.Tensor,
        gths2: cute.Tensor,
        glds: cute.Tensor,
        pubs: cute.Tensor,
        ks: cute.Tensor,
        stops: cute.Tensor,
        hss: cute.Tensor,
        gbase: Int32,
        lane: Int32,
        warp_idx: Int32,
        num_rows,
        pbase: Int32,
        count: Int32,
        ovf: Int32,
        sIds: cute.Tensor,
    ):
        """Phase 2: fold one staged pass of exact logits into this warp's rows' fresh lists."""
        NW = self.num_mma_warps
        for r in cutlass.range_constexpr(self.rows_per_warp):
            t = warp_idx + NW * r
            if t < num_rows:
                my, thr, gthr = self._fold_tile(
                    sWords,
                    t,
                    lists2[r],
                    thrs2[r],
                    gths2[r],
                    glds[r],
                    ks[r],
                    stops[r],
                    hss[r],
                    gbase,
                    lane,
                    1,
                    1,
                    Int32(0),
                    pbase,
                    count,
                    ovf,
                    sIds,
                )
                lists2[r] = my
                thrs2[r] = thr
                gths2[r] = gthr
                if const_expr(self.config.share_thr):
                    pubs[r] = self._publish(mThr, t, my, ks[r], pubs[r], glds[r], lane)

    @cute.jit
    def _load_glds(
        self, mThr: cute.Tensor, glds: cute.Tensor, warp_idx: Int32, num_rows
    ):
        """The rows' published thresholds (read before the pass; the wgmmas hide the latency)."""
        if const_expr(self.config.share_thr):
            NW = self.num_mma_warps
            for r in cutlass.range_constexpr(self.rows_per_warp):
                row = warp_idx + NW * r
                if row < num_rows:
                    glds[r] = cute.arch.load(
                        mThr.iterator + row * THR_STRIDE,
                        Int32,
                        sem="relaxed",
                        scope="gpu",
                    )

    @cute.jit
    def _publish(
        self,
        mThr: cute.Tensor,
        row: Int32,
        my: Int32,
        k: Int32,
        pub: Int32,
        g_o: Int32,
        lane: Int32,
    ) -> Int32:
        """Publish an improvement of the row's k-th value (a lower bound on the row's k-th logit)."""
        kth = cute.arch.shuffle_sync(my, k - Int32(1))
        o_k = kth >> Int32(16)
        known = _imax(pub, g_o)
        if lane == 0 and o_k > known:
            cute.arch.red(
                mThr.iterator + row * THR_STRIDE,
                o_k,
                op="max",
                dtype=Int32,
                sem="relaxed",
                scope="gpu",
            )
        return _imax(known, o_k)

    @cute.jit
    def _emit_ids(
        self,
        sIds: cute.Tensor,
        bits: Uint32,
        first: Int32,
        n: Int32,
        base: Int32,
        maxc: cutlass.Constexpr[int],
    ):
        """The set bits of one bitmap word as local ids from position `first` (dropped past maxc)."""
        mask = bits
        for j in range(n):
            b = _lowest_lane(mask)
            mask = mask & (mask - Uint32(1))
            pos = first + j
            if pos < Int32(maxc):
                sIds[pos] = base + b

    @cute.jit
    def _load_chunks8(
        self, mPl: cute.Tensor, dst: Int32, bar: cute.Pointer, tile: Int32, kt: Int32
    ):
        """The code chunks of vocab tile `tile` at K stage `kt` (one bulk copy of both groups)."""
        first = kt * self.num_groups + tile * self.config.row_wgs
        src = Int64(mPl.iterator.toint()) + Int64(first) * Int64(CHUNK)
        if cute.arch.lane_idx() == 0:
            _bulk_g2s(dst, src, Int32(bar.toint()), Int32(self.slot1))

    @cute.jit
    def _decode8(self, chunk: Int32, buf: cute.Tensor, r0: Int32, tq: Int32):
        """This thread's f16 A fragments of one stage from its chunk: per 16-byte record of a row,
        word j holds the codes of K 16 j + 2 tq + (0, 1, 8, 9). Code 1: cvt per pair. Code 2: prmt with
        sign replication, << 7, & 0xBF80BF80 per pair (the e4m3 value times 2^-8)."""
        words = cute.recast_tensor(buf, Int32)  # [4 * kb + (k8 * 2 + m8)]
        rec = chunk + r0 * Int32(64) + tq * Int32(16)
        for h in cutlass.range_constexpr(2):
            ps = _lds_v4(rec + h * 8 * 64)
            for j in cutlass.range_constexpr(4):
                if const_expr(self.config.code == 1):
                    words[4 * j + h] = _cvt_e4m3x2(ps[j], 0)
                    words[4 * j + 2 + h] = _cvt_e4m3x2(ps[j], 1)
                else:
                    words[4 * j + h] = (
                        _prmt(ps[j], Int32(0x9180)) << Int32(7)
                    ) & Int32(E4M3_MASK)
                    words[4 * j + 2 + h] = (
                        _prmt(ps[j], Int32(0xB3A2)) << Int32(7)
                    ) & Int32(E4M3_MASK)

    @cute.jit
    def _gather_frag(self, chunk: Int32, buf: cute.Tensor, r0: Int32, tq: Int32):
        """This thread's bf16 A fragments of one phase-2 stage (gathered rows, GATHER_ROW apart)."""
        words = cute.recast_tensor(buf, Int32)
        for m8 in cutlass.range_constexpr(2):
            a = chunk + (r0 + Int32(8 * m8)) * Int32(GATHER_ROW) + tq * Int32(4)
            for kb in cutlass.range_constexpr(4):
                for k8 in cutlass.range_constexpr(2):
                    words[4 * kb + 2 * k8 + m8] = _lds_u32(a + (16 * kb + 8 * k8) * 2)

    @cute.jit
    def _prologue(
        self,
        mXp: cute.Tensor,
        sXh_base: Int32,
        sHn: cute.Tensor,
        sSx: cute.Tensor,
        num_rows,
        warp_idx: Int32,
        lane: Int32,
    ):
        """x_hat into shared memory (128-byte swizzle: 16-byte unit c ^ (row & 7) of each 128-byte
        row), the block norms and the accumulation term per row, sx per row. Warp w: rows w + NW r;
        lane l: the 16-byte units l + 32 i (K 8 (l + 32 i) .. + 8) of the row."""
        bT, K, NW = self.block_t, self.hidden, self.num_mma_warps
        NU = K // 8 // 32  # 16-byte units per lane
        g = (K + 2) * 2.0**-22
        xb = Int64(mXp.iterator.toint())
        for r in cutlass.range_constexpr(self.rows_per_warp):
            m = warp_idx + NW * r
            vals = cute.make_rmem_tensor((NU * 4,), Int32)
            for i in cutlass.range_constexpr(NU * 4):
                vals[i] = Int32(0)
            if m < num_rows:
                for i in cutlass.range_constexpr(NU):
                    u = lane + 32 * i
                    q = _ldg_v4(xb + (Int64(m) * Int64(K) + Int64(u * 8)) * Int64(2))
                    for j in cutlass.range_constexpr(4):
                        vals[4 * i + j] = q[j]
            amax = Float32(0.0)
            for i in cutlass.range_constexpr(NU * 4):
                lo = _bf_lo(vals[i])
                hi = _bf_hi(vals[i])
                amax = cute.arch.fmax(
                    amax,
                    cute.arch.fmax(
                        cute.arch.fmax(lo, Float32(0.0) - lo),
                        cute.arch.fmax(hi, Float32(0.0) - hi),
                    ),
                )
            amax = _warp_max(amax)
            ex = ((_f2i(amax) >> Int32(23)) & Int32(0xFF)) - Int32(127)
            sh = _select(ex - Int32(14) > Int32(0), ex - Int32(14), Int32(0))
            sx = ((sh + Int32(127)) << Int32(23)).bitcast(Float32)
            inv = ((Int32(127) - sh) << Int32(23)).bitcast(Float32)
            dx2 = Float32(0.0)
            tot = Float32(0.0)
            for i in cutlass.range_constexpr(NU):
                u = lane + 32 * i
                ss = Float32(0.0)
                hw = cute.make_rmem_tensor((4,), Int32)
                for j in cutlass.range_constexpr(4):
                    lo = _bf_lo(vals[4 * i + j])
                    hi = _bf_hi(vals[4 * i + j])
                    ss = ss + lo * lo + hi * hi
                    h2 = _pack_f16x2(lo * inv, hi * inv)
                    hw[j] = h2
                    dlo = lo - _f16x2_lo(h2) * sx
                    dhi = hi - _f16x2_hi(h2) * sx
                    dx2 = dx2 + dlo * dlo + dhi * dhi
                kt = u // 8
                c8 = u % 8
                addr = (
                    sXh_base
                    + Int32(kt * bT * 128)
                    + m * Int32(128)
                    + ((Int32(c8) ^ (m & Int32(7))) << Int32(4))
                )
                _sts_v4(addr, hw[0], hw[1], hw[2], hw[3])
                # Unit u lies in K block u // 16 = 2 i + lane // 16.
                bs = _half_sum(ss)
                tot = tot + bs
                if lane % 16 == 0:
                    sHn[m * HN_STRIDE + 2 * i + lane // 16] = cute.math.sqrt(
                        bs
                    ) * Float32(1.0 + 2.0**-15)
            tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=16)
            dx2 = _warp_sum(dx2)
            if lane == 0:
                nx = cute.math.sqrt(tot) * Float32(1.0 + 2.0**-15)
                dxu = cute.math.sqrt(dx2) * Float32(1.0 + 2.0**-12)
                sHn[m * HN_STRIDE + BOUND_BLOCKS] = (
                    Float32(g) * (nx + dxu) + dxu
                ) * Float32(1.0 + 2.0**-15)
                sSx[m] = sx
        _fence_async_smem()
        cute.arch.barrier(barrier_id=1, number_of_threads=self.num_mma_threads)


# ------------------------------------------------------------------- host side


def pick_planes_config(num_rows: int, num_sms: int = 132, **kw) -> PlanesConfig:
    assert num_rows <= 8, num_rows  # block_t 8 only
    return PlanesConfig(block_t=8, num_ctas=num_sms, **kw)


_PL_COMPILED: dict = {}


def _planes_args(x, P, part, thr, workspace, dump_t, row_k, stop_ids):
    """The head's arguments (all but the stream)."""
    import torch

    i32 = torch.int32
    return [
        L._to_cute(P.chunks.view(-1)),
        L._to_cute(P.weight),
        L._to_cute(x, 16, 0),
        L._to_cute(x.view(i32), 16, 0),
        L._to_cute(P.sv),
        L._to_cute(P.e),
        L._to_cute(P.acct),
        L._to_cute(row_k, 4, 0),
        L._to_cute(stop_ids, 16, 0),
        L._to_cute(part, 16, 0),
        L._to_cute(thr, 4, 0),
        L._to_cute(workspace.lbs, 16),
        L._to_cute(workspace.edge, 8),
        L._to_cute(dump_t, 16, 0),
        L._to_cute(workspace.trace),
    ]


def planes_topk(x, P, row_k, stop_ids, config: PlanesConfig, workspace, dump=None):
    """Exact per-row top-k keys (as `lm_head_topk`) with the planes head and the bf16 head's merge.
    No host syncs."""
    m, hidden = x.shape
    vocab = P.vocab
    assert P.code == config.code, config
    assert m <= config.block_t and workspace.part.shape[1] == config.num_ctas
    assert workspace.lbs.shape[0] >= m and workspace.lbs.shape[1] == config.num_ctas
    if dump is not None and not config.dump:
        config = dataclasses.replace(config, dump=True)
    part = workspace.part[:m]
    thr = workspace.thr[:m]
    keys = workspace.keys[:m]
    tok = workspace.tok[:m]
    dump_t = dump if dump is not None else workspace.no_dump
    args = (
        *_planes_args(x, P, part, thr, workspace, dump_t, row_k, stop_ids),
        L._stream(),
    )
    key = (config, vocab, hidden, x.device.index)
    if key not in _PL_COMPILED:
        _PL_COMPILED[key] = cute.compile(Sm90PlanesHead(config, vocab, hidden), *args)
    _PL_COMPILED[key](*args)
    mcfg = L.HeadConfig(
        block_t=config.block_t, num_ctas=config.num_ctas, interleave=config.interleave
    )
    merge_args = (
        L._to_cute(part, 16, 0),
        L._to_cute(row_k, 4, 0),
        L._to_cute(keys, 16, 0),
        L._to_cute(tok, 8, 0),
        L._to_cute(thr, 4, 0),
        L._stream(),
    )
    L._compiled("merge", mcfg, vocab, hidden, merge_args, x.device.index)(*merge_args)
    return keys, tok


def trace_fields(trace) -> dict:
    """Per-CTA trace columns as lists (`TRACE_FIELDS`)."""
    t = trace.cpu()
    return {name: t[:, s, c].tolist() for name, s, c in TRACE_FIELDS}
