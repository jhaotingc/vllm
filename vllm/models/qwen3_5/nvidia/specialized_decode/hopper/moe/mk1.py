# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Qwen3.5/3.6 decode MoE block as one persistent CuTe DSL kernel on SM90 for
M <= 8 rows (mk1).

This kernel has a new FC2, no W2 L2 prefetch; in an earlier form of it
(the same front, tables, FC1 and combine) FC2 was a dependent chain per warp
(a synchronous W2 load a chunk, then each slot's row polled and quantized one
group at a time, in every one of the 128 unit CTAs). Here:

- Quantize (after this CTA's FC1 items): group q = (chunk, 128 intermediate
  columns) is quantized once, by CTA q % G: warp m polls slot m's 128 Lamport
  words, quantizes them with the per-(slot, 128) formula and stores the FP8
  codes and the scale in global memory; then the CTA publishes the group's
  flag (fence, then an atomic).
- W2 ring: once its FC1 items are done, a unit CTA reuses the FC1 ring's bytes
  as 8 KB W2 slots, two (or more) a warp: warp w's k-th chunk w + 8k goes to its
  slot k % n, refilled with chunk k + n when the chunk is done.
- FC2: warp w takes chunks w, w + 8, ...; it waits for the chunk's W2 slot and
  its four group flags, loads the slots' FP8 rows and scales (L2), and runs the
  mmas as before. Same bytes into the same arithmetic: y is unchanged, bitwise.

One launch per layer, one CTA per SM (G CTAs, every one resident), 8 warps. It
runs, in order, for every row of the step:

- Front (route.py's code, `norm`, `fse`, `shared_first`, `rank_all`, `g_whole`):
  CTA t < T forms s = x + residual in float32, writes the residual (bf16(s)),
  the Gemma RMSNorm h, the shared gate's sigmoid and h's FP8 codes with
  per-(token, 128) scales; it publishes them on a counter. CTAs < 128 compute
  experts 2c, 2c + 1 of the router GEMM over the whole K and publish them on a
  counter; warp t of every CTA ranks token t (top-8, ties to the lowest id,
  renormalized), so every CTA holds every token's ids and weights.
- Tables (every CTA, redundantly): chunk 0 is the shared expert (all T tokens,
  slot t * 9 + 8), then the distinct routed experts in id order, each with its
  slots in token order. The CTA stages every token's FP8 row and scales in
  shared memory.
- FC1: items (chunk, tile of 8 intermediate columns) in chunk-major order, item
  i on CTA i % G. Each item's 16 weight rows (8 gate, 8 up; 32 KiB) and their
  block scales stream through a 4-stage bulk-copy ring. `fc1_copy`:
  "contig" (default) issues 3 copies an item (the 8 gate rows, the 8 up rows,
  each 16 KiB and contiguous in w13, and the expert's 512 B of scales; rows
  2048 bytes apart, a 2-way bank conflict on the fragment loads); "rows"
  issues 18 (one a row, rows 2112 bytes apart with no conflict, and the two
  scale rows). One thread issues one bulk copy per ~115 ns at best
  (measured on H200), so "rows" is issue-bound (~2 us an item against
  ~0.95 us of HBM time); it stays as a probe of that issue rate. Both give
  the same bits. mma.sync m16n8k32 e4m3 with weight rows as M and the chunk's
  tokens as N; each 128-K block's four mmas take the weight and activation
  scales and the 16 block terms are added in K order; SiLU(gate) * up in
  float32 (IEEE exp and division) goes to the slot's row of the intermediate
  buffer as a Lamport word (sentinel 0xffffffff; NaN stored canonical).
  The shared expert's first tile is requested before griddepcontrol.wait.
- FC2 (CTA u < 128 owns output rows 16u .. 16u + 15): as above; each slot's
  partial is weighted by its routing weight.
- Combine: per token, the 9 slots' partials summed in float64 in slot order
  (the shared expert last), rounded to bf16 into y.
- The last CTA out resets the counters; each launch re-arms the other parity's
  intermediate buffer and group flags after its wait (the previous launch,
  which used them, has completed by then), so consecutive launches alternate
  `par`.

Numerics: route.py's front (bitwise to the engine's fused add-norm and its
quantizer with float32 scales below 32 rows) and the expert arithmetic
(vLLM's group quantizer, promotion order and SiLU; mma K order).

Test-only builds (`Mk1Config`, never served): `serialize` puts a grid barrier
after the rows, after the router GEMM, after FC1 and after the quantize phase,
so no reader of another CTA's rows, router partials, intermediate rows or FP8
rows can run ahead of its writer; `withhold` leaves CTA 0's rows unpublished,
so every CTA's bounded wait traps.

With trace (flags bit 1), thread 0 of each CTA stamps globaltimer: [entry, wait
passed, rows published, ranked, tables staged, first FC1 stage landed, FC1
done, FC2 done (warp 0), exit, items, chunks, FC2 chunks of warp 0]; then lane
0 of warp w stamps its FC2 done (field 12 + w, before the CTA barrier), and
thread 0 its quantize phase done (field 20).
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Float64, Int32, Int64, Uint8, Uint32

from vllm.models.common.ops.moe_tail_fusion.primitives import (
    to_cute,
    to_cute_dynamic_m,
)
from vllm.models.glm5next.nvidia.specialized_decode.cutedsl.host import (
    fake,
    resolve_kernel,
)
from vllm.models.glm5next.nvidia.specialized_decode.cutedsl.primitives import (
    add_rn,
    bits_float,
    copy_bulk,
    float_bits,
    load_words,
    mma,
    pack_fp8,
    pack_pair,
    store_words,
    wait,
)

from . import route as r2

HIDDEN = r2.HIDDEN
EXPERTS = r2.EXPERTS
TOP_K = r2.TOP_K
GROUP = r2.GROUP
INTER = 512
KS = TOP_K + 1  # slots a token (the shared expert last)
MAX_T = 8
SLOTS = MAX_T * KS  # 72
CHUNKS = TOP_K * MAX_T + 1  # 65
CSLOTS = MAX_T  # slots a chunk holds at most (one per token)
THREADS = 256
WARPS = 8
KB1 = HIDDEN // GROUP  # 16
KB2 = INTER // GROUP  # 4
TILE_COLS = 8
TILES = INTER // TILE_COLS  # 64 FC1 items a chunk
K_WARP = HIDDEN // WARPS  # 256
UP_STEPS = K_WARP // 64  # 4
DN_STEPS = INTER // 64  # 8
U_ROWS = 16
UNITS = HIDDEN // U_ROWS  # 128
SLICE = U_ROWS * INTER  # 8 KB of W2 a (chunk, unit)
RS1 = HIDDEN + 64  # "rows" FC1 stage row pitch: rows alternate banks 0 / 64
ST1 = ((U_ROWS * RS1 + 2 * 64) + 127) // 128 * 128  # "rows": rows + two scale rows
SC13 = 2 * INTER // GROUP * KB1 * 4  # one expert's w13 block scales, 512 B
ST1C = U_ROWS * HIDDEN + SC13  # "contig" stage, 33,280 B (a multiple of 128)
XRS = HIDDEN + 64  # staged token row pitch
QGROUPS = CHUNKS * KB2  # quantized groups (chunk, 128 intermediate columns)
W2ST = (SLICE + 16 + 127) // 128 * 128  # a W2 slot: 16 rows and their 4 scales
SENT = 0xFFFFFFFF
SYNC_BAR = r2.SYNC_EXIT + 1  # the test-only grid barrier's counter (`serialize`)
assert SYNC_BAR < r2.SYNC_WORDS
WAIT_LIMIT_NS = 100_000_000
TRACE_FIELDS = 21
TR_FC2_WARP = 12  # + w: warp w's FC2 done
TR_QUANT = 20  # the quantize phase done
SMEM_CAP = 227 * 1024


@dataclass(frozen=True)
class Mk1Config:
    stages: int = 4  # FC1 ring depth
    ue8m0: bool = False  # the routed/shared x quant's scales
    renormalize: bool = True
    pre_shared: bool = True  # request the shared expert's first tile before the wait
    # launch_dependents at "entry", after FC1's last copy ("fc1") or at "exit"
    trigger: str = "fc1"
    use_pdl: bool = True
    # "contig": 3 bulk copies an FC1 item; "rows": 18 (the issue-rate probe)
    fc1_copy: str = "contig"
    # Test-only builds, never served (the stage's tests):
    serialize: bool = False  # every cross-CTA hand-off behind a grid barrier
    withhold: bool = False  # CTA 0 never publishes its rows: every wait must trap

    def validate(self) -> None:
        assert 2 <= self.stages <= 5, self
        assert self.trigger in ("entry", "fc1", "exit"), self
        assert self.fc1_copy in ("contig", "rows"), self

    def route_config(self) -> r2.RouterConfig:
        return r2.RouterConfig(
            ntok=16, k_slice=256, token_tile=32, fse=True, shared_first=True, norm=True,
            ue8m0=self.ue8m0, renormalize=self.renormalize, rank_all=True, r_warps=8,
            g_whole=True, use_pdl=self.use_pdl, trigger_entry=False,
        )  # fmt: skip


@cute.jit
def _poll4(pointer):
    """Four Lamport words at `pointer` once none is the sentinel (trap after
    WAIT_LIMIT_NS: the writers are other CTAs of this grid)."""
    got = load_words(pointer, count=4, volatile=True)
    w0, w1, w2, w3 = got[0], got[1], got[2], got[3]
    pending = (
        (w0 == Uint32(SENT))
        | (w1 == Uint32(SENT))
        | (w2 == Uint32(SENT))
        | (w3 == Uint32(SENT))
    )
    if pending:
        since = r2._globaltimer()
        while pending:
            again = load_words(pointer, count=4, volatile=True)
            w0, w1, w2, w3 = again[0], again[1], again[2], again[3]
            pending = (
                (w0 == Uint32(SENT))
                | (w1 == Uint32(SENT))
                | (w2 == Uint32(SENT))
                | (w3 == Uint32(SENT))
            )
            if r2._globaltimer() - since > Int64(WAIT_LIMIT_NS):
                r2._trap()
    return w0, w1, w2, w3


@cute.jit
def _canon(value):
    """The bits of `value`, a NaN made canonical (never the sentinel)."""
    bits = Uint32(float_bits(value))
    if (bits & Uint32(0x7FFFFFFF)) > Uint32(0x7F800000):
        bits = Uint32(0x7FC00000)
    return bits


class Sm90MoEMk1(r2.Sm90MoERouter):
    """The MoE block megakernel for one `Mk1Config` (T <= 8)."""

    def __init__(self, config: Mk1Config, sms: int):
        config.validate()
        super().__init__(config.route_config(), MAX_T, sms)
        assert sms >= UNITS + 4 and self.g_ctas == EXPERTS // 2, sms
        self.mk = config
        self.d1 = config.stages
        # FC1 stage geometry as Python ints (no const_expr branch binds a name the
        # kernel reuses): row pitch, stage bytes, bytes a stage expects, and the
        # weight scales' offset in the stage = U_ROWS * rs + sc_tile * (tile // 16)
        # + sc_half * (0 gate, 1 up).
        self.contig = config.fc1_copy == "contig"
        self.rs = HIDDEN if self.contig else RS1
        self.st1 = ST1C if self.contig else ST1
        self.tx1 = U_ROWS * HIDDEN + (SC13 if self.contig else 2 * 64)
        self.sc_tile = 64 if self.contig else 0
        self.sc_half = 64 * (INTER // GROUP) if self.contig else 64
        # W2 slots a warp in the FC1 ring's bytes (warp w's slot j: w + 8 j)
        self.nw = self.d1 * self.st1 // W2ST // WARPS
        assert self.nw >= 1, (self.d1, self.st1)

    def smem_bytes(self) -> int:
        size = 0
        for nbytes, align in (
            (self.d1 * self.st1, 128),  # FC1 ring
            (8 * self.d1, 8),  # its full barriers
            (MAX_T * XRS, 128),  # staged FP8 rows
            (4 * MAX_T * KB1, 16),  # their scales
            (4 * KB1 * U_ROWS * CSLOTS, 16),  # FC1 block terms
            (4 * SLOTS, 16),  # s_ids
            (4 * SLOTS, 16),  # s_tw
            (4 * 3 * WARPS * 8, 16),  # route's sums
            (4 * CHUNKS, 16),  # eid_s
            (4 * CHUNKS, 16),  # valid_s
            (4 * CHUNKS * CSLOTS, 16),  # slots_s
            (4 * WARPS, 16),  # table scan
            (8 * WARPS * self.nw, 8),  # the W2 slots' full barriers
            (4 * SLOTS * U_ROWS, 16),  # weighted partials
        ):
            size = -(-size // align) * align + nbytes
        return size + 1024

    # ------------------------------------------------------------- front
    @cute.jit
    def _rank_mk(
        self, part, lg, ids, tw, s_ids, s_tw, sync, trace, T, t, cta, lane, flags
    ):
        """The rank_all top-8 rank, that also keeps token t's weights in this
        CTA's `s_tw`: every CTA computes them, token t's CTA stores them."""
        cfg = self.cfg
        if lane == 0:
            r2._wait_count(sync.iterator + r2.SYNC_GEMM, self.g_target)
        r2._sync_warp()
        base = part.iterator + t * EXPERTS + lane * 8
        vals = cute.make_rmem_tensor((8,), Float32)
        for h in cutlass.range_constexpr(2):
            w4 = load_words(
                base + 4 * h,
                count=4,
                word_type="f32",
                result_type=Float32,
                mutable=True,
            )
            for i in cutlass.range_constexpr(4):
                vals[4 * h + i] = w4[i]
        for i in cutlass.range_constexpr(8):
            vals[i] = r2._round_bf16(add_rn(Float32(0), vals[i]))
            if (flags & 1) != 0:  # noqa: SIM102
                if cta == t:
                    lg[t * r2.LOGIT_COLS + lane * 8 + i] = vals[i]
        top = vals[0]
        for i in cutlass.range_constexpr(1, 8):
            top = cute.arch.fmax(top, vals[i])
        for shift in cutlass.range_constexpr(5):
            top = cute.arch.fmax(
                top, cute.arch.shuffle_sync_bfly(top, offset=16 >> shift)
            )
        total = Float32(0)
        for i in cutlass.range_constexpr(8):
            vals[i] = cute.math.exp(vals[i] - top, fastmath=False)
            total = add_rn(total, vals[i])
        for shift in cutlass.range_constexpr(5):
            total = add_rn(
                total, cute.arch.shuffle_sync_bfly(total, offset=16 >> shift)
            )
        inv = r2.div_rn_nc(Float32(1), total)
        # Key = probability bits + 1, so a picked key (zeroed) never wins again.
        # The PTX ISA leaves a float32 NaN's bits unspecified, and 0xFFFFFFFF + 1
        # would wrap to 0 and pick id EXPERTS: a NaN token's keys are made
        # canonical (0x7FC00001, above every finite probability), so it still
        # picks 8 distinct ids (the lowest first) with NaN weights.
        keys = cute.make_rmem_tensor((8,), Uint32)
        for i in cutlass.range_constexpr(8):
            keys[i] = _canon(vals[i] * inv) + Uint32(1)
        sel = Float32(0)
        my_id = Int32(0)
        my_w = Float32(0)
        for k in cutlass.range_constexpr(TOP_K):
            lk = Uint32(0)
            li = Uint32(EXPERTS)
            for i in cutlass.range_constexpr(8):
                if keys[i] > lk:
                    lk = keys[i]
                    li = Uint32(lane * 8 + i)
            gk = r2._redux_max_u32(lk)
            cand = Uint32(0xFFFFFFFF)
            if lk == gk:
                cand = li
            gi = r2._redux_min_u32(cand)
            for i in cutlass.range_constexpr(8):
                if Uint32(lane * 8 + i) == gi:
                    keys[i] = Uint32(0)
            bv = bits_float(gk - Uint32(1))
            sel = add_rn(sel, bv)
            if lane == k:
                my_id = Int32(gi)
                my_w = bv
        scale = Float32(1)
        if cutlass.const_expr(cfg.renormalize):  # noqa: SIM102
            if sel > Float32(0):
                scale = r2.div_rn_nc(Float32(1), sel)
        row = t * KS
        if lane < TOP_K:
            s_ids[row + lane] = my_id
            s_tw[row + lane] = my_w * scale
            if cta == t:
                ids[row + lane] = my_id
                tw[row + lane] = my_w * scale
        if lane == TOP_K:
            s_ids[row + TOP_K] = Int32(EXPERTS)

    # ------------------------------------------------------------ tables
    @cute.jit
    def _tables(
        self, s_ids, s_tw, tw, eid_s, valid_s, slots_s, scan, T, tid, warp, lane
    ):
        """Chunk 0 the shared expert, then the distinct routed experts in id order;
        each chunk's slots in token order. Thread e looks for expert e."""
        e = tid
        cnt = Int32(0)
        kk = cute.make_rmem_tensor((MAX_T,), Int32)
        for t in cutlass.range_constexpr(MAX_T):
            kk[t] = Int32(KS)
            if t < T:
                for k in cutlass.range_constexpr(TOP_K):
                    if s_ids[t * KS + k] == e:
                        kk[t] = Int32(k)
                if kk[t] < KS:
                    cnt += 1
        has = cnt > 0
        mask = r2._ballot(has)
        below = r2._popc(mask & r2._lanemask_lt())
        if lane == 0:
            scan[warp] = Int32(r2._popc(mask))
        cute.arch.sync_threads()
        off = Int32(0)
        for w in cutlass.range_constexpr(WARPS):
            if w < warp:
                off += scan[w]
        c = 1 + off + Int32(below)
        m = Int32(0)
        if has:
            eid_s[c] = e
            valid_s[c] = cnt
            for t in cutlass.range_constexpr(MAX_T):
                if kk[t] < KS:
                    slots_s[c * CSLOTS + m] = t * KS + kk[t]
                    m += 1
        if tid == 0:
            eid_s[0] = Int32(EXPERTS)
            valid_s[0] = T
        if tid < T:
            slots_s[tid] = tid * KS + TOP_K
            sg = load_words(
                tw.iterator + tid * KS + TOP_K,
                count=1,
                word_type="f32",
                result_type=Float32,
                mutable=True,
            )
            s_tw[tid * KS + TOP_K] = sg[0]

    @cute.jit
    def _stage_x(self, xq, xs, xq_s, xs_s, T, tid):
        """Every token's FP8 row (pitch XRS) and scales into shared memory."""
        for p in cutlass.range_constexpr(MAX_T * HIDDEN // 16 // THREADS):
            idx = tid + p * THREADS
            row = idx // (HIDDEN // 16)
            col = idx % (HIDDEN // 16)
            if row < T:
                got = load_words(
                    xq.iterator + row * HIDDEN + col * 16, count=4, mutable=True
                )
                store_words(
                    xq_s + row * XRS + col * 16,
                    (got[0], got[1], got[2], got[3]),
                    shared=True,
                )
        if tid < T * KB1:
            xs_s[tid] = load_words(
                xs.iterator + tid,
                count=1,
                word_type="f32",
                result_type=Float32,
                mutable=True,
            )[0]

    # --------------------------------------------------------------- FC1
    @cute.jit
    def _issue_rows(self, wbase, sbase, dst, bar, tile):
        """(one thread) A tile's 16 weight rows (8 gate, 8 up) and their block
        scales, from one expert's w13 and scales: "contig" 3 copies (gate rows,
        up rows, all 8 scale rows), "rows" 18 (a row each, two scale rows)."""
        if cutlass.const_expr(self.contig):
            copy_bulk(dst, wbase + Int64(tile * TILE_COLS) * HIDDEN, bar, 8 * HIDDEN)
            copy_bulk(
                dst + 8 * HIDDEN,
                wbase + Int64(tile * TILE_COLS + INTER) * HIDDEN,
                bar,
                8 * HIDDEN,
            )
            copy_bulk(dst + U_ROWS * HIDDEN, sbase, bar, SC13)
        else:
            for r in cutlass.range_constexpr(U_ROWS):
                row = Int64(tile * TILE_COLS + (r % 8) + (r // 8) * INTER)
                copy_bulk(dst + r * RS1, wbase + row * HIDDEN, bar, HIDDEN)
            rb = tile // 16
            copy_bulk(dst + U_ROWS * RS1, sbase + rb * KB1, bar, 64)
            copy_bulk(
                dst + U_ROWS * RS1 + 64, sbase + (rb + INTER // GROUP) * KB1, bar, 64
            )

    @cute.jit
    def _issue_fc1(self, w13, s13, sh_w13, ss13, ring, full, n, i, e):
        """(one thread) Item i (chunk i // 64, tile i % 64) of expert e into ring
        stage n % stages (`_issue_rows`). Each branch calls the copies itself (no
        pointer is joined across the branch)."""
        slot = n % self.d1
        tile = i % TILES
        dst = ring + slot * self.st1
        bar = full + slot
        cute.arch.mbarrier_arrive_and_expect_tx(bar, self.tx1)
        if e == EXPERTS:
            self._issue_rows(sh_w13.iterator, ss13.iterator, dst, bar, tile)
        else:
            self._issue_rows(
                w13.iterator + Int64(e) * (2 * INTER * HIDDEN),
                s13.iterator + e * (2 * INTER // GROUP * KB1),
                dst,
                bar,
                tile,
            )

    @cute.jit
    def _fc1_item(
        self,
        ring,
        full,
        xq_s,
        xs_s,
        red1,
        eid_s,
        valid_s,
        slots_s,
        hb,
        n,
        i,
        warp,
        lane,
        tid,
    ):
        """Item i (ring stage n): SiLU(gate) * up of its 8 columns for the chunk's
        slots, stored as Lamport words of the intermediate rows."""
        g = lane // 4
        q = lane % 4
        slot = n % self.d1
        c = i // TILES
        tile = i % TILES
        valid = valid_s[c]
        stage = ring + slot * self.st1
        wait(full + slot, (n // self.d1) % 2, scope="cta")
        k0 = warp * K_WARP
        a = cute.make_rmem_tensor((2 * UP_STEPS * 4,), Uint32)
        for hh in cutlass.range_constexpr(2):
            for s in cutlass.range_constexpr(UP_STEPS):
                got = load_words(
                    stage + (g + 8 * hh) * self.rs + k0 + 64 * s + 16 * q,
                    count=4,
                    shared=True,
                )
                for j in cutlass.range_constexpr(4):
                    a[(hh * UP_STEPS + s) * 4 + j] = got[j]
        tok = slots_s[c * CSLOTS + cutlass.min(g, valid - 1)] // KS
        b = cute.make_rmem_tensor((UP_STEPS * 4,), Uint32)
        for s in cutlass.range_constexpr(UP_STEPS):
            got = load_words(
                xq_s + tok * XRS + k0 + 64 * s + 16 * q, count=4, shared=True
            )
            for j in cutlass.range_constexpr(4):
                b[s * 4 + j] = got[j]
        wsc = cute.make_rmem_tensor((4,), Float32)
        for hh in cutlass.range_constexpr(2):
            for j in cutlass.range_constexpr(2):
                wsc[2 * hh + j] = load_words(
                    stage + U_ROWS * self.rs + self.sc_tile * (tile // 16)
                    + self.sc_half * hh + 4 * (2 * warp + j),
                    count=1, shared=True, word_type="f32", result_type=Float32,
                )[0]  # fmt: skip
        xsc = cute.make_rmem_tensor((4,), Float32)
        for cc in cutlass.range_constexpr(2):
            tc = slots_s[c * CSLOTS + cutlass.min(2 * q + cc, valid - 1)] // KS
            for j in cutlass.range_constexpr(2):
                xsc[2 * cc + j] = xs_s[tc * KB1 + 2 * warp + j]
        for j in cutlass.range_constexpr(2):
            acc = (Float32(0.0),) * 4
            for s in cutlass.range_constexpr(2 * j, 2 * j + 2):
                for e2 in cutlass.range_constexpr(2):
                    acc = mma(
                        (
                            a[s * 4 + 2 * e2],
                            a[(UP_STEPS + s) * 4 + 2 * e2],
                            a[s * 4 + 2 * e2 + 1],
                            a[(UP_STEPS + s) * 4 + 2 * e2 + 1],
                        ),
                        (b[s * 4 + 2 * e2], b[s * 4 + 2 * e2 + 1]),
                        acc,
                        fp8=True,
                    )
            kb = 2 * warp + j
            for x in cutlass.range_constexpr(4):
                term = acc[x] * (wsc[2 * (x // 2) + j] * xsc[2 * (x % 2) + j])
                r = g + 8 * (x // 2)
                red1[(kb * U_ROWS + r) * CSLOTS + 2 * q + x % 2] = term
        cute.arch.sync_threads()
        if tid < TILE_COLS * CSLOTS:
            jc = tid // CSLOTS
            m = tid % CSLOTS
            if m < valid:
                gate = Float32(0.0)
                up = Float32(0.0)
                for kb in cutlass.range_constexpr(KB1):
                    gate = gate + red1[(kb * U_ROWS + jc) * CSLOTS + m]
                    up = up + red1[(kb * U_ROWS + 8 + jc) * CSLOTS + m]
                ex = cute.math.exp(-gate, fastmath=False)
                silu = r2.div_rn_nc(gate, Float32(1) + ex)
                sl = slots_s[c * CSLOTS + m]
                store_words(
                    hb + sl * INTER + tile * TILE_COLS + jc, (_canon(silu * up),)
                )
        cute.arch.sync_threads()

    # --------------------------------------------------------------- FC2
    @cute.jit
    def _quant_group(self, hb, h8p, hsg, hso, sl, j, lane):
        """(one warp) Slot sl's 128 intermediate columns of group j, polled until
        every word is written, quantized (per slot, 128 columns) for that
        group (vLLM's quantizer, float32 scale): the FP8 codes to h8p's row
        sl, the scale to hsg[hso + sl * 4 + j]."""
        got = _poll4(hb + sl * INTER + GROUP * j + 4 * lane)
        top = abs(bits_float(got[0]))
        for x in cutlass.range_constexpr(1, 4):
            top = cute.arch.fmax(top, abs(bits_float(got[x])))
        for shift in cutlass.range_constexpr(5):
            top = cute.arch.fmax(
                top, cute.arch.shuffle_sync_bfly(top, offset=1 << shift)
            )
        scale = r2._group_scale(top, False)
        rcp = r2.div_rn_nc(Float32(1), scale)
        code = pack_fp8(
            (
                bits_float(got[0]) * rcp,
                bits_float(got[1]) * rcp,
                bits_float(got[2]) * rcp,
                bits_float(got[3]) * rcp,
            )
        )
        store_words(h8p + sl * INTER + GROUP * j + 4 * lane, (code,))
        if lane == 0:
            hsg[hso + sl * KB2 + j] = scale

    @cute.jit
    def _issue_w2(self, w2, s2, sh_w2, ss2, dst, bar, e, unit):
        """(one thread) Expert e's 16 W2 rows of `unit` (8 KB) and their 4 block
        scales into a W2 slot. Each branch calls the copies itself."""
        rb = unit // (GROUP // U_ROWS)
        cute.arch.mbarrier_arrive_and_expect_tx(bar, SLICE + 4 * KB2)
        if e == EXPERTS:
            copy_bulk(dst, sh_w2.iterator + unit * SLICE, bar, SLICE)
            copy_bulk(dst + SLICE, ss2.iterator + rb * KB2, bar, 4 * KB2)
        else:
            copy_bulk(dst, w2.iterator + (Int64(e) * UNITS + unit) * SLICE, bar, SLICE)
            copy_bulk(
                dst + SLICE,
                s2.iterator + (e * (HIDDEN // GROUP) + rb) * KB2,
                bar,
                4 * KB2,
            )

    @cute.jit
    def _fc2_chunk(self, slot, h8p, hsg, hso, part_s, s_tw, valid_s, slots_s, c, lane):
        """(one warp) Chunk c's 16 W2 rows of this unit (W2 slot `slot`, landed)
        x its slots' FP8 rows (published): each slot's weighted partial into
        part_s, with the FC1 mma arithmetic."""
        g = lane // 4
        q = lane % 4
        valid = valid_s[c]
        a = cute.make_rmem_tensor((2 * DN_STEPS * 4,), Uint32)
        for hh in cutlass.range_constexpr(2):
            for s in cutlass.range_constexpr(DN_STEPS):
                got = load_words(
                    slot + (g + 8 * hh) * INTER + 64 * s + 16 * q, count=4, shared=True
                )
                for x in cutlass.range_constexpr(4):
                    a[(hh * DN_STEPS + s) * 4 + x] = got[x]
        ws4 = load_words(
            slot + SLICE, count=4, shared=True, word_type="f32", result_type=Float32
        )
        mg = cutlass.min(g, valid - 1)
        m0 = cutlass.min(2 * q, valid - 1)
        m1 = cutlass.min(2 * q + 1, valid - 1)
        s0 = slots_s[c * CSLOTS + m0]
        s1 = slots_s[c * CSLOTS + m1]
        row = h8p + slots_s[c * CSLOTS + mg] * INTER
        hs0 = load_words(
            hsg.iterator + hso + s0 * KB2,
            count=4,
            mutable=True,
            word_type="f32",
            result_type=Float32,
        )
        hs1 = load_words(
            hsg.iterator + hso + s1 * KB2,
            count=4,
            mutable=True,
            word_type="f32",
            result_type=Float32,
        )
        tot = cute.make_rmem_tensor((4,), Float32)
        tot.fill(0.0)
        for kb in cutlass.range_constexpr(KB2):
            acc = (Float32(0.0),) * 4
            for s in cutlass.range_constexpr(2 * kb, 2 * kb + 2):
                bw = load_words(row + 64 * s + 16 * q, count=4, mutable=True)
                for e2 in cutlass.range_constexpr(2):
                    acc = mma(
                        (
                            a[s * 4 + 2 * e2],
                            a[(DN_STEPS + s) * 4 + 2 * e2],
                            a[s * 4 + 2 * e2 + 1],
                            a[(DN_STEPS + s) * 4 + 2 * e2 + 1],
                        ),
                        (bw[2 * e2], bw[2 * e2 + 1]),
                        acc,
                        fp8=True,
                    )
            wsk = ws4[kb]
            tot[0] = tot[0] + acc[0] * (wsk * hs0[kb])
            tot[1] = tot[1] + acc[1] * (wsk * hs1[kb])
            tot[2] = tot[2] + acc[2] * (wsk * hs0[kb])
            tot[3] = tot[3] + acc[3] * (wsk * hs1[kb])
        if 2 * q < valid:
            part_s[s0 * U_ROWS + g] = tot[0] * s_tw[s0]
            part_s[s0 * U_ROWS + g + 8] = tot[2] * s_tw[s0]
        if 2 * q + 1 < valid:
            part_s[s1 * U_ROWS + g] = tot[1] * s_tw[s1]
            part_s[s1 * U_ROWS + g + 8] = tot[3] * s_tw[s1]
        r2._sync_warp()

    @cute.jit
    def _combine_pair(self, part_s, y, t, j, unit):
        """Token t's output rows 16 unit + 2j, + 1: the 9 partials in float64 in
        slot order, rounded to bf16 (float64 -> float32 -> bf16)."""
        a0 = Float64(0.0)
        a1 = Float64(0.0)
        for k in cutlass.range_constexpr(KS):
            a0 = a0 + Float64(part_s[(t * KS + k) * U_ROWS + 2 * j])
            a1 = a1 + Float64(part_s[(t * KS + k) * U_ROWS + 2 * j + 1])
        word = pack_pair(Float32(a0), Float32(a1), policy=None)
        store_words(y.iterator + t * HIDDEN + unit * U_ROWS + 2 * j, (word,))

    @cute.jit
    def _grid_bar(self, sync, target, tid):
        """Test-only (`serialize`): no thread of this CTA goes on until the
        barrier counter reaches `target` (the grid size times the barrier's
        number), so every CTA's writes before it are visible after it."""
        cute.arch.sync_threads()
        if tid == 0:
            r2._fence_gpu()
            r2._atom_add_acq_rel(sync.iterator + SYNC_BAR, 1)
            r2._wait_count(sync.iterator + SYNC_BAR, target)
        cute.arch.sync_threads()

    # ------------------------------------------------------------ kernel
    @cute.jit
    def __call__(
        self, x, res, gw, rw, sgr, xq, xs, ids, tw, sgw, hn, part, lg, sync,
        w13, s13, w2, s2, sh_w13, ss13, sh_w2, ss2, hbuf, h8g, hsg, qflag, y, trace,
        T: Int32, eps: Float32, flags: Int32, par: Int32, stream: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(
            x, res, gw, rw, sgr, xq, xs, ids, tw, sgw, hn, part, lg, sync,
            w13, s13, w2, s2, sh_w13, ss13, sh_w2, ss2, hbuf, h8g, hsg, qflag, y, trace,
            T, eps, flags, par,
        ).launch(
            grid=(self.grid, 1, 1),
            block=(THREADS, 1, 1),
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.mk.use_pdl,
            min_blocks_per_mp=1,
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self, x, res, gw, rw, sgr, xq, xs, ids, tw, sgw, hn, part, lg, sync,
        w13, s13, w2, s2, sh_w13, ss13, sh_w2, ss2, hbuf, h8g, hsg, qflag, y, trace,
        T: Int32, eps: Float32, flags: Int32, par: Int32,
    ):  # fmt: skip
        mk = self.mk
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        stamp = (flags & 2) != 0
        if stamp:  # noqa: SIM102
            if tid == 0:
                trace[cta, 0] = r2._globaltimer()
        if cutlass.const_expr(mk.trigger == "entry"):
            cute.arch.griddepcontrol_launch_dependents()

        smem = cutlass.memory.SmemAllocator()
        ring = smem.allocate_array(Uint8, self.d1 * self.st1, byte_alignment=128)
        full = smem.allocate_array(cutlass.Int64, self.d1, byte_alignment=8)
        xq_s = smem.allocate_array(Uint8, MAX_T * XRS, byte_alignment=128)
        xs_s = smem.allocate_tensor(Float32, cute.make_layout(MAX_T * KB1), 16)
        red1 = smem.allocate_tensor(
            Float32, cute.make_layout(KB1 * U_ROWS * CSLOTS), 16
        )
        s_ids = smem.allocate_tensor(Int32, cute.make_layout(SLOTS), 16)
        s_tw = smem.allocate_tensor(Float32, cute.make_layout(SLOTS), 16)
        red = smem.allocate_tensor(Float32, cute.make_layout(3 * WARPS * 8), 16)
        eid_s = smem.allocate_tensor(Int32, cute.make_layout(CHUNKS), 16)
        valid_s = smem.allocate_tensor(Int32, cute.make_layout(CHUNKS), 16)
        slots_s = smem.allocate_tensor(Int32, cute.make_layout(CHUNKS * CSLOTS), 16)
        scan = smem.allocate_tensor(Int32, cute.make_layout(WARPS), 16)
        full2 = smem.allocate_array(cutlass.Int64, WARPS * self.nw, byte_alignment=8)
        part_s = smem.allocate_tensor(Float32, cute.make_layout(SLOTS * U_ROWS), 16)
        if tid == 0:
            for k in cutlass.range_constexpr(self.d1):
                cute.arch.mbarrier_init(full + k, 1)
            for k in cutlass.range_constexpr(WARPS * self.nw):
                cute.arch.mbarrier_init(full2 + k, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        # Static operands before the wait: the router columns, R's (1 + w) and gate
        # row, and (CTAs that do not run R) the shared expert's first tile.
        wr = cute.make_rmem_tensor((16,), Float32)
        if cta < self.g_ctas:
            self._load_wr(rw, wr, cta, tid)
        gv = cute.make_rmem_tensor((self.cols,), Float32)
        sv = cute.make_rmem_tensor((self.cols,), Float32)
        if cta < T:
            self._statics(gw, sgr, gv, sv, warp % self.rw, lane)
        pre = Int32(0)
        if cutlass.const_expr(mk.pre_shared):  # noqa: SIM102
            if cta < TILES:  # noqa: SIM102
                if cta >= T:
                    if tid == 0:
                        self._issue_fc1(
                            w13,
                            s13,
                            sh_w13,
                            ss13,
                            ring,
                            full,
                            Int32(0),
                            cta,
                            Int32(EXPERTS),
                        )
                    pre = Int32(1)
        cute.arch.griddepcontrol_wait()
        if stamp:  # noqa: SIM102
            if tid == 0:
                trace[cta, 1] = r2._globaltimer()
        # Re-arm the other parity's intermediate rows and group flags (the previous
        # launch used them and has completed).
        other = hbuf.iterator + (1 - par) * (SLOTS * INTER)
        v4 = cta * THREADS + tid
        if v4 < SLOTS * INTER // 4:
            store_words(
                other + v4 * 4, (Uint32(SENT), Uint32(SENT), Uint32(SENT), Uint32(SENT))
            )
        if v4 < QGROUPS:
            r2._st_relaxed(qflag.iterator + (1 - par) * QGROUPS + v4, 0)
        hb = hbuf.iterator + par * (SLOTS * INTER)
        h8p = h8g.iterator + par * (SLOTS * INTER)
        hso = par * (SLOTS * KB2)
        qf = qflag.iterator + par * QGROUPS

        # R: token t = cta (r_warps 8), then the rows counter.
        if cta < T:
            self._rows(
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
                cta,
                cta < T,
                warp,
                lane,
                eps,
                flags,
            )
        cute.arch.sync_threads()
        if tid == 0:
            if cta < T:
                if cutlass.const_expr(self.mk.withhold):
                    if cta != 0:
                        r2._fence_gpu()
                        r2._atom_add_acq_rel(sync.iterator + r2.SYNC_ROWS, 1)
                else:
                    r2._fence_gpu()
                    r2._atom_add_acq_rel(sync.iterator + r2.SYNC_ROWS, 1)
            if stamp:
                trace[cta, 2] = r2._globaltimer()
            if cta < self.g_ctas:
                r2._wait_count(
                    sync.iterator + r2.SYNC_ROWS, cutlass.min(T, Int32(self.grid))
                )
        cute.arch.sync_threads()
        if cutlass.const_expr(mk.serialize):
            self._grid_bar(sync, Int32(self.grid), tid)
        if cta < self.g_ctas:
            self._g_whole(wr, hn, part, red, sync, T, cta, warp, lane, tid)
        if cutlass.const_expr(mk.serialize):
            self._grid_bar(sync, Int32(2 * self.grid), tid)
        if warp < T:
            self._rank_mk(
                part, lg, ids, tw, s_ids, s_tw, sync, trace, T, warp, cta, lane, flags
            )
        if stamp:  # noqa: SIM102
            if tid == 0:
                trace[cta, 3] = r2._globaltimer()
        cute.arch.sync_threads()

        self._tables(s_ids, s_tw, tw, eid_s, valid_s, slots_s, scan, T, tid, warp, lane)
        self._stage_x(xq, xs, xq_s, xs_s, T, tid)
        cute.arch.sync_threads()
        nch = Int32(1)
        for w in cutlass.range_constexpr(WARPS):
            nch += scan[w]
        if stamp:  # noqa: SIM102
            if tid == 0:
                trace[cta, 4] = r2._globaltimer()
        n_items = nch * TILES
        n1 = Int32(0)
        if cta < n_items:
            n1 = (n_items - cta + self.grid - 1) // self.grid
        if tid == 0:
            for n in cutlass.range(pre, cutlass.min(n1, Int32(self.d1)), 1, unroll=1):
                i = cta + n * self.grid
                self._issue_fc1(
                    w13, s13, sh_w13, ss13, ring, full, n, i, eid_s[i // TILES]
                )
        for n in cutlass.range(0, n1, 1, unroll=1):
            i = cta + n * self.grid
            if stamp:  # noqa: SIM102
                if n == 0:  # noqa: SIM102
                    if tid == 0:
                        wait(full, 0, scope="cta")
                        trace[cta, 5] = r2._globaltimer()
            self._fc1_item(
                ring,
                full,
                xq_s,
                xs_s,
                red1,
                eid_s,
                valid_s,
                slots_s,
                hb,
                n,
                i,
                warp,
                lane,
                tid,
            )
            if tid == 0:  # noqa: SIM102
                if n + self.d1 < n1:
                    i2 = cta + (n + self.d1) * self.grid
                    self._issue_fc1(
                        w13,
                        s13,
                        sh_w13,
                        ss13,
                        ring,
                        full,
                        n + self.d1,
                        i2,
                        eid_s[i2 // TILES],
                    )
        if stamp:  # noqa: SIM102
            if tid == 0:
                trace[cta, 6] = r2._globaltimer()
        if cutlass.const_expr(mk.serialize):
            self._grid_bar(sync, Int32(3 * self.grid), tid)
        if cutlass.const_expr(mk.trigger == "fc1"):
            cute.arch.griddepcontrol_launch_dependents()

        # W2 slots in the FC1 ring's bytes (its last item ended with a CTA barrier,
        # and every copy into it has been waited for): warp w's first chunks.
        if cta < UNITS:  # noqa: SIM102
            if lane == 0:
                for j0 in cutlass.range_constexpr(self.nw):
                    c0 = warp + j0 * WARPS
                    if c0 < nch:  # chunk c0 = warp + 8 j0 into slot c0
                        self._issue_w2(
                            w2,
                            s2,
                            sh_w2,
                            ss2,
                            ring + c0 * W2ST,
                            full2 + c0,
                            eid_s[c0],
                            cta,
                        )
        # Quantize: group gq = (chunk gq // 4, columns 128 (gq % 4)) on CTA gq % G.
        for gq in cutlass.range(cta, nch * KB2, self.grid, unroll=1):
            cq = gq // KB2
            if warp < valid_s[cq]:
                self._quant_group(
                    hb, h8p, hsg, hso, slots_s[cq * CSLOTS + warp], gq % KB2, lane
                )
            cute.arch.sync_threads()
            if tid == 0:
                r2._fence_gpu()
                r2._atom_add_acq_rel(qf + gq, 1)
        if stamp:  # noqa: SIM102
            if tid == 0:
                trace[cta, TR_QUANT] = r2._globaltimer()
        if cutlass.const_expr(mk.serialize):
            self._grid_bar(sync, Int32(4 * self.grid), tid)

        if cta < UNITS:
            for c in cutlass.range(warp, nch, WARPS, unroll=1):
                k = (c - warp) // WARPS
                sidx = warp + (k % self.nw) * WARPS
                wait(full2 + sidx, (k // self.nw) % 2, scope="cta")
                if lane < KB2:
                    r2._wait_count(qf + c * KB2 + lane, Int32(1))
                r2._sync_warp()
                self._fc2_chunk(
                    ring + sidx * W2ST,
                    h8p,
                    hsg,
                    hso,
                    part_s,
                    s_tw,
                    valid_s,
                    slots_s,
                    c,
                    lane,
                )
                cn = c + self.nw * WARPS
                if lane == 0:  # noqa: SIM102
                    if cn < nch:
                        self._issue_w2(
                            w2,
                            s2,
                            sh_w2,
                            ss2,
                            ring + sidx * W2ST,
                            full2 + sidx,
                            eid_s[cn],
                            cta,
                        )
            if stamp:
                if lane == 0:
                    trace[cta, TR_FC2_WARP + warp] = r2._globaltimer()
                if tid == 0:
                    trace[cta, 7] = r2._globaltimer()
            cute.arch.sync_threads()
            if tid < T * (U_ROWS // 2):
                self._combine_pair(
                    part_s, y, tid // (U_ROWS // 2), tid % (U_ROWS // 2), cta
                )
        if cutlass.const_expr(mk.trigger == "exit"):
            cute.arch.griddepcontrol_launch_dependents()
        if tid == 0:
            if stamp:
                trace[cta, 8] = r2._globaltimer()
                trace[cta, 9] = Int64(n1)
                trace[cta, 10] = Int64(nch)
                trace[cta, 11] = Int64((nch - warp + WARPS - 1) // WARPS)
            old = r2._atom_add_acq_rel(sync.iterator + r2.SYNC_EXIT, 1)
            if old == Uint32(self.grid - 1):
                for qq in cutlass.range_constexpr(r2.MAX_TILES):
                    r2._st_relaxed(sync.iterator + r2.SYNC_GEMM + qq, 0)
                r2._st_relaxed(sync.iterator + r2.SYNC_ROWS, 0)
                r2._st_relaxed(sync.iterator + r2.SYNC_RANK, 0)
                r2._st_relaxed(sync.iterator + r2.SYNC_EXIT, 0)
                if cutlass.const_expr(self.mk.serialize):
                    r2._st_relaxed(sync.iterator + SYNC_BAR, 0)


# ---------------------------------------------------------------------- host
_COMPILED: dict = {}
KERNEL_INFO: dict = {}


def compile_mk1(config: Mk1Config, device):
    device = torch.device(device)
    key = (config, device.index)
    if key in _COMPILED:
        return _COMPILED[key]
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    kernel = Sm90MoEMk1(config, sms)
    smem = kernel.smem_bytes()
    assert smem <= SMEM_CAP, (smem, SMEM_CAP)
    m = MAX_T
    u8, f32, i32, bf16 = torch.uint8, torch.float32, torch.int32, torch.bfloat16
    args = (
        fake((cute.sym_int32(), HIDDEN), dtype=bf16),  # x
        fake((cute.sym_int32(), HIDDEN), dtype=bf16),  # residual
        fake((HIDDEN,), dtype=f32),  # 1 + norm weight
        fake((EXPERTS, HIDDEN), dtype=bf16),  # router
        fake((HIDDEN,), dtype=bf16),  # shared gate
        fake((m, HIDDEN), dtype=u8),  # xq
        fake((m * KB1,), dtype=f32),  # xs
        fake((m * KS,), dtype=i32),  # ids
        fake((m * KS,), dtype=f32),  # tw
        fake((m,), dtype=f32),  # sgw (unused with fse)
        fake((m, HIDDEN), dtype=bf16),  # h (norm)
        fake((r2.NKS_MAX * m * EXPERTS,), dtype=f32),  # router partials
        fake((m * r2.LOGIT_COLS,), dtype=f32),  # logits (dump)
        fake((r2.SYNC_WORDS,), dtype=i32),
        fake((EXPERTS * 2 * INTER * HIDDEN,), dtype=u8),  # w13
        fake((EXPERTS * (2 * INTER // GROUP) * KB1,), dtype=f32),
        fake((EXPERTS * HIDDEN * INTER,), dtype=u8),  # w2
        fake((EXPERTS * (HIDDEN // GROUP) * KB2,), dtype=f32),
        fake((2 * INTER * HIDDEN,), dtype=u8),  # shared w13
        fake(((2 * INTER // GROUP) * KB1,), dtype=f32),
        fake((HIDDEN * INTER,), dtype=u8),  # shared w2
        fake(((HIDDEN // GROUP) * KB2,), dtype=f32),
        fake(
            (2 * SLOTS * INTER,), dtype=i32
        ),  # Lamport intermediate rows, two parities
        fake((2 * SLOTS * INTER,), dtype=u8),  # FP8 intermediate rows, two parities
        fake((2 * SLOTS * KB2,), dtype=f32),  # their scales
        fake((2 * QGROUPS,), dtype=i32),  # group flags, two parities
        fake((cute.sym_int32(), HIDDEN), dtype=bf16),  # y
        fake((sms, TRACE_FIELDS), dtype=torch.int64),
    )
    with torch.accelerator.device_index(device.index):
        compiled = cute.compile(
            kernel, *args, Int32(1), Float32(1e-6), Int32(0), Int32(0), cuda.CUstream(0)
        )
    info = {"launch_smem": smem, "grid": kernel.grid, "threads": THREADS}
    _, function = resolve_kernel(compiled, device.index)
    attribute = cuda.CUfunction_attribute
    for name in ("NUM_REGS", "LOCAL_SIZE_BYTES", "SHARED_SIZE_BYTES"):
        status, value = cuda.cuFuncGetAttribute(
            getattr(attribute, f"CU_FUNC_ATTRIBUTE_{name}"), function
        )
        info[name.lower()] = value if status == cuda.CUresult.CUDA_SUCCESS else None
    cuda.cuFuncSetAttribute(
        function, attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100
    )
    status, per_sm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        function, THREADS, smem
    )
    info["ctas_per_sm"] = per_sm if status == cuda.CUresult.CUDA_SUCCESS else None
    KERNEL_INFO[key] = info
    if info["ctas_per_sm"] is not None and info["ctas_per_sm"] < 1:
        raise RuntimeError(f"MoE mk1: no CTA fits an SM: {info}")
    _COMPILED[key] = compiled
    return compiled


class Mk1Workspace:
    """Shared by every layer (one launch at a time): route.py's scratch and
    outputs, the Lamport intermediate rows (both parities armed), the FP8 rows,
    their scales, the group flags (both parities clear) and the trace."""

    def __init__(self, device):
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.rws = r2.RouterWorkspace(MAX_T, device)
        self.outs = r2.RouterOutputs(MAX_T, device)
        self.hbuf = torch.full(
            (2 * SLOTS * INTER,), -1, dtype=torch.int32, device=device
        )
        self.h8g = torch.zeros(2 * SLOTS * INTER, dtype=torch.uint8, device=device)
        self.hsg = torch.zeros(2 * SLOTS * KB2, dtype=torch.float32, device=device)
        self.qflag = torch.zeros(2 * QGROUPS, dtype=torch.int32, device=device)
        self.trace = torch.zeros(sms, TRACE_FIELDS, dtype=torch.int64, device=device)

    def rearm(self):
        """Both parities back to the sentinel and clear flags (after a failed or
        aborted launch)."""
        self.hbuf.fill_(-1)
        self.qflag.zero_()
        self.rws.sync.zero_()


class MoEMk1:
    """One layer's MoE block as the mk1 launch: router, shared gate and norm
    weights (route.py's router conventions) and the expert weights of a
    fused-MoE layer (w13/w2 FP8 with float32 block scales)."""

    def __init__(
        self,
        block,
        norm_w,
        eps: float,
        ws: Mk1Workspace,
        config: Mk1Config | None = None,
    ):
        self.cfg = config or Mk1Config()
        self.ws = ws
        router_w = block.router_w.contiguous()
        assert router_w.shape == (EXPERTS, HIDDEN) and router_w.dtype == torch.bfloat16
        shared_gate, sh_w13, sh_w13_s, sh_w2, sh_w2_s = block.keep
        self.gw = 1.0 + norm_w.reshape(HIDDEN).float()
        self.eps = float(eps)
        weights = (
            block.w13,
            block.w13_s,
            block.w2,
            block.w2_s,
            sh_w13,
            sh_w13_s,
            sh_w2,
            sh_w2_s,
        )
        for t in weights:
            assert t.is_contiguous() and t.data_ptr() % 16 == 0, t.shape
        for t in weights[1::2]:
            assert t.dtype == torch.float32, t.dtype
        self._keep = (router_w, shared_gate.reshape(HIDDEN).contiguous()) + tuple(
            t.view(torch.uint8).reshape(-1) if t.element_size() == 1 else t.reshape(-1)
            for t in weights
        )
        o, rws = ws.outs, ws.rws
        self._head = tuple(to_cute(t) for t in (self.gw, self._keep[0], self._keep[1]))
        self._mid = tuple(
            to_cute(t)
            for t in (o.xq, o.xs, o.ids, o.tw, o.sgw, o.hn, rws.part, rws.lg, rws.sync)
        )
        self._w = tuple(to_cute(t) for t in self._keep[2:])
        self._tail = tuple(to_cute(t) for t in (ws.hbuf, ws.h8g, ws.hsg, ws.qflag))
        self._trace = to_cute(ws.trace)

    def __call__(
        self, x, residual, y, par: int, *, trace: bool = False, dump: bool = False
    ):
        """Run the MoE block: y <- MoE(x), x the attention output, and
        residual <- bf16(x + residual) in place. `par` alternates between
        consecutive launches."""
        T = x.shape[0]
        assert 1 <= T <= MAX_T, T
        assert (
            x.dtype == torch.bfloat16 and x.is_contiguous() and residual.is_contiguous()
        )
        assert y.shape == x.shape and y.is_contiguous()
        compiled = compile_mk1(self.cfg, x.device)
        stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        compiled(
            to_cute_dynamic_m(x, mode=0),
            to_cute_dynamic_m(residual, mode=0),
            *self._head,
            *self._mid,
            *self._w,
            *self._tail,
            to_cute_dynamic_m(y, mode=0),
            self._trace,
            Int32(T),
            Float32(self.eps),
            Int32(int(dump) | (int(trace) << 1)),
            Int32(par & 1),
            stream,
        )
        return y


__all__ = [
    "Mk1Config",
    "Mk1Workspace",
    "MoEMk1",
    "Sm90MoEMk1",
    "compile_mk1",
    "KERNEL_INFO",
]
