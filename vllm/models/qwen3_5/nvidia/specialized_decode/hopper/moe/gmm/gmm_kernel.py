# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grouped block-FP8 MoE GEMMs for SM90 at large M (CuTe DSL).

The routed-expert call of a large mixed step as two persistent kernels over
``moe_align_block_size(topk_ids, 128, E)``'s sorted rows:

* ``w13``: ``A2 = quant(silu(x @ w1^T) * (x @ w3^T))``. A 128-row block of
  sorted (token, slot) rows of one expert times 128 gate + the matching 128 up
  weight rows (one 128-wide group of the intermediate), K = hidden. The
  activation rows are gathered from the token-major ``a1q`` with ``cp.async``
  (zero-filled past the block's rows); the weight rows come by TMA. The
  epilogue does stock's SiLU-mul + per-128 group FP8 quant (bf16 rounding of
  the GEMM output, of SiLU and of the product, UE8M0 scales) in registers and
  writes ``A2`` and its scales in sorted-row order.
* ``w2``: ``C3[sid] = bf16((A2 @ w2^T) * topk_weight[sid])``. ``A2`` comes by
  TMA (sorted rows are contiguous), 128 rows x 256 weight rows per tile; the
  epilogue scatters rows to ``C3[token * topk + slot]`` as stock's
  ``MUL_ROUTED_WEIGHT`` GEMM does; ``moe_sum`` stays.

Each CTA is two consumer warpgroups (64 rows each, wgmma m64n128k32, two
128-column halves into one fp32 temp, promoted per 128-K block as
``total += acc * (w_scale * x_scale)``, the order stock's Triton kernel uses)
and one producer warpgroup (setmaxnreg 40/232). A warpgroup whose 64 rows are
all padding skips its MMAs. Tiles are (block, n-tile) with n innermost, a
static round robin over ``num_tokens_post_padded`` read on device (graph-safe).
"""

import re
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cuda.bindings.driver import CUstream
from cutlass import Float8E4M3FN, Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

BLOCK = 128  # quantization block: 128x128 weights, 1x128 activations
TILE_M = 128  # sorted rows per tile (the moe_align block size)
HALF = 128  # weight rows per half tile
MMA_K = 32
PRODUCER_REGS = 40
CONSUMER_REGS = 232
THREADS = 384  # 2 consumer warpgroups + 1 producer warpgroup
PRODUCER_WARP = 8
# epilogue == "wg": a fourth (epilogue) warpgroup; 2 x 128 x 216 + 2 x 128 x 40 = 65536 registers
WG_THREADS = 512
WG_CONSUMER_REGS = 216
EPI_REGS = 40
STG_ROW = 2 * 2 * HALF + 16  # staging row: 128 gate + 128 up bf16, padded to 528 B (conflict-free v4 rows)
TRACE_SLOTS = 18
TURN_BAR = 6  # named barriers TURN_BAR (consumer warpgroup 0's turn) and TURN_BAR + 1 (warpgroup 1's)
# fp32 bit patterns
_INV_FP8_MAX = "0f3B124925"  # fl32(1 / 448), stock's `1.0 / fp8_max`
_NEG_LOG2E = "0fBFB8AA3B"  # -fl32(log2(e)): stock's exp(-x) is ex2(-x * log2e)
_EPS = "0f2EDBE6FF"  # 1e-10, stock's eps


@dataclass(frozen=True)
class GmmConfig:
    """One compiled variant.

    mode: "w13" (gather A, fused SiLU-mul + quant) or "w2" (TMA A, weighted
        scatter to C3).
    stages: depth of the 128-K ring (48 KB a stage).
    trace: write a per-CTA record to the trace tensor (int64, TRACE_SLOTS a
        CTA): 0 start, 1 first full stage, 2 end (globaltimer ns, consumer
        thread 0); 3 tiles; 4 SM id; 5 the epilogue warpgroup's end ("wg");
        6, 7 clock64 at start and end (the in-kernel SM clock is
        (7 - 6) / (2 - 0)); consumer warpgroup 0's clocks summed over its
        tiles in 8 full-barrier wait, 9 MMA (issue to wait_group done),
        10 promotion, 11 epilogue; 12 the producer's empty-barrier wait
        clocks (TMA warp, lane 0), 13 the producer's end (globaltimer),
        14 the wait for the MMA turn ("turn"); gmm_dec w2: 15 the combine's
        clocks, 16 the epilogue's start through its first barrier (router
        weights, the previous unit's copy wait or the combine's arrivals);
        this kernel's w2 ``bulk`` epilogue: 16 its start through its first
        barrier (the wait for the previous tile's copies to have read the
        staging rows), 15 its first barrier through its second (weighting,
        shared stores, proxy fence; the rest of 11 issues the copies);
        gmm_dec w13 ``split``: 5 the 128-K blocks run in the stream-K region,
        15 the clocks of the cut units' part stores, arrivals and sums, 16 the
        cut units' parts run (3 counts units and parts, whole or cut);
        the compacted walk (``pp`` 2): 17 the list build's clocks (all
        threads, from the start stamps 0 and 6, which it precedes).
        The phase clocks come from ``%clock`` reads between the phases
        (ptxas may move work across them a little); a traced build is a
        separate compile, so compare its span with the untraced timing.
    proxy_fence: w13 only: the consumers issue ``fence.proxy.async`` after
        each full-barrier wait, ordering the producers' ``cp.async`` (generic
        proxy) writes before the ``wgmma`` (async proxy) reads.
    epilogue: w13 only. "fused" (SiLU-mul + quant in the consumers); "wg"
        (the consumers stage bf16 gate/up rows in shared memory and a fourth
        warpgroup does the SiLU-mul + quant while they run the next tile's
        mainloop; at most 3 stages); "bf16" stores the gate and up outputs as
        bf16 rows (R, N) in sorted order instead (a timing probe of the fused
        epilogue's cost: w2 then reads an unwritten A2). w2: "fused" (bf16x2
        stores straight from the fragments) or "bulk" (each consumer
        warpgroup stages its weighted bf16 rows in shared memory and 64 of its
        threads write them to C3 with one 512-byte bulk copy a row, while the
        warpgroup goes on to the next tile; at most 3 stages).
    promote: False accumulates every K block straight into the totals with no
        per-block scale (wrong numbers; a timing probe of the promotion's
        cost and of the MMA + pipeline ceiling).
    acc_mode: how each half's 128-K MMA chain starts (promote only).
        "fill" zero-fills the temp accumulator first. ptxas then sees
        fresh values, gives them new registers and hoists the next half's
        MMAs above the previous half's promotion: two accumulators plus the
        totals are live (about 256 fp32 registers) and the totals spill
        (measured: 1,224 STL in w13). "tie" skips the fill: the first k-step
        runs with the accumulate flag set to a runtime false, so the wgmma's
        tied in/out registers still hold the previous half's accumulator and
        ptxas must finish the promotion reads first (one accumulator, about
        192 live). "dep" zero-fills from the just-promoted totals
        (``acc[i] = t[i] - t[i]``, exact zero for finite totals), a data
        dependence that orders the fill after the promotion (fallback if
        "tie" does not build).
    turn: the two consumer warpgroups take turns issuing their MMAs (a
        token passed through two named barriers, CUTLASS's ordered-sequence
        idea at half-block rather than tile granularity). Without it both
        warpgroups wait on the same full barrier, issue and drain together,
        and promote while the tensor pipe idles; with it one warpgroup's
        drain and promotion run under the other's MMA batch.
    epi_pack: w13 only: the SiLU-mul works on neighbouring pairs, each bf16
        rounding one packed cvt, and both rows' pairs come before the scales
        (``_silu_mul2``). Bitwise equal to the scalar form; it breaks the
        dependent chain ptxas builds across elements when it pairs the scalar
        cvts itself (w13's SASS: element k's sigmoid packed with element
        k+1's gate).
    prefetch: the consumers load the next tile's expert id and sorted ids
        while the current tile runs (loop-carried registers), so a tile starts
        without the dependent sorted-id -> scale loads in front of its first
        MMA; w2 also loads the rows' router weights (and the bulk epilogue its
        row ids) at the tile start instead of at the epilogue.
    skip_pad: padding rows (sorted id >= numel; each block lists its valid
        rows first) skip epilogue work: a warp whose first row is padding
        skips its epilogue (w13 fused, w2 fused), a warpgroup without valid
        rows skips w2's bulk epilogue, and w13's packed epilogue stores only
        valid rows. Padding rows of A2 are then left unwritten; w2 reads them
        into padding rows only (wgmma rows are independent) and never stores
        them. For decode M (a few rows an expert).
    ntok: 0 for this module's 128-row tiles; 16, 32 or 64 for gmm_dec's
        swap-AB decode kernels (weights on the wgmma M operand, a chunk of
        ``ntok`` tokens of one expert on N; ``moe_align_block_size`` then
        aligns to ``ntok``). Their design is fixed (tie, SiLU-mul pairs,
        padding never stored); only ``stages``, ``trace``, ``pdl``,
        ``combine``, ``split`` and ``prefetch`` (w2: the epilogue's router
        weights and row ids loaded at the unit start) apply.
    pdl: gmm_dec only (``ntok``): launch both kernels as programmatic
        dependents (PDL) with ``griddepcontrol`` wait / trigger (gmm_dec's
        docstring); config_pair turns it on for the decode variants.
    combine: gmm_dec w2 only: the kernel also writes the combined output ``Y[t] = sum_k C3[t*topk + k]``
        (stock ``moe_sum``'s arithmetic: slot order, fp32, one bf16 rounding). Each C3 row's copy, once
        written, counts at (token, 256-column block) in a zeroed int32 counter (acq_rel, GPU scope); the
        token's last row resets the counter and its CTA sums the token's rows from L2 (gmm_dec
        ``_combine``). C3 is still written (the rows other CTAs read); ``routed_experts`` then skips
        ``moe_sum``.
    split: gmm_dec w13 only: stream-K over the last full wave and the remainder (gmm_dec's docstring): equal
        contiguous (unit, 128-K block) ranges a CTA; a unit cut between two CTAs is finished by the part that
        counts last on a zeroed int32 counter a unit, from the parts' fp32 totals in a workspace (``nctas`` x 2
        slots), summed in k order (deterministic; near-equal to the unsplit one). ``grouped_gemm`` holds the
        workspace and the counters (left zero by the call).
    qpipe: promotion under the MMAs (tie only, this module's tiles). Each half's 128 columns run as two
        m64n64 quarters through two 32-register temps: quarter q + 1 is issued before quarter q is waited
        (``wait_group(1)``) and promoted into its 32 elements of the half's totals, so the FFMAs run while the
        tensor pipe works on the next quarter; only a block's last quarter is promoted with nothing queued.
        Same registers as the one 64-register temp (totals 128 + temps 64), same tile, same smem (the quarter
        operands are 64-row views of each half's stage). The totals see the same FFMAs in the same order;
        bitwise to the halves only if the tensor core's per-element sum does not depend on N.
    mma: False is the feed probe ("nomma", a timing probe, output not written): the producer streams every
        tile's A and B stages as in the op; the consumers wait for each stage and release it with no MMA, no
        promotion and no epilogue. A tile's time is then the L2 / HBM -> shared-memory feed of this access
        pattern (the traced per-tile clocks).
    mcast: 2-CTA clusters share the weight (B) tile by TMA multicast ("mc"). A cluster takes the block pair
        (2q, 2q + 1) x one column group; CTA r of the cluster computes block 2q + r with this module's tile.
        When both blocks belong to one expert each CTA loads half of every B tile (64 of its 128 rows) and
        multicasts it to both, so the pair reads each weight tile from L2 once; a pair that straddles two
        experts (and the last block of an odd count, whose partner is a copy of it: both CTAs compute it and
        store the same bits) loads its own B unshared. The stage ring is cluster-wide: a stage is free once the
        consumers of both CTAs have released it. Grid: 2 x the device's active 2-CTA clusters. Same tiles,
        same MMAs, same order: bitwise to the unshared kernel.
    pp: a ping-pong kernel (not included): each consumer warpgroup takes tiles of its own (64 sorted rows x 256
        weight rows), alternating by walk position, so one warpgroup's MMAs run under the other's promotion and
        epilogue; padding-only 64-row halves take no stages. Ring of ``stages`` 40 KiB stages, acc_mode "tie";
        ``turn`` orders the warpgroups' mainloops (one tile's at a time). w2: bulk epilogue, at most 4 stages;
        w13: the producer warpgroup gathers A, the packed fused epilogue (valid rows only), at most 5 stages.
        1: static round robin over all halves (padding-only positions skipped in place); 2: compacted walk (the
        round robin over valid halves only, from a per-CTA position list built at kernel start). Bitwise to the
        bulk-epilogue twin.
    """

    mode: str = "w13"
    stages: int = 4
    trace: bool = False
    proxy_fence: bool = True
    epilogue: str = "fused"
    promote: bool = True
    acc_mode: str = "fill"
    turn: bool = False
    epi_pack: bool = False
    prefetch: bool = False
    skip_pad: bool = False
    ntok: int = 0
    pdl: bool = False
    combine: bool = False
    split: bool = False
    qpipe: bool = False
    mma: bool = True
    mcast: bool = False
    pp: int = 0

    def validate(self) -> None:
        assert self.mode in ("w13", "w2"), self
        assert self.ntok in (0, 16, 32, 64), self
        assert self.ntok or not self.pdl, self
        assert not self.combine or (self.ntok and self.mode == "w2"), self
        assert not self.split or (self.ntok and self.mode == "w13"), self
        assert 2 <= self.stages <= (6 if self.ntok else (5 if self.pp and self.mode == "w13" else 4)), self
        assert not self.ntok or (self.epilogue == "fused" and self.promote), self
        assert self.epilogue in ("fused", "bf16", "wg", "bulk"), self
        assert self.mode == "w13" or self.epilogue in ("fused", "bulk"), self
        assert self.mode == "w2" or self.epilogue != "bulk", self
        assert self.epilogue not in ("wg", "bulk") or self.stages <= 3 or self.pp, self
        assert self.acc_mode in ("fill", "tie", "dep"), self
        assert not self.qpipe or (not self.ntok and self.promote and self.acc_mode == "tie" and not self.turn), self
        assert self.mma or not (self.ntok or self.turn or self.qpipe or self.epilogue == "wg"), self
        assert not self.mcast or not (self.ntok or self.turn or self.qpipe or self.epilogue == "wg"), self
        assert not self.pp or (self.pp in (1, 2) and self.acc_mode == "tie" and self.promote and self.mma
                               and not (self.ntok or self.qpipe or self.mcast or self.skip_pad)
                               and ((self.mode == "w2" and self.epilogue == "bulk" and self.stages <= 4)
                                    or (self.mode == "w13" and self.epilogue == "fused" and self.epi_pack))), self

    @property
    def checkable(self) -> bool:
        """False for the timing probes, whose outputs are not the op's."""
        return self.epilogue in ("fused", "wg", "bulk") and self.promote and self.mma

    @property
    def threads(self) -> int:
        return WG_THREADS if self.epilogue == "wg" else THREADS


def config_pair(spec: str) -> tuple["GmmConfig", "GmmConfig"]:
    """``(w13, w2)`` configs from a variant name: ``s<stages>`` then any of
    ``nofence``, ``bf16epi``, ``epiwg``, ``w2bulk``, ``nopromo``, ``tie``,
    ``dep``, ``turn``, ``pk``, joined by "-" (e.g. "s4", "s3-nofence", "s3-epiwg",
    "s3-epiwg-w2bulk", "s4-nopromo-bf16epi", "s4-tie", "s4-tie-turn", "s4-tie-pk").
    ``w2bulk`` gives w2 the bulk-store epilogue at 3 stages; ``tie`` and
    ``dep`` set both kernels' ``acc_mode``; ``turn`` sets both kernels'
    ``turn``; ``pk`` sets w13's ``epi_pack``; ``pf`` sets both kernels' ``prefetch``; ``sp`` both kernels'
    ``skip_pad``; ``qp`` both kernels' ``qpipe`` (with ``tie``); ``pp[c][t][3]``: w2's ping-pong kernel (with
    ``tie`` and ``w2bulk``), ``c`` the compacted walk, ``t`` its warpgroups taking turns (w2's ``turn`` only), ``3``
    3 stages instead of 4 (``pp``, ``pp3``, ``ppt``, ``ppc``, ``ppct3``, ...); ``p13[c][t][3|4|5]`` the same for
    w13 (with ``tie`` and ``pk``; default 5 stages; ``t`` sets w13's ``turn`` only). ``d16``, ``d32``, ``d64``:
    gmm_dec's swap-AB decode kernels with that chunk (``GmmConfig.ntok``), launched with PDL; with them only
    ``s<stages>`` (default: the deepest ring that fits, per kernel), ``np`` (no PDL), ``cb`` (w2
    ``combine``), ``pf`` (w2 ``prefetch``) and ``sk`` (w13 ``split``) may follow, e.g. "d32", "d64-s4",
    "d32-np", "d32-cb", "d16-sk-cb-pf"."""
    toks = spec.split("-")
    if toks[0] in ("d16", "d32", "d64"):  # tokens after it: s<n>, np, cb, pf (w2 prefetch), sk (w13 split)
        from .gmm_dec import default_stages, smem_bytes, SMEM_LIMIT

        ntok = int(toks[0][1:])
        st = None
        pdl = True
        cb = False
        pf = False
        sk = False
        for tok in toks[1:]:
            if tok.startswith("s") and tok[1:].isdigit():
                st = int(tok[1:])
            elif tok == "np":
                pdl = False
            elif tok == "cb":
                cb = True
            elif tok == "pf":
                pf = True
            elif tok == "sk":
                sk = True
            else:
                raise ValueError(f"unknown decode variant token {tok!r} in {spec!r}")
        out = []
        for mode in ("w13", "w2"):
            s = default_stages(mode, ntok) if st is None else st
            assert smem_bytes(mode, ntok, s) <= SMEM_LIMIT, (spec, mode, s)
            out.append(GmmConfig(mode, stages=s, acc_mode="tie", epi_pack=mode == "w13", skip_pad=True, ntok=ntok,
                                 pdl=pdl, combine=cb and mode == "w2", prefetch=pf and mode == "w2",
                                 split=sk and mode == "w13"))
        return out[0], out[1]
    stages, fence, epi, promo, w2bulk, accm, turn, pk, pf, sp = 4, True, "fused", True, False, "fill", False, False, \
        False, False
    qp = False
    mma = True
    mc = False
    pp = 0  # w2 ping-pong ring depth (0: off)
    ppt = False
    ppmode = 0
    q13 = 0  # w13 ping-pong ring depth (0: off)
    q13t = False
    q13mode = 0
    for tok in toks:
        if tok.startswith("s") and tok[1:].isdigit():
            stages = int(tok[1:])
        elif tok == "nofence":
            fence = False
        elif tok == "bf16epi":
            epi = "bf16"
        elif tok == "epiwg":
            epi = "wg"
        elif tok == "w2bulk":
            w2bulk = True
        elif tok == "nopromo":
            promo = False
        elif tok in ("tie", "dep"):
            accm = tok
        elif tok == "turn":
            turn = True
        elif tok == "pk":
            pk = True
        elif tok == "pf":
            pf = True
        elif tok == "sp":
            sp = True
        elif tok == "qp":
            qp = True
        elif tok == "nomma":
            mma = False
        elif tok == "mc":
            mc = True
        elif re.fullmatch(r"pp(c?)(t?)(3?)", tok):
            mpp = re.fullmatch(r"pp(c?)(t?)(3?)", tok)
            pp = 3 if mpp.group(3) else 4
            ppt = bool(mpp.group(2))
            ppmode = 2 if mpp.group(1) else 1
        elif re.fullmatch(r"p13(c?)(t?)([345]?)", tok):
            mq = re.fullmatch(r"p13(c?)(t?)([345]?)", tok)
            q13 = int(mq.group(3) or 5)
            q13t = bool(mq.group(2))
            q13mode = 2 if mq.group(1) else 1
        else:
            raise ValueError(f"unknown variant token {tok!r} in {spec!r}")
    # a staging buffer caps a kernel at 3 stages; otherwise w2 keeps 4 when w13 needs 3 for its own
    w2_stages = 3 if w2bulk else (4 if epi == "wg" else stages)
    if pp:  # 40 KiB stages: the staging buffer leaves room for 4
        assert w2bulk and not turn, spec
        w2_stages = pp
    if q13:
        assert pk and accm == "tie" and epi == "fused" and not turn, spec
    return (GmmConfig("w13", stages=q13 or stages, proxy_fence=fence, epilogue=epi, promote=promo, acc_mode=accm,
                      turn=turn or q13t, epi_pack=pk, prefetch=pf, skip_pad=sp, qpipe=qp, mma=mma, mcast=mc,
                      pp=q13mode),
            GmmConfig("w2", stages=w2_stages, promote=promo, epilogue="bulk" if w2bulk else "fused",
                      acc_mode=accm, turn=turn or ppt, prefetch=pf, skip_pad=sp, qpipe=qp, mma=mma, mcast=mc,
                      pp=ppmode))


def _asm(result, code, constraints, operands, loc, ip, side_effects=True):
    return llvm.inline_asm(
        result,
        operands,
        code,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _v(x, ty, loc, ip):
    return ty(x).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _globaltimer(*, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), "mov.u64 $0, %globaltimer;", "=l", [], loc, ip))


@dsl_user_op
def _clock64(*, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), "mov.u64 $0, %clock64;", "=l", [], loc, ip))


@dsl_user_op
def _clock(*, loc=None, ip=None) -> Int32:
    """The low 32 bits of the SM clock: differences of two reads are exact
    modulo 2^32 (a phase lasts far less than 2^31 clocks)."""
    return Int32(_asm(T.i32(), "mov.u32 $0, %clock;", "=r", [], loc, ip))


@dsl_user_op
def _bar_sync(bar_id, *, loc=None, ip=None):
    """``bar.sync`` on a named barrier of the two consumer warpgroups (256 threads)."""
    _asm(None, "bar.sync $0, 256;", "r,~{memory}", [_v(bar_id, Int32, loc, ip)], loc, ip)


@dsl_user_op
def _bar_arrive(bar_id, *, loc=None, ip=None):
    """``bar.arrive`` (no wait) on a named barrier of the two consumer warpgroups."""
    _asm(None, "bar.arrive $0, 256;", "r,~{memory}", [_v(bar_id, Int32, loc, ip)], loc, ip)


@dsl_user_op
def _smid(*, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), "mov.u32 $0, %smid;", "=r", [], loc, ip))


@dsl_user_op
def _cp_async_16(smem_addr, gmem_addr, src_bytes, *, loc=None, ip=None):
    """16-byte global -> shared copy; bytes past ``src_bytes`` are zero-filled."""
    _asm(
        None,
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r,~{memory}",
        [
            _v(smem_addr, Int32, loc, ip),
            _v(gmem_addr, Int64, loc, ip),
            _v(src_bytes, Int32, loc, ip),
        ],
        loc,
        ip,
    )


@dsl_user_op
def _cp_async_arrive_noinc(mbar_ptr, *, loc=None, ip=None):
    """Arrive on the stage's full barrier once this thread's cp.asyncs land;
    counts as one of the barrier's expected arrivals."""
    _asm(
        None,
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "r,~{memory}",
        [_v(mbar_ptr.toint(loc=loc, ip=ip), Int32, loc, ip)],
        loc,
        ip,
    )


@dsl_user_op
def _cp_async_wait_all(*, loc=None, ip=None):
    _asm(None, "cp.async.wait_all;", "~{memory}", [], loc, ip)


@dsl_user_op
def _fence_proxy_async(*, loc=None, ip=None):
    _asm(None, "fence.proxy.async.shared::cta;", "~{memory}", [], loc, ip)


@dsl_user_op
def _bulk_s2g(gaddr, saddr, nbytes: int, *, loc=None, ip=None):
    """Shared -> global bulk copy (async proxy), tracked by this thread's bulk groups."""
    _asm(None, f"cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], {nbytes};", "l,r,~{memory}",
         [_v(gaddr, Int64, loc, ip), _v(saddr, Int32, loc, ip)], loc, ip)


@dsl_user_op
def _bulk_commit(*, loc=None, ip=None):
    _asm(None, "cp.async.bulk.commit_group;", "~{memory}", [], loc, ip)


@dsl_user_op
def _bulk_wait_read(*, loc=None, ip=None):
    _asm(None, "cp.async.bulk.wait_group.read 0;", "~{memory}", [], loc, ip)


@dsl_user_op
def _bulk_wait_all(*, loc=None, ip=None):
    _asm(None, "cp.async.bulk.wait_group 0;", "~{memory}", [], loc, ip)


@dsl_user_op
def _lds_v4(addr, *, loc=None, ip=None):
    """Four 32-bit words from shared memory (ordered after the barrier wait)."""
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
               "=r,=r,=r,=r,r,~{memory}", [_v(addr, Int32, loc, ip)], loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _sts_v4(addr, w, *, loc=None, ip=None):
    _asm(None, "st.shared.v4.b32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r,~{memory}",
         [_v(addr, Int32, loc, ip)] + [_v(x, Int32, loc, ip) for x in w], loc, ip)


@dsl_user_op
def _sts_bf16x2(addr, lo, hi, *, loc=None, ip=None):
    _asm(None, "{\n.reg .b32 q;\ncvt.rn.bf16x2.f32 q, $2, $1;\nst.shared.b32 [$0], q;\n}", "r,f,f,~{memory}",
         [_v(addr, Int32, loc, ip), _v(lo, Float32, loc, ip), _v(hi, Float32, loc, ip)], loc, ip)


@dsl_user_op
def _bf16x2(lo, hi, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f",
                      [_v(lo, Float32, loc, ip), _v(hi, Float32, loc, ip)], loc, ip, side_effects=False))


@dsl_user_op
def _bf16_lo(w, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), "{\n.reg .b32 t;\nshl.b32 t, $1, 16;\nmov.b32 $0, t;\n}", "=f,r",
                        [_v(w, Int32, loc, ip)], loc, ip, side_effects=False))


@dsl_user_op
def _bf16_hi(w, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), "{\n.reg .b32 t;\nand.b32 t, $1, -65536;\nmov.b32 $0, t;\n}", "=f,r",
                        [_v(w, Int32, loc, ip)], loc, ip, side_effects=False))


@dsl_user_op
def _e4m3x4(a, b, c, d, *, loc=None, ip=None) -> Int32:
    """Four values to e4m3 (RN, saturating), bytes a, b, c, d from the low end."""
    code = ("{\n.reg .b16 l, h;\ncvt.rn.satfinite.e4m3x2.f32 l, $2, $1;\n"
            "cvt.rn.satfinite.e4m3x2.f32 h, $4, $3;\nmov.b32 $0, {l, h};\n}")
    return Int32(_asm(T.i32(), code, "=r,f,f,f,f", [_v(x, Float32, loc, ip) for x in (a, b, c, d)], loc, ip,
                      side_effects=False))


@dsl_user_op
def _stg_v4(addr, w, *, loc=None, ip=None):
    _asm(None, "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r,~{memory}",
         [_v(addr, Int64, loc, ip)] + [_v(x, Int32, loc, ip) for x in w], loc, ip)


@dsl_user_op
def _silu_mul(g, u, *, loc=None, ip=None) -> Float32:
    """Stock's fused SiLU-mul on the bf16 GEMM output:
    ``bf16(bf16(gb / (1 + exp(-gb))) * bf16(u))`` with ``gb = bf16(g)``."""
    code = (
        "{\n.reg .f32 gb, ub, t, d;\n.reg .b16 h, z;\n.reg .b32 w;\n"
        "mov.b16 z, 0;\n"
        "cvt.rn.bf16.f32 h, $1;\nmov.b32 w, {z, h};\nmov.b32 gb, w;\n"
        "cvt.rn.bf16.f32 h, $2;\nmov.b32 w, {z, h};\nmov.b32 ub, w;\n"
        f"mul.f32 t, gb, {_NEG_LOG2E};\n"
        "ex2.approx.f32 t, t;\n"
        "add.f32 d, t, 0f3F800000;\n"
        "div.full.f32 t, gb, d;\n"
        "cvt.rn.bf16.f32 h, t;\nmov.b32 w, {z, h};\nmov.b32 t, w;\n"
        "mul.f32 t, t, ub;\n"
        "cvt.rn.bf16.f32 h, t;\nmov.b32 w, {z, h};\nmov.b32 $0, w;\n}"
    )
    return Float32(
        _asm(T.f32(), code, "=f,f,f", [_v(g, Float32, loc, ip), _v(u, Float32, loc, ip)],
             loc, ip, side_effects=False)
    )


# _silu_mul on two neighbouring elements, every bf16 rounding one packed cvt of the pair. ptxas pairs
# _silu_mul's scalar cvts itself, but across elements (element k's sigmoid with element k+1's gate:
# s4-tie w13's SASS), which chains the whole epilogue into one dependent sequence. Bitwise equal to
# _silu_mul: the packed cvt rounds each half as the scalar one does, and ex2.ftz differs only where
# the non-ftz result is below 2^-126, where 1 + t rounds to 1 either way.
_SILU2_BODY = (
    f"mul.f32 t0, g0, {_NEG_LOG2E};\nmul.f32 t1, g1, {_NEG_LOG2E};\n"
    "ex2.approx.ftz.f32 t0, t0;\nex2.approx.ftz.f32 t1, t1;\n"
    "add.f32 t0, t0, 0f3F800000;\nadd.f32 t1, t1, 0f3F800000;\n"
    "div.full.f32 t0, g0, t0;\ndiv.full.f32 t1, g1, t1;\n"
    "cvt.rn.bf16x2.f32 q, t1, t0;\n"
    "shl.b32 w, q, 16;\nmov.b32 t0, w;\nand.b32 w, q, -65536;\nmov.b32 t1, w;\n"
    "mul.f32 t0, t0, u0;\nmul.f32 t1, t1, u1;\n"
    "cvt.rn.bf16x2.f32 $0, t1, t0;\n}"
)
_SILU2_REGS = "{\n.reg .f32 g0, g1, u0, u1, t0, t1;\n.reg .b32 q, w;\n"


def _unpack_asm(src: str, lo: str, hi: str) -> str:
    return (f"shl.b32 w, {src}, 16;\nmov.b32 {lo}, w;\n"
            f"and.b32 w, {src}, -65536;\nmov.b32 {hi}, w;\n")


@dsl_user_op
def _silu_mul2(g0, g1, u0, u1, *, loc=None, ip=None) -> Int32:
    """``_silu_mul`` of (g0, u0) and (g1, u1) from fp32 GEMM outputs, as one bf16x2 word (element 0 low)."""
    code = (_SILU2_REGS
            + "cvt.rn.bf16x2.f32 q, $2, $1;\n" + _unpack_asm("q", "g0", "g1")
            + "cvt.rn.bf16x2.f32 q, $4, $3;\n" + _unpack_asm("q", "u0", "u1")
            + _SILU2_BODY)
    return Int32(_asm(T.i32(), code, "=r,f,f,f,f", [_v(x, Float32, loc, ip) for x in (g0, g1, u0, u1)],
                      loc, ip, side_effects=False))


@dsl_user_op
def _silu_mul2w(gw, uw, *, loc=None, ip=None) -> Int32:
    """``_silu_mul2`` on bf16x2 words (already rounded gate and up pairs)."""
    code = _SILU2_REGS + _unpack_asm("$1", "g0", "g1") + _unpack_asm("$2", "u0", "u1") + _SILU2_BODY
    return Int32(_asm(T.i32(), code, "=r,r,r", [_v(gw, Int32, loc, ip), _v(uw, Int32, loc, ip)],
                      loc, ip, side_effects=False))


@dsl_user_op
def _absmax(a, v, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), "{\n.reg .f32 t;\nabs.f32 t, $2;\nmax.f32 $0, $1, t;\n}", "=f,f,f",
             [_v(a, Float32, loc, ip), _v(v, Float32, loc, ip)], loc, ip, side_effects=False)
    )


@dsl_user_op
def _ue8m0(amax, *, loc=None, ip=None) -> Float32:
    """``exp2(ceil(log2(max(amax, eps) * (1 / 448))))`` as stock computes it."""
    code = (
        "{\n.reg .f32 t;\n"
        f"max.f32 t, $1, {_EPS};\n"
        f"mul.f32 t, t, {_INV_FP8_MAX};\n"
        "lg2.approx.f32 t, t;\n"
        "cvt.rpi.f32.f32 t, t;\n"
        "ex2.approx.f32 $0, t;\n}"
    )
    return Float32(_asm(T.f32(), code, "=f,f", [_v(amax, Float32, loc, ip)], loc, ip,
                        side_effects=False))


@dsl_user_op
def _rcp_pow2(s, *, loc=None, ip=None) -> Float32:
    """1/s, exact for the power-of-two scales (``y * (1/s) == y / s``)."""
    return Float32(_asm(T.f32(), "div.rn.f32 $0, 0f3F800000, $1;", "=f,f", [_v(s, Float32, loc, ip)],
                        loc, ip, side_effects=False))


@dsl_user_op
def _st_e4m3x2(addr, lo, hi, *, loc=None, ip=None):
    """Two values to e4m3 (RN, saturating as stock's clamp + cast), one 2-byte store."""
    _asm(
        None,
        "{\n.reg .b16 q;\ncvt.rn.satfinite.e4m3x2.f32 q, $2, $1;\nst.global.b16 [$0], q;\n}",
        "l,f,f,~{memory}",
        [_v(addr, Int64, loc, ip), _v(lo, Float32, loc, ip), _v(hi, Float32, loc, ip)],
        loc,
        ip,
    )


@dsl_user_op
def _st_bf16x2(addr, lo, hi, *, loc=None, ip=None):
    _asm(
        None,
        "{\n.reg .b32 q;\ncvt.rn.bf16x2.f32 q, $2, $1;\nst.global.b32 [$0], q;\n}",
        "l,f,f,~{memory}",
        [_v(addr, Int64, loc, ip), _v(lo, Float32, loc, ip), _v(hi, Float32, loc, ip)],
        loc,
        ip,
    )


@dsl_user_op
def _st_f32(addr, v, *, loc=None, ip=None):
    _asm(None, "st.global.f32 [$0], $1;", "l,f,~{memory}",
         [_v(addr, Int64, loc, ip), _v(v, Float32, loc, ip)], loc, ip)


@dsl_user_op
def _st_u64(addr, v, *, loc=None, ip=None):
    _asm(None, "st.global.u64 [$0], $1;", "l,l,~{memory}",
         [_v(addr, Int64, loc, ip), _v(v, Int64, loc, ip)], loc, ip)


def _set_regs(count: int, increase: bool):
    name = "setmaxregister_increase" if increase else "setmaxregister_decrease"
    if hasattr(cute.arch, name):
        getattr(cute.arch, name)(count)
    elif increase:
        cute.arch.warpgroup_reg_alloc(count)
    else:
        cute.arch.warpgroup_reg_dealloc(count)


def _issue_half(tiled_mma, acc, tCrA, tCrB, stage, acc_mode="fill", mma0=None, src=None):
    """One 128-K block of one 128-column half into ``acc`` (overwritten).
    ``acc_mode`` (``GmmConfig``): "fill" zeroes ``acc`` and accumulates from
    the first k-step; "tie" runs the first k-step on ``mma0``, whose
    accumulate flag is a runtime false set once outside the tile loop (a
    ``set()`` inside the loop's dynamic regions would chain the atom value
    across regions), so ``acc``'s registers are tied to the last chain;
    "dep" zeroes ``acc`` as ``src[i] - src[i]`` (``src``: the totals just
    promoted).

    A plain Python helper (not ``@cute.jit``): the DSL never preprocesses its
    body, so its loops are plain ``range`` (unrolled at trace time) and its
    branches plain ``if`` on Python values; ``cutlass.range_constexpr`` here
    raises "range_constexpr should be preprocessed" at trace time."""
    if acc_mode == "fill":
        acc.fill(0.0)
    elif acc_mode == "dep":
        for i in range(cute.size(acc)):
            acc[i] = src[i] - src[i]
    warpgroup.fence()
    for kk in range(BLOCK // MMA_K):
        mma = mma0 if (acc_mode == "tie" and kk == 0) else tiled_mma
        cute.gemm(mma, acc, tCrA[(None, None, kk, stage)], tCrB[(None, None, kk, stage)], acc)
    warpgroup.commit_group()


@dsl_user_op
def _ffma_pinned(a, b, c, *, loc=None, ip=None) -> Float32:
    """``a * b + c`` (one rounding) as an ordered asm statement: the read of
    the accumulator ``a`` cannot be scheduled above the preceding
    ``wgmma.wait_group`` (the hazard CUTLASS's ``warpgroup_fence_operand``
    guards against)."""
    return Float32(
        _asm(T.f32(), "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f",
             [_v(a, Float32, loc, ip), _v(b, Float32, loc, ip), _v(c, Float32, loc, ip)], loc, ip)
    )


def _store_q_row(base, ys, inv):
    """One row's 32 quantized values (pairs ``ys[2j], ys[2j+1]`` at byte ``8j``). Plain Python: ``range``
    runs at trace time (``range_constexpr`` needs the preprocessor; an earlier build failed to compile on it)."""
    for j in range(HALF // 8):
        _st_e4m3x2(base + 8 * j, ys[2 * j] * inv, ys[2 * j + 1] * inv)


def _promote(total, acc, s0, s1):
    """``total += acc * s``: element ``c + 2 r + 4 j`` of the m64 fragment is
    on row ``r`` of the thread's two rows. Plain Python like ``_issue_half``:
    ``range`` and ``if`` run at trace time."""
    n = cute.size(acc)
    assert isinstance(n, int), n  # a static register fragment
    for i in range(n):
        if (i // 2) % 2 == 0:
            total[i] = _ffma_pinned(acc[i], s0, total[i])
        else:
            total[i] = _ffma_pinned(acc[i], s1, total[i])


def _tile_blk(t, nt: int, mc: bool, rank, nblk):
    """The row block of tile ``t`` (plain Python, traced inline). mc: tile ``t`` is the pair tile (q, column
    group); CTA ``rank`` of the cluster takes block 2q + rank, and an odd count's last pair computes its one
    block on both CTAs (the same bits stored twice)."""
    if mc:
        return cutlass.min(2 * (t // nt) + rank, nblk - 1)
    return t // nt


def _tile_cnt(t, nt: int):
    """The column group of tile ``t``."""
    return t - (t // nt) * nt


QUARTER = HALF // 2  # qpipe: the m64n64 quarter of a half
Q_ELEMS = QUARTER // 2  # its fp32 elements a thread (the half's 64 elements, cols 0-63 then 64-127)


def _issue_q(tiled_mma_q, mma_q0, acc, tCrA, tCrB, stage):
    """qpipe: one 128-K block of one m64n64 quarter into ``acc`` (overwritten: the first k-step runs on
    ``mma_q0``, accumulate flag a runtime false, as acc_mode "tie"). The fence orders the promotion's reads
    of ``acc`` before the wgmma that overwrites it. Plain Python like ``_issue_half``."""
    warpgroup.fence()
    for kk in range(BLOCK // MMA_K):
        mma = mma_q0 if kk == 0 else tiled_mma_q
        cute.gemm(mma, acc, tCrA[(None, None, kk, stage)], tCrB[(None, None, kk, stage)], acc)
    warpgroup.commit_group()


def _promote_q(total, base, acc, s0, s1):
    """qpipe: ``total[base + i] += acc[i] * s`` for a quarter's 32 elements. The wgmma D fragment's element
    ``i`` is at column ``8 (i // 4) + 2 (lane % 4) + i % 2`` for every N, so the quarter's elements are the
    half's ``base .. base + 31`` (base 0 or 32) with the same row parity ``(i // 2) % 2``."""
    n = cute.size(acc)
    assert n == Q_ELEMS, n
    for i in range(n):
        if (i // 2) % 2 == 0:
            total[base + i] = _ffma_pinned(acc[i], s0, total[base + i])
        else:
            total[base + i] = _ffma_pinned(acc[i], s1, total[base + i])


class Sm90GroupedFp8Moe:
    """One persistent grouped GEMM (``GmmConfig.mode``) for fixed weight
    shapes; the token count and the sorted-row count are runtime shapes."""

    def __init__(self, config: GmmConfig, num_experts: int, n_per_expert: int, k: int, topk: int):
        config.validate()
        self.config = config
        self.mode = config.mode
        self.stages = config.stages
        self.E = num_experts
        self.N = n_per_expert  # w13: 2 * I; w2: H
        self.K = k
        self.topk = topk
        assert k % BLOCK == 0 and self.N % (2 * HALF) == 0
        self.kb = k // BLOCK
        # n-tiles per row block; the half offsets in 128-row weight tiles
        if self.mode == "w13":
            self.nt = self.N // 2 // HALF  # intermediate groups
            self.up_off = self.N // 2 // HALF
        else:
            self.nt = self.N // (2 * HALF)
        self.rt_per_expert = self.N // HALF

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,  # w13: a1q (T, K) fp8; w2: a2q (R, K) fp8 in sorted order
        mAs: cute.Tensor,  # w13: (T, K/128) fp32; w2: (R, K/128) fp32
        mB: cute.Tensor,  # (E * N, K) fp8, K-major
        mBs: cute.Tensor,  # (E, N/128, K/128) fp32
        mSorted: cute.Tensor,  # (R,) int32
        mExpert: cute.Tensor,  # (R/128,) int32
        mNumPost: cute.Tensor,  # (1,) int32
        mTw: cute.Tensor,  # (T * topk,) fp32 router weights (w2)
        mOut: cute.Tensor,  # w13: a2q (R, N/2) fp8; w2: C3 (T * topk, N) bf16
        mOutS: cute.Tensor,  # w13: (R, N/2/128) fp32
        mTrace: cute.Tensor,  # (nctas, TRACE_SLOTS) int64
        numel: Int32,  # T * topk
        nctas: Int32,
        stream: CUstream,
    ):
        S = self.stages
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            Float8E4M3FN,
            Float8E4M3FN,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.K,
            Float32,
            (2, 1, 1),
            (64, HALF),
        )
        # the same MMA for acc_mode "tie"'s first k-step (its accumulate flag is set in the kernel)
        tiled_mma0 = sm90_utils.make_trivial_tiled_mma(
            Float8E4M3FN,
            Float8E4M3FN,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.K,
            Float32,
            (2, 1, 1),
            (64, HALF),
        )
        # qpipe's m64n64 quarter MMA and its "tie" twin (built always; unused otherwise)
        tiled_mma_q = sm90_utils.make_trivial_tiled_mma(
            Float8E4M3FN,
            Float8E4M3FN,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.K,
            Float32,
            (2, 1, 1),
            (64, QUARTER),
        )
        tiled_mma_q0 = sm90_utils.make_trivial_tiled_mma(
            Float8E4M3FN,
            Float8E4M3FN,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.K,
            Float32,
            (2, 1, 1),
            (64, QUARTER),
        )
        a_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR, (TILE_M, HALF, BLOCK), Float8E4M3FN, S
        )
        b_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR, (TILE_M, HALF, BLOCK), Float8E4M3FN, S
        )
        tma_b, mB_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mB, cute.slice_(b_layout, (None, None, 0)), (HALF, BLOCK)
        )
        tma_a, mA_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mA, cute.slice_(a_layout, (None, None, 0)), (TILE_M, BLOCK)
        )
        if const_expr(self.config.mcast):
            # each CTA of a pair loads half of a B tile (num_multicast 2: a 64 x 128 box) for both
            tma_bm, mBm_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SMulticastOp(), mB, cute.slice_(b_layout, (None, None, 0)),
                (HALF, BLOCK), num_multicast=2
            )
        else:
            tma_bm, mBm_tma = tma_b, mB_tma  # unused

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, S * 2]
            sA: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, cute.cosize(a_layout)], 1024]
            sB0: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, cute.cosize(b_layout)], 1024]
            sB1: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, cute.cosize(b_layout)], 1024]

        @cute.struct
        class SharedStorageWg:
            mbar: cute.struct.MemRange[cutlass.Int64, S * 2]
            stg_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            sA: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, cute.cosize(a_layout)], 1024]
            sB0: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, cute.cosize(b_layout)], 1024]
            sB1: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, cute.cosize(b_layout)], 1024]
            stg: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, TILE_M * STG_ROW], 128]

        self.shared_storage = SharedStorageWg if self.config.epilogue in ("wg", "bulk") else SharedStorage
        self.kernel(
            tma_a, mA_tma, mA, mAs, tma_b, mB_tma, tma_bm, mBm_tma, mBs, mSorted, mExpert, mNumPost, mTw, mOut,
            mOutS, mTrace, numel, tiled_mma, tiled_mma0, tiled_mma_q, tiled_mma_q0, a_layout, b_layout,
        ).launch(grid=[nctas, 1, 1], block=[self.config.threads, 1, 1],
                 cluster=[2, 1, 1] if const_expr(self.config.mcast) else None, stream=stream)

    @cute.kernel
    def kernel(
        self,
        tma_a: cute.CopyAtom,
        mA_tma: cute.Tensor,
        mA: cute.Tensor,
        mAs: cute.Tensor,
        tma_b: cute.CopyAtom,
        mB_tma: cute.Tensor,
        tma_bm: cute.CopyAtom,
        mBm_tma: cute.Tensor,
        mBs: cute.Tensor,
        mSorted: cute.Tensor,
        mExpert: cute.Tensor,
        mNumPost: cute.Tensor,
        mTw: cute.Tensor,
        mOut: cute.Tensor,
        mOutS: cute.Tensor,
        mTrace: cute.Tensor,
        numel: Int32,
        tiled_mma: cute.TiledMma,
        tiled_mma0: cute.TiledMma,
        tiled_mma_q: cute.TiledMma,
        tiled_mma_q0: cute.TiledMma,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
    ):
        S = self.stages
        w13 = const_expr(self.mode == "w13")
        qp = const_expr(self.config.qpipe)
        mc = const_expr(self.config.mcast)
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        nctas, _, _ = cute.arch.grid_dim()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
        if const_expr(qp):
            tiled_mma_q.set(warpgroup.Field.ACCUMULATE, True)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        b_bytes = cute.size_in_bytes(Float8E4M3FN, cute.slice_(b_layout, (None, None, 0)))
        a_bytes = cute.size_in_bytes(Float8E4M3FN, cute.slice_(a_layout, (None, None, 0)))
        if const_expr(w13):
            # TMA weights (one elected arrive with the byte count) + one
            # cp.async noinc arrive per producer thread for the gathered rows.
            producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1 + 128)
            tx_bytes = 2 * b_bytes
        else:
            producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            tx_bytes = 2 * b_bytes + a_bytes
        mainloop = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=S,
            producer_group=producer_group,
            # mc: each consumer warp releases the stage in both CTAs of the pair (peers in the m mode)
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 16 if mc else 8),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 2, 1, 1) if mc else (1, 1, 1, 1)),
            defer_sync=True,
        )
        if const_expr(self.config.epilogue == "wg"):
            # one staging buffer: the consumers (256 threads) fill it, the
            # epilogue warpgroup (128 threads) drains it
            stg_pipe = pipeline.PipelineAsync.create(
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 256),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
                barrier_storage=storage.stg_mbar.data_ptr(),
                defer_sync=True,
            )
        # mc: the peer multicasts into this CTA's stages, so the barriers are initialized cluster-wide first
        pipeline_init_arrive(cluster_shape_mn=(2, 1) if mc else (1, 1), is_relaxed=True)

        sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB0 = storage.sB0.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        sB1 = storage.sB1.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        gB = cute.local_tile(mB_tma, (HALF, BLOCK), (None, None))  # (128, 128, row tiles, k tiles)
        tBsB0, tBgB = cpasync.tma_partition(
            tma_b, 0, cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB, 0, 2)
        )
        tBsB1, _ = cpasync.tma_partition(
            tma_b, 0, cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB, 0, 2)
        )
        gA = cute.local_tile(mA_tma, (TILE_M, BLOCK), (None, None))
        tAsA, tAgA = cpasync.tma_partition(
            tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 2), cute.group_modes(gA, 0, 2)
        )
        nblk = mNumPost[0] // TILE_M
        num_tiles = nblk * self.nt
        rpe = self.rt_per_expert
        # the tile walk: (first, end, step) over tile indices; a tile's row block and column group below
        if const_expr(mc):
            rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            gBm = cute.local_tile(mBm_tma, (HALF, BLOCK), (None, None))
            tBsBm0, tBgBm = cpasync.tma_partition(
                tma_bm, rank, cute.make_layout(2), cute.group_modes(sB0, 0, 2), cute.group_modes(gBm, 0, 2)
            )
            tBsBm1, _ = cpasync.tma_partition(
                tma_bm, rank, cute.make_layout(2), cute.group_modes(sB1, 0, 2), cute.group_modes(gBm, 0, 2)
            )
            mc_mask = cute.make_layout_image_mask(cute.make_layout((2, 1, 1)), (rank, 0, 0), mode=0)
            t_first = bid // 2
            t_step = nctas // 2
            t_end = (nblk + 1) // 2 * self.nt
        else:
            rank = Int32(0)
            t_first = bid
            t_step = nctas
            t_end = num_tiles

        pipeline_init_wait(cluster_shape_mn=(2, 1) if mc else (1, 1))

        # ------------------------------------------------------------ producer
        # (names differ from the consumer branch's: each branch is its own
        # region, and a name bound in both would have to join)
        wg_id = warp_idx // 4  # 0, 1: consumers; 2: producer; 3: epilogue ("wg")
        if wg_id == 2:
            _set_regs(PRODUCER_REGS, increase=False)
            ptid = tidx - PRODUCER_WARP * 32
            pstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, S)
            if warp_idx == PRODUCER_WARP:
                cpasync.prefetch_descriptor(tma_b)
                if const_expr(not w13):
                    cpasync.prefetch_descriptor(tma_a)
                if const_expr(mc):
                    cpasync.prefetch_descriptor(tma_bm)
            if const_expr(w13):
                a_base = Int64(mA.iterator.toint())
                s_base = Int32(storage.sA.data_ptr().toint())
                chunk = ptid % 8
                rsub = ptid // 8  # rows rsub + 16 i
                # the 128B swizzle (Swizzle<3,4,3>) of a K-major 8-row atom
                s_off = rsub * BLOCK + ((chunk ^ (rsub % 8)) * 16)
                ph_pw = Int32(0)
                for ptile in range(t_first, t_end, t_step):
                    pblk = _tile_blk(ptile, self.nt, self.config.mcast, rank, nblk)
                    pnt = _tile_cnt(ptile, self.nt)
                    if const_expr(mc):
                        # the pair shares B when both of its blocks are one expert's
                        pq2 = 2 * (ptile // self.nt)
                        pnext = cutlass.select_(pq2 + 1 < nblk, mExpert[cutlass.min(pq2 + 1, nblk - 1)], Int32(-1))
                        pshare = pnext == mExpert[pq2]
                    prt0 = mExpert[pblk] * rpe + pnt
                    prt1 = prt0 + self.up_off
                    goff = []
                    gsz = []
                    for i in cutlass.range_constexpr(8):
                        psid = mSorted[pblk * TILE_M + rsub + 16 * i]
                        ptok = cutlass.min(psid, numel - 1) // self.topk
                        goff.append(Int64(ptok) * self.K + Int64(chunk * 16))
                        gsz.append(Int32(cutlass.select_(psid < numel, Int32(16), Int32(0))))
                    for kb in cutlass.range_constexpr(self.kb):
                        if warp_idx == PRODUCER_WARP:
                            if const_expr(self.config.trace):
                                ph_q0 = _clock()
                            mainloop.producer_acquire(pstate)
                            if const_expr(self.config.trace):
                                ph_pw = ph_pw + (_clock() - ph_q0)
                            if const_expr(mc):
                                if pshare:
                                    cute.copy(tma_bm, tBgBm[(None, prt0, kb)], tBsBm0[(None, pstate.index)],
                                              tma_bar_ptr=mainloop.producer_get_barrier(pstate), mcast_mask=mc_mask)
                                    cute.copy(tma_bm, tBgBm[(None, prt1, kb)], tBsBm1[(None, pstate.index)],
                                              tma_bar_ptr=mainloop.producer_get_barrier(pstate), mcast_mask=mc_mask)
                                else:
                                    cute.copy(tma_b, tBgB[(None, prt0, kb)], tBsB0[(None, pstate.index)],
                                              tma_bar_ptr=mainloop.producer_get_barrier(pstate))
                                    cute.copy(tma_b, tBgB[(None, prt1, kb)], tBsB1[(None, pstate.index)],
                                              tma_bar_ptr=mainloop.producer_get_barrier(pstate))
                            else:
                                cute.copy(tma_b, tBgB[(None, prt0, kb)], tBsB0[(None, pstate.index)],
                                          tma_bar_ptr=mainloop.producer_get_barrier(pstate))
                                cute.copy(tma_b, tBgB[(None, prt1, kb)], tBsB1[(None, pstate.index)],
                                          tma_bar_ptr=mainloop.producer_get_barrier(pstate))
                        else:
                            mainloop.sync_object_empty.wait(pstate.index, pstate.phase)
                        stage_base = s_base + pstate.index * (TILE_M * BLOCK) + s_off
                        for i in cutlass.range_constexpr(8):
                            _cp_async_16(stage_base + 16 * i * BLOCK, a_base + goff[i] + kb * BLOCK, gsz[i])
                        _cp_async_arrive_noinc(mainloop.producer_get_barrier(pstate))
                        pstate.advance()
                _cp_async_wait_all()  # no thread exits with copies in flight
                if warp_idx == PRODUCER_WARP:
                    mainloop.producer_tail(pstate)
                if const_expr(self.config.trace):
                    if ptid == 0:
                        mTrace[bid, 12] = Int64(ph_pw)
                        mTrace[bid, 13] = _globaltimer()
            else:
                if warp_idx == PRODUCER_WARP:
                    ph_pw = Int32(0)
                    for ptile in range(t_first, t_end, t_step):
                        pblk = _tile_blk(ptile, self.nt, self.config.mcast, rank, nblk)
                        pnt = _tile_cnt(ptile, self.nt)
                        if const_expr(mc):
                            pq2 = 2 * (ptile // self.nt)
                            pnext = cutlass.select_(pq2 + 1 < nblk, mExpert[cutlass.min(pq2 + 1, nblk - 1)],
                                                    Int32(-1))
                            pshare = pnext == mExpert[pq2]
                        prt0 = mExpert[pblk] * rpe + 2 * pnt
                        for kb in cutlass.range_constexpr(self.kb):
                            if const_expr(self.config.trace):
                                ph_q0 = _clock()
                            mainloop.producer_acquire(pstate)
                            if const_expr(self.config.trace):
                                ph_pw = ph_pw + (_clock() - ph_q0)
                            cute.copy(tma_a, tAgA[(None, pblk, kb)], tAsA[(None, pstate.index)],
                                      tma_bar_ptr=mainloop.producer_get_barrier(pstate))
                            if const_expr(mc):
                                if pshare:
                                    cute.copy(tma_bm, tBgBm[(None, prt0, kb)], tBsBm0[(None, pstate.index)],
                                              tma_bar_ptr=mainloop.producer_get_barrier(pstate), mcast_mask=mc_mask)
                                    cute.copy(tma_bm, tBgBm[(None, prt0 + 1, kb)], tBsBm1[(None, pstate.index)],
                                              tma_bar_ptr=mainloop.producer_get_barrier(pstate), mcast_mask=mc_mask)
                                else:
                                    cute.copy(tma_b, tBgB[(None, prt0, kb)], tBsB0[(None, pstate.index)],
                                              tma_bar_ptr=mainloop.producer_get_barrier(pstate))
                                    cute.copy(tma_b, tBgB[(None, prt0 + 1, kb)], tBsB1[(None, pstate.index)],
                                              tma_bar_ptr=mainloop.producer_get_barrier(pstate))
                            else:
                                cute.copy(tma_b, tBgB[(None, prt0, kb)], tBsB0[(None, pstate.index)],
                                          tma_bar_ptr=mainloop.producer_get_barrier(pstate))
                                cute.copy(tma_b, tBgB[(None, prt0 + 1, kb)], tBsB1[(None, pstate.index)],
                                          tma_bar_ptr=mainloop.producer_get_barrier(pstate))
                            mainloop.producer_commit(pstate)
                            pstate.advance()
                    mainloop.producer_tail(pstate)
                    if const_expr(self.config.trace):
                        if ptid == 0:
                            mTrace[bid, 12] = Int64(ph_pw)
                            mTrace[bid, 13] = _globaltimer()

        # ------------------------------------------------------------ consumers
        if wg_id < 2:
            _set_regs(WG_CONSUMER_REGS if const_expr(self.config.epilogue == "wg") else CONSUMER_REGS,
                      increase=True)
            thr_mma = tiled_mma.get_slice(tidx)
            tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA))
            tCrB0 = tiled_mma.make_fragment_B(thr_mma.partition_B(sB0))
            tCrB1 = tiled_mma.make_fragment_B(thr_mma.partition_B(sB1))
            tCcAcc = thr_mma.partition_C(cute.make_identity_tensor((TILE_M, HALF)))
            acc = cute.make_rmem_tensor(tCcAcc.shape, Float32)
            tot0 = cute.make_rmem_tensor(tCcAcc.shape, Float32)
            tot1 = cute.make_rmem_tensor(tCcAcc.shape, Float32)
            if const_expr(qp):
                # quarter operands: 64-row views of each half's stages (gate/up or the two w2 halves); two
                # 32-register temps take the place of ``acc``
                thr_q = tiled_mma_q.get_slice(tidx)
                tCrAq = tiled_mma_q.make_fragment_A(thr_q.partition_A(sA))
                qs0 = cute.local_tile(sB0, (QUARTER, BLOCK), (0, 0, None))  # (64, 128, stages)
                qs1 = cute.local_tile(sB0, (QUARTER, BLOCK), (1, 0, None))
                qs2 = cute.local_tile(sB1, (QUARTER, BLOCK), (0, 0, None))
                qs3 = cute.local_tile(sB1, (QUARTER, BLOCK), (1, 0, None))
                qB0 = tiled_mma_q.make_fragment_B(thr_q.partition_B(qs0))
                qB1 = tiled_mma_q.make_fragment_B(thr_q.partition_B(qs1))
                qB2 = tiled_mma_q.make_fragment_B(thr_q.partition_B(qs2))
                qB3 = tiled_mma_q.make_fragment_B(thr_q.partition_B(qs3))
                tCcQ = thr_q.partition_C(cute.make_identity_tensor((TILE_M, QUARTER)))
                qa = cute.make_rmem_tensor(tCcQ.shape, Float32)
                qb = cute.make_rmem_tensor(tCcQ.shape, Float32)
            row0 = tCcAcc[0][0]
            row1 = tCcAcc[2][0]
            col0 = tCcAcc[0][1]  # 2 * (lane % 4)
            wg_row = (tidx // 128) * 64
            cstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, S)
            if const_expr(self.config.epilogue == "wg"):
                sstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                stg_base = Int32(storage.stg.data_ptr().toint())
            if const_expr(self.config.epilogue == "bulk"):
                bstg = Int32(storage.stg.data_ptr().toint())
                bwg = tidx // 128
            out_base = Int64(mOut.iterator.toint())
            n_done = Int32(0)
            # "tie": the first k-step's accumulate flag is a false ptxas cannot fold (numel >= 0), so it
            # must treat the accumulator input as read; set here, outside the tile loop's regions
            if const_expr(self.config.acc_mode == "tie"):
                tiled_mma0.set(warpgroup.Field.ACCUMULATE, numel < 0)
                if const_expr(qp):
                    tiled_mma_q0.set(warpgroup.Field.ACCUMULATE, numel < 0)
            acc.fill(0.0)
            if const_expr(qp):
                qa.fill(0.0)
                qb.fill(0.0)
            # phase clocks (trace only; otherwise loop-carried constants that compile away)
            ph_wait = Int32(0)
            ph_mma = Int32(0)
            ph_pro = Int32(0)
            ph_epi = Int32(0)
            ph_turn = Int32(0)
            ph_epre = Int32(0)  # w2 bulk: the epilogue's first two parts (slots 16, 15)
            ph_estg = Int32(0)
            if const_expr(self.config.turn):
                twg = tidx // 128
                t_mine = TURN_BAR + twg
                t_other = TURN_BAR + 1 - twg
                if twg == 1:
                    _bar_arrive(TURN_BAR)  # warpgroup 0 takes the first turn
            if const_expr(self.config.prefetch):
                # the first tile's ids (clamped: a CTA without tiles reads a valid entry and never uses it)
                pf_t = cutlass.min(t_first, t_end - 1)
                pf_r0 = cutlass.max(_tile_blk(pf_t, self.nt, self.config.mcast, rank, nblk), 0) * TILE_M
                pf_ce = mExpert[pf_r0 // TILE_M]
                pf_s0 = mSorted[pf_r0 + row0]
                pf_s1 = mSorted[pf_r0 + row1]
                pf_sw = mSorted[pf_r0 + wg_row]
                if const_expr(self.config.epilogue == "bulk"):
                    pf_sb = mSorted[pf_r0 + bwg * 64 + (tidx - bwg * 128) % 64]
            if const_expr(self.config.trace):
                if tidx == 0:
                    mTrace[bid, 0] = _globaltimer()
                    mTrace[bid, 6] = _clock64()
            for ctile in range(t_first, t_end, t_step):
                cblk = _tile_blk(ctile, self.nt, self.config.mcast, rank, nblk)
                cnt = _tile_cnt(ctile, self.nt)
                r0 = cblk * TILE_M
                if const_expr(self.config.prefetch):
                    ce = pf_ce
                    sid0 = pf_s0
                    sid1 = pf_s1
                    active = pf_sw < numel
                    if const_expr(self.config.epilogue == "bulk"):
                        bsid_c = pf_sb
                    # the next tile's ids land while this one runs (the last tile reloads its own)
                    pf_t = cutlass.min(ctile + t_step, t_end - 1)
                    pf_r0 = _tile_blk(pf_t, self.nt, self.config.mcast, rank, nblk) * TILE_M
                    pf_ce = mExpert[pf_r0 // TILE_M]
                    pf_s0 = mSorted[pf_r0 + row0]
                    pf_s1 = mSorted[pf_r0 + row1]
                    pf_sw = mSorted[pf_r0 + wg_row]
                    if const_expr(self.config.epilogue == "bulk"):
                        pf_sb = mSorted[pf_r0 + bwg * 64 + (tidx - bwg * 128) % 64]
                    if const_expr(not w13):
                        tw_c0 = mTw[cutlass.min(sid0, numel - 1)]
                        tw_c1 = mTw[cutlass.min(sid1, numel - 1)]
                else:
                    ce = mExpert[cblk]
                    sid0 = mSorted[r0 + row0]
                    sid1 = mSorted[r0 + row1]
                    active = mSorted[r0 + wg_row] < numel
                    tw_c0 = Float32(0.0)  # unused: the epilogue loads the weights itself
                    tw_c1 = Float32(0.0)
                    bsid_c = Int32(0)
                if const_expr(w13):
                    nb0 = cnt
                    nb1 = cnt + self.up_off
                    arow0 = cutlass.min(sid0, numel - 1) // self.topk
                    arow1 = cutlass.min(sid1, numel - 1) // self.topk
                else:
                    nb0 = 2 * cnt
                    nb1 = 2 * cnt + 1
                    arow0 = r0 + row0
                    arow1 = r0 + row1
                tot0.fill(0.0)
                tot1.fill(0.0)
                # each block's scales are loaded one block ahead (Python lists:
                # the K loop is unrolled)
                sw0 = [mBs[ce, nb0, 0]]
                sw1 = [mBs[ce, nb1, 0]]
                sx0 = [mAs[arow0, 0]]
                sx1 = [mAs[arow1, 0]]
                for kb in cutlass.range_constexpr(self.kb):
                    if const_expr(kb + 1 < self.kb):
                        sw0.append(mBs[ce, nb0, kb + 1])
                        sw1.append(mBs[ce, nb1, kb + 1])
                        sx0.append(mAs[arow0, kb + 1])
                        sx1.append(mAs[arow1, kb + 1])
                    if const_expr(self.config.trace):
                        ph_t0 = _clock()
                    mainloop.consumer_wait(cstate)
                    if const_expr(self.config.trace):
                        ph_t1 = _clock()
                        ph_wait = ph_wait + (ph_t1 - ph_t0)
                    if const_expr(w13 and self.config.proxy_fence):
                        _fence_proxy_async()
                    if const_expr(self.config.trace and kb == 0):
                        if tidx == 0:
                            if n_done == 0:
                                mTrace[bid, 1] = _globaltimer()
                    if const_expr(not self.config.mma):
                        # the feed probe: the stage was waited for above and is released below, nothing else
                        if const_expr(self.config.trace):
                            ph_mma = ph_mma + (_clock() - ph_t1)
                    elif const_expr(qp):
                        # four quarters, two temps: quarter q + 1 is in flight while quarter q is promoted;
                        # issue, waits and promotions stay in one block (one pipeline for ptxas)
                        if active:
                            _issue_q(tiled_mma_q, tiled_mma_q0, qa, tCrAq, qB0, cstate.index)
                            _issue_q(tiled_mma_q, tiled_mma_q0, qb, tCrAq, qB1, cstate.index)
                            warpgroup.wait_group(1)
                            _promote_q(tot0, 0, qa, sw0[kb] * sx0[kb], sw0[kb] * sx1[kb])
                            _issue_q(tiled_mma_q, tiled_mma_q0, qa, tCrAq, qB2, cstate.index)
                            warpgroup.wait_group(1)
                            _promote_q(tot0, Q_ELEMS, qb, sw0[kb] * sx0[kb], sw0[kb] * sx1[kb])
                            _issue_q(tiled_mma_q, tiled_mma_q0, qb, tCrAq, qB3, cstate.index)
                            warpgroup.wait_group(1)
                            _promote_q(tot1, 0, qa, sw1[kb] * sx0[kb], sw1[kb] * sx1[kb])
                            warpgroup.wait_group(0)
                            _promote_q(tot1, Q_ELEMS, qb, sw1[kb] * sx0[kb], sw1[kb] * sx1[kb])
                            if const_expr(self.config.trace):
                                ph_mma = ph_mma + (_clock() - ph_t1)  # MMA and promotion together
                    elif const_expr(self.config.turn and self.config.promote):
                        # each half: wait for the turn, issue, hand the turn over, then drain and promote while
                        # the other warpgroup's batch runs (issue, hand-over and drain stay in one block so
                        # ptxas keeps the wgmma pipeline)
                        if const_expr(self.config.trace):
                            ph_u0 = _clock()
                        _bar_sync(t_mine)
                        if const_expr(self.config.trace):
                            ph_u1 = _clock()
                            ph_turn = ph_turn + (ph_u1 - ph_u0)
                        if active:
                            _issue_half(tiled_mma, acc, tCrA, tCrB0, cstate.index, self.config.acc_mode,
                                        tiled_mma0, tot1)
                            _bar_arrive(t_other)
                            warpgroup.wait_group(0)
                            if const_expr(self.config.trace):
                                ph_t2 = _clock()
                            _promote(tot0, acc, sw0[kb] * sx0[kb], sw0[kb] * sx1[kb])
                            if const_expr(self.config.trace):
                                ph_t3 = _clock()
                                ph_mma = ph_mma + (ph_t2 - ph_u1)
                                ph_pro = ph_pro + (ph_t3 - ph_t2)
                        else:
                            _bar_arrive(t_other)
                        if const_expr(self.config.trace):
                            ph_u2 = _clock()
                        _bar_sync(t_mine)
                        if const_expr(self.config.trace):
                            ph_u3 = _clock()
                            ph_turn = ph_turn + (ph_u3 - ph_u2)
                        if active:
                            _issue_half(tiled_mma, acc, tCrA, tCrB1, cstate.index, self.config.acc_mode,
                                        tiled_mma0, tot0)
                            _bar_arrive(t_other)
                            warpgroup.wait_group(0)
                            if const_expr(self.config.trace):
                                ph_t4 = _clock()
                            _promote(tot1, acc, sw1[kb] * sx0[kb], sw1[kb] * sx1[kb])
                            if const_expr(self.config.trace):
                                ph_t5 = _clock()
                                ph_mma = ph_mma + (ph_t4 - ph_u3)
                                ph_pro = ph_pro + (ph_t5 - ph_t4)
                        else:
                            _bar_arrive(t_other)
                    elif const_expr(self.config.turn):
                        # no promotion: one turn a block, both halves in one batch
                        if const_expr(self.config.trace):
                            ph_u0 = _clock()
                        _bar_sync(t_mine)
                        if const_expr(self.config.trace):
                            ph_u1 = _clock()
                            ph_turn = ph_turn + (ph_u1 - ph_u0)
                        if active:
                            warpgroup.fence()
                            for kk in cutlass.range_constexpr(BLOCK // MMA_K):
                                cute.gemm(tiled_mma, tot0, tCrA[(None, None, kk, cstate.index)],
                                          tCrB0[(None, None, kk, cstate.index)], tot0)
                            for kk in cutlass.range_constexpr(BLOCK // MMA_K):
                                cute.gemm(tiled_mma, tot1, tCrA[(None, None, kk, cstate.index)],
                                          tCrB1[(None, None, kk, cstate.index)], tot1)
                            warpgroup.commit_group()
                            _bar_arrive(t_other)
                            warpgroup.wait_group(0)
                            if const_expr(self.config.trace):
                                ph_mma = ph_mma + (_clock() - ph_u1)
                        else:
                            _bar_arrive(t_other)
                    else:
                        if active:
                            if const_expr(self.config.promote):
                                _issue_half(tiled_mma, acc, tCrA, tCrB0, cstate.index, self.config.acc_mode,
                                            tiled_mma0, tot1)
                                warpgroup.wait_group(0)
                                if const_expr(self.config.trace):
                                    ph_t2 = _clock()
                                _promote(tot0, acc, sw0[kb] * sx0[kb], sw0[kb] * sx1[kb])
                                if const_expr(self.config.trace):
                                    ph_t3 = _clock()
                                _issue_half(tiled_mma, acc, tCrA, tCrB1, cstate.index, self.config.acc_mode,
                                            tiled_mma0, tot0)
                                warpgroup.wait_group(0)
                                if const_expr(self.config.trace):
                                    ph_t4 = _clock()
                                _promote(tot1, acc, sw1[kb] * sx0[kb], sw1[kb] * sx1[kb])
                                if const_expr(self.config.trace):
                                    ph_t5 = _clock()
                                    ph_mma = ph_mma + (ph_t2 - ph_t1) + (ph_t4 - ph_t3)
                                    ph_pro = ph_pro + (ph_t3 - ph_t2) + (ph_t5 - ph_t4)
                            else:
                                warpgroup.fence()
                                for kk in cutlass.range_constexpr(BLOCK // MMA_K):
                                    cute.gemm(tiled_mma, tot0, tCrA[(None, None, kk, cstate.index)],
                                              tCrB0[(None, None, kk, cstate.index)], tot0)
                                for kk in cutlass.range_constexpr(BLOCK // MMA_K):
                                    cute.gemm(tiled_mma, tot1, tCrA[(None, None, kk, cstate.index)],
                                              tCrB1[(None, None, kk, cstate.index)], tot1)
                                warpgroup.commit_group()
                                warpgroup.wait_group(0)
                                if const_expr(self.config.trace):
                                    ph_mma = ph_mma + (_clock() - ph_t1)
                    mainloop.consumer_release(cstate)
                    cstate.advance()
                if const_expr(self.config.trace):
                    ph_t6 = _clock()
                # (the feed probe, mma False, writes nothing: no branch below runs)
                if const_expr(self.config.mma and w13 and self.config.epilogue == "bf16"):
                    self._epilogue_w13_bf16(tot0, tot1, out_base, r0, row0, row1, col0, cnt)
                elif const_expr(self.config.mma and w13 and self.config.epilogue == "wg"):
                    stg_pipe.producer_acquire(sstate)
                    self._stage_w13(tot0, tot1, stg_base, row0, row1, col0)
                    stg_pipe.producer_commit(sstate)
                    sstate.advance()
                elif const_expr(self.config.mma and w13):
                    if const_expr(self.config.skip_pad):
                        # lane 0 holds the warp's first row; valid rows come first in a block
                        if cute.arch.shuffle_sync(sid0, offset=0) < numel:
                            self._epilogue_w13(tot0, tot1, out_base, mOutS, r0, row0, row1, col0, cnt, sid0, sid1,
                                               numel)
                    else:
                        self._epilogue_w13(tot0, tot1, out_base, mOutS, r0, row0, row1, col0, cnt, sid0, sid1,
                                           numel)
                elif const_expr(self.config.mma and self.config.epilogue == "bulk"):
                    e_pre = Int32(0)
                    e_stg = Int32(0)
                    if const_expr(self.config.skip_pad):
                        if active:  # warpgroup-uniform: its named barriers stay matched
                            e_pre, e_stg = self._epilogue_w2_bulk(tot0, tot1, bstg, bwg, tidx - bwg * 128, out_base,
                                                                  mSorted, mTw, r0, row0, row1, col0, sid0, sid1,
                                                                  cnt, numel, tw_c0, tw_c1, bsid_c)
                    else:
                        e_pre, e_stg = self._epilogue_w2_bulk(tot0, tot1, bstg, bwg, tidx - bwg * 128, out_base,
                                                              mSorted, mTw, r0, row0, row1, col0, sid0, sid1, cnt,
                                                              numel, tw_c0, tw_c1, bsid_c)
                    if const_expr(self.config.trace):
                        ph_epre = ph_epre + e_pre
                        ph_estg = ph_estg + e_stg
                elif const_expr(self.config.mma):
                    if const_expr(self.config.skip_pad):
                        if cute.arch.shuffle_sync(sid0, offset=0) < numel:
                            self._epilogue_w2(tot0, tot1, out_base, mTw, sid0, sid1, col0, cnt, numel, tw_c0, tw_c1)
                    else:
                        self._epilogue_w2(tot0, tot1, out_base, mTw, sid0, sid1, col0, cnt, numel, tw_c0, tw_c1)
                if const_expr(self.config.trace):
                    ph_epi = ph_epi + (_clock() - ph_t6)
                n_done = n_done + 1
            if const_expr(self.config.turn):
                if twg == 0:
                    _bar_sync(TURN_BAR)  # warpgroup 1's last hand-over (it gives one more turn than it takes)
            if const_expr(self.config.epilogue == "bulk"):
                _bulk_wait_all()  # every C3 row written before the CTA retires
            if const_expr(self.config.trace):
                if tidx == 0:
                    mTrace[bid, 2] = _globaltimer()
                    mTrace[bid, 7] = _clock64()
                    mTrace[bid, 3] = Int64(n_done)
                    mTrace[bid, 4] = Int64(_smid())
                    mTrace[bid, 8] = Int64(ph_wait)
                    mTrace[bid, 9] = Int64(ph_mma)
                    mTrace[bid, 10] = Int64(ph_pro)
                    mTrace[bid, 11] = Int64(ph_epi)
                    mTrace[bid, 14] = Int64(ph_turn)
                    if const_expr(self.config.epilogue == "bulk"):
                        mTrace[bid, 15] = Int64(ph_estg)
                        mTrace[bid, 16] = Int64(ph_epre)

        # ------------------------------------------------------------ epilogue warpgroup
        if const_expr(self.config.epilogue == "wg"):
            if wg_id == 3:
                _set_regs(EPI_REGS, increase=False)
                et = tidx - 3 * 128  # this thread's row of the tile
                estate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                e_row = Int32(storage.stg.data_ptr().toint()) + et * STG_ROW
                e_out = Int64(mOut.iterator.toint())
                for etile in range(bid, num_tiles, nctas):
                    eblk = etile // self.nt
                    ent = etile - eblk * self.nt
                    stg_pipe.consumer_wait(estate)
                    self._epilogue_wg_row(e_row, e_out, mOutS, eblk * TILE_M + et, ent)
                    stg_pipe.consumer_release(estate)
                    estate.advance()
                if const_expr(self.config.trace):
                    if et == 0:
                        mTrace[bid, 5] = _globaltimer()

    @cute.jit
    def _epilogue_w13(self, tot0, tot1, out_base, mOutS, r0, row0, row1, col0, nt, sid0, sid1, numel):
        """SiLU-mul + one 128-group quant per row: the quad (4 lanes) holding
        a row shares its absmax by shuffles."""
        i_dim = self.N // 2
        if const_expr(self.config.epi_pack):
            # both rows' 32 pairs first (independent chains, so ptxas can overlap their MUFU latencies),
            # two absmax chains a row; then the per-row scale, quant and stores as below
            ys2 = []
            am2 = []
            for r in cutlass.range_constexpr(2):
                ys = []
                am_e = Float32(0.0)
                am_o = Float32(0.0)
                for j in cutlass.range_constexpr(HALF // 8):
                    i = 2 * r + 4 * j
                    qy = _silu_mul2(tot0[i], tot0[i + 1], tot1[i], tot1[i + 1])
                    y_e = _bf16_lo(qy)
                    y_o = _bf16_hi(qy)
                    ys.append(y_e)
                    ys.append(y_o)
                    am_e = _absmax(am_e, y_e)
                    am_o = _absmax(am_o, y_o)
                ys2.append(ys)
                am2.append(cute.arch.fmax(am_e, am_o))
            ss = []
            for r in cutlass.range_constexpr(2):
                amax = am2[r]
                amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
                amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
                ss.append(_ue8m0(amax))
            for r in cutlass.range_constexpr(2):
                row = row0 if const_expr(r == 0) else row1
                inv = _rcp_pow2(ss[r])
                base = out_base + Int64(r0 + row) * i_dim + nt * HALF + col0
                if const_expr(self.config.skip_pad):
                    sid_r = sid0 if const_expr(r == 0) else sid1
                    if sid_r < numel:
                        _store_q_row(base, ys2[r], inv)
                else:
                    _store_q_row(base, ys2[r], inv)
            if col0 == 0:
                if const_expr(self.config.skip_pad):
                    if sid0 < numel:
                        mOutS[r0 + row0, nt] = ss[0]
                    if sid1 < numel:
                        mOutS[r0 + row1, nt] = ss[1]
                else:
                    mOutS[r0 + row0, nt] = ss[0]
                    mOutS[r0 + row1, nt] = ss[1]
        else:
            self._epilogue_w13_scalar(tot0, tot1, out_base, mOutS, r0, row0, row1, col0, nt)

    @cute.jit
    def _epilogue_w13_scalar(self, tot0, tot1, out_base, mOutS, r0, row0, row1, col0, nt):
        """The fused epilogue (one ``_silu_mul`` an element)."""
        i_dim = self.N // 2
        for r in cutlass.range_constexpr(2):
            row = row0 if const_expr(r == 0) else row1
            ys = []
            amax = Float32(0.0)
            for j in cutlass.range_constexpr(HALF // 8):
                for c in cutlass.range_constexpr(2):
                    i = c + 2 * r + 4 * j
                    y = _silu_mul(tot0[i], tot1[i])
                    ys.append(y)
                    amax = _absmax(amax, y)
            amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
            amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
            s = _ue8m0(amax)
            inv = _rcp_pow2(s)
            grow = Int64(r0 + row)
            base = out_base + grow * i_dim + nt * HALF + col0
            for j in cutlass.range_constexpr(HALF // 8):
                _st_e4m3x2(base + 8 * j, ys[2 * j] * inv, ys[2 * j + 1] * inv)
            if col0 == 0:
                mOutS[r0 + row, nt] = s

    @cute.jit
    def _stage_w13(self, tot0, tot1, stg_base, row0, row1, col0):
        """bf16 gate and up (stock's rounding of the GEMM output) into the
        staging rows: gate at bytes [0, 256), up at [256, 512)."""
        for r in cutlass.range_constexpr(2):
            row = row0 if const_expr(r == 0) else row1
            base = stg_base + row * STG_ROW + col0 * 2
            for j in cutlass.range_constexpr(HALF // 8):
                i = 2 * r + 4 * j
                _sts_bf16x2(base + 16 * j, tot0[i], tot0[i + 1])
                _sts_bf16x2(base + 2 * HALF + 16 * j, tot1[i], tot1[i + 1])

    @cute.jit
    def _epilogue_wg_row(self, e_row, e_out, mOutS, grow, nt):
        """One staged row: stock's SiLU-mul (y rounded to bf16, written back
        over the gate), the row's UE8M0 scale, then FP8 quant, 16 B stores."""
        amax = Float32(0.0)
        amax_o = Float32(0.0)  # epi_pack: the odd elements' chain
        for c in cutlass.range_constexpr(HALF // 8):
            g = _lds_v4(e_row + 16 * c)
            u = _lds_v4(e_row + 2 * HALF + 16 * c)
            yw = []
            for k in cutlass.range_constexpr(4):
                if const_expr(self.config.epi_pack):
                    qy = _silu_mul2w(g[k], u[k])
                    amax = _absmax(amax, _bf16_lo(qy))
                    amax_o = _absmax(amax_o, _bf16_hi(qy))
                    yw.append(qy)
                else:
                    y0 = _silu_mul(_bf16_lo(g[k]), _bf16_lo(u[k]))
                    y1 = _silu_mul(_bf16_hi(g[k]), _bf16_hi(u[k]))
                    amax = _absmax(_absmax(amax, y0), y1)
                    yw.append(_bf16x2(y0, y1))
            _sts_v4(e_row + 16 * c, yw)
        if const_expr(self.config.epi_pack):
            amax = cute.arch.fmax(amax, amax_o)
        s = _ue8m0(amax)
        inv = _rcp_pow2(s)
        base = e_out + Int64(grow) * (self.N // 2) + nt * HALF
        for c in cutlass.range_constexpr(HALF // 16):
            ya = _lds_v4(e_row + 32 * c)
            yb = _lds_v4(e_row + 32 * c + 16)
            q = []
            for h in cutlass.range_constexpr(2):
                w4 = ya if const_expr(h == 0) else yb
                for k in cutlass.range_constexpr(2):
                    q.append(_e4m3x4(_bf16_lo(w4[2 * k]) * inv, _bf16_hi(w4[2 * k]) * inv,
                                     _bf16_lo(w4[2 * k + 1]) * inv, _bf16_hi(w4[2 * k + 1]) * inv))
            _stg_v4(base + 16 * c, q)
        mOutS[grow, nt] = s

    @cute.jit
    def _epilogue_w13_bf16(self, tot0, tot1, out_base, r0, row0, row1, col0, nt):
        """Timing probe: bf16 gate and up rows, (R, N) in sorted order."""
        for r in cutlass.range_constexpr(2):
            row = row0 if const_expr(r == 0) else row1
            base = out_base + (Int64(r0 + row) * self.N + nt * HALF + col0) * 2
            for h in cutlass.range_constexpr(2):
                tot = tot0 if const_expr(h == 0) else tot1
                for j in cutlass.range_constexpr(HALF // 8):
                    i = 2 * r + 4 * j
                    _st_bf16x2(base + (h * self.up_off * HALF + 8 * j) * 2, tot[i], tot[i + 1])

    @cute.jit
    def _epilogue_w2_bulk(self, tot0, tot1, bstg, bwg, wtid, out_base, mSorted, mTw, r0, row0, row1, col0,
                          sid0, sid1, nt, numel, tw0, tw1, bsid_pre):
        """Weighted bf16 rows into this warpgroup's 64 staging rows, then one
        512-byte bulk copy per valid row to ``C3[sid, nt * 256:]``. ``tw0``,
        ``tw1``, ``bsid_pre``: loaded at the tile start under ``prefetch``. Returns the clocks of its first
        two parts (``trace``; otherwise constants that compile away)."""
        d_pre = Int32(0)
        d_stg = Int32(0)
        if const_expr(self.config.trace):
            q0 = _clock()
        _bulk_wait_read()  # this thread's copies of the previous tile have read the staging rows
        cute.arch.barrier(barrier_id=1 + bwg, number_of_threads=128)
        if const_expr(self.config.trace):
            q1 = _clock()
            d_pre = q1 - q0
        for r in cutlass.range_constexpr(2):
            row = row0 if const_expr(r == 0) else row1
            sid = sid0 if const_expr(r == 0) else sid1
            if const_expr(self.config.prefetch):
                w = tw0 if const_expr(r == 0) else tw1
            else:
                w = mTw[cutlass.min(sid, numel - 1)]
            base = bstg + row * STG_ROW + col0 * 2
            for h in cutlass.range_constexpr(2):
                tot = tot0 if const_expr(h == 0) else tot1
                for j in cutlass.range_constexpr(HALF // 8):
                    i = 2 * r + 4 * j
                    _sts_bf16x2(base + 2 * HALF * h + 16 * j, tot[i] * w, tot[i + 1] * w)
        _fence_proxy_async()  # generic-proxy writes before the bulk copies read them
        cute.arch.barrier(barrier_id=1 + bwg, number_of_threads=128)
        if const_expr(self.config.trace):
            d_stg = _clock() - q1
        if wtid < 64:
            brow = bwg * 64 + wtid
            if const_expr(self.config.prefetch):
                bsid = bsid_pre
            else:
                bsid = mSorted[r0 + brow]
            if bsid < numel:
                _bulk_s2g(out_base + (Int64(bsid) * self.N + nt * 2 * HALF) * 2, bstg + brow * STG_ROW,
                          2 * HALF * 2)
            _bulk_commit()
        return d_pre, d_stg

    @cute.jit
    def _epilogue_w2(self, tot0, tot1, out_base, mTw, sid0, sid1, col0, nt, numel, tw0, tw1):
        """``tw0``, ``tw1``: the rows' router weights when ``prefetch`` loaded them at the tile start."""
        for r in cutlass.range_constexpr(2):
            if const_expr(r == 0):
                if sid0 < numel:
                    self._store_row_w2(tot0, tot1, out_base, mTw, sid0, col0, nt, 0, tw0)
            else:
                if sid1 < numel:
                    self._store_row_w2(tot0, tot1, out_base, mTw, sid1, col0, nt, 1, tw1)

    @cute.jit
    def _store_row_w2(self, tot0, tot1, out_base, mTw, sid, col0, nt, r: cutlass.Constexpr, tw_pre):
        """One C3 row: ``bf16(acc * topk_weight)`` as stock's MUL_ROUTED_WEIGHT."""
        if const_expr(self.config.prefetch):
            w = tw_pre
        else:
            w = mTw[sid]
        base = out_base + (Int64(sid) * self.N + nt * 2 * HALF + col0) * 2
        for h in cutlass.range_constexpr(2):
            tot = tot0 if const_expr(h == 0) else tot1
            for j in cutlass.range_constexpr(HALF // 8):
                i = 2 * r + 4 * j
                _st_bf16x2(base + (h * HALF + 8 * j) * 2, tot[i] * w, tot[i + 1] * w)


# --------------------------------------------------------------------------- host

_COMPILED: dict = {}


def _stream():
    import cuda.bindings.driver as cuda
    import torch

    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _to_cute(tensor, align: int = 16, dynamic_mode: int | None = None, div: int = 1):
    from vllm.models.common.ops.moe_tail_fusion.primitives import to_cute

    t = to_cute(tensor, align)
    if dynamic_mode is not None:
        t = t.mark_compact_shape_dynamic(
            mode=dynamic_mode, stride_order=tensor.dim_order(), divisibility=div
        )
    return t


def _args(a, a_s, w2d, w_s, sorted_ids, expert_ids, num_post, tw, out, out_s, trace):
    return (
        _to_cute(a, 16, 0),
        _to_cute(a_s, 4, 0),
        _to_cute(w2d),
        _to_cute(w_s, 4),
        _to_cute(sorted_ids, 4, 0),
        _to_cute(expert_ids, 4, 0),
        _to_cute(num_post, 4),
        _to_cute(tw, 4, 0),
        _to_cute(out, 16, 0),
        _to_cute(out_s, 4, 0),
        _to_cute(trace, 8, 0),
    )


def grouped_gemm(config: GmmConfig, a, a_s, w, w_s, sorted_ids, expert_ids, num_post, tw, out, out_s,
                 numel: int, topk: int, trace=None, nctas: int | None = None, y=None, cnt=None):
    """Run one grouped GEMM. ``w`` is the 3-D expert weight (E, N, K) fp8,
    ``w_s`` its (E, N/128, K/128) fp32 block scales. ``y``, ``cnt``: ``combine``'s (T, N) output and
    zeroed (T, N/256) int32 counters (left zero by the call). ``split`` (w13) takes its parts' workspace and
    its zeroed per-unit counters from ``split_buffers`` (cached; left zero by the call)."""
    import torch

    E, N, K = w.shape
    dev = a.device
    if nctas is None:
        nctas = torch.cuda.get_device_properties(dev).multi_processor_count
        if config.mcast:
            nctas = 2 * max_clusters2(dev)
    assert not config.mcast or nctas % 2 == 0, nctas
    assert not config.pp, "the ping-pong kernel (pp) is not included"
    if trace is None:
        trace = _dummy(dev, "trace", torch.int64, (nctas, TRACE_SLOTS))
    w2d = w.view(E * N, K)
    args = _args(a, a_s, w2d, w_s, sorted_ids, expert_ids, num_post, tw, out, out_s, trace)
    key = (config, E, N, K, topk, dev.index)
    tail = (Int32(numel), Int32(nctas))
    if config.ntok:
        yp = cp = 0
        if config.combine:
            T = numel // topk
            assert y is not None and y.is_contiguous() and tuple(y.shape) == (T, N) and y.dtype == out.dtype, y
            assert cnt is not None and cnt.dtype == torch.int32 and cnt.numel() >= T * (N // 256), cnt
            yp, cp = y.data_ptr(), cnt.data_ptr()
        if config.split:
            # (the kernel's y / cnt slots carry the parts' workspace and the per-unit counters)
            sws, scnt = split_buffers(dev, config.ntok, nctas, sorted_ids.numel(), N)
            yp, cp = sws.data_ptr(), scnt.data_ptr()
        tail += (Int64(yp), Int64(cp))
    if key not in _COMPILED:
        if config.ntok:
            from .gmm_dec import Sm90DecodeFp8Moe as cls
        else:
            cls = Sm90GroupedFp8Moe
        _COMPILED[key] = cute.compile(cls(config, E, N, K, topk), *args, *tail, _stream())
    _COMPILED[key](*args, *tail, _stream())
    return out


_DUMMY: dict = {}
_CLUSTERS2: dict = {}


def max_clusters2(dev) -> int:
    """2-CTA clusters the device runs at once (mcast's persistent grid is twice this), at most half its SMs."""
    import torch

    if dev.index not in _CLUSTERS2:
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        _CLUSTERS2[dev.index] = min(sms // 2, int(cutlass.utils.HardwareInfo(dev.index).get_max_active_clusters(2)))
    return _CLUSTERS2[dev.index]


def split_buffers(dev, ntok: int, nctas: int, rows: int, n: int):
    """gmm_dec w13 ``split``'s buffers: the parts' fp32 workspace (``nctas`` x 2 slots x 256 consumer threads x
    ``ntok`` totals) and the zeroed int32 counters, one a unit ((``rows`` / ``ntok``) x (``n`` / 256) units)."""
    import torch

    ws = _dummy(dev, "split_ws", torch.float32, (nctas * 2 * 256 * ntok,))
    cnt = _dummy(dev, "split_cnt", torch.int32, ((rows // ntok) * (n // 256),))
    return ws, cnt


def _dummy(dev, name, dtype, shape):
    import torch

    key = (dev.index, name, dtype, shape)
    if key not in _DUMMY:
        _DUMMY[key] = torch.zeros(shape, dtype=dtype, device=dev)
    return _DUMMY[key]


_ENGINE_UE8M0: list = []  # is_deep_gemm_e8m0_used(), filled on the first call


class ScaleFormatRefused(NotImplementedError):
    """The call's activation-scale format is not the one this kernel writes (see ``routed_experts``)."""


def routed_experts(x, w13, w13_s, w2, w2_s, topk_weights, topk_ids, out=None, a1=None,
                   cfg13: GmmConfig = GmmConfig("w13"), cfg2: GmmConfig = GmmConfig("w2"),
                   trace13=None, trace2=None, keep=None, ws13=None, ws2=None, act_ue8m0=None, nctas13=None,
                   nctas2=None):
    """The routed-expert call: stock's activation quant and alignment (block
    128), the two grouped GEMMs, stock's ``moe_sum`` (or w2's ``combine``). ``a1``: an already
    quantized (a1q, a1s) pair; ``x`` may then be None if ``out`` is given.
    ``ws13``, ``ws2``: the served call's workspaces (contiguous); (a2q, a2s)
    are carved from ``ws13`` and C3 from ``ws2`` (stock's intermediate cache
    3 lives there too) instead of being allocated. ``keep``: a dict that
    receives the intermediates (for checks). ``nctas13``, ``nctas2``: the
    grids (default: one CTA an SM; probes only).

    Scale formats. The weights' block scales are read as given (fp32, one per 128 x 128 block: the
    checkpoint's own scales, never re-quantized here). The w13 epilogue writes A2 with UE8M0 scales, which is
    stock's MoE rule only when DeepGEMM E8M0 is on (TritonExperts: fused SiLU-mul + UE8M0 group quant then,
    ``silu_and_mul_per_block_quant`` with fp32 scales otherwise). ``act_ue8m0``: the engine's activation-scale
    format for this call (None: ``is_deep_gemm_e8m0_used()``). False is refused with ``ScaleFormatRefused``
    before any work, so a caller falls back to Triton instead of running below the engine's precision.
    Non-fp32 weight scales are refused the same way."""
    if act_ue8m0 is None:
        if not _ENGINE_UE8M0:  # read once: the engine's setting does not change in a process
            from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used
            _ENGINE_UE8M0.append(bool(is_deep_gemm_e8m0_used()))
        act_ue8m0 = _ENGINE_UE8M0[0]
    if not act_ue8m0:
        raise ScaleFormatRefused("fp32 activation scales: the w13 epilogue writes UE8M0 A2 scales; stock's MoE "
                                 "uses fp32 scales when DeepGEMM E8M0 is off (fall back to Triton)")
    if str(w13_s.dtype) != "torch.float32" or str(w2_s.dtype) != "torch.float32":
        raise ScaleFormatRefused(f"weight block scales must be fp32 (got {w13_s.dtype}, {w2_s.dtype})")
    import torch

    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

    E, N13, _ = w13.shape
    H = w2.shape[1]
    topk = topk_ids.shape[1]
    I = N13 // 2
    if a1 is None:
        a1 = per_token_group_quant_fp8(x, BLOCK, use_ue8m0=True)  # act_ue8m0 holds here
    a1q, a1s = a1
    T = a1q.shape[0]
    dev = a1q.device
    dtype = out.dtype if out is not None else x.dtype
    assert cfg13.ntok == cfg2.ntok, (cfg13, cfg2)
    sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, cfg13.ntok or TILE_M, E)
    R = sorted_ids.numel()
    if ws13 is not None:
        b = ws13.reshape(-1).view(torch.uint8)
        nq, ns = R * I, R * (I // BLOCK) * 4
        assert b.numel() >= nq + ns, (b.numel(), nq + ns)
        a2q = b[:nq].view(torch.float8_e4m3fn).view(R, I)
        a2s = b[nq:nq + ns].view(torch.float32).view(R, I // BLOCK)
    else:
        a2q = torch.empty((R, I), dtype=torch.float8_e4m3fn, device=dev)
        a2s = torch.empty((R, I // BLOCK), dtype=torch.float32, device=dev)
    tw = topk_weights.reshape(-1).to(torch.float32)
    numel = T * topk
    if cfg13.epilogue == "bf16":  # timing probe: w2 below reads the unwritten a2q
        ic1 = torch.empty((R, N13), dtype=torch.bfloat16, device=dev)
        grouped_gemm(cfg13, a1q, a1s, w13, w13_s, sorted_ids, expert_ids, num_post, tw, ic1, a2s, numel, topk,
                     trace=trace13, nctas=nctas13)
    else:
        grouped_gemm(cfg13, a1q, a1s, w13, w13_s, sorted_ids, expert_ids, num_post, tw, a2q, a2s, numel, topk,
                     trace=trace13, nctas=nctas13)
    if ws2 is not None:
        assert ws2.dtype == dtype and ws2.numel() >= numel * H, (ws2.dtype, ws2.numel(), numel * H)
        c3 = ws2.reshape(-1)[:numel * H].view(numel, H)
    else:
        c3 = torch.empty((numel, H), dtype=dtype, device=dev)
    dummy_s = _dummy(dev, "outs", torch.float32, (1, 1))
    if out is None:
        out = torch.empty((T, H), dtype=dtype, device=dev)
    if cfg2.combine:
        # w2 writes ``out`` itself (stock moe_sum's arithmetic); its counters are zero again after each call
        cnt = _dummy(dev, "combine_cnt", torch.int32, (T, H // 256))
        grouped_gemm(cfg2, a2q, a2s, w2, w2_s, sorted_ids, expert_ids, num_post, tw, c3, dummy_s, numel, topk,
                     trace=trace2, y=out, cnt=cnt, nctas=nctas2)
    else:
        grouped_gemm(cfg2, a2q, a2s, w2, w2_s, sorted_ids, expert_ids, num_post, tw, c3, dummy_s, numel, topk,
                     trace=trace2, nctas=nctas2)
        ops.moe_sum(c3.view(T, topk, H), out)
    if keep is not None:
        keep.update(a1q=a1q, a1s=a1s, sorted_ids=sorted_ids, expert_ids=expert_ids, num_post=num_post,
                    a2q=a2q, a2s=a2s, c3=c3)
    return out


def fse_pack(w13, w13_s, w2, w2_s, sh_w13, sh_w13_s, sh_w2, sh_w2_s):
    """The shared expert as one more routed expert (index E), as vLLM's fused shared experts (AITER FSE,
    ``maybe_fuse_shared_experts``) pack it: (E + 1, ...) copies of the routed weights and block scales with
    the shared expert's appended. The shared MLP's gate_up rows are [gate; up], the routed w13's layout."""
    import torch

    def cat(r, s):
        assert tuple(s.shape) == tuple(r.shape[1:]), (tuple(r.shape), tuple(s.shape))
        if r.dtype == torch.float8_e4m3fn:  # cat on the bytes (fp8 cat is not implemented everywhere)
            out = torch.cat([r.view(torch.uint8), s.contiguous().view(torch.uint8).unsqueeze(0)])
            return out.view(torch.float8_e4m3fn)
        assert r.dtype == s.dtype == torch.float32, (r.dtype, s.dtype)
        return torch.cat([r, s.contiguous().unsqueeze(0)])

    return cat(w13, sh_w13), cat(w13_s, sh_w13_s), cat(w2, sh_w2), cat(w2_s, sh_w2_s)


def fse_route(topk_ids, topk_weights, sgw, num_experts: int):
    """Routing for ``fse_pack``'s weights: slot k (after the routed slots) is expert ``num_experts`` (the
    shared expert) for every token, weighted by ``sgw`` = sigmoid(shared_expert_gate(x)) (T, 1) in fp32,
    which scales the shared expert's down output in the w2 epilogue as a routed weight does."""
    import torch

    T = topk_ids.shape[0]
    ids = torch.cat([topk_ids, torch.full((T, 1), num_experts, dtype=topk_ids.dtype, device=topk_ids.device)], 1)
    tw = torch.cat([topk_weights.float(), sgw.float().reshape(T, 1)], 1)
    return ids.contiguous(), tw.contiguous()
