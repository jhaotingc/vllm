# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed experts at decode M 32-128 on SM90 (CuTe DSL): FC1, FC2 and the combine in one persistent launch.

The work is gmm_dec's swap-AB items (weights as the wgmma M operand, a 16-row chunk of one expert's sorted slots as
N), taken from one queue in a single launch:

* an FC1 item is (chunk c, intermediate group g): the gate tile g and the up tile G + g of the chunk's expert over
  K = H (H / 128 stages). Its epilogue is gmm_dec's w13 epilogue (SiLU-mul, transposed staging, the per-(row,
  group) UE8M0 scale and FP8 quant) into ``h8`` / ``hs`` (sorted rows); then E_H[c] += 1;
* an FC2 item is (chunk c, 256 output rows o) over K = I (I / 128 stages). Its weight tiles are issued before it
  waits for E_H[c] == G (every group of the chunk written). Its epilogue stores ``acc * router weight`` in fp32 to
  the slots' partial rows ``P[sid, o*256:(o+1)*256]``;
* the combine: the last of a (token, o)'s ``topk`` partials to arrive sums them in slot order
  k = 0..topk-1 and writes ``y[t, o*256:]`` in bf16 (RNE): in float64 then one fp32 rounding (``sum64``), or in
  fp32 adds (``sum64`` False, the T >= 32 build: f64 cost 1.0-2.1 us a layer on the edge chain,
  against a 0.5 us budget). Either way the order is fixed, so the result is deterministic and does not depend
  on which CTA arrives last; each is bitwise to its torch reference (``combine_ref``).

Roles (32 * (9 + ne) threads): consumer warps 0-7 (two warpgroups: wgmma, promotion, epilogues), the producer warp 8
(the queue ticket, TMA weight tiles, cp.async token rows and each stage's scales), the edge warps 9 .. 8 + ne (every
gpu-scope release and the combine). Consumers never issue a gpu-scope release, because a release waits for the SM's
in-flight bulk copies: gmm_dec's consumer-side combine measured +4 to +9 us a layer. Consumers hand
each finished item to the edge warps through a shared-memory queue; every edge warp reads every entry. Edge warp e
takes the FC1 releases of the entries it ranks e (mod ne) and, of each FC2 item, the slots j = e (mod ne): their
counter atomics and the combines they finish. Each is a chain of dependent gpu-scope round trips (measured: about
3 us a release, 4-5 us a combined row under the weight stream), so ne chains overlap and the last item's rows split
ne ways (one edge warp alone ended 16-38 us after consumers).

Queue: ticket n of 12 nC (nC = num_post / 16 chunks; the 12 assumes G = 4 and H / 256 = 8). With lag L (0: L = nC):
FC1 of chunks 0..L-1, then blocks of 12 (FC1 of chunk L + s, groups 0-3; FC2 of chunk s, blocks 0-7), then FC2 of
the last L chunks, chunk-major (a chunk's 8 blocks together; ``omajor``: block-major, every chunk's block 0, then
block 1, ..., which measured 6-42 us slower). A CTA's first ticket is its index, then one atomic ticket a
step, taken one item ahead. With
``nf`` > 0 the chunk order is rotated so the shared expert's chunks (the last nf in moe_align's order, expert E - 1
of a fused-shared-expert pack) come first. Deadlock-free on a resident grid: an FC2 item waits only for FC1 items of
lower tickets, and a CTA runs its tickets in increasing order, so the lowest waiting ticket's producers are never
waiting themselves.

Stages: two 128 x 128 FP8 weight tiles (TMA, 32 KiB) plus the chunk's 16 rows of the 128-K block (cp.async, 2 KiB,
zero-filled past the valid slots) plus the stage's scales (cp.async: 16 row scales, 2 tile scales), so the
consumer's K loop reads nothing from global memory. The item and K loops are dynamic (compact code). With ``cap``
> 0 a stage has two barriers (its weight tiles; its rows and scales) and the producer issues stage n's tiles only
after stage n - cap's landed: at most cap x 32 KiB in flight a CTA, so every dependent global round trip (E_H, the
counters, the combine's loads) waits behind a shorter queue. The routing metadata (sorted ids, chunk experts,
router weights) is copied to shared memory once after the PDL wait (``smeta``): no item waits on a global load for
its expert or slot ids.

Numerics: the products, the promotion order and the FC1 epilogue are gmm_dec d16's: h8 / hs equal d16's A2 and its
scales bit for bit, and bf16(P) equals d16's C3. The combine's float64 sum is the reference contract.

Counters: the last CTA out resets the queue ticket, the exit counter and E_H; the last arriver of each (token, o)
resets its counter. Every counter is zero between calls (CUDA-graph replayable).

Trace (``RgConfig.trace``): int64 slots a CTA (TRACE); clocks are SM clocks summed over the CTA's items.
"""

import os
import sys


def _preload_modules(argv):
    """Self-test: ``--modules name=path,...`` loads the given files under their module names before the imports
    below (in order: gmm_kernel first, gmm_dec imports it)."""
    if "--modules" not in argv:
        return
    import importlib.util

    for item in argv[argv.index("--modules") + 1].split(","):
        name, path = item.split("=", 1)
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)


if __name__ == "__main__":
    _preload_modules(sys.argv)

from dataclasses import dataclass, replace  # noqa: E402

import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
import cutlass.utils as utils  # noqa: E402
import cutlass.utils.hopper_helpers as sm90_utils  # noqa: E402
from cuda.bindings.driver import CUstream  # noqa: E402
from cutlass import Float8E4M3FN, Float32, Float64, Int32, Int64, const_expr  # noqa: E402
from cutlass._mlir.dialects import llvm  # noqa: E402
from cutlass.cute.nvgpu import cpasync, warpgroup  # noqa: E402
from cutlass.cutlass_dsl import T, dsl_user_op  # noqa: E402

from .gmm_dec import (  # noqa: E402
    WT,
    _atom_add_acq_rel,
    _issue,
    _ldg_cg_v4f,
    _lds_i32,
    _promote_cols,
    _st_relaxed_gpu,
    _stg_v2,
    _sts_i32,
    _stsm_x4_trans,
)
from .gmm_kernel import (  # noqa: E402
    BLOCK,
    _set_regs,
    _absmax,
    _asm,
    _bar_sync,
    _bf16_hi,
    _bf16_lo,
    _bf16x2,
    _clock,
    _clock64,
    _cp_async_16,
    _cp_async_wait_all,
    _e4m3x4,
    _fence_proxy_async,
    _globaltimer,
    _lds_v4,
    _rcp_pow2,
    _silu_mul2,
    _smid,
    _stg_v4,
    _ue8m0,
    _v,
)

PRODUCER_WARP = 8
EDGE_WARP = 9  # the first edge warp (RgConfig.ne of them)
EDGE_BAR = 2  # named barrier of the edge warps (trace only)
ETR_WORDS = 4 * 8  # the edge warps' trace values: 4 words a warp, up to 8 warps
EVICT_FIRST = 0x12F0000000000000  # CUTLASS CacheHintSm90::EVICT_FIRST (the TMA copies' L2 cache-policy operand)
NTOK = 16
EPI_BAR = 1  # named barrier of the 256 consumer threads
QI = 4  # item queue (producer -> consumers): bounded by the ring, an item has >= 4 stages
QE = 8  # hand-off queue (consumers -> edge warp)
META = 32  # fp32 words a stage: [0, 16) the row scales, 16 / 17 the two weight tiles' scales
STG_ROW = 2 * WT + 16  # FC1 staging: token rows of 128 bf16, padded 16 B (gmm_dec's w13 rows)
CROW = WT + 16  # FC1 fp32-form staging: token rows of 128 e4m3 codes, padded 16 B
CST_BYTES = NTOK * CROW  # then the (token, warp) partial maxima, fp32, inside the same staging region
assert CST_BYTES + NTOK * 8 * 4 <= NTOK * STG_ROW
FP8_MAX = 448.0
QUANT_EPS = 1e-10  # per_token_group_quant_fp8's eps
SMEM_LIMIT = 227 * 1024
TRACE_SLOTS = 32
WAIT_LIMIT_NS = 1_000_000_000  # a stuck wait traps instead of holding the GPU
TRACE = {  # slot: what (ns: %globaltimer; clk: SM clocks summed over the CTA's items)
    "cons_start_ns": 0, "first_full_ns": 1, "cta_end_ns": 2, "n_fc1": 3, "n_fc2": 4, "smid": 5, "clk_start": 6,
    "clk_end": 7, "c_wait": 8, "c_mma": 9, "c_promo": 10, "c_epi1": 11, "p_empty_wait": 12, "prod_end_ns": 13,
    "p_poll": 14, "c_epi2": 15, "e_busy": 16, "e_cmb": 17, "edge_end_ns": 18, "e_rows": 19, "p_stages": 20,
    "c_post": 21, "c_handoff": 22, "e_rel": 23, "cons_end_ns": 24, "p_items": 25, "p_issue": 26, "p_cap": 27,
}
# with ne > 1 edge warps: e_busy is the busiest warp's, e_cmb and e_rows sum over the warps, e_rel is their mean (a
# warp's release and atomic clocks), edge_end_ns is after the last edge warp's last item
# routing metadata staged in shared memory (RgConfig.smeta), sized for T * topk <= TW_MAX (M <= 128 rows, topk 9):
# moe_align's padded rows are at most T * topk + E * 15 (5007 at E 257)
R_MAX = 5120
XC_MAX = R_MAX // NTOK
TW_MAX = 1152
# the fused front in this launch (RgConfig.front): the MoE front (front.py) on the consumer warps (ltid = tid),
# its own named barrier, 132 CTAs (128 route, all build the tables); the scratch it keeps until post returns aliases
# the ring (sW0 | sW1 | sX | stg, contiguous) and, past that, fpad
FRONT_BAR = 3
FRONT_CTAS = 132
FRONT_TB = 8  # the front's tokens a block (WideConfig.tb's default)
FRONT_ROW = 4096  # a bf16 row of 2048 (y rows, router rows)
FRONT_HIST = 288
FRONT_OPTS = {"merge": {"fast_rank": True, "merge_rank": True}, "fast": {"fast_rank": True},
              "g5": {"gate5": True}, "wt": {"wt": True}, "nacc2": {"nacc": 2}, "nacc4": {"nacc": 4},
              "ax2": {"ax2": True}, "swl": {"stab_wlate": True}, "spre": {"stab_pre": True},
              "ep": {"ex_par": True},  # ep: E_X in two parities (a fixed target M; avoids a cross-launch hazard)
              "wsm": {"w_smem": True}}  # wsm: the norm weight and the gate row in shared memory


def _front_nbar(fopts: str) -> int:
    """The front's mbarrier words in rg's barrier array: its router-rows mbarrier and trace word, (wsm) its weight
    rows' mbarrier (the front's mbar + 2), then rg's fdone."""
    return 4 if "wsm" in fopts.split(".") else 3


def _round(n: int, a: int) -> int:
    return -(-n // a) * a


def front_geom(M: int, fopts: str = "", topk: int = 9, experts: int = 256) -> dict:
    """The front's shared memory at M (its __init__ / smem_plan arithmetic, checked against the instance when a
    kernel is built): the tables' entries (sid16 scap, xc ccap, tws slots) and the scratch buffers in carve order
    (y rows, router rows, partial logits, counts, offsets, packed ids; the router-rows mbarrier lives with rg's)."""
    ntok = NTOK
    scap = _round(M * topk + (experts + 1) * (ntok - 1), 8)
    ccap = _round(scap // ntok, 8)
    nb = M // FRONT_TB
    eb = experts // (128 // nb)
    ep = max(16, eb)
    kp = 8 if "wt" in fopts.split(".") else 8 // (ep // 16)
    rr = eb + (2 if "wsm" in fopts.split(".") else 0)  # (wsm) the norm weight's and the gate's rows after the router's
    scratch = [(FRONT_TB * FRONT_ROW, 128), (rr * FRONT_ROW, 128), (4 * kp * ep * FRONT_TB, 16),
               (4 * FRONT_HIST, 16), (4 * FRONT_HIST, 16), (2 * M * 4, 16)]
    offs, size = [], 0
    for nbytes, align in scratch:
        size = _round(size, align)
        offs.append(size)
        size += nbytes
    return {"scap": scap, "ccap": ccap, "slots": M * topk, "scratch": scratch, "offs": offs, "need": size}


@dataclass(frozen=True)
class RgConfig:
    stages: int = 5
    lag: int = 0  # FC1 chunks ahead of the first FC2 item (0: every FC1 item first)
    fse_first: bool = True  # with a fused-shared-expert pack: its chunks first
    sum64: bool = True  # the combine in float64; False: fp32 adds in slot order (deterministic; the T >= 32 build)
    ue8m0: bool = False  # True: UE8M0 activation scales and gmm_dec's bf16 epilogue (d16's bits; outside the
    # fp32-scale format, kept as a bitwise check against d16). False: fp32 scales
    nc: bool = True  # the fp32 epilogue's divisions without the slow-path CALL (_div_rn_nc); False: div.rn.f32
    omajor: bool = False  # FC2 tickets o-major (every chunk's block o, then o + 1; slower); False: chunk-major
    # (a chunk's 8 blocks together), default
    smeta: bool = True  # sorted ids, chunk experts and router weights staged in shared memory once (after the
    # PDL wait); False: read from global memory where used
    cap: int = 0  # > 0: at most cap stages' weight tiles in flight a CTA (the producer waits for stage n - cap's
    # tiles before issuing stage n); 0: the ring's depth
    ne: int = 1  # edge warps (1, 2, 3, 4, 7 or 8): FC1 releases by entry rank, FC2 slots j = e (mod ne); 3 and 7
    # split an item's 16 slots unevenly (6/5/5, 3/3/2/2/2/2/2) but make the CTA whole warp groups (12 or 16 warps)
    evict_first: bool = False  # the weight TMA loads with an L2 evict_first cache hint (read once a step, so they
    # need not displace other parts' L2 lines); False: no hint (the default build's code is unchanged)
    front: int = 0  # > 0: the fused front at M = front tokens in this launch, on the consumer warps before
    # their items (norm, router, gate, top-8, the FP8 rows to global, and stab: each CTA's own sorted-slot tables in
    # shared memory, ascending tokens, the shared expert's chunks first); the kernel's routing, router weights and x
    # rows are then the front's. 0: they are inputs (moe_align, the stock quant)
    fopts: str = ""  # the front's WideConfig options, '.'-joined (FRONT_OPTS)
    trace: bool = False
    pdl: bool = True
    rsplit: int = 0  # > 0 ('-r<N>'): setmaxnreg split after the barrier init: the consumer warp groups (0-1) rise to N
    # registers, the others (producer, edge warps) fall to rother(); needs whole warp groups (ne 3 or 7) and mb1.
    # Not useful yet: the roles rejoin between their blocks (the PDL wait, the front's post), and a compile of
    # s5-w7-...-x128-...-r168 spilled more than without the split (344 B stack against 168), so ptxas holds code
    # either role reaches to the lower count; it needs one branch per role from the split to the tail
    mb1: bool = True  # launch with min_blocks_per_mp=1 (PTX .minnctapersm 1, for a
    # persistent 1-CTA/SM kernel; ptxas schedules for latency); False ('-nm'): no occupancy hint (earlier builds)
    shx: bool = False  # ('-sx') the shared expert, id E - 1 of the tables, read in place from its own tensors (the
    # module's gate_up / down weights and scales: two more TMA descriptors and scale bases, picked per item by the
    # producer); the routed tensors hold E - 1 experts. False: a fused-shared-expert pack (or no shared expert)

    def ring_bytes(self) -> int:
        """sW0 | sW1 | sX | stg: contiguous in SharedStorage (1024-aligned sizes), the front scratch's home."""
        return self.stages * (2 * WT * BLOCK + NTOK * BLOCK) + NTOK * STG_ROW

    def fpad_bytes(self) -> int:
        """Front scratch past the ring (16 when the ring holds it all)."""
        if not self.front:
            return 16
        return max(16, _round(front_geom(self.front, self.fopts)["need"] - self.ring_bytes(), 16))

    def smem_bytes(self) -> int:
        s = self.stages
        if self.front:
            fg = front_geom(self.front, self.fopts)
            tables = 2 * fg["scap"] + 2 * fg["ccap"] + 4 * fg["slots"] + 3 * 16 + 8 * _front_nbar(self.fopts)
        else:
            tables = 4 * (R_MAX + XC_MAX + TW_MAX)
        return (s * (2 * WT * BLOCK + NTOK * BLOCK + META * 4) + NTOK * STG_ROW + 8 * (3 * s + QI + 2 * QE)
                + tables + 3 * 1024 + 3 * 16 + 4 * ETR_WORDS + 16 + self.fpad_bytes() + 16)

    def threads(self) -> int:
        return 32 * (EDGE_WARP + self.ne)

    def rother(self) -> int:
        """The producer / edge warp groups' registers under rsplit: what the launch pool (threads x 65536 /
        threads) leaves after the consumers' 256 x rsplit, a multiple of 8."""
        return (65536 - 256 * self.rsplit) // (self.threads() - 256) // 8 * 8


def config(name: str) -> RgConfig:
    """Variant names: 's5' / 's6' (ring depth), then optional '-l<L>' (lag), '-nf' (shared expert not first),
    '-f32' (fp32 combine: a timing probe), '-np' (no PDL), '-e8' (UE8M0 scales, d16's epilogue: bitwise to d16),
    '-dn' (div.rn.f32 with its slow-path CALL: a control build), '-cm' (FC2 chunk-major), '-gm' (routing
    metadata from global memory), '-c<N>' (N stages' weight tiles in flight), '-om' (FC2 block-major), '-w<N>'
    (N edge warps), '-ef' (weight loads L2 evict_first), '-x<M>' (the fused front at M tokens in this launch),
    '-xo<a.b..>' (its options, FRONT_OPTS), '-sx' (the shared expert read in place: RgConfig.shx). '-cm' (chunk-major)
    is the default and kept as a no-op name."""
    parts = name.split("-")
    assert parts[0][0] == "s", name
    kw = {"stages": int(parts[0][1:])}
    for p in parts[1:]:
        if p.startswith("l"):
            kw["lag"] = int(p[1:])
        elif p == "nf":
            kw["fse_first"] = False
        elif p == "f32":
            kw["sum64"] = False
        elif p == "np":
            kw["pdl"] = False
        elif p == "e8":
            kw["ue8m0"] = True
        elif p == "dn":
            kw["nc"] = False
        elif p == "cm":
            kw["omajor"] = False
        elif p == "ef":
            kw["evict_first"] = True
        elif p == "om":
            kw["omajor"] = True
        elif p.startswith("w"):
            kw["ne"] = int(p[1:])
        elif p == "gm":
            kw["smeta"] = False
        elif p == "nm":
            kw["mb1"] = False
        elif p == "sx":
            kw["shx"] = True
        elif p.startswith("r"):
            kw["rsplit"] = int(p[1:])
        elif p.startswith("xo"):
            kw["fopts"] = p[2:]
        elif p.startswith("x"):
            kw["front"] = int(p[1:])
        elif p.startswith("c"):
            kw["cap"] = int(p[1:])
        else:
            raise ValueError(name)
    cfg = RgConfig(**kw)
    assert cfg.stages >= 4 and cfg.smem_bytes() <= SMEM_LIMIT, (name, cfg.smem_bytes())
    assert 0 <= cfg.cap < cfg.stages, name  # the cap's parity wait needs stage n - cap's slot not yet re-armed
    assert cfg.ne in (1, 2, 3, 4, 7, 8), name  # 3: 12 warps, whose launch cap is 168 registers (the front's need)
    assert cfg.front in (0, 32, 64, 128), name  # the front's stab tables (ntok 16) at the rg widths
    assert all(o in FRONT_OPTS for o in cfg.fopts.split(".") if o) and (cfg.front or not cfg.fopts), name
    assert not (cfg.front and cfg.ue8m0), name  # the front's rows carry fp32 scales only
    # a split needs whole warp groups, the occupancy hint (ptxas ignores setmaxnreg without it: warning C7508), a
    # launch pool the split fits (65536 / threads, the 16-warp cap 128) and room for the others' code (60-94)
    assert not cfg.rsplit or (cfg.threads() % 128 == 0 and cfg.mb1 and cfg.rsplit % 8 == 0
                              and 65536 // cfg.threads() <= cfg.rsplit <= 240 and cfg.rother() >= 64), name
    return cfg


def _front_module():
    """The MoE front (front.py), for the fused-front builds (RgConfig.front > 0)."""
    from .. import front

    return front


# The in-tree front (hopper/moe/front.py) fixes these WideConfig choices and
# drops the fields; rg's forms use exactly these (stab with its late-weight poll and prefill: swl, spre)
FRONT_FIXED = {"ue8m0": False, "ntok": NTOK, "shared_first": True, "ew": "ll", "ll_poll": 1, "tb": FRONT_TB,
               "stab_wlate": True, "stab_pre": True}


def _front_cfg(fw, **kw):
    """fw.WideConfig(**kw): each FRONT_FIXED field given must equal its fixed value and is dropped; a stab
    form must name swl and spre (the front's stab always runs them), so no form is silently changed."""
    for k, v in FRONT_FIXED.items():
        if k in kw:
            assert kw.pop(k) == v, (k, v)
        elif k in ("stab_wlate", "stab_pre"):
            assert not kw.get("stab"), f"the in-tree front's stab always runs {k}: name it (swl / spre)"
    return fw.WideConfig(**kw)


def _front_mkr(fw, fws, dev, tc):
    """The kernel's fMask / fKmap / fRcnt operands: placeholders, never read (the front has no such fields)."""
    return [_front_placeholders(dev)[0]] * 3


def _front_views(fw, out, M: int, fcfg):
    """WideOutputs.views (the front takes no config)."""
    return out.views(M)


# ------------------------------------------------------------------------------------------------ PTX helpers
@dsl_user_op
def _mbar_init(addr, count, *, loc=None, ip=None):
    _asm(None, "mbarrier.init.shared::cta.b64 [$0], $1;", "r,r,~{memory}",
         [_v(addr, Int32, loc, ip), _v(count, Int32, loc, ip)], loc, ip)


@dsl_user_op
def _mbar_arrive(addr, *, loc=None, ip=None):
    _asm(None, "mbarrier.arrive.shared::cta.b64 _, [$0];", "r,~{memory}", [_v(addr, Int32, loc, ip)], loc, ip)


@dsl_user_op
def _mbar_arrive_tx(addr, tx, *, loc=None, ip=None):
    _asm(None, "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r,~{memory}",
         [_v(addr, Int32, loc, ip), _v(tx, Int32, loc, ip)], loc, ip)


@dsl_user_op
def _mbar_try_wait(addr, parity, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), "{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [$1], $2;\n"
                      "selp.u32 $0, 1, 0, p;\n}", "=r,r,r,~{memory}",
                      [_v(addr, Int32, loc, ip), _v(parity, Int32, loc, ip)], loc, ip))


@dsl_user_op
def _lds_u16(addr, *, loc=None, ip=None) -> Int32:
    """A 16-bit shared word, zero-extended (the front's sid16 / xc tables)."""
    return Int32(_asm(T.i32(), "ld.shared.u16 $0, [$1];", "=r,r,~{memory}", [_v(addr, Int32, loc, ip)], loc, ip))


@dsl_user_op
def _cp_async_4(smem_addr, gmem_addr, src_bytes, *, loc=None, ip=None):
    """4-byte global -> shared copy; zero-filled when ``src_bytes`` is 0."""
    _asm(None, "cp.async.ca.shared.global [$0], [$1], 4, $2;", "r,l,r,~{memory}",
         [_v(smem_addr, Int32, loc, ip), _v(gmem_addr, Int64, loc, ip), _v(src_bytes, Int32, loc, ip)], loc, ip)


@dsl_user_op
def _cp_async_arrive_noinc_addr(addr, *, loc=None, ip=None):
    _asm(None, "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];", "r,~{memory}", [_v(addr, Int32, loc, ip)],
         loc, ip)


@dsl_user_op
def _lds_f32(addr, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), "ld.shared.f32 $0, [$1];", "=f,r,~{memory}", [_v(addr, Int32, loc, ip)], loc, ip))


@dsl_user_op
def _atom_add_relaxed(addr, v, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), "atom.relaxed.gpu.global.add.u32 $0, [$1], $2;", "=r,l,r,~{memory}",
                      [_v(addr, Int64, loc, ip), _v(v, Int32, loc, ip)], loc, ip))


@dsl_user_op
def _red_release(addr, v, *, loc=None, ip=None):
    _asm(None, "red.release.gpu.global.add.u32 [$0], $1;", "l,r,~{memory}",
         [_v(addr, Int64, loc, ip), _v(v, Int32, loc, ip)], loc, ip)


@dsl_user_op
def _ld_acquire(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), "ld.acquire.gpu.global.b32 $0, [$1];", "=r,l,~{memory}",
                      [_v(addr, Int64, loc, ip)], loc, ip))


@dsl_user_op
def _stg_f32_if(addr, f, pred, *, loc=None, ip=None):
    """``st.global.f32`` when ``pred`` != 0 (a predicated store: no branch region in the caller)."""
    _asm(None, "{\n.reg .pred p;\nsetp.ne.u32 p, $2, 0;\n@p st.global.f32 [$0], $1;\n}", "l,f,r,~{memory}",
         [_v(addr, Int64, loc, ip), _v(f, Float32, loc, ip), _v(pred, Int32, loc, ip)], loc, ip)


@dsl_user_op
def _nanosleep(ns, *, loc=None, ip=None):
    _asm(None, "nanosleep.u32 $0;", "r,~{memory}", [_v(ns, Int32, loc, ip)], loc, ip)


@dsl_user_op
def _trap(*, loc=None, ip=None):
    _asm(None, "trap;", "~{memory}", [], loc, ip)


@dsl_user_op
def _syncwarp(*, loc=None, ip=None):
    _asm(None, "bar.warp.sync -1;", "~{memory}", [], loc, ip)


@dsl_user_op
def _bar_all(*, loc=None, ip=None):
    """``bar.sync 0`` over the whole CTA (every thread, any edge-warp count)."""
    _asm(None, "bar.sync 0;", "~{memory}", [], loc, ip)


@dsl_user_op
def _bar_named(bar_id, nthreads, *, loc=None, ip=None):
    """``bar.sync`` on named barrier ``bar_id`` of ``nthreads`` threads."""
    _asm(None, "bar.sync $0, $1;", "r,r,~{memory}", [_v(bar_id, Int32, loc, ip), _v(nthreads, Int32, loc, ip)],
         loc, ip)


@dsl_user_op
def _div_rn(a, b, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), "div.rn.f32 $0, $1, $2;", "=f,f,f", [_v(a, Float32, loc, ip), _v(b, Float32, loc, ip)],
                        loc, ip, side_effects=False))


@dsl_user_op
def _div_rn_nc(a, b, *, loc=None, ip=None) -> Float32:
    """a / b equal to div.rn.f32 with no slow-path CALL (rcp.approx, one
    Newton step, two remainder corrections; b >= 2^64 scaled with a by 2^-64; a zero, inf or NaN operand through
    a * rcp.approx(b)). Valid where b is not +-0 or subnormal and a / b is normal, or a = +-0, or an operand is not
    finite. This kernel's sites: g / (1 + exp(-g)) (b in [1, inf]), max(amax, 1e-10) / 448, 1 / scale (scale in
    [2.2e-13, 7.6e35] or inf); each site checked against div.rn.f32 over every float32 input."""
    code = ("{ .reg .f32 s,a1,b1,nb,r,e,r1,q,m,q1,m2,q2,fb; .reg .pred pb,pa; "
            "setp.ge.f32 pb,$2,0f5F800000; selp.f32 s,0f1F800000,0f3F800000,pb; "
            "mul.rn.f32 a1,$1,s; mul.rn.f32 b1,$2,s; "
            "rcp.approx.ftz.f32 r,b1; neg.f32 nb,b1; "
            "fma.rn.f32 e,nb,r,0f3F800000; fma.rn.f32 r1,r,e,r; "
            "mul.rn.f32 q,a1,r1; fma.rn.f32 m,nb,q,a1; fma.rn.f32 q1,m,r1,q; "
            "fma.rn.f32 m2,nb,q1,a1; fma.rn.f32 q2,m2,r1,q1; "
            "mul.rn.f32 fb,a1,r; "
            "testp.finite.f32 pa,$1; testp.finite.f32 pb,$2; and.pred pa,pa,pb; "
            "setp.ne.and.f32 pa,$1,0f00000000,pa; "
            "selp.f32 $0,q2,fb,pa; }")
    return Float32(_asm(T.f32(), code, "=f,f,f", [_v(a, Float32, loc, ip), _v(b, Float32, loc, ip)], loc, ip,
                        side_effects=False))


@dsl_user_op
def _sts_f32(addr, f, *, loc=None, ip=None):
    _asm(None, "st.shared.f32 [$0], $1;", "r,f,~{memory}", [_v(addr, Int32, loc, ip), _v(f, Float32, loc, ip)], loc, ip)


@dsl_user_op
def _sts_b8(addr, w, *, loc=None, ip=None):
    """The low byte of ``w`` to shared memory."""
    _asm(None, "st.shared.b8 [$0], $1;", "r,r,~{memory}", [_v(addr, Int32, loc, ip), _v(w, Int32, loc, ip)], loc, ip)


@dsl_user_op
def _lds_v4f(addr, *, loc=None, ip=None):
    res = _asm(llvm.StructType.get_literal([T.f32()] * 4), "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
               "=f,=f,=f,=f,r,~{memory}", [_v(addr, Int32, loc, ip)], loc, ip)
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _e4m3x2(lo, hi, *, loc=None, ip=None) -> Int32:
    """Two values to e4m3 (RN, saturating): ``lo`` in bits 0-7, ``hi`` in bits 8-15."""
    code = "{\n.reg .b16 q;\ncvt.rn.satfinite.e4m3x2.f32 q, $2, $1;\ncvt.u32.u16 $0, q;\n}"
    return Int32(_asm(T.i32(), code, "=r,f,f", [_v(lo, Float32, loc, ip), _v(hi, Float32, loc, ip)], loc, ip,
                      side_effects=False))


@cute.jit
def _wait(addr: Int32, parity: Int32):
    """mbarrier wait on ``parity``, bounded in wall time (traps after WAIT_LIMIT_NS)."""
    done = _mbar_try_wait(addr, parity)
    if done == 0:
        t_w = _globaltimer()
        while done == 0:
            done = _mbar_try_wait(addr, parity)
            if done == 0:
                if _globaltimer() - t_w > Int64(WAIT_LIMIT_NS):
                    _trap()


def _decode(n, nC, L, rot, omajor):
    """Ticket n -> item code c * 16 + fc1 * 8 + sub (module docstring's order, the chunk rotated by ``rot``).
    Branch-free: the three ranges' values are all formed and selected. ``omajor`` (trace time): the last range's
    FC2 items block-major over its L chunks, else chunk-major."""
    a4 = 4 * L
    mid = a4 + 12 * (nC - L)
    m = n - a4
    s = m // 12
    e = m - 12 * s
    mc = n - mid
    if omajor:
        mq = mc // L
        jc = nC - L + (mc - L * mq)
        subc = mq
    else:
        mq = mc // 8
        jc = nC - L + mq
        subc = mc - 8 * mq
    in_a = n < a4
    in_m = n < mid
    e1 = e < 4
    fc1 = cutlass.select_(in_a, Int32(1), cutlass.select_(in_m, cutlass.select_(e1, Int32(1), Int32(0)), Int32(0)))
    j = cutlass.select_(in_a, n // 4, cutlass.select_(in_m, cutlass.select_(e1, L + s, s), jc))
    sub = cutlass.select_(in_a, n - 4 * (n // 4), cutlass.select_(in_m, cutlass.select_(e1, e, e - 4), subc))
    c = j + rot
    c = cutlass.select_(c >= nC, c - nC, c)
    return c * 16 + fc1 * 8 + sub


class Sm90RoutedFp8Moe:
    """One persistent launch of the routed experts' FC1, FC2 and combine (module docstring) for fixed weight shapes;
    the token count and the sorted-row count are runtime shapes."""

    def __init__(self, cfg: RgConfig, num_experts: int, hidden: int, inter: int, topk: int):
        assert cfg.smem_bytes() <= SMEM_LIMIT, cfg
        assert hidden == 2048 and inter == 512, (hidden, inter)  # the queue's 12 items a chunk: G 4, O 8
        self.cfg = cfg
        self.S = cfg.stages
        self.E = num_experts
        self.H = hidden
        self.I = inter
        self.topk = topk
        self.G = inter // BLOCK  # intermediate groups (FC1 items a chunk)
        self.O = hidden // 256  # 256-row output blocks (FC2 items a chunk)
        self.kb1 = hidden // BLOCK  # FC1 128-K blocks
        self.kb2 = inter // BLOCK  # FC2 128-K blocks
        assert self.kb2 <= cfg.stages, "FC2 issues all its weight stages before its readiness wait"
        self.tp = 256 // NTOK  # FC1 quant: threads a token row (16)
        self.ept = WT // self.tp  # FC1 quant: elements a thread (8)
        self.fr = cfg.front > 0
        if self.fr:
            fw = _front_module()
            assert topk == fw.SLOTS and num_experts == fw.EXPERTS + 1 and hidden == fw.HIDDEN, (num_experts, topk)
            assert fw.THREADS == 32 * PRODUCER_WARP and fw.ROW == FRONT_ROW and fw.HIST == FRONT_HIST
            kw = {}
            for o in [o for o in cfg.fopts.split(".") if o]:
                kw.update(FRONT_OPTS[o])
            self.fcfg = _front_cfg(
                fw, tokens=cfg.front, ue8m0=False, ntok=NTOK, shared_first=True, ew="ll", ll_poll=1, tables=True,
                stab=True, ctas=FRONT_CTAS, bar_id=FRONT_BAR, tb=FRONT_TB, instrument=False, tready=False, **kw)
            self.front = fw.Sm90MoEFrontWide(self.fcfg)
            self.fjb = fw.JB  # the norm and gate rows' words a lane / 2
            self.fload = fw.load_words  # (the front's primitive: a mutable global load, never hoisted)
            self.fg = front_geom(cfg.front, cfg.fopts, topk, fw.EXPERTS)
            plan = self.front.smem_plan()
            # carve order: y rows, router rows, partials, counts, offsets, mbarrier (ours), packed ids, then the
            # tables sid16 / xc / tws / nC
            assert [plan[i] for i in (0, 1, 2, 3, 4, 6)] == self.fg["scratch"], (plan, self.fg)
            assert plan[7:] == ((2 * self.fg["scap"], 16), (2 * self.fg["ccap"], 16), (4 * self.fg["slots"], 16),
                                (16, 16)), plan
            assert self.front.scap == self.fg["scap"] and self.front.ccap == self.fg["ccap"]
            assert self.fg["need"] <= cfg.ring_bytes() + cfg.fpad_bytes(), (self.fg, cfg)

    @cute.jit
    def __call__(
        self,
        mA1: cute.Tensor,  # (T, H) fp8: x quantized
        mA1s: cute.Tensor,  # (T, H/128) fp32
        mB13: cute.Tensor,  # (E * 2I, H) fp8, K-major
        mB13s: cute.Tensor,  # (E, 2I/128, H/128) fp32
        mB2: cute.Tensor,  # (E * H, I) fp8, K-major
        mB2s: cute.Tensor,  # (E, H/128, I/128) fp32
        mSh13: cute.Tensor,  # (shx) the shared expert's gate_up (2I, H) fp8, K-major; else mB13 again (unread)
        mSh13s: cute.Tensor,  # (shx) its scales (2I/128, H/128) fp32; else mB13s again
        mSh2: cute.Tensor,  # (shx) its down (H, I) fp8, K-major; else mB2 again
        mSh2s: cute.Tensor,  # (shx) its scales (H/128, I/128) fp32; else mB2s again
        mSorted: cute.Tensor,  # (R,) int32: moe_align's sorted slot ids (block 16)
        mExpert: cute.Tensor,  # (R/16,) int32
        mNumPost: cute.Tensor,  # (1,) int32
        mTw: cute.Tensor,  # (T * topk,) fp32 router weights
        mH8: cute.Tensor,  # (R, I) fp8 out: the intermediate in sorted rows
        mHs: cute.Tensor,  # (R, I/128) fp32 out
        mP: cute.Tensor,  # (T * topk, H) fp32: the slots' weighted partials
        mY: cute.Tensor,  # (T, H) bf16 out
        mEH: cute.Tensor,  # (>= R/16,) int32, zero between calls
        mCnt: cute.Tensor,  # (T, H/256) int32, zero between calls
        mCtl: cute.Tensor,  # (4,) int32: [ticket, exit], zero between calls
        mTrace: cute.Tensor,  # (nctas, TRACE_SLOTS) int64
        fS: cute.Tensor,  # the front's operands (cfg.front; otherwise unused placeholders), compile_front's order:
        fNw: cute.Tensor,  # s (M, H) fp32 the residual sum, the norm weight, router (256, H), shared gate (bf16),
        fRw: cute.Tensor,
        fSgr: cute.Tensor,
        fXq: cute.Tensor,  # its FP8 rows (uint8; mA1 is the same memory) and scales (mA1s), ids and weights [M][9],
        fXs: cute.Tensor,
        fIds: cute.Tensor,
        fTw: cute.Tensor,
        fSrt: cute.Tensor,  # sorted rows / block ids (unused under stab), the padded total (CTA 0 stores it),
        fEid: cute.Tensor,
        fNpost: cute.Tensor,
        fHn: cute.Tensor,  # then its workspace: dump rows, Lamport logits, E_W bitmaps, kmap, ranked counters,
        fLl: cute.Tensor,
        fMask: cute.Tensor,
        fKmap: cute.Tensor,
        fRcnt: cute.Tensor,
        fIdl: cute.Tensor,  # (ll) packed ids and weights,
        fTww: cute.Tensor,
        fXcnt: cute.Tensor,  # the E_X counter (M a call),
        fState: cute.Tensor,  # the per-CTA call counters (the Lamport parity),
        fLg: cute.Tensor,  # dump logits, trace, probe (an uninstrumented front never writes them)
        fTrace: cute.Tensor,
        fPr: cute.Tensor,
        numel: Int32,  # T * topk
        nf: Int32,  # chunks of the shared expert to run first (0: none)
        lag: Int32,  # 0: nC
        eps: Float32,  # (front) the norm's epsilon
        nctas: Int32,
        stream: CUstream,
    ):
        S = self.S
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            Float8E4M3FN, Float8E4M3FN, warpgroup.OperandMajorMode.K, warpgroup.OperandMajorMode.K, Float32,
            (2, 1, 1), (64, NTOK),
        )
        tiled_mma0 = sm90_utils.make_trivial_tiled_mma(
            Float8E4M3FN, Float8E4M3FN, warpgroup.OperandMajorMode.K, warpgroup.OperandMajorMode.K, Float32,
            (2, 1, 1), (64, NTOK),
        )
        w_layout = sm90_utils.make_smem_layout_a(utils.LayoutEnum.ROW_MAJOR, (WT, NTOK, BLOCK), Float8E4M3FN, S)
        x_layout = sm90_utils.make_smem_layout_b(utils.LayoutEnum.ROW_MAJOR, (WT, NTOK, BLOCK), Float8E4M3FN, S)
        tma_w13, mB13_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mB13, cute.slice_(w_layout, (None, None, 0)), (WT, BLOCK)
        )
        tma_w2, mB2_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mB2, cute.slice_(w_layout, (None, None, 0)), (WT, BLOCK)
        )
        # (shx) the shared expert's descriptors; otherwise the routed ones again (never issued)
        if const_expr(self.cfg.shx):
            tma_s13, mS13_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), mSh13, cute.slice_(w_layout, (None, None, 0)), (WT, BLOCK)
            )
            tma_s2, mS2_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), mSh2, cute.slice_(w_layout, (None, None, 0)), (WT, BLOCK)
            )
        else:
            tma_s13, mS13_tma, tma_s2, mS2_tma = tma_w13, mB13_tma, tma_w2, mB2_tma
        stg_bytes = NTOK * STG_ROW
        # (front) + the router rows' mbarrier and its trace word (the front's mbar[2]) and fdone (count 8: each
        # consumer warp once its front is done and fenced to the async proxy)
        nbar = 3 * S + QI + 2 * QE + (_front_nbar(self.cfg.fopts) if const_expr(self.fr) else 0)
        # the routing tables: the front's sid16 / xc (16-bit) / tws, or the staged copies of moe_align's (smeta)
        tdt = cutlass.Int16 if const_expr(self.fr) else Int32
        n_sid = self.fg["scap"] if const_expr(self.fr) else R_MAX
        n_xc = self.fg["ccap"] if const_expr(self.fr) else XC_MAX
        n_tw = self.fg["slots"] if const_expr(self.fr) else TW_MAX
        n_fpad = self.cfg.fpad_bytes()  # (a field's name in the struct body would shadow it)
        assert cute.cosize(w_layout) == S * WT * BLOCK and cute.cosize(x_layout) == S * NTOK * BLOCK

        @cute.struct
        class SharedStorage:
            bars: cute.struct.MemRange[cutlass.Int64, nbar]
            rsort: cute.struct.Align[cute.struct.MemRange[tdt, n_sid], 16]
            rexp: cute.struct.Align[cute.struct.MemRange[tdt, n_xc], 16]
            rtw: cute.struct.Align[cute.struct.MemRange[Float32, n_tw], 16]
            sq: cute.struct.MemRange[Int32, QI]
            seq: cute.struct.MemRange[Int32, QE]
            flg: cute.struct.MemRange[Int32, 4]
            etr: cute.struct.Align[cute.struct.MemRange[Int32, ETR_WORDS], 16]  # edge warps' trace values (ne > 1)
            fnc: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]  # (front) nC
            meta: cute.struct.Align[cute.struct.MemRange[Float32, S * META], 16]
            # sW0 | sW1 | sX | stg | fpad are contiguous (sizes multiples of their successors' alignments): the
            # front's scratch (front_geom) from sW0 on
            sW0: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, cute.cosize(w_layout)], 1024]
            sW1: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, cute.cosize(w_layout)], 1024]
            sX: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, cute.cosize(x_layout)], 1024]
            stg: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, stg_bytes], 128]
            fpad: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, n_fpad], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            mA1, mA1s, tma_w13, mB13_tma, mB13s, tma_w2, mB2_tma, mB2s, tma_s13, mS13_tma, mSh13s, tma_s2, mS2_tma,
            mSh2s, mSorted, mExpert, mNumPost, mTw, mH8, mHs,
            mP, mY, mEH, mCnt, mCtl, mTrace, fS, fNw, fRw, fSgr, fXq, fXs, fIds, fTw, fSrt, fEid, fNpost, fHn, fLl,
            fMask, fKmap, fRcnt, fIdl, fTww, fXcnt, fState, fLg, fTrace, fPr, numel, nf, lag, eps, tiled_mma,
            tiled_mma0, w_layout, x_layout,
        ).launch(grid=[nctas, 1, 1], block=[self.cfg.threads(), 1, 1], stream=stream, use_pdl=self.cfg.pdl,
                 **({"min_blocks_per_mp": 1} if self.cfg.mb1 else {}))

    @cute.kernel
    def kernel(
        self,
        mA1: cute.Tensor,
        mA1s: cute.Tensor,
        tma_w13: cute.CopyAtom,
        mB13_tma: cute.Tensor,
        mB13s: cute.Tensor,
        tma_w2: cute.CopyAtom,
        mB2_tma: cute.Tensor,
        mB2s: cute.Tensor,
        tma_s13: cute.CopyAtom,
        mS13_tma: cute.Tensor,
        mSh13s: cute.Tensor,
        tma_s2: cute.CopyAtom,
        mS2_tma: cute.Tensor,
        mSh2s: cute.Tensor,
        mSorted: cute.Tensor,
        mExpert: cute.Tensor,
        mNumPost: cute.Tensor,
        mTw: cute.Tensor,
        mH8: cute.Tensor,
        mHs: cute.Tensor,
        mP: cute.Tensor,
        mY: cute.Tensor,
        mEH: cute.Tensor,
        mCnt: cute.Tensor,
        mCtl: cute.Tensor,
        mTrace: cute.Tensor,
        fS: cute.Tensor,
        fNw: cute.Tensor,
        fRw: cute.Tensor,
        fSgr: cute.Tensor,
        fXq: cute.Tensor,
        fXs: cute.Tensor,
        fIds: cute.Tensor,
        fTw: cute.Tensor,
        fSrt: cute.Tensor,
        fEid: cute.Tensor,
        fNpost: cute.Tensor,
        fHn: cute.Tensor,
        fLl: cute.Tensor,
        fMask: cute.Tensor,
        fKmap: cute.Tensor,
        fRcnt: cute.Tensor,
        fIdl: cute.Tensor,
        fTww: cute.Tensor,
        fXcnt: cute.Tensor,
        fState: cute.Tensor,
        fLg: cute.Tensor,
        fTrace: cute.Tensor,
        fPr: cute.Tensor,
        numel: Int32,
        nf: Int32,
        lag: Int32,
        eps: Float32,
        tiled_mma: cute.TiledMma,
        tiled_mma0: cute.TiledMma,
        w_layout: cute.ComposedLayout,
        x_layout: cute.ComposedLayout,
    ):
        # Each role's names are its own: a name bound in two dynamic regions, or in an off const_expr branch and a
        # dynamic region, fails the DSL's join.
        S = self.S
        TOPK = self.topk
        NTHR = self.cfg.threads()
        NE = self.cfg.ne
        trace = const_expr(self.cfg.trace)
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        nctas, _, _ = cute.arch.grid_dim()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tidx % 32
        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        w_bytes = cute.size_in_bytes(Float8E4M3FN, cute.slice_(w_layout, (None, None, 0)))
        bar_ptr = storage.bars.data_ptr()  # full[S], empty[S], rows[S], posted[QI], efull[QE], eempty[QE]
        full0 = Int32(bar_ptr.toint())  # the stage's weight tiles (with cap 0 also its rows and scales)
        empty0 = full0 + 8 * S
        rows0 = full0 + 16 * S  # with cap > 0: the stage's rows and scales (cp.async), apart from its tiles
        posted0 = full0 + 24 * S
        efull0 = posted0 + 8 * QI
        eempty0 = efull0 + 8 * QE
        split = const_expr(self.cfg.cap > 0)
        cap = self.cfg.cap
        rbar0 = rows0 if const_expr(split) else full0  # the cp.async arrivals' barrier
        ss0 = Int32(storage.rsort.data_ptr().toint())
        se0 = Int32(storage.rexp.data_ptr().toint())
        st0 = Int32(storage.rtw.data_ptr().toint())
        sq0 = Int32(storage.sq.data_ptr().toint())
        seq0 = Int32(storage.seq.data_ptr().toint())
        flg0 = Int32(storage.flg.data_ptr().toint())
        etr0 = Int32(storage.etr.data_ptr().toint())
        meta0 = Int32(storage.meta.data_ptr().toint())
        sx0 = Int32(storage.sX.data_ptr().toint())
        stg = Int32(storage.stg.data_ptr().toint())
        fnc0 = Int32(storage.fnc.data_ptr().toint())
        fmb0 = full0 + 8 * (3 * S + QI + 2 * QE)  # (front) its router-rows mbarrier [2], then fdone
        fdone0 = fmb0 + 8 * (_front_nbar(self.cfg.fopts) - 1)  # after the front's words (mbar [0, 1], wsm: [2])
        fr = const_expr(self.fr)
        xep = 1 if (self.fr and self.fcfg.ex_par) else 0  # the E_X wait's form (a Python constant)

        if tidx == 0:
            if const_expr(fr):
                _mbar_init(fdone0, Int32(8))  # lane 0 of each consumer warp after its front (the front inits fmb0)
            for bs in cutlass.range_constexpr(S):
                # the expect-tx arrival (+ the 32 cp.async noinc arrivals when not split)
                _mbar_init(full0 + 8 * bs, Int32(1 if const_expr(split) else 1 + 32))
                _mbar_init(empty0 + 8 * bs, Int32(8))  # lane 0 of each consumer warp
                _mbar_init(rows0 + 8 * bs, Int32(32))
            for bq in cutlass.range_constexpr(QI):
                _mbar_init(posted0 + 8 * bq, Int32(1))
            for be in cutlass.range_constexpr(QE):
                _mbar_init(efull0 + 8 * be, Int32(1))
                _mbar_init(eempty0 + 8 * be, Int32(NE))  # lane 0 of each edge warp
            cute.arch.mbarrier_init_fence()

        sW0 = storage.sW0.get_tensor(w_layout.outer, swizzle=w_layout.inner)
        sW1 = storage.sW1.get_tensor(w_layout.outer, swizzle=w_layout.inner)
        sX = storage.sX.get_tensor(x_layout.outer, swizzle=x_layout.inner)
        gW13 = cute.local_tile(mB13_tma, (WT, BLOCK), (None, None))  # (128, 128, row tiles, k tiles)
        gW2 = cute.local_tile(mB2_tma, (WT, BLOCK), (None, None))
        tWsW0, tWgW13 = cpasync.tma_partition(
            tma_w13, 0, cute.make_layout(1), cute.group_modes(sW0, 0, 2), cute.group_modes(gW13, 0, 2)
        )
        tWsW1, _ = cpasync.tma_partition(
            tma_w13, 0, cute.make_layout(1), cute.group_modes(sW1, 0, 2), cute.group_modes(gW13, 0, 2)
        )
        tVsW0, tVgW2 = cpasync.tma_partition(
            tma_w2, 0, cute.make_layout(1), cute.group_modes(sW0, 0, 2), cute.group_modes(gW2, 0, 2)
        )
        tVsW1, _ = cpasync.tma_partition(
            tma_w2, 0, cute.make_layout(1), cute.group_modes(sW1, 0, 2), cute.group_modes(gW2, 0, 2)
        )
        # (shx) the shared expert's tiles: its own tensors' row tiles (gate g, up G + g; down rows 2 o, 2 o + 1)
        gS13 = cute.local_tile(mS13_tma, (WT, BLOCK), (None, None))
        gS2 = cute.local_tile(mS2_tma, (WT, BLOCK), (None, None))
        tSsW0, tSgS13 = cpasync.tma_partition(
            tma_s13, 0, cute.make_layout(1), cute.group_modes(sW0, 0, 2), cute.group_modes(gS13, 0, 2)
        )
        tSsW1, _ = cpasync.tma_partition(
            tma_s13, 0, cute.make_layout(1), cute.group_modes(sW1, 0, 2), cute.group_modes(gS13, 0, 2)
        )
        tUsW0, tUgS2 = cpasync.tma_partition(
            tma_s2, 0, cute.make_layout(1), cute.group_modes(sW0, 0, 2), cute.group_modes(gS2, 0, 2)
        )
        tUsW1, _ = cpasync.tma_partition(
            tma_s2, 0, cute.make_layout(1), cute.group_modes(sW1, 0, 2), cute.group_modes(gS2, 0, 2)
        )
        _bar_all()  # the barriers are initialized
        if const_expr(self.cfg.rsplit > 0):  # warp groups 0-1 (the consumers) up, 2.. down (whole groups each)
            if warp_idx < PRODUCER_WARP:
                _set_regs(self.cfg.rsplit, True)
            else:
                _set_regs(self.cfg.rother(), False)

        if const_expr(fr):
            # The front's buffers: its scratch on the ring from sW0 on (dead once post returns: the producer's
            # first copy into the ring waits for fdone), its tables in rsort / rexp / rtw / fnc, its mbarrier
            # with ours. Before the wait: its static operands (router rows into the ring, norm and gate weights
            # into registers).
            f_base = cute.recast_ptr(storage.sW0.data_ptr(), dtype=cutlass.Uint8)
            # (no list- or module-valued locals here: the DSL carries locals through the dynamic ifs below)
            f_y = f_base + self.fg["offs"][0]
            f_w = f_base + self.fg["offs"][1]
            f_part = cute.make_tensor(cute.recast_ptr(f_base + self.fg["offs"][2], dtype=Float32),
                                      cute.make_layout(self.fg["scratch"][2][0] // 4))
            f_hist = cute.make_tensor(cute.recast_ptr(f_base + self.fg["offs"][3], dtype=Int32),
                                      cute.make_layout(self.fg["scratch"][3][0] // 4))
            f_offs = cute.make_tensor(cute.recast_ptr(f_base + self.fg["offs"][4], dtype=Int32),
                                      cute.make_layout(self.fg["scratch"][4][0] // 4))
            f_sid = cute.make_tensor(cute.recast_ptr(f_base + self.fg["offs"][5], dtype=Int32),
                                     cute.make_layout(self.fg["scratch"][5][0] // 4))
            f_mbar = bar_ptr + (3 * S + QI + 2 * QE)
            f_sid16 = storage.rsort.get_tensor(cute.make_layout(self.fg["scap"]))
            f_xc = storage.rexp.get_tensor(cute.make_layout(self.fg["ccap"]))
            f_tws = storage.rtw.get_tensor(cute.make_layout(self.fg["slots"]))
            f_ncs = storage.fnc.get_tensor(cute.make_layout(4))
            f_gw = cute.make_rmem_tensor((2 * self.fjb,), cutlass.Uint32)
            f_sv = cute.make_rmem_tensor((2 * self.fjb,), cutlass.Uint32)
            if warp_idx < PRODUCER_WARP:
                self.front.pre(fRw, fNw, fSgr, f_w, f_mbar, f_gw, f_sv, bid, tidx)

        if const_expr(self.cfg.pdl):
            # every input (x's quant, the routing, the router weights; with the front, s) is an earlier kernel's
            # output
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        eh_base = Int64(mEH.iterator.toint())
        ctl_base = Int64(mCtl.iterator.toint())
        p_base = Int64(mP.iterator.toint())
        if const_expr(self.cfg.smeta and not fr):
            # the routing metadata to shared memory once: 16 B cp.async copies (no register round trip a copy),
            # the tails zero-filled; the host checked the bounds and the 16 B alignment
            snC = mNumPost[0] // NTOK
            srt_g = Int64(mSorted.iterator.toint())
            exp_g = Int64(mExpert.iterator.toint())
            tw_g = Int64(mTw.iterator.toint())
            for zi in range(tidx, snC * (NTOK // 4), NTHR):
                _cp_async_16(ss0 + 16 * zi, srt_g + Int64(zi) * 16, Int32(16))
            for zj in range(tidx, (snC + 3) // 4, NTHR):
                _cp_async_16(se0 + 16 * zj, exp_g + Int64(zj) * 16, cutlass.min(Int32(16), (snC - 4 * zj) * 4))
            for zk in range(tidx, (numel + 3) // 4, NTHR):
                _cp_async_16(st0 + 16 * zk, tw_g + Int64(zk) * 16, cutlass.min(Int32(16), (numel - 4 * zk) * 4))
            _cp_async_wait_all()
            _bar_all()
        if const_expr(fr):
            if warp_idx < PRODUCER_WARP:
                # the front (norm, router, gate and the FP8 rows to global, top-8, the tables); its call counter's
                # bit 0 is the Lamport parity (the standalone kernel's form)
                fcall = Int32(self.fload(fState.iterator + bid, count=1, mutable=True)[0])
                # (fMask / fKmap / fRcnt are placeholders)
                self.front.post(
                    fS, fXq, fXs, fIds, fTw, fSrt, fEid, fNpost, fHn, fLl, fIdl, fTww, fXcnt,
                    fcall, fLg, fTrace, fPr, f_y, f_w, f_part, f_hist, f_offs, f_mbar, f_sid, f_sid16, f_xc,
                    f_tws, f_ncs, f_gw, f_sv, bid, tidx, eps, Int32(0),
                )
                # its generic-proxy reads and writes of the scratch before the producer's TMA / cp.async into it
                _fence_proxy_async()
                _syncwarp()
                if lane == 0:
                    _mbar_arrive(fdone0)

        # ------------------------------------------------------------------------------------- producer warp
        if warp_idx == PRODUCER_WARP:
            # the weight copies' cache hint (trace time): CUTLASS CacheHintSm90::EVICT_FIRST, else none
            wkw = {"cache_policy": Int64(EVICT_FIRST)} if const_expr(self.cfg.evict_first) else {}
            cpasync.prefetch_descriptor(tma_w13)
            cpasync.prefetch_descriptor(tma_w2)
            if const_expr(self.cfg.shx):
                cpasync.prefetch_descriptor(tma_s13)
                cpasync.prefetch_descriptor(tma_s2)
            if const_expr(fr):
                # the x rows are the front's (the gate warps of every CTA store them, then add M to E_X: after
                # call n it holds n M; ex_par: call n adds M to xcnt[n & 1], which CTA 0's post of call n - 1
                # zeroed), the tables and the ring are free once every consumer warp passed fdone
                if lane == 0:
                    xcall = Int32(self.fload(fState.iterator + bid, count=1, mutable=True)[0])
                    xaddr = Int64(fXcnt.iterator.toint()) + Int64(4 * xep) * Int64(xcall & 1)
                    xneed = (xcall * (1 - xep) + 1) * self.cfg.front
                    xseen = _ld_acquire(xaddr)
                    if xseen < xneed:
                        xsince = _globaltimer()
                        while xseen < xneed:
                            _nanosleep(Int32(128))
                            xseen = _ld_acquire(xaddr)
                            if xseen < xneed:
                                if _globaltimer() - xsince > Int64(WAIT_LIMIT_NS):
                                    _trap()
                _syncwarp()
                _wait(fdone0, 0)
            pnC = self._nchunks(mNumPost, fnc0)
            total = 12 * pnC
            pL = cutlass.select_(lag > 0, cutlass.min(lag, pnC), pnC)
            prot = cutlass.select_(nf > 0, pnC - nf, Int32(0))
            a1_base = Int64(mA1.iterator.toint())
            a1s_base = Int64(mA1s.iterator.toint())
            w13s_base = Int64(mB13s.iterator.toint())
            w2s_base = Int64(mB2s.iterator.toint())
            s13s_base = Int64(mSh13s.iterator.toint())
            s2s_base = Int64(mSh2s.iterator.toint())
            h8_src = Int64(mH8.iterator.toint())
            hs_base = Int64(mHs.iterator.toint())
            pchunk = lane % 8  # 16-byte chunk of a 128-byte row
            prsub = lane // 8  # rows prsub + 4 i
            # the 128B swizzle (Swizzle<3,4,3>) of a K-major 8-row atom: rows at 128 B (gmm_dec's offsets)
            s_off = []
            for si in cutlass.range_constexpr(NTOK // 4):
                srow = prsub + 4 * si
                s_off.append(srow * BLOCK + ((pchunk ^ (srow % 8)) * 16))
            pit = Int32(0)  # stages issued
            npost = Int32(0)  # items posted
            pw_clk = Int32(0)
            poll_clk = Int32(0)
            iss_clk = Int32(0)
            cap_clk = Int32(0)
            nxt = Int32(0)
            if lane == 0:
                nxt = _atom_add_relaxed(ctl_base, Int32(1)) + nctas
            pn = bid + 0
            while pn < total:
                pcode = _decode(pn, pnC, pL, prot, self.cfg.omajor)
                pq = npost % QI
                if lane == 0:
                    _sts_i32(sq0 + 4 * pq, pcode)
                    _mbar_arrive(posted0 + 8 * pq)
                npost = npost + 1
                pc = pcode // 16
                pfc1 = (pcode // 8) % 2
                psub = pcode % 8
                pe = self._exp(mExpert, se0, pc)
                psh = pe == self.E - 1  # (shx) the shared expert's item: its own tensors
                pr0 = pc * NTOK
                # the stage's scales: lanes 0-15 the rows', 16 / 17 the two weight tiles'
                lsid = self._sid(mSorted, ss0, pr0 + lane % NTOK)
                lok = cutlass.select_(lsid < numel, Int32(4), Int32(0))
                if pfc1 != 0:
                    prt0 = pe * (2 * self.G) + psub
                    prt1 = prt0 + self.G
                    gsrc = []
                    gsz = []
                    for gi in cutlass.range_constexpr(NTOK // 4):
                        gsid = self._sid(mSorted, ss0, pr0 + prsub + 4 * gi)
                        gtok = cutlass.min(gsid, numel - 1) // TOPK
                        gsrc.append(a1_base + Int64(gtok) * self.H + Int64(pchunk * 16))
                        gsz.append(cutlass.select_(gsid < numel, Int32(16), Int32(0)))
                    ltok = cutlass.min(lsid, numel - 1) // TOPK
                    wsrc = w13s_base + Int64((prt0 + (lane - NTOK) * self.G) * self.kb1) * 4
                    if const_expr(self.cfg.shx):
                        wsrc = cutlass.select_(
                            psh, s13s_base + Int64((psub + (lane - NTOK) * self.G) * self.kb1) * 4, wsrc)
                    msrc = cutlass.select_(lane < NTOK, a1s_base + Int64(ltok * self.kb1) * 4, wsrc)
                    msz = cutlass.select_(lane < NTOK, lok, Int32(4))
                    for fk in cutlass.range(0, self.kb1, 1, unroll=1):
                        fslot = pit % S
                        if const_expr(trace):
                            pt0 = _clock()
                        _wait(empty0 + 8 * fslot, ((pit // S) % 2) ^ 1)
                        if const_expr(trace):
                            pt1 = _clock()
                            pw_clk = pw_clk + (pt1 - pt0)
                        if const_expr(split):
                            if pit >= cap:  # stage pit - cap's tiles landed
                                _wait(full0 + 8 * ((pit - cap) % S), ((pit - cap) // S) % 2)
                            if const_expr(trace):
                                pt2 = _clock()
                                cap_clk = cap_clk + (pt2 - pt1)
                                pt1 = pt2
                        if lane == 0:
                            _mbar_arrive_tx(full0 + 8 * fslot, Int32(2 * w_bytes))
                        if const_expr(self.cfg.shx):
                            if psh:
                                cute.copy(tma_s13, tSgS13[(None, psub, fk)], tSsW0[(None, fslot)],
                                          tma_bar_ptr=bar_ptr + fslot, **wkw)
                                cute.copy(tma_s13, tSgS13[(None, psub + self.G, fk)], tSsW1[(None, fslot)],
                                          tma_bar_ptr=bar_ptr + fslot, **wkw)
                            else:
                                cute.copy(tma_w13, tWgW13[(None, prt0, fk)], tWsW0[(None, fslot)],
                                          tma_bar_ptr=bar_ptr + fslot, **wkw)
                                cute.copy(tma_w13, tWgW13[(None, prt1, fk)], tWsW1[(None, fslot)],
                                          tma_bar_ptr=bar_ptr + fslot, **wkw)
                        else:
                            cute.copy(tma_w13, tWgW13[(None, prt0, fk)], tWsW0[(None, fslot)],
                                      tma_bar_ptr=bar_ptr + fslot, **wkw)
                            cute.copy(tma_w13, tWgW13[(None, prt1, fk)], tWsW1[(None, fslot)],
                                      tma_bar_ptr=bar_ptr + fslot, **wkw)
                        if const_expr(trace):
                            iss_clk = iss_clk + (_clock() - pt1)
                        fbase = sx0 + fslot * (NTOK * BLOCK)
                        for fi in cutlass.range_constexpr(NTOK // 4):
                            _cp_async_16(fbase + s_off[fi], gsrc[fi] + Int64(fk * BLOCK), gsz[fi])
                        if lane < NTOK + 2:
                            _cp_async_4(meta0 + (fslot * META + lane) * 4, msrc + Int64(fk * 4), msz)
                        _cp_async_arrive_noinc_addr(rbar0 + 8 * fslot)
                        pit = pit + 1
                else:
                    vrt0 = pe * (2 * self.O) + 2 * psub
                    # the weights first (they do not depend on FC1): every stage of the item
                    for vk in cutlass.range(0, self.kb2, 1, unroll=1):
                        vslot = (pit + vk) % S
                        if const_expr(trace):
                            pv0 = _clock()
                        _wait(empty0 + 8 * vslot, (((pit + vk) // S) % 2) ^ 1)
                        if const_expr(trace):
                            pv1 = _clock()
                            pw_clk = pw_clk + (pv1 - pv0)
                        if const_expr(split):
                            if pit + vk >= cap:
                                _wait(full0 + 8 * ((pit + vk - cap) % S), ((pit + vk - cap) // S) % 2)
                            if const_expr(trace):
                                pv3 = _clock()
                                cap_clk = cap_clk + (pv3 - pv1)
                                pv1 = pv3
                        if lane == 0:
                            _mbar_arrive_tx(full0 + 8 * vslot, Int32(2 * w_bytes))
                        if const_expr(self.cfg.shx):
                            if psh:
                                cute.copy(tma_s2, tUgS2[(None, 2 * psub, vk)], tUsW0[(None, vslot)],
                                          tma_bar_ptr=bar_ptr + vslot, **wkw)
                                cute.copy(tma_s2, tUgS2[(None, 2 * psub + 1, vk)], tUsW1[(None, vslot)],
                                          tma_bar_ptr=bar_ptr + vslot, **wkw)
                            else:
                                cute.copy(tma_w2, tVgW2[(None, vrt0, vk)], tVsW0[(None, vslot)],
                                          tma_bar_ptr=bar_ptr + vslot, **wkw)
                                cute.copy(tma_w2, tVgW2[(None, vrt0 + 1, vk)], tVsW1[(None, vslot)],
                                          tma_bar_ptr=bar_ptr + vslot, **wkw)
                        else:
                            cute.copy(tma_w2, tVgW2[(None, vrt0, vk)], tVsW0[(None, vslot)],
                                      tma_bar_ptr=bar_ptr + vslot, **wkw)
                            cute.copy(tma_w2, tVgW2[(None, vrt0 + 1, vk)], tVsW1[(None, vslot)],
                                      tma_bar_ptr=bar_ptr + vslot, **wkw)
                        if const_expr(trace):
                            iss_clk = iss_clk + (_clock() - pv1)
                    # then every FC1 group of the chunk written (lane 0's acquire, then the warp barrier)
                    if const_expr(trace):
                        pv2 = _clock()
                    if lane == 0:
                        seen = _ld_acquire(eh_base + Int64(pc) * 4)
                        if seen < self.G:
                            since = _globaltimer()
                            while seen < self.G:
                                _nanosleep(Int32(64))
                                seen = _ld_acquire(eh_base + Int64(pc) * 4)
                                if seen < self.G:
                                    if _globaltimer() - since > Int64(WAIT_LIMIT_NS):
                                        _trap()
                    _syncwarp()
                    if const_expr(trace):
                        poll_clk = poll_clk + (_clock() - pv2)
                    hsrc = []
                    hsz = []
                    for hi in cutlass.range_constexpr(NTOK // 4):
                        hrow = pr0 + prsub + 4 * hi
                        hsid = self._sid(mSorted, ss0, hrow)
                        hsrc.append(h8_src + Int64(hrow) * self.I + Int64(pchunk * 16))
                        hsz.append(cutlass.select_(hsid < numel, Int32(16), Int32(0)))
                    usrc = w2s_base + Int64((vrt0 + (lane - NTOK)) * self.kb2) * 4
                    if const_expr(self.cfg.shx):
                        usrc = cutlass.select_(psh, s2s_base + Int64((2 * psub + (lane - NTOK)) * self.kb2) * 4, usrc)
                    vsrc = cutlass.select_(lane < NTOK, hs_base + Int64((pr0 + lane % NTOK) * self.kb2) * 4, usrc)
                    vsz = cutlass.select_(lane < NTOK, lok, Int32(4))
                    for vk2 in cutlass.range(0, self.kb2, 1, unroll=1):
                        hslot = (pit + vk2) % S
                        hbase = sx0 + hslot * (NTOK * BLOCK)
                        for vi in cutlass.range_constexpr(NTOK // 4):
                            _cp_async_16(hbase + s_off[vi], hsrc[vi] + Int64(vk2 * BLOCK), hsz[vi])
                        if lane < NTOK + 2:
                            _cp_async_4(meta0 + (hslot * META + lane) * 4, vsrc + Int64(vk2 * 4), vsz)
                        _cp_async_arrive_noinc_addr(rbar0 + 8 * hslot)
                    pit = pit + self.kb2
                # the next ticket (taken one item ahead)
                pn = cute.arch.shuffle_sync(nxt, 0)
                if lane == 0:
                    if pn < total:
                        nxt = _atom_add_relaxed(ctl_base, Int32(1)) + nctas
            pq_end = npost % QI
            if lane == 0:
                _sts_i32(sq0 + 4 * pq_end, Int32(-1))
                _mbar_arrive(posted0 + 8 * pq_end)
            _cp_async_wait_all()  # no lane exits with copies in flight
            if const_expr(trace):
                if lane == 0:
                    mTrace[bid, 12] = Int64(pw_clk)
                    mTrace[bid, 13] = _globaltimer()
                    mTrace[bid, 14] = Int64(poll_clk)
                    mTrace[bid, 20] = Int64(pit)
                    mTrace[bid, 25] = Int64(npost)
                    mTrace[bid, 26] = Int64(iss_clk)
                    mTrace[bid, 27] = Int64(cap_clk)

        # ------------------------------------------------------------------------------------------ consumers
        if warp_idx < PRODUCER_WARP:
            thr_mma = tiled_mma.get_slice(tidx)
            tCrW0 = tiled_mma.make_fragment_A(thr_mma.partition_A(sW0))
            tCrW1 = tiled_mma.make_fragment_A(thr_mma.partition_A(sW1))
            tCrX = tiled_mma.make_fragment_B(thr_mma.partition_B(sX))
            tCcAcc = thr_mma.partition_C(cute.make_identity_tensor((WT, NTOK)))
            acc0 = cute.make_rmem_tensor(tCcAcc.shape, Float32)
            acc1 = cute.make_rmem_tensor(tCcAcc.shape, Float32)
            tot0 = cute.make_rmem_tensor(tCcAcc.shape, Float32)
            tot1 = cute.make_rmem_tensor(tCcAcc.shape, Float32)
            col0 = tCcAcc[0][1]  # 2 * (lane % 4): the thread's first token column
            rbase = (tidx // 32) * 16  # this warp's first weight row of a tile (warpgroup 1: 64 + ...)
            sm_m = lane // 8  # stmatrix: the matrix this lane addresses
            sm_k = lane % 8  # and its row (the matrix's column before the transpose)
            h8_base = Int64(mH8.iterator.toint())
            hs_cbase = Int64(mHs.iterator.toint())
            # "tie": the first k-step's accumulate flag is a false ptxas cannot fold (numel >= 0)
            tiled_mma0.set(warpgroup.Field.ACCUMULATE, numel < 0)
            acc0.fill(0.0)
            acc1.fill(0.0)
            cit = Int32(0)  # stages consumed
            nci = Int32(0)  # items taken
            nho = Int32(0)  # items handed to the edge warp
            n1 = Int32(0)
            n2 = Int32(0)
            c_wait = Int32(0)
            c_mma = Int32(0)
            c_pro = Int32(0)
            c_e1 = Int32(0)
            c_e2 = Int32(0)
            c_post = Int32(0)
            c_ho = Int32(0)
            t_first = Int64(0)
            if const_expr(trace):
                if tidx == 0:
                    mTrace[bid, 0] = _globaltimer()
                    mTrace[bid, 6] = _clock64()
            go = Int32(1)
            while go != 0:
                q = nci % QI
                if const_expr(trace):
                    cu0 = _clock()
                _wait(posted0 + 8 * q, (nci // QI) % 2)
                if const_expr(trace):
                    c_post = c_post + (_clock() - cu0)
                code = _lds_i32(sq0 + 4 * q)
                nci = nci + 1
                if code < 0:
                    go = Int32(0)
                else:
                    cc = code // 16
                    cfc1 = (code // 8) % 2
                    csub = code % 8
                    r0 = cc * NTOK
                    nkb = cutlass.select_(cfc1 != 0, Int32(self.kb1), Int32(self.kb2))
                    tot0.fill(0.0)
                    tot1.fill(0.0)
                    for _ck in cutlass.range(0, nkb, 1, unroll=1):
                        slot = cit % S
                        if const_expr(trace):
                            ck0 = _clock()
                        _wait(full0 + 8 * slot, (cit // S) % 2)
                        if const_expr(split):
                            _wait(rows0 + 8 * slot, (cit // S) % 2)
                        if const_expr(trace):
                            ck1 = _clock()
                            c_wait = c_wait + (ck1 - ck0)
                            if t_first == 0:
                                t_first = _globaltimer()
                        mrow = meta0 + slot * (META * 4)
                        sx = []
                        for xj in cutlass.range_constexpr(NTOK // 8):
                            for xc in cutlass.range_constexpr(2):
                                sx.append(_lds_f32(mrow + (col0 + 8 * xj + xc) * 4))
                        sw0 = _lds_f32(mrow + NTOK * 4)
                        sw1 = _lds_f32(mrow + (NTOK + 1) * 4)
                        _fence_proxy_async()  # the producer's cp.async rows before the wgmma reads
                        warpgroup.fence()
                        _issue(tiled_mma, tiled_mma0, acc0, tCrW0, tCrX, slot)
                        _issue(tiled_mma, tiled_mma0, acc1, tCrW1, tCrX, slot)
                        warpgroup.wait_group(1)
                        if const_expr(trace):
                            ck2 = _clock()
                        _promote_cols(tot0, acc0, sw0, sx)  # under tile 1's MMAs
                        warpgroup.wait_group(0)
                        _promote_cols(tot1, acc1, sw1, sx)
                        if const_expr(trace):
                            ck3 = _clock()
                            c_mma = c_mma + (ck2 - ck1)
                            c_pro = c_pro + (ck3 - ck2)
                        if lane == 0:
                            _mbar_arrive(empty0 + 8 * slot)
                        cit = cit + 1
                    if const_expr(trace):
                        ce0 = _clock()
                    if cfc1 != 0:
                        if const_expr(self.cfg.ue8m0):
                            self._epi1(tot0, tot1, stg, h8_base, mHs, mSorted, ss0, r0, csub, numel, tidx, sm_m,
                                       sm_k, rbase)
                        else:
                            self._epi1f(tot0, tot1, stg, h8_base, hs_cbase, mSorted, ss0, r0, csub, numel, tidx,
                                        col0, rbase)
                        n1 = n1 + 1
                        if const_expr(trace):
                            c_e1 = c_e1 + (_clock() - ce0)
                    else:
                        self._epi2(tot0, tot1, p_base, mSorted, mTw, ss0, st0, r0, csub, numel, col0,
                                   rbase + lane // 4)
                        n2 = n2 + 1
                        if const_expr(trace):
                            c_e2 = c_e2 + (_clock() - ce0)
                    # hand the item to the edge warp once every consumer's stores are issued (this barrier also
                    # orders the FC1 quant's staging reads before the next FC1 item's staging writes)
                    _bar_sync(EPI_BAR)
                    if tidx == 0:
                        qe = nho % QE
                        if const_expr(trace):
                            ch0 = _clock()
                        _wait(eempty0 + 8 * qe, ((nho // QE) % 2) ^ 1)
                        if const_expr(trace):
                            c_ho = c_ho + (_clock() - ch0)
                        _sts_i32(seq0 + 4 * qe, code)
                        _mbar_arrive(efull0 + 8 * qe)
                    nho = nho + 1
            if tidx == 0:
                qz = nho % QE
                _wait(eempty0 + 8 * qz, ((nho // QE) % 2) ^ 1)
                _sts_i32(seq0 + 4 * qz, Int32(-1))
                _mbar_arrive(efull0 + 8 * qz)
            if const_expr(trace):
                if tidx == 0:
                    mTrace[bid, 1] = t_first
                    mTrace[bid, 3] = Int64(n1)
                    mTrace[bid, 4] = Int64(n2)
                    mTrace[bid, 5] = Int64(_smid())
                    mTrace[bid, 8] = Int64(c_wait)
                    mTrace[bid, 9] = Int64(c_mma)
                    mTrace[bid, 10] = Int64(c_pro)
                    mTrace[bid, 11] = Int64(c_e1)
                    mTrace[bid, 15] = Int64(c_e2)
                    mTrace[bid, 21] = Int64(c_post)
                    mTrace[bid, 22] = Int64(c_ho)
                    mTrace[bid, 24] = _globaltimer()

        # ----------------------------------------------------------------------------------------- edge warps
        if warp_idx >= EDGE_WARP:
            ew = warp_idx - EDGE_WARP
            cnt_base = Int64(mCnt.iterator.toint())
            y_base = Int64(mY.iterator.toint())
            nei = Int32(0)
            d_busy = Int32(0)
            d_cmb = Int32(0)
            d_rel = Int32(0)
            n_rows = Int32(0)
            ego = Int32(1)
            while ego != 0:
                eq = nei % QE
                _wait(efull0 + 8 * eq, (nei // QE) % 2)
                if const_expr(trace):
                    ed0 = _clock()
                ecode = _lds_i32(seq0 + 4 * eq)
                _syncwarp()  # every lane read the entry before lane 0 frees it (the slot frees after NE arrivals)
                if lane == 0:
                    _mbar_arrive(eempty0 + 8 * eq)
                erank = nei % NE
                nei = nei + 1
                if ecode < 0:
                    ego = Int32(0)
                else:
                    ec = ecode // 16
                    efc1 = (ecode // 8) % 2
                    eo = ecode % 8
                    if efc1 != 0:
                        if erank == ew:
                            if lane == 0:
                                if const_expr(trace):
                                    eg0 = _clock()
                                _red_release(eh_base + Int64(ec) * 4, Int32(1))
                                if const_expr(trace):
                                    d_rel = d_rel + (_clock() - eg0)
                    else:
                        esid = self._sid(mSorted, ss0, ec * NTOK + lane % NTOK)
                        etok = esid // TOPK
                        mine = Int32(0)
                        if const_expr(trace):
                            eg1 = _clock()
                        if lane < NTOK:
                            if lane % NE == ew:
                                if esid < numel:
                                    caddr = cnt_base + Int64(etok * self.O + eo) * 4
                                    old = _atom_add_acq_rel(caddr, Int32(1))
                                    if old == TOPK - 1:
                                        mine = Int32(1)
                                        _st_relaxed_gpu(caddr, Int32(0))  # every slot has arrived
                        _syncwarp()  # the finishing lanes' acquires before every lane's reads
                        if const_expr(trace):
                            eg2 = _clock()
                            d_rel = d_rel + (eg2 - eg1)
                        for pp in cutlass.range(ew, NTOK, NE, unroll=1):  # this warp's slots
                            flag = cute.arch.shuffle_sync(mine, pp)
                            if flag != 0:
                                self._combine_row(cute.arch.shuffle_sync(etok, pp), p_base, y_base,
                                                  eo * 256 + lane * 8)
                                n_rows = n_rows + 1
                        if const_expr(trace):
                            d_cmb = d_cmb + (_clock() - eg2)
                    if const_expr(trace):
                        d_busy = d_busy + (_clock() - ed0)
            if const_expr(trace):
                if const_expr(NE == 1):
                    if lane == 0:
                        mTrace[bid, 16] = Int64(d_busy)
                        mTrace[bid, 17] = Int64(d_cmb)
                        mTrace[bid, 18] = _globaltimer()
                        mTrace[bid, 19] = Int64(n_rows)
                        mTrace[bid, 23] = Int64(d_rel)
                else:
                    if lane == 0:
                        _sts_i32(etr0 + 16 * ew, d_busy)
                        _sts_i32(etr0 + 16 * ew + 4, d_cmb)
                        _sts_i32(etr0 + 16 * ew + 8, n_rows)
                        _sts_i32(etr0 + 16 * ew + 12, d_rel)
                    _bar_named(EDGE_BAR, 32 * NE)  # every edge warp's last item done and its values stored
                    if warp_idx == EDGE_WARP:
                        if lane == 0:
                            tb = Int32(0)
                            tc = Int32(0)
                            tn = Int32(0)
                            tr_ = Int32(0)
                            for we in cutlass.range_constexpr(NE):
                                tb = cutlass.max(tb, _lds_i32(etr0 + 16 * we))
                                tc = tc + _lds_i32(etr0 + 16 * we + 4)
                                tn = tn + _lds_i32(etr0 + 16 * we + 8)
                                tr_ = tr_ + _lds_i32(etr0 + 16 * we + 12)
                            mTrace[bid, 16] = Int64(tb)
                            mTrace[bid, 17] = Int64(tc)
                            mTrace[bid, 18] = _globaltimer()
                            mTrace[bid, 19] = Int64(tn)
                            mTrace[bid, 23] = Int64(tr_ // NE)

        # ----------------------------------------------------------------- the last CTA out resets the counters
        _bar_all()
        if tidx == 0:
            xold = _atom_add_acq_rel(ctl_base + 4, Int32(1))
            _sts_i32(flg0, cutlass.select_(xold == nctas - 1, Int32(1), Int32(0)))
        _bar_all()
        if _lds_i32(flg0) != 0:
            znC = self._nchunks(mNumPost, fnc0)
            for zc in range(tidx, znC, NTHR):
                _st_relaxed_gpu(eh_base + Int64(zc) * 4, Int32(0))
            if tidx == 0:
                _st_relaxed_gpu(ctl_base, Int32(0))
                _st_relaxed_gpu(ctl_base + 4, Int32(0))
        if const_expr(fr):
            if tidx == 0:
                # the next call's parity (every read of this call's counter is behind the bars above)
                fState[bid] = fState[bid] + 1
        if const_expr(trace):
            if tidx == 0:
                mTrace[bid, 2] = _globaltimer()
                mTrace[bid, 7] = _clock64()

    @cute.jit
    def _epi1(self, tot0, tot1, stg, h8_base, mHs, mSorted, ss0, r0, g, numel, tidx, sm_m, sm_k, rbase):
        """FC1 epilogue (gmm_dec's w13 epilogue): SiLU-mul pairs transposed into token rows of 128 bf16 in shared
        memory, then each (row, group)'s UE8M0 scale and FP8 quant into h8 / hs. The caller's hand-off barrier
        after the previous item ordered that item's staging reads before these writes."""
        for q in cutlass.range_constexpr(NTOK // 16):
            yw = []
            for m in cutlass.range_constexpr(4):
                i = 4 * (2 * q + m // 2) + 2 * (m % 2)
                yw.append(_silu_mul2(tot0[i], tot0[i + 1], tot1[i], tot1[i + 1]))
            saddr = stg + (8 * (2 * q + sm_m // 2) + sm_k) * STG_ROW + (rbase + 8 * (sm_m % 2)) * 2
            _stsm_x4_trans(saddr, yw[0], yw[1], yw[2], yw[3])
        et = tidx // self.tp
        ep = tidx - et * self.tp
        esid = self._sid(mSorted, ss0, r0 + et)
        _bar_sync(EPI_BAR)
        ebase = stg + et * STG_ROW + ep * (self.ept * 2)
        ew = []
        for c in cutlass.range_constexpr(self.ept // 8):
            ew.extend(_lds_v4(ebase + 16 * c))
        am_e = Float32(0.0)
        am_o = Float32(0.0)
        for c in cutlass.range_constexpr(self.ept // 2):
            am_e = _absmax(am_e, _bf16_lo(ew[c]))
            am_o = _absmax(am_o, _bf16_hi(ew[c]))
        amax = cute.arch.fmax(am_e, am_o)
        for o in cutlass.range_constexpr(self.tp.bit_length() - 1):
            amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << o))
        es = _ue8m0(amax)
        einv = _rcp_pow2(es)
        eq = []
        for c in cutlass.range_constexpr(self.ept // 4):
            eq.append(_e4m3x4(_bf16_lo(ew[2 * c]) * einv, _bf16_hi(ew[2 * c]) * einv,
                              _bf16_lo(ew[2 * c + 1]) * einv, _bf16_hi(ew[2 * c + 1]) * einv))
        if esid < numel:
            gaddr = h8_base + Int64(r0 + et) * self.I + g * WT + ep * self.ept
            _stg_v2(gaddr, eq)
            if ep == 0:
                mHs[r0 + et, g] = es

    def _div(self, a, b):
        """The fp32 epilogue's division, picked at trace time (cfg.nc)."""
        return _div_rn_nc(a, b) if self.cfg.nc else _div_rn(a, b)

    def _sid(self, mSorted, ss0, i):
        """Sorted slot id i: the front's sid16 (cfg.front), the staged copy (cfg.smeta) or global memory, picked
        at trace time."""
        if self.fr:
            return _lds_u16(ss0 + 2 * i)
        return _lds_i32(ss0 + 4 * i) if self.cfg.smeta else mSorted[i]

    def _exp(self, mExpert, se0, c):
        if self.fr:
            return _lds_u16(se0 + 2 * c)
        return _lds_i32(se0 + 4 * c) if self.cfg.smeta else mExpert[c]

    def _twv(self, mTw, st0, f):
        return _lds_f32(st0 + 4 * f) if (self.fr or self.cfg.smeta) else mTw[f]

    def _nchunks(self, mNumPost, fnc0):
        """Chunks of 16 sorted rows: the front's nC (valid after fdone) or moe_align's padded total / 16."""
        if self.fr:
            return _lds_i32(fnc0)
        return mNumPost[0] // NTOK

    @cute.jit
    def _epi1f(self, tot0, tot1, stg, h8_base, hs_base, mSorted, ss0, r0, g, numel, tidx, col0, rbase):
        """FC1 epilogue with fp32 scales: v = SiLU(gate) * up in fp32 (exp without
        fast math, div.rn), never rounded before the quant (stock keeps it fp32). Per (token, group) amax over v's 128
        features: in-thread over r, across the 8 row lanes (shuffles), across the 8 consumer warps (shared memory).
        scale = div.rn(max(amax, 1e-10), 448); code = rn-satfinite(v * div.rn(1, scale)). The codes are staged as
        [token][feature] bytes for 16 B stores. Fragment element c + 2 r + 4 j: token col0 + 8 j + c, feature
        rbase + lane / 4 + 8 r. The caller's hand-off barrier after the previous item ordered that item's staging
        reads before these writes."""
        lane = tidx % 32
        warp = tidx // 32
        red = stg + CST_BYTES
        vs = []
        for i in cutlass.range_constexpr(NTOK // 2):
            gt = tot0[i]
            ex = cute.math.exp(-gt, fastmath=False)
            vs.append(self._div(gt, Float32(1.0) + ex) * tot1[i])
        cm = []
        for k1 in cutlass.range_constexpr(NTOK // 4):
            am = _absmax(Float32(0.0), vs[k1 % 2 + 4 * (k1 // 2)])
            am = _absmax(am, vs[k1 % 2 + 2 + 4 * (k1 // 2)])
            for sh in cutlass.range_constexpr(3):  # lane bits 2-4: the 8 row groups of the warp
                am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, offset=4 << sh))
            cm.append(am)
        if lane < 4:
            for k2 in cutlass.range_constexpr(NTOK // 4):
                _sts_f32(red + ((col0 + 8 * (k2 // 2) + k2 % 2) * 8 + warp) * 4, cm[k2])
        _bar_sync(EPI_BAR)
        for k3 in cutlass.range_constexpr(NTOK // 4):
            tcol = col0 + 8 * (k3 // 2) + k3 % 2
            pw = _lds_v4f(red + tcol * 32) + _lds_v4f(red + tcol * 32 + 16)
            gm = pw[0]
            for w in cutlass.range_constexpr(1, 8):
                gm = cute.arch.fmax(gm, pw[w])
            sc = self._div(cute.arch.fmax(gm, Float32(QUANT_EPS)), Float32(FP8_MAX))
            rc = self._div(Float32(1.0), sc)
            q2 = _e4m3x2(vs[k3 % 2 + 4 * (k3 // 2)] * rc, vs[k3 % 2 + 2 + 4 * (k3 // 2)] * rc)  # r = 0 low, r = 1 high
            cad = stg + tcol * CROW + rbase + lane // 4
            _sts_b8(cad, q2)
            _sts_b8(cad + 8, q2 >> 8)
            ssid = self._sid(mSorted, ss0, r0 + tcol)
            _stg_f32_if(hs_base + (Int64(r0 + tcol) * self.G + g) * 4, sc,
                        cutlass.select_(tidx < 4, cutlass.select_(ssid < numel, Int32(1), Int32(0)), Int32(0)))
        _bar_sync(EPI_BAR)
        if tidx < NTOK * 8:
            ot = tidx // 8
            oseg = tidx - ot * 8
            osid = self._sid(mSorted, ss0, r0 + ot)
            ow = _lds_v4(stg + ot * CROW + oseg * 16)
            if osid < numel:
                _stg_v4(h8_base + Int64(r0 + ot) * self.I + g * WT + oseg * 16, ow)

    @cute.jit
    def _epi2(self, tot0, tot1, p_base, mSorted, mTw, ss0, st0, r0, o, numel, col0, rlane):
        """FC2 epilogue: fp32 ``acc * router weight`` straight to the slots' partial rows. Fragment element
        c + 2 r + 4 j is column col0 + 8 j + c, row rlane + 8 r (tile h: + 128 h); a warp's store covers 4 slots x
        8 consecutive rows (four full 32 B sectors). Predicated stores: padding slots write nothing."""
        for k in cutlass.range_constexpr(NTOK // 4):
            fsid = self._sid(mSorted, ss0, r0 + col0 + 8 * (k // 2) + k % 2)
            fok = cutlass.select_(fsid < numel, Int32(1), Int32(0))
            fs = cutlass.min(fsid, numel - 1)
            ftw = self._twv(mTw, st0, fs)
            prow = p_base + (Int64(fs) * self.H + o * 256 + rlane) * 4
            for h in cutlass.range_constexpr(2):
                tot = tot0 if const_expr(h == 0) else tot1
                for r in cutlass.range_constexpr(2):
                    _stg_f32_if(prow + (h * WT + 8 * r) * 4, tot[(k % 2) + 2 * r + 4 * (k // 2)] * ftw, fok)

    @cute.jit
    def _combine_row(self, tk, p_base, y_base, col):
        """``y[tk, col:col+8] = bf16(f32(sum_k P[tk*topk + k, col:col+8]))``, the sum in float64 in slot order
        (``sum64``; else fp32 adds, a timing probe). ``ld.global.cg``: partials other CTAs stored in this kernel,
        from L2 (the caller's acquire ordered them)."""
        rb = p_base + (Int64(tk * self.topk) * self.H + Int64(col)) * 4
        lw = []  # every slot's loads first: one round trip a row
        for k in cutlass.range_constexpr(self.topk):
            lw.append(_ldg_cg_v4f(rb + k * self.H * 4) + _ldg_cg_v4f(rb + k * self.H * 4 + 16))
        fo = []
        if const_expr(self.cfg.sum64):
            # the float64 form (bitwise to its reference): exact widening, f64 adds in slot order, then one
            # f64 -> f32 rounding (RNE)
            dacc = []
            for k in cutlass.range_constexpr(self.topk):
                for z in cutlass.range_constexpr(8):
                    if const_expr(k == 0):
                        dacc.append(Float64(lw[k][z]))
                    else:
                        dacc[z] = dacc[z] + Float64(lw[k][z])
            for z in cutlass.range_constexpr(8):
                fo.append(Float32(dacc[z]))
        else:
            for k in cutlass.range_constexpr(self.topk):
                for z in cutlass.range_constexpr(8):
                    if const_expr(k == 0):
                        fo.append(lw[k][z])
                    else:
                        fo[z] = fo[z] + lw[k][z]
        yw = []
        for z in cutlass.range_constexpr(4):
            yw.append(_bf16x2(fo[2 * z], fo[2 * z + 1]))
        _stg_v4(y_base + (Int64(tk) * self.H + Int64(col)) * 2, yw)


# ------------------------------------------------------------------------------------------------------- host
_COMPILED: dict = {}
_WS: dict = {}
_SASS: dict = {}
_FPH: dict = {}


def cfg_tag(cfg: RgConfig) -> str:
    return (f"s{cfg.stages}-l{cfg.lag}" + ("" if cfg.fse_first else "-nf") + ("" if cfg.sum64 else "-f32")
            + ("" if cfg.pdl else "-np") + ("-e8" if cfg.ue8m0 else "") + ("" if cfg.nc else "-dn")
            + ("-om" if cfg.omajor else "") + ("" if cfg.smeta else "-gm") + (f"-c{cfg.cap}" if cfg.cap else "")
            + (f"-w{cfg.ne}" if cfg.ne > 1 else "") + ("-ef" if cfg.evict_first else "")
            + (f"-x{cfg.front}" if cfg.front else "") + (f"-xo{cfg.fopts}" if cfg.fopts else "")
            + (f"-r{cfg.rsplit}" if cfg.rsplit else "") + ("" if cfg.mb1 else "-nm")
            + ("-trace" if cfg.trace else ""))


def _cubin_stats():
    import glob

    d = os.environ.get("CUTE_DSL_DUMP_DIR")
    if not d or not os.environ.get("CUTE_DSL_KEEP_CUBIN"):
        return None
    return {p: (os.stat(p).st_mtime_ns, os.stat(p).st_size)
            for p in glob.glob(os.path.join(d, "*.cubin")) + glob.glob(os.path.join(d, "*.ptx"))}


CENSUS_OPS = ("CALL", "HGMMA", "QGMMA", "WARPGROUP.DEPBAR", "WARPGROUP.ARRIVE", "MUFU.RCP", "BAR.SYNC", "MEMBAR")


def _record_sass(key, compiled, before, cfg: RgConfig):
    """The new build's SASS .text bytes, resource use and census (the checks: CALL, HGMMA against
    WARPGROUP.DEPBAR, and ptxas -v's wgmma serialization lines on the kept PTX): from ``__cubin__``, else the dump
    files this compile changed (one fixed name per kernel class, so the changed one), copied to rg_<tag>.*."""
    import collections
    import re
    import shutil
    import subprocess

    info = {}
    cubin = getattr(compiled, "__cubin__", None)
    if isinstance(cubin, str) and os.path.isfile(cubin):
        with open(cubin, "rb") as f:
            cubin = f.read()
    elif not isinstance(cubin, (bytes, bytearray)):
        cubin = None
    d = os.environ.get("CUTE_DSL_DUMP_DIR")
    changed = [p for p, v in (_cubin_stats() or {}).items()
               if before is not None and before.get(p) != v and "RoutedFp8Moe" in p]
    if cubin is None:
        for p in changed:
            if p.endswith(".cubin"):
                with open(p, "rb") as f:
                    cubin = f.read()
    info["text_bytes"] = elf_text_bytes(cubin)
    if cubin is None or not d:
        _SASS[key] = info
        return
    dst = os.path.join(d, f"rg_{cfg_tag(cfg)}.cubin")
    with open(dst, "wb") as f:
        f.write(cubin)
    tool = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if os.path.exists(tool):
        txt = subprocess.run([tool, "--dump-resource-usage", dst], capture_output=True, text=True, timeout=60).stdout
        for k in ("REG", "STACK", "LOCAL", "SHARED"):
            v = re.findall(rf"\b{k}:(\d+)", txt)
            if v:
                info[k.lower()] = max(int(x) for x in v)
        sass = subprocess.run([tool, "-sass", dst], capture_output=True, text=True, timeout=300).stdout
        with open(dst[:-6] + ".sass", "w") as f:
            f.write(sass)
        cnt = collections.Counter()
        for ln in sass.splitlines():
            m = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_.]*)", ln)
            if m:
                cnt["instr"] += 1
                cnt.update(f for f in CENSUS_OPS if m.group(1) == f or m.group(1).startswith(f + "."))
        info["census"] = dict(cnt)
    ptx = [p for p in changed if p.endswith(".ptx")]
    pt = shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
    if ptx and os.path.exists(pt):
        pdst = dst[:-6] + ".ptx"
        shutil.copyfile(ptx[0], pdst)
        with open(pdst) as f:
            mm = re.search(r"\.minnctapersm\s+(\d+)", f.read())
        info["minnctapersm"] = int(mm.group(1)) if mm else 0
        run = subprocess.run([pt, "-arch=sm_90a", "-O3", "-v", pdst, "-o", dst[:-6] + ".ptxas.cubin"],
                             capture_output=True, text=True, timeout=600)
        lines = (run.stdout + run.stderr).splitlines()
        info["ptxas_wgmma"] = [s.strip()[:200] for s in lines if "C75" in s or "serializ" in s.lower()][:6]
        info["ptxas_regs"] = [s.strip()[:120] for s in lines if "registers" in s][:2]
    _SASS[key] = info


def _workspace(dev, T: int, topk: int, R: int, H: int, I: int, nctas: int):
    """Persistent buffers (grown on demand; the counters stay zero between calls)."""
    import torch

    ws = _WS.get(dev.index)
    if ws is None or ws["T"] < T or ws["R"] < R:
        Tc, Rc = max(T, 256), max(R, 8192)
        ws = {
            "T": Tc, "R": Rc,
            "h8": torch.zeros((Rc, I), dtype=torch.float8_e4m3fn, device=dev),
            "hs": torch.zeros((Rc, I // BLOCK), dtype=torch.float32, device=dev),
            "P": torch.zeros((Tc * topk, H), dtype=torch.float32, device=dev),
            "eh": torch.zeros((Rc // NTOK,), dtype=torch.int32, device=dev),
            "cnt": torch.zeros((Tc, H // 256), dtype=torch.int32, device=dev),
            "ctl": torch.zeros((4,), dtype=torch.int32, device=dev),
            "trace": torch.zeros((nctas, TRACE_SLOTS), dtype=torch.int64, device=dev),
        }
        _WS[dev.index] = ws
    return ws


def _front_placeholders(dev):
    """The front's operands in a build without it: never read (one small tensor in every place)."""
    import torch

    from .gmm_kernel import _to_cute

    d = _FPH.get(dev.index)
    if d is None:
        d = _FPH[dev.index] = _to_cute(torch.zeros(16, dtype=torch.int32, device=dev), 4)
    return (d,) * 23


def _shared_args(cfg: RgConfig, shared, w13, w13_s, w2, w2_s):
    """The kernel's mSh13 / mSh13s / mSh2 / mSh2s: (shx) the shared expert's gate_up (2I, H), its scales
    (2I/128, H/128), down (H, I) and its scales (H/128, I/128), each checked against the routed experts' per-expert
    shapes and read in place; otherwise the routed tensors again (never read)."""
    from .gmm_kernel import _to_cute

    E, N13, H = w13.shape
    I = N13 // 2
    if not cfg.shx:
        assert shared is None, "the shared tensors need an shx build ('-sx')"
        return (_to_cute(w13.view(E * N13, H)), _to_cute(w13_s, 4), _to_cute(w2.view(E * H, I)), _to_cute(w2_s, 4))
    assert shared is not None and len(shared) == 4, "an shx build takes shared = (gate_up, its scales, down, its scales)"
    sw13, sw13_s, sw2, sw2_s = shared
    for name, t, ref in (("gate_up", sw13, w13[0]), ("gate_up scales", sw13_s, w13_s[0]), ("down", sw2, w2[0]),
                         ("down scales", sw2_s, w2_s[0])):
        assert tuple(t.shape) == tuple(ref.shape) and t.dtype == ref.dtype, (name, t.shape, t.dtype, ref.shape)
        assert t.is_contiguous(), (name, t.stride())
    assert sw13.data_ptr() % 16 == 0 and sw2.data_ptr() % 16 == 0
    return (_to_cute(sw13), _to_cute(sw13_s, 4), _to_cute(sw2), _to_cute(sw2_s, 4))


def routed(x, w13, w13_s, w2, w2_s, topk_weights, topk_ids, out=None, cfg: RgConfig | None = None, a1=None,
           keep=None, trace=None, nctas=None, fse=False, align=None, shared=None):
    """The routed-expert call: stock's activation quant (UE8M0 groups of 128) and alignment (block 16), then the
    one kernel. ``w13`` (E, 2I, H), ``w2`` (E, H, I) FP8 with fp32 128 x 128 block scales. ``fse``: the weights
    are a fused-shared-expert pack (gmm_kernel.fse_pack / fse_route: the shared expert is expert E - 1, slot
    topk - 1 of every token); with ``cfg.fse_first`` its ceil(T / 16) chunks run first. ``align``: (sorted ids,
    block expert ids, padded total) in place of moe_align's (the fused front's global tables: the shared expert's
    chunks already first, so ``fse`` False). ``shared`` (an shx build): the shared expert's (gate_up, its scales,
    down, its scales), read in place as expert E of the tables, where E = w13's expert count (the routed ones)."""
    import torch

    from .gmm_kernel import _stream, _to_cute
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

    cfg = cfg or RgConfig()
    E, N13, H = w13.shape
    I = N13 // 2
    assert tuple(w2.shape) == (E, H, I), (w13.shape, w2.shape)
    assert str(w13_s.dtype) == "torch.float32" and str(w2_s.dtype) == "torch.float32"
    topk = topk_ids.shape[1]
    if a1 is None:
        a1 = per_token_group_quant_fp8(x, BLOCK, use_ue8m0=cfg.ue8m0)
    a1q, a1s = a1
    T = a1q.shape[0]
    assert a1q.is_contiguous() and a1s.is_contiguous() and tuple(a1s.shape) == (T, H // BLOCK), a1s.shape
    assert w13_s.is_contiguous() and w2_s.is_contiguous(), (w13_s.stride(), w2_s.stride())
    dev = a1q.device
    if nctas is None:
        nctas = torch.cuda.get_device_properties(dev).multi_processor_count
    assert not cfg.front, "routed_front runs the front builds"
    sh_args = _shared_args(cfg, shared, w13, w13_s, w2, w2_s)
    Et = E + 1 if cfg.shx else E  # the tables' experts (shx: the shared expert is id E)
    if align is None:
        sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, NTOK, Et)
    else:
        sorted_ids, expert_ids, num_post = align
    R = sorted_ids.numel()
    ws = _workspace(dev, T, topk, R, H, I, nctas)
    h8, hs, P, cnt = ws["h8"][:R], ws["hs"][:R], ws["P"][:T * topk], ws["cnt"][:T]
    if out is None:
        out = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
    if trace is None:
        trace = ws["trace"]
    nf = (T + NTOK - 1) // NTOK if (fse and cfg.fse_first) else 0
    tw = topk_weights.reshape(-1).to(torch.float32)
    if cfg.smeta:  # the staged copies' bounds and their 16 B cp.async sources
        assert R <= R_MAX and T * topk <= TW_MAX, (R, T, topk)
        if tw.data_ptr() % 16:
            tw = tw.clone()
        assert sorted_ids.data_ptr() % 16 == 0 and expert_ids.data_ptr() % 16 == 0
    args = (
        _to_cute(a1q, 16, 0), _to_cute(a1s, 4, 0), _to_cute(w13.view(E * N13, H)), _to_cute(w13_s, 4),
        _to_cute(w2.view(E * H, I)), _to_cute(w2_s, 4), *sh_args, _to_cute(sorted_ids, 4, 0),
        _to_cute(expert_ids, 4, 0), _to_cute(num_post, 4), _to_cute(tw, 4, 0), _to_cute(h8, 16, 0),
        _to_cute(hs, 4, 0), _to_cute(P, 16, 0), _to_cute(out, 16, 0), _to_cute(ws["eh"], 4, 0), _to_cute(cnt, 4, 0),
        _to_cute(ws["ctl"], 4), _to_cute(trace, 8, 0), *_front_placeholders(dev),
    )
    tail = (Int32(T * topk), Int32(nf), Int32(cfg.lag), Float32(0.0), Int32(nctas))
    key = (cfg, Et, H, I, topk, dev.index)
    if key not in _COMPILED:
        before = _cubin_stats()
        _COMPILED[key] = cute.compile(Sm90RoutedFp8Moe(cfg, Et, H, I, topk), *args, *tail, _stream())
        try:
            _record_sass(key, _COMPILED[key], before, cfg)
        except Exception as ex:  # noqa: BLE001 (a measurement, never the call's failure)
            _SASS[key] = {"sass_error": repr(ex)[:200]}
    _COMPILED[key](*args, *tail, _stream())
    if keep is not None:
        keep.update(a1q=a1q, a1s=a1s, sorted_ids=sorted_ids, expert_ids=expert_ids, num_post=num_post, h8=h8,
                    hs=hs, P=P, ws=ws, nf=nf, nctas=nctas)
    return out


def routed_front(s, router_w, shared_gate_w, norm_w, eps, w13, w13_s, w2, w2_s, cfg: RgConfig, fws, fouts,
                 out=None, keep=None, trace=None, shared=None):
    """The routed experts with the fused front in the same launch (``cfg.front`` = M rows): ``s`` (M, H)
    fp32, the residual sum; ``router_w`` (256, H), ``shared_gate_w`` and ``norm_w`` (H) bf16 as shipped (the norm
    forms 1 + w); ``w13`` / ``w2`` a fused-shared-expert pack (257 experts, the shared expert last: the front's id
    256). ``fws`` / ``fouts``: the front's WideWorkspace / WideOutputs, one M per workspace (its E_X counter and call
    counters advance one call a launch). The front's ids, weights, FP8 rows and scales land in ``fouts`` as its
    standalone kernel's would; y in ``out``. ``shared`` (an shx build): ``w13`` / ``w2`` hold the 256 routed
    experts and the shared expert (the front's id 256) is read in place from these four tensors (``routed``'s)."""
    import torch

    from .gmm_kernel import _stream, _to_cute

    fw = _front_module()
    assert cfg.front, cfg
    M = cfg.front
    E, N13, H = w13.shape
    I = N13 // 2
    topk = fw.SLOTS
    sh_args = _shared_args(cfg, shared, w13, w13_s, w2, w2_s)
    Et = E + 1 if cfg.shx else E
    assert tuple(w2.shape) == (E, H, I) and Et == fw.EXPERTS + 1, (w13.shape, w2.shape)
    assert tuple(s.shape) == (M, H) and s.dtype == torch.float32 and s.is_contiguous() and s.data_ptr() % 16 == 0
    dev = s.device
    nctas = FRONT_CTAS
    assert torch.cuda.get_device_properties(dev).multi_processor_count >= nctas
    fg = front_geom(M, cfg.fopts, topk, fw.EXPERTS)
    R = fg["scap"]
    ws = _workspace(dev, M, topk, R, H, I, nctas)
    h8, hs, P, cnt = ws["h8"][:R], ws["hs"][:R], ws["P"][:M * topk], ws["cnt"][:M]
    if out is None:
        out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    if trace is None:
        trace = ws["trace"]
    a1q = fouts.xq[:M].view(torch.float8_e4m3fn)
    a1s = fouts.xs[:M * fw.GROUPS].view(M, fw.GROUPS)
    tc = fw.to_cute
    fmkr = _front_mkr(fw, fws, dev, tc)
    rw = router_w.contiguous()
    sg = shared_gate_w.reshape(H).contiguous()
    nw = norm_w.reshape(H).contiguous()
    o = fouts
    args = (
        _to_cute(a1q, 16, 0), _to_cute(a1s, 4, 0), _to_cute(w13.view(E * N13, H)), _to_cute(w13_s, 4),
        _to_cute(w2.view(E * H, I)), _to_cute(w2_s, 4), *sh_args, _to_cute(o.srt[:16], 4, 0),
        _to_cute(o.eid[:16], 4, 0),
        _to_cute(o.npost[:1], 4), _to_cute(o.tw[:16], 4, 0), _to_cute(h8, 16, 0), _to_cute(hs, 4, 0),
        _to_cute(P, 16, 0), _to_cute(out, 16, 0), _to_cute(ws["eh"], 4, 0), _to_cute(cnt, 4, 0),
        _to_cute(ws["ctl"], 4), _to_cute(trace, 8, 0),
        tc(s), tc(nw), tc(rw), tc(sg), tc(o.xq), tc(o.xs), tc(o.ids), tc(o.tw), tc(o.srt), tc(o.eid), tc(o.npost),
        tc(o.hn), tc(fws.ll), *fmkr, tc(fws.idl), tc(fws.tww), tc(fws.xcnt),
        tc(fws.state), tc(fws.lg), tc(fws.trace), tc(fws.pr),
    )
    tail = (Int32(M * topk), Int32(0), Int32(cfg.lag), Float32(float(eps)), Int32(nctas))
    key = (cfg, Et, H, I, topk, dev.index)
    if key not in _COMPILED:
        before = _cubin_stats()
        _COMPILED[key] = cute.compile(Sm90RoutedFp8Moe(cfg, Et, H, I, topk), *args, *tail, _stream())
        try:
            _record_sass(key, _COMPILED[key], before, cfg)
        except Exception as ex:  # noqa: BLE001 (a measurement, never the call's failure)
            _SASS[key] = {"sass_error": repr(ex)[:200]}
    _COMPILED[key](*args, *tail, _stream())
    if keep is not None:
        keep.update(a1q=a1q, a1s=a1s, h8=h8, hs=hs, P=P, ws=ws, nf=0, nctas=nctas, R=R)
    return out


def combine_ref(P, T: int, topk: int, sum64: bool = True):
    """The combine's arithmetic in torch: slot order k = 0..topk-1 in float64 then fp32 (``sum64``), or in fp32
    adds (elementwise, RN each: the kernel's FADD chain), then bf16 (RNE)."""
    import torch

    v = P[:T * topk].view(T, topk, -1)
    s = v[:, 0].double() if sum64 else v[:, 0].clone()
    for k in range(1, topk):
        s = s + (v[:, k].double() if sum64 else v[:, k])
    return s.float().to(torch.bfloat16)


def _deq(w, sc):
    return w.float().double() * sc.double().repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)


def ref64(x, w13, w13_s, w2, w2_s, topk_weights, topk_ids):
    """The routed call in float64: dequantized FP8 weights x their 128 x 128 block
    scales, unquantized bf16 activations, exact SiLU, fp64 sums, the router weights as given. (T, H) float64."""
    import torch

    T = x.shape[0]
    I = w13.shape[1] // 2
    topk = topk_ids.shape[1]
    ref = torch.zeros((T, w2.shape[1]), dtype=torch.float64, device=x.device)
    xd = x.double()
    flat = topk_ids.long().reshape(-1)
    tok = torch.arange(T, device=x.device).repeat_interleave(topk)
    wts = topk_weights.reshape(-1).double()
    for e in torch.unique(flat).tolist():
        idx = (flat == e).nonzero().squeeze(1)
        t = tok[idx]
        h = xd[t] @ _deq(w13[e], w13_s[e]).t()
        gg, uu = h[:, :I], h[:, I:]
        ref.index_add_(0, t, ((gg / (1 + torch.exp(-gg)) * uu) @ _deq(w2[e], w2_s[e]).t()) * wts[idx, None])
    return ref


def intermediate_ref(keep, w13, w13_s, topk: int):
    """float64 gate and up for each valid sorted row, from the kernel's own x codes (a1q x a1s), and v = SiLU(gate)
    * up: the value its FC1 epilogue quantizes. Returns (v, gate, up: (npo, I) float64 with padding rows zero, the
    valid-row mask)."""
    import torch

    a1q, a1s = keep["a1q"], keep["a1s"]
    T = a1q.shape[0]
    I = w13.shape[1] // 2
    npo = int(keep["num_post"].item())
    sid = keep["sorted_ids"][:npo].long()
    valid = sid < T * topk
    rexp = keep["expert_ids"][:npo // NTOK].long().repeat_interleave(NTOK)
    xd = a1q.float().double() * a1s.double().repeat_interleave(BLOCK, 1)
    gu = torch.zeros((npo, 2 * I), dtype=torch.float64, device=a1q.device)
    for e in torch.unique(rexp[valid]).tolist():
        rows = (valid & (rexp == e)).nonzero().squeeze(1)
        gu[rows] = xd[sid[rows] // topk] @ _deq(w13[e], w13_s[e]).t()
    gg, uu = gu[:, :I], gu[:, I:]
    return gg / (1 + torch.exp(-gg)) * uu, gg, uu, valid


def _ord8(codes):
    """e4m3 codes as signed ordinals (adjacent representable values differ by 1; +0 and -0 are both 0)."""
    import torch

    b = codes.view(torch.uint8).to(torch.int16)
    m = b & 0x7F
    return torch.where(b >= 128, -m, m)


def quant32(g, u):
    """The FC1 quant in fp32 torch ops, as the kernel forms it (tensor / tensor is div.rn; never a scalar
    division): v = (g / (1 + exp(-g))) * u, scale = max(amax, 1e-10) / 448, code = rn-sat(v * (1 / scale)).
    Inputs (n, I) fp32. Returns (codes e4m3 (n, I), scales fp32 (n, G))."""
    import torch

    n, i_ = g.shape
    t = lambda c: torch.tensor(c, dtype=torch.float32, device=g.device)  # noqa: E731
    v = (g / (1 + torch.exp(-g))) * u
    sc = torch.maximum(v.abs().view(n, i_ // BLOCK, BLOCK).amax(-1), t(QUANT_EPS)) / t(FP8_MAX)
    q = (v.view(n, -1, BLOCK) * (t(1.0) / sc)[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.view(n, i_), sc


def code_stats(h8, hs, v, ue8m0: bool = False) -> dict:
    """Codes ``h8`` with scales ``hs`` against the float64 v: the scales' largest relative error against max(amax,
    eps) / 448 (UE8M0: its power of two at or above); codes against rn(v / own scale): the equal share and the
    largest distance in e4m3 steps; and the largest value error |code * scale - v| / the group's amax."""
    import torch

    n, G = hs.shape
    hs = hs.double()
    am = v.abs().view(n, G, BLOCK).amax(-1)
    s_ref = am.clamp_min(QUANT_EPS) / FP8_MAX
    if ue8m0:
        s_ref = torch.exp2(torch.ceil(torch.log2(s_ref)))
    q = (v.view(n, G, BLOCK) / hs[..., None]).clamp(-FP8_MAX, FP8_MAX).float().to(torch.float8_e4m3fn)
    d = (_ord8(h8) - _ord8(q.view(n, -1))).abs()
    ve = (h8.float().double().view(n, G, BLOCK) * hs[..., None] - v.view(n, G, BLOCK)).abs()
    return {"hs_rel_max": float((hs / s_ref - 1).abs().max()), "code_eq": float((d == 0).float().mean()),
            "code_dist_max": int(d.max()), "verr_max": float((ve / am.clamp_min(1e-300)[..., None]).max()), "rows": n}


def admit_stats(keep, ref, ue8m0: bool) -> dict:
    """The kernel's intermediate (codes and scales) against the float64 v (intermediate_ref ``ref``), beside two
    references measured the same way: ``em_*`` the quant32 form of the fp32-rounded float64 gate / up (equal
    to the kernel's own inputs when the FC1 sums are exact), and ``st_*`` stock's served form, gate / up rounded to
    bf16 (C1) before the same fp32 quant (it omits stock's own MMA error, so it flatters stock)."""
    import torch

    v, gg, uu, valid = ref
    npo = v.shape[0]
    out = {f"{k}": x for k, x in code_stats(keep["h8"][:npo][valid], keep["hs"][:npo][valid], v[valid], ue8m0).items()}
    for tag, cast in (("em", lambda z: z.float()), ("st", lambda z: z.to(torch.bfloat16).float())):
        q, sc = quant32(cast(gg[valid]), cast(uu[valid]))
        out.update({f"{tag}_{k}": x for k, x in code_stats(q, sc, v[valid]).items() if k != "rows"})
        if tag == "em" and not ue8m0:
            dk = (_ord8(keep["h8"][:npo][valid]) - _ord8(q)).abs()
            out["em_bit_eq"] = float((dk == 0).float().mean())
            out["em_bit_dist_max"] = int(dk.max())
            out["em_hs_eq"] = float((keep["hs"][:npo][valid] == sc).float().mean())
    return out


def check_all(y, keep, cfg: RgConfig, x, w13, w13_s, w2, w2_s, tw9, ids9, y_d16=None, keep_d16=None, ref=None,
              exact=False):
    """One call's checks. Every variant: y bitwise to the float64 combine of its own P (unless an fp32-combine
    probe), every counter zero after the call, y's error against ``ref64`` (and d16's, when given), and the
    intermediate against the float64 v from its own x codes (admit_stats). The fp32-scale form: with
    ``exact`` inputs (FC1 sums exact), codes and scales equal to quant32's; otherwise no further from the float64 v
    than stock's bf16-C1 form, and y's fp64 error at most 1.1x d16's. The -e8 build: h8 / hs / bf16(P) bitwise to
    d16's (check_call)."""
    T, topk = x.shape[0], ids9.shape[1]
    out = {}
    if ref is None:
        ref = ref64(x, w13, w13_s, w2, w2_s, tw9, ids9)
    rn = float(ref.norm())
    out["rel_l2_vs_ref64"] = float((y.double() - ref).norm()) / rn
    if y_d16 is not None:
        out["d16_rel_l2_vs_ref64"] = float((y_d16.double() - ref).norm()) / rn
        out["err_ratio_vs_d16"] = out["rel_l2_vs_ref64"] / max(out["d16_rel_l2_vs_ref64"], 1e-30)
    out["y_eq_ref"] = float((y == combine_ref(keep["P"], T, topk, cfg.sum64)).float().mean())
    ws = keep["ws"]
    out["counters_zero"] = bool(int(ws["eh"].abs().sum()) == 0 and int(ws["cnt"].abs().sum()) == 0
                                and int(ws["ctl"].abs().sum()) == 0)
    out.update({f"im_{k}": val for k, val in
                admit_stats(keep, intermediate_ref(keep, w13, w13_s, topk), cfg.ue8m0).items()})
    ok = out["counters_zero"] and out["y_eq_ref"] == 1.0
    if cfg.ue8m0:
        if keep_d16 is not None:
            out.update(check_call(y, keep, y_d16, keep_d16, T, topk))
            ok = (ok and out["h8_eq"] == 1.0 and out["hs_eq"] == 1.0 and out["c3_eq"] == 1.0
                  and out["y_vs_d16_rel_l2"] < 1e-2)
    elif exact:
        # FC1's sums are exact here, so the kernel's quant inputs are the float64 ones: codes and scales bitwise to
        # quant32 but for an exp ulp at a rounding edge (distance 1), and the fp64 quant within one step
        ok = (ok and out["im_em_bit_eq"] >= 0.9999 and out["im_em_bit_dist_max"] <= 1 and out["im_em_hs_eq"] >= 0.999
              and out["im_code_dist_max"] <= 1 and out["im_hs_rel_max"] <= 1e-5)
    else:
        # margin rule: at least as close to the float64 v as stock's bf16-C1 form (which flatters stock), and y's
        # fp64 error at most 1.1x d16's
        ok = (ok and out["im_code_eq"] >= out["im_st_code_eq"] and out["im_verr_max"] <= out["im_st_verr_max"]
              and out["im_hs_rel_max"] <= out["im_st_hs_rel_max"] and out.get("err_ratio_vs_d16", 1.0) <= 1.1)
    return ok, out


def elf_text_bytes(cubin):
    """Total size of the cubin's .text.* sections (ELF64 section headers): the kernel's SASS code bytes."""
    import struct

    if not isinstance(cubin, (bytes, bytearray)) or cubin[:4] != b"\x7fELF":
        return None
    shoff = struct.unpack_from("<Q", cubin, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", cubin, 0x3A)

    def sh(i):
        name, _typ, _flags, _addr, off, size = struct.unpack_from("<IIQQQQ", cubin, shoff + i * shentsize)
        return name, off, size

    _, stroff, strsz = sh(shstrndx)
    strtab = cubin[stroff:stroff + strsz]
    tot = 0
    for i in range(shnum):
        name, _, size = sh(i)
        if strtab[name:strtab.index(b"\0", name)].startswith(b".text"):
            tot += size
    return tot


def sass_info(cfg: RgConfig, E: int, H: int = 2048, I: int = 512, topk: int = 9, dev_index: int = 0) -> dict:
    """The compiled variant's SASS .text bytes and resource use (CUTE_DSL_KEEP_CUBIN + CUTE_DSL_DUMP_DIR set when
    the process starts; otherwise text_bytes is None)."""
    return dict(_SASS.get((cfg, E, H, I, topk, dev_index), {"text_bytes": None}))


# ------------------------------------------------------------------------------------------------- self-test
def check_call(y, keep, y_ref, keep_ref, T: int, topk: int) -> dict:
    """The kernel's outputs against gmm_dec d16's on the same inputs: h8 / hs == A2 / its scales on valid sorted
    rows, bf16(P) == C3, y == combine_ref(P) (all bitwise); y vs d16's output (moe_sum's fp32 sum of the bf16 C3,
    so not bitwise: rel L2); every counter zero after the call."""
    import torch

    numel = T * topk

    def by_slot(kp, name):
        """Rows of kp[name] indexed by slot id: moe_align orders the slots inside an expert's segment by atomics,
        so two calls' sorted rows match by slot, not by position."""
        n = int(kp["num_post"].item())
        sid = kp["sorted_ids"][:n].long()
        ok_ = sid < numel
        src = kp[name][:n][ok_]
        src = src.view(torch.uint8) if src.dtype == torch.float8_e4m3fn else src
        t = torch.zeros((numel,) + tuple(src.shape[1:]), dtype=src.dtype, device=src.device)
        t[sid[ok_]] = src
        return t

    h8, a2 = by_slot(keep, "h8"), by_slot(keep_ref, "a2q")
    out = {
        "h8_eq": float((h8 == a2).float().mean()),
        "hs_eq": float((by_slot(keep, "hs") == by_slot(keep_ref, "a2s")).float().mean()),
        "c3_eq": float((keep["P"][:numel].to(torch.bfloat16) == keep_ref["c3"][:numel]).float().mean()),
        "y_eq_ref": float((y == combine_ref(keep["P"], T, topk)).float().mean()),
    }
    d = (y.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-30)
    out["y_vs_d16_rel_l2"] = float(d)
    ws = keep["ws"]
    out["counters_zero"] = bool(int(ws["eh"].abs().sum()) == 0 and int(ws["cnt"].abs().sum()) == 0
                                and int(ws["ctl"].abs().sum()) == 0)
    return out


def _front_ref_config(fw, cfg: RgConfig):
    """The standalone front matching ``cfg``'s fused one but with global tables (moe_align's outputs): the same
    arithmetic, so the same ids, weights, rows and scales. Its grid is the front's default (CTAs from ROUTER_CTAS on
    route nothing, so 132 CTAs change no arithmetic): the reference stays on the front's checked form, and a fault
    in the 132-CTA form shows as a fused-build mismatch. swl, spre and ep (E_X parities) change no arithmetic and
    stay off here."""
    kw = {}
    for o in [o for o in cfg.fopts.split(".") if o and o not in ("swl", "spre", "ep")]:
        kw.update(FRONT_OPTS[o])
    return _front_cfg(fw, tokens=cfg.front, ue8m0=False, ntok=NTOK, shared_first=True, ew="ll", ll_poll=1,
                      tables=True, stab=False, **kw)


def _graph_us(fn, calls: int = 16, reps: int = 20) -> float:
    """us a call: one CUDA graph of ``calls`` calls, replayed ``reps`` times after three warm replays."""
    import torch

    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(calls):
            fn()
    for _ in range(3):
        gr.replay()
    torch.cuda.synchronize()
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(reps):
        gr.replay()
    t1.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(t1) * 1000.0 / (reps * calls)


def _selftest_front(a, dev, g) -> tuple:
    """The front builds (-x<M>): random router, gate and norm weights and s, a random 257-expert pack. Against the
    standalone front with global tables plus the same rg build reading them (two launches): the front's ids,
    weights, FP8 rows and scales, P and y all bitwise; y bitwise its own combine_ref; counters zero; a second call
    (the other Lamport parity) bitwise. Timing (--front-bench): one CUDA graph of 16 calls, fused against the two
    launches, the standalone front alone and rg alone."""
    import json
    import traceback

    import torch

    fw = _front_module()
    E, H, I = fw.EXPERTS + 1, 2048, 512

    def fp8(shape):
        return (torch.randn(shape, generator=g) * 0.6).to(torch.float8_e4m3fn).to(dev)

    def scl(shape):
        return torch.exp2(torch.randint(-9, -5, shape, generator=g).float() + torch.rand(shape, generator=g)).to(dev)

    w13, w13s = fp8((E, 2 * I, H)), scl((E, 2 * I // BLOCK, H // BLOCK))
    w2, w2s = fp8((E, H, I)), scl((E, H // BLOCK, I // BLOCK))
    rw = (torch.randn((fw.EXPERTS, H), generator=g) * 0.03).to(dev, torch.bfloat16)
    sg = (torch.randn((H,), generator=g) * 0.03).to(dev, torch.bfloat16)
    nw = (torch.randn((H,), generator=g) * 0.1).to(dev, torch.bfloat16)
    eps = 1e-6
    results, bad = [], []
    for name in [v for v in a.front_variants.split(",") if v]:
        cfg = config(name)
        M = cfg.front
        r = {}
        try:
            s = (torch.randn((M, H), generator=g) * 2.0).to(dev)
            fcfg = _front_ref_config(fw, cfg)
            ref_ws, ref_out = fw.WideWorkspace(dev), fw.WideOutputs(dev)
            front_ref = fw.MoEFrontWide(rw, sg, nw, eps, ref_ws, ref_out)
            rcfg = replace(cfg, front=0, fopts="")

            def two_launch(keep=None):
                front_ref(s, fcfg)
                v = _front_views(fw, ref_out, M, fcfg)
                return routed(None, w13, w13s, w2, w2s, v["weights"], v["ids"], cfg=rcfg, a1=(v["xq"], v["xs"]),
                              keep=keep, fse=False, align=(v["sorted"], v["expert_ids"], v["num_post"]))

            keep_ref = {}
            y_ref = two_launch(keep_ref).clone()
            torch.cuda.synchronize()
            P_ref = keep_ref["P"].clone()
            f_ws, f_out = fw.WideWorkspace(dev), fw.WideOutputs(dev)
            keep = {}
            y = routed_front(s, rw, sg, nw, eps, w13, w13s, w2, w2s, cfg, f_ws, f_out, keep=keep).clone()
            torch.cuda.synchronize()
            P = keep["P"].clone()
            n9 = M * fw.SLOTS
            r["ids_eq"] = bool(torch.equal(f_out.ids[:n9], ref_out.ids[:n9]))
            r["tw_eq"] = bool(torch.equal(f_out.tw[:n9], ref_out.tw[:n9]))
            r["xq_eq"] = bool(torch.equal(f_out.xq[:M], ref_out.xq[:M]))
            r["xs_eq"] = bool(torch.equal(f_out.xs[:M * fw.GROUPS], ref_out.xs[:M * fw.GROUPS]))
            r["P_eq"] = bool(torch.equal(P, P_ref))
            r["y_eq_two_launch"] = bool(torch.equal(y, y_ref))
            r["y_eq_ref"] = float((y == combine_ref(P, M, fw.SLOTS, cfg.sum64)).float().mean())
            ws = keep["ws"]
            r["counters_zero"] = bool(int(ws["eh"].abs().sum()) == 0 and int(ws["cnt"].abs().sum()) == 0
                                      and int(ws["ctl"].abs().sum()) == 0)
            ep = "ep" in cfg.fopts.split(".")
            r["xcnt"] = [int(v) for v in f_ws.xcnt[:2].tolist()]
            r["npost"] = int(f_out.npost[0])
            r["npost_ref"] = int(ref_out.npost[0])
            y2 = routed_front(s, rw, sg, nw, eps, w13, w13s, w2, w2s, cfg, f_ws, f_out, keep=keep).clone()
            torch.cuda.synchronize()
            r["repeat_bitwise"] = bool(torch.equal(y2, y) and torch.equal(keep["P"], P)
                                       and torch.equal(f_out.ids[:n9], ref_out.ids[:n9]))
            r["xcnt_after_2"] = [int(v) for v in f_ws.xcnt[:2].tolist()]
            ids9 = ref_out.ids[:n9].view(M, fw.SLOTS)
            tw9 = ref_out.tw[:n9].view(M, fw.SLOTS)
            xr = (ref_out.xq[:M].view(torch.float8_e4m3fn).double()
                  * ref_out.xs[:M * fw.GROUPS].view(M, fw.GROUPS).double().repeat_interleave(BLOCK, 1))
            ref = ref64(xr, w13, w13s, w2, w2s, tw9, ids9)
            r["rel_l2_vs_ref64_xq"] = float((y.double() - ref).norm()) / float(ref.norm())
            r["unique_experts"] = int(torch.unique(ids9[:, :8]).numel())
            r.update(sass_info(cfg, E, H, I, fw.SLOTS, dev.index))
            ok = (r["ids_eq"] and r["tw_eq"] and r["xq_eq"] and r["xs_eq"] and r["P_eq"] and r["y_eq_two_launch"]
                  and r["y_eq_ref"] == 1.0 and r["counters_zero"] and r["repeat_bitwise"]
                  and r["npost"] == r["npost_ref"] and r["xcnt"] == [M, 0]
                  and r["xcnt_after_2"] == ([0, M] if ep else [2 * M, 0]))
            if a.front_bench and ok:
                r["us_fused"] = _graph_us(lambda: routed_front(s, rw, sg, nw, eps, w13, w13s, w2, w2s, cfg, f_ws,
                                                               f_out))
                r["us_two_launch"] = _graph_us(two_launch)
                r["us_front_alone"] = _graph_us(lambda: front_ref(s, fcfg))
                v0 = _front_views(fw, ref_out, M, fcfg)
                r["us_rg_alone"] = _graph_us(lambda: routed(
                    None, w13, w13s, w2, w2s, v0["weights"], v0["ids"], cfg=rcfg, a1=(v0["xq"], v0["xs"]),
                    fse=False, align=(v0["sorted"], v0["expert_ids"], v0["num_post"])))
                y3 = routed_front(s, rw, sg, nw, eps, w13, w13s, w2, w2s, cfg, f_ws, f_out)
                torch.cuda.synchronize()
                r["after_bench_bitwise"] = bool(torch.equal(y3, y))
                ok = ok and r["after_bench_bitwise"]
        except Exception as ex:  # noqa: BLE001
            r, ok = {"error": repr(ex)[:400], "tb": traceback.format_exc()[-2500:]}, False
        r.update(variant=name, T=M, ok=ok)
        results.append(r)
        print(f"{'PASS' if ok else 'FAIL'} rg_front {name} T {M}: "
              + json.dumps({k: v for k, v in r.items() if k not in ("variant", "T", "ok", "tb")}), flush=True)
        if not ok:
            bad.append(name)
            if "tb" in r:
                print(r["tb"], flush=True)
        torch.cuda.empty_cache()
    return results, bad


def _selftest():
    import argparse
    import json
    import traceback

    import torch

    from . import gmm_kernel as gk

    ap = argparse.ArgumentParser()
    ap.add_argument("--modules", default="")
    ap.add_argument("--variants", default="s5,s6,s5-l8,s5-nf,s5-f32,s5-np,s5-e8")
    ap.add_argument("--tokens", default="32,64,128")
    ap.add_argument("--experts", type=int, default=64, help="routed experts (plus one shared)")
    ap.add_argument("--traced", default="s5", help="variants also compiled and checked with trace on")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exact", type=int, default=1, help="also the exact-FC1 input set (the quant's positive control)")
    ap.add_argument("--front-variants", default="", help="front builds (-x<M>) checked against the two launches")
    ap.add_argument("--front-bench", type=int, default=0, help="also time the front builds (CUDA graphs)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if os.environ.get("CUTE_DSL_DUMP_DIR"):
        os.makedirs(os.environ["CUTE_DSL_DUMP_DIR"], exist_ok=True)
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(a.seed)  # CPU generator: inputs do not depend on the SM count
    E, H, I, K = a.experts + 1, 2048, 512, 8

    def fp8(shape):
        return (torch.randn(shape, generator=g) * 0.6).to(torch.float8_e4m3fn).to(dev)

    def scl(shape):
        return torch.exp2(torch.randint(-9, -5, shape, generator=g).float() + torch.rand(shape, generator=g)).to(dev)

    def small(shape):  # {0, +-1, +-2}: every FC1 product and sum exact in the tensor core and in fp32
        return torch.randint(-2, 3, shape, generator=g).float().to(torch.float8_e4m3fn).to(dev)

    def ones(shape):
        return torch.ones(shape, dtype=torch.float32, device=dev)

    sets = {"rand": (fp8((E, 2 * I, H)), scl((E, 2 * I // BLOCK, H // BLOCK)), fp8((E, H, I)),
                     scl((E, H // BLOCK, I // BLOCK)))}
    if a.exact:
        sets["exact"] = (small((E, 2 * I, H)), ones((E, 2 * I // BLOCK, H // BLOCK)), small((E, H, I)),
                         ones((E, H // BLOCK, I // BLOCK)))
    c13, c2 = gk.config_pair("d16")
    runs = [(v, config(v)) for v in a.variants.split(",") if v]
    runs += [(v + "+trace", replace(config(v), trace=True)) for v in a.traced.split(",") if v]
    results, bad = [], []
    if a.front_variants:
        results, bad = _selftest_front(a, dev, g)
        bad = [f"front {b}" for b in bad]
    for kind, tt in ([(k, int(t)) for k in sets for t in a.tokens.split(",")] if runs else []):
        w13, w13s, w2, w2s = sets[kind]
        a1 = None
        if kind == "exact":
            a1 = (small((tt, H)), ones((tt, H // BLOCK)))
            x = a1[0].float().to(torch.bfloat16)
        else:
            x = torch.randn((tt, H), generator=g).to(dev, torch.bfloat16)
        ids = torch.stack([torch.randperm(E - 1, generator=g)[:K] for _ in range(tt)]).to(dev, torch.int32)
        tw = torch.rand((tt, K), generator=g) + 0.05
        tw = (tw / tw.sum(-1, keepdim=True)).to(dev)
        sgw = torch.sigmoid(torch.randn((tt, 1), generator=g)).to(dev)
        ids9, tw9 = gk.fse_route(ids, tw, sgw, E - 1)
        keep_ref = {}
        y_ref = gk.routed_experts(x, w13, w13s, w2, w2s, tw9, ids9, cfg13=c13, cfg2=c2, keep=keep_ref,
                                  act_ue8m0=True)
        ref = ref64(x, w13, w13s, w2, w2s, tw9, ids9)
        torch.cuda.synchronize()
        # (shx) the routed experts alone and the shared expert in separate allocations (the module's layout)
        wr = (w13[:E - 1], w13s[:E - 1], w2[:E - 1], w2s[:E - 1])
        sh = tuple(t[E - 1].clone() for t in (w13, w13s, w2, w2s))
        for name, cfg in runs:
            try:
                keep = {}
                wsel, kws = (wr, {"shared": sh}) if cfg.shx else ((w13, w13s, w2, w2s), {})
                y = routed(x, *wsel, tw9, ids9, cfg=cfg, keep=keep, fse=True, a1=a1, **kws)
                torch.cuda.synchronize()
                ok, r = check_all(y, keep, cfg, x, w13, w13s, w2, w2s, tw9, ids9, y_d16=y_ref, keep_d16=keep_ref,
                                  ref=ref, exact=kind == "exact")
                p1 = keep["P"].clone()
                if cfg.shx:  # the same build without shx on the pack: every output bit for bit (h8 / hs / P are
                    # workspace views, so the shx call's are copied first)
                    h81, hs1 = keep["h8"].clone(), keep["hs"].clone()
                    kp = {}
                    yp = routed(x, w13, w13s, w2, w2s, tw9, ids9, cfg=replace(cfg, shx=False), keep=kp, fse=True,
                                a1=a1)
                    torch.cuda.synchronize()
                    R_ = h81.shape[0]
                    r["shx_vs_pack_bitwise"] = bool(
                        torch.equal(yp, y) and torch.equal(kp["P"], p1)
                        and torch.equal(kp["h8"][:R_].view(torch.uint8), h81.view(torch.uint8))
                        and torch.equal(kp["hs"][:R_], hs1))
                    ok = ok and r["shx_vs_pack_bitwise"]
                y2 = routed(x, *wsel, tw9, ids9, cfg=cfg, fse=True, a1=a1, **kws)
                torch.cuda.synchronize()
                r["repeat_bitwise"] = bool(torch.equal(y2, y) and torch.equal(keep["P"], p1))
                if cfg.trace:
                    tr = keep["ws"]["trace"].cpu()
                    r["trace_items"] = int(tr[:, TRACE["n_fc1"]].sum() + tr[:, TRACE["n_fc2"]].sum())
                    r["trace_items_expected"] = 12 * int(keep["num_post"].item()) // NTOK
                    r["trace_rows"] = int(tr[:, TRACE["e_rows"]].sum())
                    r["trace_rows_expected"] = tt * (H // 256)
                r.update(sass_info(cfg, E, H, I, ids9.shape[1], dev.index))
                ok = (ok and r["repeat_bitwise"] and r.get("trace_items") == r.get("trace_items_expected")
                      and r.get("trace_rows") == r.get("trace_rows_expected"))
            except Exception as ex:  # noqa: BLE001
                r, ok = {"error": repr(ex)[:400], "tb": traceback.format_exc()[-1500:]}, False
            r.update(variant=name, set=kind, T=tt, ok=ok)
            results.append(r)
            print(f"{'PASS' if ok else 'FAIL'} rg_selftest {name} {kind} T {tt}: "
                  + json.dumps({k: v for k, v in r.items() if k not in ("variant", "set", "T", "ok", "tb")}),
                  flush=True)
            if not ok:
                bad.append(f"{name} {kind} T {tt}")
                if "tb" in r:
                    print(r["tb"], flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "rg_selftest.json"), "w") as f:
            json.dump(results, f, indent=1)
    print(("FAIL" if bad else "PASS") + f" rg_selftest: {len(results) - len(bad)}/{len(results)} ok"
          + (f"; failed {bad}" if bad else ""), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    _selftest()
