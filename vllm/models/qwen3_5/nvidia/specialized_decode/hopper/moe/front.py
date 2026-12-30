# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501,SIM102
"""Qwen3.5/3.6 decode: the MoE block's front on SM90 in one launch.

For M = 8, 16, 32, 64 or 128 tokens, one kernel (or its `pre` / `post` halves
inside a larger persistent kernel) forms the Gemma RMSNorm of the residual sum,
the router GEMM on tensor cores, the shared expert's gate logit, the softmax
top-8 (the ids and weights of vLLM's `topk_softmax`), the FP8 activations
(per-token groups of 128 columns, float32 scales) and every expert's token set.

Input: the residual sum s in float32, or (`pair`) x and the residual r in bf16,
with s = x + r formed in the kernel and bf16(s), the next residual, written to
`rout`. Outputs: `ids` / `tw` [M, 9] token-major, the shared expert as id 256 in
slot 8 with the sigmoid of its gate logit as its weight; the FP8 rows `xq` and
scales `xs`; and (`tables`) `moe_align_block_size`'s sorted rows, block expert
ids and padded total for blocks of NTOK rows, or (`stab`) the same tables in
every CTA's shared memory.

The CTAs exchange data through global memory, with no grid-wide barrier:
  E_R  each token's 256 router logits (bf16 pairs) and its shared-gate logit as
       Lamport words: a reader reloads them until no word is the sentinel;
  E_W  each token's 8 ids packed in two Lamport words (byte k: pick k) and its
       9 weights as Lamport words;
  E_X  a counter each quantized FP8 row releases.

Work split: 128 router CTAs of 8 warps. The M tokens form NB = M / 8 blocks; CTA
c takes token block c // NE and the EB = 2 NB experts of expert block c % NE
(NE = 128 / NB).
  pre     before griddepcontrol.wait (static operands only): the CTA's router
          rows into shared memory by bulk copies (4 KiB a row; row r rotated by
          16 (r % 8) bytes, so ldmatrix's 8 rows hit 8 bank groups), the norm
          weight w into registers and, for the gate warp, the shared gate's row.
  rows    warp w loads its block's row w (lane l: columns 128 j + 4 l .. + 3)
          and normalizes it: rstd = rsqrt.approx(mean(s^2) + eps), y = bf16((s *
          rstd) * (1 + w)) with 1 + w in float32. It stores y into its shared
          row, 16-byte chunk c at chunk c ^ w: the router's B operand.
  router  mma.sync m16n8k16 bf16 with float32 accumulation; the K parts are
          summed in a fixed order, rounded to bf16 and published on E_R.
  gate    the CTA of expert block e < 8 owns token 8 tb + e (tb: its token
          block): warp e publishes the shared gate's logit, then quantizes the
          row (FP8 codes and scales to global memory) and releases E_X.
  rank    warp e + 1 of that CTA reloads the token's logits and ranks them as
          `topk_softmax` does (`fast_rank`: by bf16 logit, with a guard that
          falls back to the probability order wherever the two could differ;
          `merge_rank`: the fast keys' top 8 by a bitonic warp merge), stores
          the ids and weights and publishes E_W.
  tables  threads < 2 M of every CTA reload one E_W word each, keep the ids in
          shared memory and count them; all 8 warps scan the padded counts into
          offsets (position 0, the shared expert, holds M rows); then warp j of
          CTA c writes position c + j * ctas's sorted rows (ascending tokens, as
          `moe_align_block_size`). `stab`: every CTA builds the tables in its
          own shared memory from token bitmaps instead, so every CTA holds the
          same tables.

Parity: bit 0 of `post`'s `pword` picks the call's half of E_R and E_W;
consecutive calls must alternate it (a persistent kernel passes its layer index,
the standalone kernel a per-CTA call counter). After the wait, each CTA re-arms
its own E_R words of the other parity for every token up to MAX_TOKENS, so one
workspace serves every M, and each rank warp re-arms the other parity's E_W
words. The launch that used them has completed by then, and the next one uses
them only after its own wait. E_X grows by M a call, or (`ex_par`) is kept in
two parities, CTA 0 resetting the other parity's counter.

Every float32 division is `_div_rn_nc`: div.rn without the slow-path call.

`instrument` builds read the runtime `flags`: bit 0 dumps the logits (`lg`),
the normalized rows (`hn`) and the probe words (`pr`); bit 1 stamps per-CTA
globaltimer values (TRACE_NAMES). Other builds carry no such code.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32

from vllm.cute_utils import warp_scan_inclusive_i32
from vllm.models.common.ops.moe_tail_fusion.primitives import to_cute
from vllm.models.glm5next.nvidia.specialized_decode.cutedsl.host import (
    fake,
    resolve_kernel,
)
from vllm.models.glm5next.nvidia.specialized_decode.cutedsl.primitives import (
    add_rn,
    asm,
    bits_float,
    copy_g2s,
    float_bits,
    fma,
    ldmatrix,
    load_words,
    mma,
    pack_fp8,
    pack_pair,
    store_words,
    wait,
    warp_sum,
)

HIDDEN = 2048
EXPERTS = 256
TOP_K = 8
SLOTS = TOP_K + 1  # the shared expert is slot 8
GROUP = 128
GROUPS = HIDDEN // GROUP
FP8_MAX = 448.0
QUANT_EPS = 1e-10
THREADS = 256
WARPS = THREADS // 32
TB = 8  # tokens a block (warp w: the block's token w)
JB = HIDDEN // GROUP  # column blocks of a lane: columns 128 j + 4 lane + i
ROUTER_CTAS = 128
MAX_CTAS = 132
MAX_TOKENS = 128
ROW = (
    HIDDEN * 2
)  # a bf16 row in shared memory (y: chunks XOR-swizzled; router: rotated)
LLW = 132  # Lamport words of a token's logits: 128 expert pairs, the gate's, pad
GATE_WORD = 128
LOGIT_COLS = 264  # (dump) 256 logits, the shared gate's, padding
HIST = 288
SENTINEL = 0xFFFFFFFF
CANON_NAN = 0x7FC00000
WAIT_LIMIT_NS = 200_000_000
# The fault path (`Sm90MoEFrontWide.fault_host`): the edge each front wait reports (the host's own waits
# use lower edges), and the spin polls between the host's timeout checks (each poll is an L2 round trip)
FAULT_E_PRE = 9  # pre's router rows landed (land_pre)
FAULT_E_POST = 10  # post's router rows landed
FAULT_E_LOGITS = 11  # the rank's logit / gate words (row: token, word: word index)
FAULT_E_EW = 13  # E_W packed-id / weight words (row: thread or index)
FAULT_E_EW_W = 14  # (stab) the weight chunks' second poll (row: thread)
FAULT_POLL_CHECKS = 16
TRACE_NAMES = (
    "entry",
    "wait",
    "row loaded",
    "y stored",
    "W landed",
    "published",
    "token polled",
    "ranked",
    "E_W acquired",
    "counts done",
    "offsets done",
    "rows done",
    "exit",
    "scan start",
    "scan local",  # warp 0 after the tail's bar; after the scan's first loop and warp scan
    # (stab) the last thread's time: its picks placed, its positions' chunk ids (and padding) written,
    # its weight chunks stored
    "placed",
    "chunks done",
    "weights stored",
    # (x_local at 16 tokens) the last warp's time with its other-block rows in the CTA's shared memory
    "other rows",
)
TRACE_FIELDS = len(TRACE_NAMES)
PROBE_CTA = ROUTER_CTAS - 1
PROBE_WORDS = 2 * MAX_TOKENS * SLOTS
MIN_SMEM = 116 * 1024  # one CTA an SM, as in the megakernel
WSUM = 272  # (scan_all) offs[WSUM + w]: warp w's padded total (offs holds HIST words; positions use 0 .. 257)
# (stab, dump) every CTA's shared-memory tables, as words at pr[cta * TDW + ...]: sid16 (one word an entry),
# xc (one word a chunk), tws (weight bits), nC
NTOK = 16  # moe_align's block size (the tables' chunk)
TD_SID = 0
TD_XC = 5120  # >= sorted_capacity(MAX_TOKENS, NTOK) = 5007
TD_TW = 5440  # >= TD_XC + 5007 // 16
TD_NC = TD_TW + MAX_TOKENS * SLOTS
TDW = 6656  # >= TD_NC + 1, a multiple of 16
# (x_local) the caller's shared-memory FP8 rows: pitch XQ_PITCH bytes (2048 gives a 2-way LDS.128 conflict)
XQ_PITCH = HIDDEN + 64
X_LOCAL_M = 8  # x_local's block (tb = 8: every warp a row): tokens 8 or 2 x 8
X_LOCAL_MAX = 2 * X_LOCAL_M  # x_local's widest call: two token blocks
# (x_local, dump) every CTA's local rows and scales as words at pr[PROBE_WORDS + cta * XDW + ...]: row t's
# HIDDEN / 4 code words at t * HIDDEN / 4, then the M x GROUPS scales (beside the probe's words)
XDW = X_LOCAL_MAX * (HIDDEN // 4 + GROUPS)
# (self_rank, dump) every CTA's shared-memory ids and weights as words at pr[SR_BASE + cta * SRW + ...]: the
# 2 M packed id words (byte k: pick k), then the M x SLOTS weight bits
SR_BASE = PROBE_WORDS + MAX_CTAS * XDW
SRW = X_LOCAL_M * (2 + SLOTS)
# every CTA of the widest grid
PR_WORDS = max(SR_BASE + MAX_CTAS * SRW, MAX_CTAS * TDW)


# ---------------------------------------------------------------- primitives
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


@asm(Uint32, pure=True)
def _max_u32(a, b):
    return "max.u32 $0,$1,$2;", "=r,r,r", (Uint32(a), Uint32(b))


@asm(Uint32, pure=True)
def _min_u32(a, b):
    return "min.u32 $0,$1,$2;", "=r,r,r", (Uint32(a), Uint32(b))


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


@asm()
def _red_shared_add(address, value):
    return "red.shared.add.u32 [$0],$1;", "r,r,~{memory}", (address, Uint32(value))


@asm()
def _red_shared_or(address, value):
    return "red.shared.or.b32 [$0],$1;", "r,r,~{memory}", (address, Uint32(value))


@asm()
def _red_shared_max_u64(address, value):
    return "red.shared.max.u64 [$0],$1;", "r,l,~{memory}", (address, Int64(value))


@asm()
def _red_release_add(address, value):
    """A gpu-scope release add (the E_X counter)."""
    return (
        "red.release.gpu.global.add.u32 [$0],$1;",
        "l,r,~{memory}",
        (address, Uint32(value)),
    )


@asm(Float32, pure=True)
def _mul_rn(a, b):
    return "mul.rn.f32 $0,$1,$2;", "=f,f,f", (Float32(a), Float32(b))


@asm(Float32, pure=True)
def _rsqrt_approx(value):
    return "rsqrt.approx.ftz.f32 $0,$1;", "=f,f", (Float32(value),)


@asm(Float32, pure=True)
def _div_rn_nc(a_, b_):
    """The quotient a / b as div.rn.f32 with no slow-path CALL.
    Exact where b is not +-0 or subnormal and a / b is normal, or a = +-0, or a or b is not finite. The front's
    sites are inside that domain: max(amax, 1e-10) / 448; 1 / scale (scale in [2.2e-13, 7.6e35] or inf); 1 / sum
    (sum in [1, 256]); 1 / sel (sel in (0, 1], only when sel > 0); 1 / (1 + exp(-g)) (in [1, inf])."""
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
    return code, "=f,f,f", (Float32(a_), Float32(b_))


@asm((Int32, Uint32, Uint32, Uint32, Uint32))
def _ll_ld4(address):
    """One relaxed 16-byte load; the first result is 1 when no word is the sentinel."""
    code = "{ .reg .pred p; ld.relaxed.gpu.global.v4.u32 {$1,$2,$3,$4},[$5]; "
    code += "mov.b32 $0,1; "
    for i in range(1, 5):
        code += f"setp.eq.u32 p,${i},0xFFFFFFFF; @p mov.b32 $0,0; "
    code += "}"
    return code, "=r,=r,=r,=r,=r,l,~{memory}", (address,)


@asm((Int32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32))
def _ll_ld9(a1, a4, b4):
    """(stab) One relaxed word and two relaxed 16-byte loads, all issued before any
    test; the first result is 1 when none of the nine words is the sentinel."""
    code = "{ .reg .pred p; ld.relaxed.gpu.global.u32 $1,[$10]; "
    code += "ld.relaxed.gpu.global.v4.u32 {$2,$3,$4,$5},[$11]; "
    code += "ld.relaxed.gpu.global.v4.u32 {$6,$7,$8,$9},[$12]; mov.b32 $0,1; "
    for i in range(1, 10):
        code += f"setp.eq.u32 p,${i},0xFFFFFFFF; @p mov.b32 $0,0; "
    code += "}"
    return code, "=r," * 10 + "l,l,l,~{memory}", (a1, a4, b4)


@asm((Int32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32))
def _ll_ld8(a4, b4):
    """(stab) Two relaxed 16-byte loads, both issued before any test; the
    first result is 1 when none of the eight words is the sentinel."""
    code = "{ .reg .pred p; ld.relaxed.gpu.global.v4.u32 {$1,$2,$3,$4},[$9]; "
    code += "ld.relaxed.gpu.global.v4.u32 {$5,$6,$7,$8},[$10]; mov.b32 $0,1; "
    for i in range(1, 9):
        code += f"setp.eq.u32 p,${i},0xFFFFFFFF; @p mov.b32 $0,0; "
    code += "}"
    return code, "=r," * 9 + "l,l,~{memory}", (a4, b4)


@asm((Int32, Uint32, Uint32, Uint32, Uint32, Uint32))
def _ll_ld5(a4, a1):
    """(gate5) One relaxed 16-byte load and one relaxed word, both issued before
    any test; the first result is 1 when none of the five words is the sentinel."""
    code = "{ .reg .pred p; ld.relaxed.gpu.global.v4.u32 {$1,$2,$3,$4},[$6]; "
    code += "ld.relaxed.gpu.global.u32 $5,[$7]; mov.b32 $0,1; "
    for i in range(1, 6):
        code += f"setp.eq.u32 p,${i},0xFFFFFFFF; @p mov.b32 $0,0; "
    code += "}"
    return code, "=r," * 6 + "l,l,~{memory}", (a4, a1)


@asm((Int32, Uint32))
def _ll_ld1(address):
    """One relaxed word; the first result is 1 when it is not the sentinel."""
    code = "{ .reg .pred p; ld.relaxed.gpu.global.u32 $1,[$2]; mov.b32 $0,1; "
    code += "setp.eq.u32 p,$1,0xFFFFFFFF; @p mov.b32 $0,0; }"
    return code, "=r,=r,l,~{memory}", (address,)


@cute.jit
def _canon_bits(value):
    """`value`'s bits, NaN as one canonical NaN: never the sentinel."""
    bits = Uint32(float_bits(value))
    if (bits & Uint32(0x7FFFFFFF)) > Uint32(0x7F800000):
        bits = Uint32(CANON_NAN)
    return bits


@cute.jit
def _group_scale(amax):
    """The per-token-group scale of vLLM: max(amax, eps) / 448 (float32)."""
    num = cute.arch.fmax(amax, Float32(QUANT_EPS))
    scale = _div_rn_nc(num, Float32(FP8_MAX))
    return scale


@cute.jit
def _bf16_lo(word):
    return bits_float(Uint32(word) << Uint32(16))


@cute.jit
def _bf16_hi(word):
    return bits_float(Uint32(word) & Uint32(0xFFFF0000))


@asm(Uint32)
def _ld_acquire(address):
    """A gpu-scope acquire load of one word (the MoE block kernel's counter waits)."""
    return "ld.acquire.gpu.global.u32 $0,[$1];", "=r,l,~{memory}", (address,)


# -------------------------------------------------------------------- config
@dataclass(frozen=True)
class WideConfig:
    """One build of the front. Every form normalizes 8-token blocks (TB), ranks
    from Lamport words, polls one packed-ids word a thread and forms every
    float32 division without a slow-path call; activation scales are float32."""

    tokens: int = 32  # M: 8, 16, 32, 64 or 128
    use_pdl: bool = True
    trigger_entry: bool = (
        True  # (standalone kernel) dependents may launch once every CTA has started
    )
    fast_rank: bool = (
        False  # top-8 by bf16 logit with an exact guard, else by probability
    )
    merge_rank: bool = False  # (fast_rank) the fast keys' top-8 by a bitonic warp merge instead of 8 redux rounds
    land_pre: bool = (
        False  # `pre` waits for the router rows (before griddepcontrol.wait)
    )
    instrument: bool = False  # compile the dump (flags bit 0) and trace (flags bit 1) code; False: neither
    ctas: int = ROUTER_CTAS  # the grid; CTAs from ROUTER_CTAS on route no experts
    bar_id: int = 1  # the front warps' named barrier
    tables: bool = True  # moe_align's outputs (sorted rows, block expert ids, padded total); False: the front
    # ends after the rank, and the caller builds its tables from the packed-id and weight words
    stab: bool = False  # (tables) instead of the global sorted rows and block ids, each CTA builds the tables in
    # its shared memory: sid16 (slot ids, chunk-major, padding 9 M, the shared expert's chunks first), xc (the
    # expert of each chunk), tws (the 9 M weights) and nC; ascending tokens within an expert, from per-CTA token
    # bitmaps, so every CTA holds the same tables
    nacc: int = 1  # independent router accumulator sets a warp: k-step i accumulates into set i % nacc, summed in
    # a fixed order before the partial store (the accumulation order changes, as the K split already does)
    ax2: bool = False  # (2 M / TB <= 8 experts a CTA) the A fragment by one ldmatrix x2: rows 8-15 alias rows 0-7
    gate5: bool = False  # the rank warp polls its four logit words and the shared gate's word in one load round
    wt: bool = False  # (32 or more experts a CTA) a warp takes every MMA tile of its K part, so the tiles share
    # one B fragment
    x_local: bool = False  # (tokens 8 or 16, tables off) every CTA, those from ROUTER_CTAS on too, holds every
    # row's FP8 codes and scales in the caller's shared memory (`_quant`'s arithmetic): codes at
    # xq_s + t XQ_PITCH + 128 j + 4 l, scales at xs_s[t GROUPS + g], complete at post's last bar. At 16 tokens a
    # router CTA normalizes its own block's rows for the router and the other block's rows after the publish
    x_global: bool = True  # the gate warps' FP8 rows and scales to global memory, and the E_X release (False:
    # neither; needs x_local)
    ex_par: bool = (
        False  # E_X in two parities: a call releases into xcnt[parity] and CTA 0 resets
    )
    # xcnt[1 - parity] after its wait (False: xcnt[0] grows by M a call)
    tready: bool = False  # after post's last bar, local thread 0 arrives once on the caller's count-1 mbarrier
    # `tmb` (the tables and rows are ready)
    self_rank: bool = False  # (tokens 8, tables off) every CTA, those from ROUTER_CTAS on too, polls every
    # token's published logits and warp w ranks token w into its own shared memory: the packed ids at sid[2 w],
    # sid[2 w + 1] (byte k: pick k) and the weights at tws[w SLOTS + k], complete at post's last bar; CTA 0 alone
    # writes the global ids and weights. A CTA may start call n + 1 only once every CTA has finished call n's rank
    ew_acquire: bool = False  # (tokens 8, tables off) after the rank warps' words, every CTA polls every token's
    # packed ids and weights into sid / tws (self_rank's outputs, by the rank warps' words)
    pair: bool = False  # the input is x and the residual r (bf16 [M, HIDDEN] each; the kernel's `s` is x, `rin`
    # is r): s = float(x) + float(r) (add.rn), the norm as from the fp32 s; the block-head CTA of each row's
    # block (x_local at 8 tokens: CTA 0) writes bf16(s) to `rout`, a separate tensor: never in place, since every
    # router CTA of a block (x_local: every CTA) reads the block's r rows

    def validate(self) -> None:
        assert self.tokens in (8, 16, 32, 64, 128), self
        assert self.fast_rank or not self.merge_rank, self
        assert ROUTER_CTAS <= self.ctas <= MAX_CTAS, self
        assert 1 <= self.bar_id <= 15, self
        assert self.tables or not self.stab, self
        assert self.nacc in (1, 2, 4), self
        assert not self.ax2 or self.tokens // TB <= 4, self  # eb = 2 M / TB <= 8
        assert self.x_global or self.x_local, self
        assert not self.x_local or (
            self.tokens in (X_LOCAL_M, X_LOCAL_MAX) and not self.stab
        ), self
        # two blocks: tables off (their trace slot holds the other rows' stamp)
        assert not (self.x_local and self.tokens == X_LOCAL_MAX) or not self.tables, (
            self
        )
        # (self_rank, ew_acquire) 8 tokens: warp w ranks token w
        assert not self.self_rank or (self.tokens == X_LOCAL_M and not self.tables), (
            self
        )
        assert not self.ew_acquire or (
            self.tokens == X_LOCAL_M and not self.tables and not self.self_rank
        ), self


def sorted_capacity(max_tokens: int, ntok: int) -> int:
    """Rows of `moe_align_block_size`'s worst case: every position's count padded."""
    return max_tokens * SLOTS + (EXPERTS + 1) * (ntok - 1)


# -------------------------------------------------------------------- kernel
class Sm90MoEFrontWide:
    """The front for one `WideConfig`: `carve`, `pre` (before
    griddepcontrol.wait) and `post` (after it) on 8 warps of a CTA (local ids,
    the named barrier `bar_id`); `kernel` is the standalone launch.

    `fault_host`: None (unbounded mbarrier waits; the spin polls trap after
    WAIT_LIMIT_NS without a record), or the persistent kernel's object whose
    fault path the front's waits take, duck-typed: @cute.jit `_held(edge)` ->
    Int32 (1 while a test withholds the edge), `_check(t0, held, edge, row,
    word, value)` -> t0 (gives up past its limit or on poison, no return) and
    `_bwait(bar, parity, edge, row, value)` (a bounded mbarrier wait). Set it on
    the instance before the build that inlines pre / post; edges FAULT_E_*."""

    fault_host = None

    def __init__(self, config: WideConfig):
        config.validate()
        self.cfg = config
        M = self.M = config.tokens
        self.tb = TB  # tokens a block (warp w: the block's token w)
        self.nb = M // self.tb  # token blocks
        self.ne = ROUTER_CTAS // self.nb  # expert blocks: CTAs a token block
        self.eb = EXPERTS // self.ne  # experts a CTA
        self.hp = self.eb // 2  # Lamport words a token from one CTA
        self.ep = max(16, self.eb)  # MMA rows (rows from eb on alias row % eb)
        self.mt = self.ep // 16  # MMA tiles
        self.kp = WARPS if config.wt else WARPS // self.mt  # K parts
        self.wm = self.mt if config.wt else 1  # MMA tiles a warp
        self.ks = (HIDDEN // 16) // self.kp  # k-steps a warp
        self.positions = EXPERTS + 1
        self.own = -(-self.positions // config.ctas)
        self.slots = M * SLOTS
        self.mw = -(-M // 32)  # (stab) token-bitmap words a position
        self.sid_words = 2 * M  # every token's packed ids
        self.reps = MAX_TOKENS // M  # re-arm passes: every token up to MAX_TOKENS
        self.pollers = 2 * M  # threads polling the packed ids (one word each)
        self.stab = config.stab
        # (self_rank, ew_acquire) every token's packed ids and weights in each CTA's sid / tws at post's end
        self.own_ranks = config.self_rank or config.ew_acquire
        # (stab) table capacities: sid16 entries and xc chunks (multiples of 8), tws's 16-byte chunks
        self.scap = -(-sorted_capacity(M, NTOK) // 8) * 8
        self.ccap = -(-(self.scap // NTOK) // 8) * 8
        self.tq = self.slots // 4
        if self.stab:
            # the token bitmaps alias the y rows; two 16-byte weight chunks a poller at most
            assert (
                self.positions * self.mw * 4 <= self.tb * ROW
                and self.tq <= 2 * self.pollers
            )
            assert self.scap <= TD_XC and TD_XC + self.ccap <= TD_TW
        # instrumentation masks: `flags & 0` folds to 0 at compile time, so an
        # uninstrumented build carries no dump, probe or trace code
        self.f_dump = 1 if config.instrument else 0
        self.f_trace = 2 if config.instrument else 0
        assert THREADS == EXPERTS  # the offsets' scan: thread e takes routed expert e
        assert self.ne >= self.tb and self.ks % 2 == 0 and self.slots % 4 == 0
        assert self.tb * self.hp <= THREADS and self.own <= WARPS

    def _div(self, a, b):
        """The quotient a / b (float32, round to nearest), with no slow-path call."""
        return _div_rn_nc(a, b)

    def smem_plan(self) -> tuple:
        """(bytes, alignment) of each buffer, in `carve`'s order."""
        return (
            (self.tb * ROW, 128),  # the block's y rows (bf16, swizzled)
            (self.eb * ROW, 128),  # router rows (rotated): the megakernel's ring stages
            (
                4 * self.kp * self.ep * self.tb,
                16,
            ),  # partial logits [K part][expert][token]
            (4 * HIST, 16),  # counts
            (4 * HIST, 16),  # offsets
            (16, 8),  # mbarrier: router rows; (trace) the last poller's done time
            (self.sid_words * 4, 16),  # every token's packed ids
            *self._stab_plan(),
        )

    def _stab_plan(self) -> tuple:
        """(stab) sid16, xc, tws and nC: the consumer's regions (16 bytes each without stab; self_rank: tws
        holds the M x SLOTS weights)."""
        if not self.stab:
            return (
                (16, 16),
                (16, 16),
                (4 * self.slots if self.own_ranks else 16, 16),
                (16, 16),
            )
        return (
            (2 * self.scap, 16),
            (2 * self.ccap, 16),
            (4 * self.slots, 16),
            (16, 16),
        )

    def scratch_bytes(self) -> int:
        """Shared memory outside the router rows (the megakernel's front scratch); stab's tables are the
        consumer's regions and the token bitmaps alias the y rows."""
        return (
            self.tb * ROW
            + 4 * self.kp * self.ep * self.tb
            + 8 * HIST
            + 16
            + 4 * self.sid_words
        )

    def x_plan(self) -> tuple:
        """(bytes, alignment) of `carve_x`'s buffers: the caller's regions (the megakernel carves its own)."""
        plan = ()
        if self.cfg.x_local:
            plan += ((self.M * XQ_PITCH, 128), (4 * self.M * GROUPS, 16))
        if self.cfg.tready:
            plan += ((8, 8),)
        return plan

    def smem_bytes(self) -> int:
        size = 0
        for nbytes, align in self.smem_plan() + self.x_plan():
            size = -(-size // align) * align + nbytes
        return max(size + 512, MIN_SMEM)

    def carve(self, smem) -> tuple:
        """The buffers from a SmemAllocator, at trace time, in `smem_plan`'s order."""
        return (
            smem.allocate_array(cutlass.Uint8, self.tb * ROW, byte_alignment=128),
            smem.allocate_array(cutlass.Uint8, self.eb * ROW, byte_alignment=128),
            smem.allocate_tensor(
                Float32, cute.make_layout(self.kp * self.ep * self.tb), 16
            ),
            smem.allocate_tensor(Int32, cute.make_layout(HIST), 16),
            smem.allocate_tensor(Int32, cute.make_layout(HIST), 16),
            smem.allocate_array(cutlass.Int64, 2, byte_alignment=8),
            smem.allocate_tensor(Int32, cute.make_layout(self.sid_words), 16),
            # (stab) sid16, xc, tws, nC (16 bytes each without stab)
            smem.allocate_tensor(
                cutlass.Int16, cute.make_layout(self.scap if self.stab else 8), 16
            ),
            smem.allocate_tensor(
                cutlass.Int16, cute.make_layout(self.ccap if self.stab else 8), 16
            ),
            smem.allocate_tensor(
                Float32,
                cute.make_layout(self.slots if self.stab or self.own_ranks else 4),
                16,
            ),
            smem.allocate_tensor(Int32, cute.make_layout(4), 16),
        )

    def carve_x(self, smem) -> tuple:
        """(standalone and harness kernels, after `carve`) The caller's regions in `x_plan`'s order:
        xq_s, xs_s (x_local) and tmb (tready); None where off."""
        xq_s = xs_s = tmb = None
        if self.cfg.x_local:
            xq_s = smem.allocate_array(
                cutlass.Uint8, self.M * XQ_PITCH, byte_alignment=128
            )
            xs_s = smem.allocate_tensor(Float32, cute.make_layout(self.M * GROUPS), 16)
        if self.cfg.tready:
            tmb = smem.allocate_array(cutlass.Int64, 1, byte_alignment=8)
        return xq_s, xs_s, tmb

    @cute.jit
    def _bar(self):
        cute.arch.barrier(barrier_id=self.cfg.bar_id, number_of_threads=THREADS)

    # ------------------------------------------------------------ positions
    @cute.jit
    def _pos(self, e):
        """Expert e's position: the shared expert (id EXPERTS) at 0, routed expert e at e + 1."""
        pos = e + 1
        if e == EXPERTS:
            pos = Int32(0)
        return pos

    @cute.jit
    def _expert(self, pos):
        """The expert at position `pos` (`_pos`'s inverse)."""
        e = pos - 1
        if pos == 0:
            e = Int32(EXPERTS)
        return e

    # ------------------------------------------------------------------ pre
    @cute.jit
    def _row_copy(self, wsm, rw, mbar, ebi, ri, piece):
        """Router row ri of the CTA's expert block, rotated by R = 16 (ri % 8)
        bytes: piece 0 is bytes [0, 4096 - R) to [R, 4096), piece 1 the rest to
        [0, R)."""
        rot = (ri % 8) * 16
        src = rw.iterator + (ebi * self.eb + ri) * HIDDEN
        dst = wsm + ri * ROW
        if piece == 0:
            copy_g2s(dst + rot, src, Int32(ROW) - rot, mbar)
        else:
            if rot != 0:  # noqa: SIM102
                copy_g2s(dst, src + (Int32(HIDDEN) - rot // 2), rot, mbar)

    @cute.jit
    def _load_row_words(self, src, dst, lane, mutable: cutlass.Constexpr[bool] = False):
        """(one warp) A bf16 [HIDDEN] row into dst [32] (lane l: columns 128 j +
        4 l .. + 3 as two words). `mutable`: a side-effecting load (a reload of
        pre()'s row is then neither merged with it nor hoisted)."""
        for j in cutlass.range_constexpr(JB):
            w2 = load_words(src + GROUP * j + 4 * lane, count=2, mutable=mutable)
            dst[2 * j] = w2[0]
            dst[2 * j + 1] = w2[1]

    @cute.jit
    def pre(self, rw, nw, sgr, wsm, mbar, gw, sv, cta, ltid):
        """Before griddepcontrol.wait (static operands only): the mbarrier, the
        router rows' bulk copies, the norm weight into `gw` and (the gate warp)
        the shared gate's row into `sv`."""
        warp = cute.arch.make_warp_uniform(ltid // 32)
        lane = ltid % 32
        router = cta < ROUTER_CTAS
        ebi = cta % self.ne
        if ltid == 0:
            cute.arch.mbarrier_init(mbar, 1)
            cute.arch.mbarrier_init_fence()
            if router:
                cute.arch.mbarrier_arrive_and_expect_tx(mbar, Int32(self.eb * ROW))
        self._bar()
        if router:
            # copy ci from warp ci % 8, lane ci // 8: one warp issuing every copy
            # serializes them (about 68 ns a copy)
            ci = lane * WARPS + warp
            if ci < 2 * self.eb:
                self._row_copy(wsm, rw, mbar, ebi, ci // 2, ci % 2)
        self._load_row_words(nw.iterator, gw, lane)
        if router:  # noqa: SIM102
            if ebi < self.tb:  # noqa: SIM102
                if warp == ebi:
                    self._load_row_words(sgr.iterator, sv, lane)
        if cutlass.const_expr(self.cfg.land_pre):  # noqa: SIM102
            if router:
                if cutlass.const_expr(self.fault_host is None):
                    wait(mbar, 0, scope="cta")
                else:
                    self.fault_host._bwait(mbar, 0, FAULT_E_PRE, Int32(0), Int32(0))

    # ------------------------------------------------------------------ rows
    @cute.jit
    def _norm(
        self,
        s,
        gw,
        v,
        ybuf,
        hn,
        trace,
        cta,
        warp,
        lane,
        t,
        eps,
        flags,
        rin=None,
        rout=None,
        wr=None,
        other: cutlass.Constexpr[bool] = False,
    ):
        """(one warp) Row t from global memory into v, normalized (bf16 values as
        float32); y (bf16) into the warp's shared row, chunk c at c ^ warp.
        `pair`: s is x and `rin` r (bf16), the row s = x + r (add.rn); `wr`
        (the row's writer) also stores bf16(s) to `rout`. `other` (x_local, 16
        tokens: an other-block row for the local quant only): no y row, no stamp,
        no dump, no `rout` store."""
        if cutlass.const_expr(self.cfg.pair):
            xsrc = s.iterator + t * HIDDEN + 4 * lane
            rsrc = rin.iterator + t * HIDDEN + 4 * lane
            # Every load before the first add, the rout stores after the last: a store (a memory
            # clobber) between two chunks orders the next chunk's loads behind this chunk's data,
            # JB serialized round trips (measured: 4.3 to 5.6 us more a call).
            xa = cute.make_rmem_tensor((2 * JB,), Uint32)
            ra = cute.make_rmem_tensor((2 * JB,), Uint32)
            for j in cutlass.range_constexpr(JB):
                # mutable: never hoisted above griddepcontrol.wait; 4 bf16 of x and of r a lane
                xw = load_words(xsrc + GROUP * j, count=2, mutable=True)
                rw2 = load_words(rsrc + GROUP * j, count=2, mutable=True)
                for h in cutlass.range_constexpr(2):
                    xa[2 * j + h] = xw[h]
                    ra[2 * j + h] = rw2[h]
            for j in cutlass.range_constexpr(JB):
                for h in cutlass.range_constexpr(2):
                    v[4 * j + 2 * h] = add_rn(
                        _bf16_lo(xa[2 * j + h]), _bf16_lo(ra[2 * j + h])
                    )
                    v[4 * j + 2 * h + 1] = add_rn(
                        _bf16_hi(xa[2 * j + h]), _bf16_hi(ra[2 * j + h])
                    )
            if cutlass.const_expr(not other):  # noqa: SIM102
                if wr != 0:
                    for j in cutlass.range_constexpr(JB):
                        store_words(
                            rout.iterator + t * HIDDEN + GROUP * j + 4 * lane,
                            (
                                pack_pair(v[4 * j], v[4 * j + 1], policy=None),
                                pack_pair(v[4 * j + 2], v[4 * j + 3], policy=None),
                            ),
                        )
        else:
            src = s.iterator + t * HIDDEN + 4 * lane
            for j in cutlass.range_constexpr(JB):
                # mutable: never hoisted above griddepcontrol.wait
                f4 = load_words(
                    src + GROUP * j,
                    count=4,
                    word_type="f32",
                    result_type=Float32,
                    mutable=True,
                )
                for i in cutlass.range_constexpr(4):
                    v[4 * j + i] = f4[i]
        acc = Float32(0)
        for k in cutlass.range_constexpr(4 * JB):
            acc = fma(v[k], v[k], acc)
        total = warp_sum(acc)
        # The mean is exact (a power-of-two divisor).
        rstd = _rsqrt_approx(add_rn(_mul_rn(total, Float32(1.0 / HIDDEN)), eps))
        if cutlass.const_expr(not other):  # noqa: SIM102
            if (flags & self.f_trace) != 0:  # noqa: SIM102
                if warp == 0:  # noqa: SIM102
                    if lane == 0:
                        trace[cta, 2] = _globaltimer()
        row = ybuf + warp * ROW + 8 * (lane % 2)
        for j in cutlass.range_constexpr(JB):
            yw = cute.make_rmem_tensor((2,), Uint32)
            for h in cutlass.range_constexpr(2):
                g0 = add_rn(_bf16_lo(gw[2 * j + h]), Float32(1.0))
                g1 = add_rn(_bf16_hi(gw[2 * j + h]), Float32(1.0))
                yw[h] = pack_pair(
                    _mul_rn(_mul_rn(v[4 * j + 2 * h], rstd), g0),
                    _mul_rn(_mul_rn(v[4 * j + 2 * h + 1], rstd), g1),
                    policy=None,
                )
                v[4 * j + 2 * h] = _bf16_lo(yw[h])
                v[4 * j + 2 * h + 1] = _bf16_hi(yw[h])
            if cutlass.const_expr(not other):
                words = (yw[0], yw[1])
                chunk = (Int32(16 * j) + lane // 2) ^ warp
                store_words(row + chunk * 16, words, shared=True)
                if (flags & self.f_dump) != 0:  # noqa: SIM102
                    if cutlass.const_expr(self.cfg.x_local and self.M == X_LOCAL_M):
                        if cta == 0:  # (CTA 128 normalizes the same rows)
                            store_words(
                                hn.iterator + t * HIDDEN + GROUP * j + 4 * lane, words
                            )
                    else:
                        if cta % self.ne == 0:
                            store_words(
                                hn.iterator + t * HIDDEN + GROUP * j + 4 * lane, words
                            )

    # ---------------------------------------------------------------- router
    @cute.jit
    def _mma(self, ybuf, wsm, part, warp, lane):
        """(one warp) Tile warp // KP (wt: every tile) over K part warp % KP: float32 partials of
        experts (tile rows; rows from eb on alias row % eb) x the block's tb
        tokens into `part`. k-step i of the warp accumulates into set i % nacc
        (independent MMA chains); the sets are summed in a fixed order, pairwise
        for 4: ((s0 + s1) + (s2 + s3))."""
        mi = warp // self.kp  # (wt: 0) the warp's first tile
        kq = warp % self.kp
        j4 = lane // 8
        r8 = lane % 8
        na = self.cfg.nacc
        wm = self.wm
        acc = cute.make_rmem_tensor((4 * na * wm,), Float32)  # [tile][set][4]
        for q in cutlass.range_constexpr(4 * na * wm):
            acc[q] = Float32(0)
        ax2 = self.cfg.ax2
        a_off = r8 + 8 * (j4 % 2)
        if cutlass.const_expr(ax2):
            a_off = r8  # x2: (rows 0-7, k 0-7) by lanes 0-7, (rows 0-7, k 8-15) by lanes 8-15
        b_row = r8
        b_base = ybuf + b_row * ROW
        for kk in cutlass.range_constexpr(self.ks // 2):
            k0 = kq * self.ks + 2 * kk  # two k-steps of 16
            b = ldmatrix(b_base + ((2 * k0 + j4) ^ b_row) * 16)
            for h in cutlass.range_constexpr(2):
                for mm in cutlass.range_constexpr(wm):
                    a_row = 16 * (mi + mm) + a_off
                    if cutlass.const_expr(self.eb < 16):
                        a_row = a_row % self.eb
                    a_base = wsm + a_row * ROW
                    a_rot = a_row % 8
                    if cutlass.const_expr(ax2):
                        ca = 2 * (k0 + h) + j4 % 2
                        a2 = ldmatrix(
                            a_base + ((ca + a_rot) & (ROW // 16 - 1)) * 16, count=2
                        )
                        a = (a2[0], a2[0], a2[1], a2[1])
                    else:
                        ca = 2 * (k0 + h) + j4 // 2
                        a = ldmatrix(a_base + ((ca + a_rot) & (ROW // 16 - 1)) * 16)
                    s4 = 4 * (
                        mm * na + (2 * kk + h) % na
                    )  # the tile's accumulator set for this k-step
                    out = mma(
                        a,
                        (b[2 * h], b[2 * h + 1]),
                        (acc[s4], acc[s4 + 1], acc[s4 + 2], acc[s4 + 3]),
                        bf16=True,
                    )
                    for q in cutlass.range_constexpr(4):
                        acc[s4 + q] = out[q]
        g = lane // 4
        c = lane % 4
        for mm in cutlass.range_constexpr(wm):
            s4 = 4 * mm * na
            if cutlass.const_expr(na == 2):
                for q in cutlass.range_constexpr(4):
                    acc[s4 + q] = add_rn(acc[s4 + q], acc[s4 + 4 + q])
            if cutlass.const_expr(na == 4):
                for q in cutlass.range_constexpr(4):
                    acc[s4 + q] = add_rn(
                        add_rn(acc[s4 + q], acc[s4 + 4 + q]),
                        add_rn(acc[s4 + 8 + q], acc[s4 + 12 + q]),
                    )
            for q in cutlass.range_constexpr(4):
                e = 16 * (mi + mm) + g + 8 * (q // 2)
                tt = 2 * c + q % 2
                part[(kq * self.ep + e) * self.tb + tt] = acc[s4 + q]

    @cute.jit
    def _publish(self, part, ll, lg, pb, tb, ebi, ltid, flags):
        """(tb x EB / 2 threads) Sum the K parts in order, round to bf16, publish
        two logits a word."""
        hp = self.hp
        tt = ltid // hp
        pi = ltid % hp
        e0 = 2 * pi
        s0 = part[e0 * self.tb + tt]
        s1 = part[(e0 + 1) * self.tb + tt]
        for kq in cutlass.range_constexpr(1, self.kp):
            s0 = add_rn(s0, part[(kq * self.ep + e0) * self.tb + tt])
            s1 = add_rn(s1, part[(kq * self.ep + e0 + 1) * self.tb + tt])
        rt = tb * self.tb + tt
        word = pack_pair(s0, s1, policy="stage")
        store_words(ll.iterator + pb + rt * LLW + ebi * hp + pi, (word,), scope="gpu")
        if (flags & self.f_dump) != 0:
            lg[rt * LOGIT_COLS + ebi * self.eb + e0] = _bf16_lo(word)
            lg[rt * LOGIT_COLS + ebi * self.eb + e0 + 1] = _bf16_hi(word)

    # ------------------------------------------------------------------ gate
    @cute.jit
    def _gate(self, v, sv, ll, lg, pb, t, lane, flags):
        """(the gate CTA's warp) The shared gate's logit of token t (float32 dot,
        rounded to bf16) as word GATE_WORD of its row; the gate row in `sv`."""
        gpart = Float32(0)
        for j in cutlass.range_constexpr(JB):
            for h in cutlass.range_constexpr(2):
                gpart = fma(_bf16_lo(sv[2 * j + h]), v[4 * j + 2 * h], gpart)
                gpart = fma(_bf16_hi(sv[2 * j + h]), v[4 * j + 2 * h + 1], gpart)
        word = pack_pair(warp_sum(gpart), Float32(0), policy="stage")
        if lane == 0:
            store_words(ll.iterator + pb + t * LLW + GATE_WORD, (word,), scope="gpu")
            if (flags & self.f_dump) != 0:
                lg[t * LOGIT_COLS + EXPERTS] = _bf16_lo(word)

    @cute.jit
    def _quant(
        self, v, xq, xs, xcnt, t, lane, parity, local: cutlass.Constexpr[bool] = False
    ):
        """(one warp) Token t's FP8 codes and scales to global (vLLM's per-token-
        group formula), then the E_X release (one add a row; ex_par: into
        xcnt[parity]). Lane l forms group l % 16's scale and reciprocal; the
        reciprocals reach the warp by shuffle. `local` (x_local): the same
        arithmetic into shared memory (xq a byte pointer, pitch XQ_PITCH; xs
        [M x GROUPS]), no release."""
        cfg = self.cfg
        gmax = cute.make_rmem_tensor((JB,), Uint32)
        for j in cutlass.range_constexpr(JB):
            top = abs(v[4 * j])
            for i in cutlass.range_constexpr(1, 4):
                top = cute.arch.fmax(top, abs(v[4 * j + i]))
            # NaN counts as 0 (fmax drops it, as vLLM's quant kernel's fmaxf does);
            # non-negative floats order as their bits.
            top = cute.arch.fmax(top, Float32(0))
            gmax[j] = _redux_max_u32(Uint32(float_bits(top)))
        g = lane % JB
        mine = gmax[0]
        for j in cutlass.range_constexpr(1, JB):
            if g == j:
                mine = gmax[j]
        scale = _group_scale(bits_float(mine))
        inv = self._div(Float32(1), scale)
        if lane < JB:
            xs[t * GROUPS + lane] = scale
        for j in cutlass.range_constexpr(JB):
            inv_j = cute.arch.shuffle_sync(inv, j)
            code = pack_fp8(
                (
                    v[4 * j] * inv_j,
                    v[4 * j + 1] * inv_j,
                    v[4 * j + 2] * inv_j,
                    v[4 * j + 3] * inv_j,
                )
            )
            if cutlass.const_expr(local):
                store_words(
                    xq + t * XQ_PITCH + GROUP * j + 4 * lane, (code,), shared=True
                )
            else:
                store_words(xq.iterator + t * HIDDEN + GROUP * j + 4 * lane, (code,))
        if cutlass.const_expr(not local):
            _sync_warp()
            if lane == 0:
                if cutlass.const_expr(cfg.ex_par):
                    _red_release_add(xcnt.iterator + parity, 1)
                else:
                    _red_release_add(xcnt.iterator, 1)

    @cute.jit
    def _other_row(
        self,
        s,
        nw,
        v,
        ybuf,
        hn,
        trace,
        tmx,
        xq_s,
        xs_s,
        xcnt,
        cta,
        warp,
        lane,
        t,
        eps,
        flags,
        rin,
        stamp,
    ):
        """(x_local at 16 tokens; one warp) Row t normalized and quantized into
        the CTA's shared memory alone (no y row, global row, release, rout or dump);
        (trace) the warp's done time into the shared maximum tmx[0]. The norm
        weight is reloaded from `nw` (L2), so pre()'s `gw` is not live across the
        router's MMA."""
        gwo = cute.make_rmem_tensor((2 * JB,), Uint32)
        self._load_row_words(nw.iterator, gwo, lane, mutable=True)
        self._norm(
            s,
            gwo,
            v,
            ybuf,
            hn,
            trace,
            cta,
            warp,
            lane,
            t,
            eps,
            flags,
            rin,
            None,
            None,
            other=True,
        )
        self._quant(v, xq_s, xs_s, xcnt, t, lane, Int32(0), local=True)
        if stamp:  # noqa: SIM102
            if lane == 0:
                _red_shared_max_u64(tmx.iterator, _globaltimer())

    # ------------------------------------------------------------------ rank
    @cute.jit
    def _fcheck(self, polls, since, ok, held, edge, row, word, value):
        """(fault_host) One spin poll counted; every FAULT_POLL_CHECKS polls a
        still-waiting thread runs the host's timeout check (t0: the wait's first
        poll time). Returns (polls, t0)."""
        polls = polls + 1
        if polls == FAULT_POLL_CHECKS:
            polls = Int32(0)
            if ok == 0:  # noqa: SIM102
                since = self.fault_host._check(since, held, edge, row, word, value)
        return polls, since

    @cute.jit
    def _poll4(
        self, src, words, edge: cutlass.Constexpr[int] = FAULT_E_EW, row=None, widx=None
    ):
        """Reload four words until none is the sentinel.
        (fault_host) A bounded wait named (edge, row, widx)."""
        if cutlass.const_expr(self.fault_host is None):
            r0 = _ll_ld4(src)
            ok = r0[0]
            for i in cutlass.range_constexpr(4):
                words[i] = r0[i + 1]
            if ok == 0:
                since = _globaltimer()
                while ok == 0:
                    r1 = _ll_ld4(src)
                    ok = r1[0]
                    for i in cutlass.range_constexpr(4):
                        words[i] = r1[i + 1]
                    if _globaltimer() - since > Int64(WAIT_LIMIT_NS):
                        _trap()
        else:
            frow = Int32(0)
            if cutlass.const_expr(row is not None):
                frow = row
            fwi = Int32(0)
            if cutlass.const_expr(widx is not None):
                fwi = widx
            held = self.fault_host._held(edge)
            q0 = _ll_ld4(src)
            fok = q0[0] * (Int32(1) - held)
            for j in cutlass.range_constexpr(4):
                words[j] = q0[j + 1]
            if fok == 0:
                t0 = _globaltimer()
                polls = Int32(0)
                while fok == 0:
                    q1 = _ll_ld4(src)
                    fok = q1[0] * (Int32(1) - held)
                    for j in cutlass.range_constexpr(4):
                        words[j] = q1[j + 1]
                    polls, t0 = self._fcheck(
                        polls, t0, fok, held, edge, frow, fwi, Int32(0)
                    )

    @cute.jit
    def _poll5(
        self,
        src4,
        src1,
        words,
        edge: cutlass.Constexpr[int] = FAULT_E_EW,
        row=None,
        widx=None,
    ):
        """Reload four words and one word until none is the sentinel; the one word.
        (fault_host) A bounded wait named (edge, row, widx)."""
        if cutlass.const_expr(self.fault_host is None):
            r0 = _ll_ld5(src4, src1)
            ok = r0[0]
            for i in cutlass.range_constexpr(4):
                words[i] = r0[i + 1]
            word = r0[5]
            if ok == 0:
                since = _globaltimer()
                while ok == 0:
                    r1 = _ll_ld5(src4, src1)
                    ok = r1[0]
                    for i in cutlass.range_constexpr(4):
                        words[i] = r1[i + 1]
                    word = r1[5]
                    if _globaltimer() - since > Int64(WAIT_LIMIT_NS):
                        _trap()
        else:
            frow = Int32(0)
            if cutlass.const_expr(row is not None):
                frow = row
            fwi = Int32(0)
            if cutlass.const_expr(widx is not None):
                fwi = widx
            held = self.fault_host._held(edge)
            q0 = _ll_ld5(src4, src1)
            fok = q0[0] * (Int32(1) - held)
            for j in cutlass.range_constexpr(4):
                words[j] = q0[j + 1]
            word = q0[5]
            if fok == 0:
                t0 = _globaltimer()
                polls = Int32(0)
                while fok == 0:
                    q1 = _ll_ld5(src4, src1)
                    fok = q1[0] * (Int32(1) - held)
                    for j in cutlass.range_constexpr(4):
                        words[j] = q1[j + 1]
                    word = q1[5]
                    polls, t0 = self._fcheck(
                        polls, t0, fok, held, edge, frow, fwi, Int32(0)
                    )
        return word

    @cute.jit
    def _poll1(
        self, src, edge: cutlass.Constexpr[int] = FAULT_E_EW, row=None, widx=None
    ):
        """Reload one word until it is not the sentinel.
        (fault_host) A bounded wait named (edge, row, widx)."""
        if cutlass.const_expr(self.fault_host is None):
            r0 = _ll_ld1(src)
            ok = r0[0]
            word = r0[1]
            if ok == 0:
                since = _globaltimer()
                while ok == 0:
                    r1 = _ll_ld1(src)
                    ok = r1[0]
                    word = r1[1]
                    if _globaltimer() - since > Int64(WAIT_LIMIT_NS):
                        _trap()
        else:
            frow = Int32(0)
            if cutlass.const_expr(row is not None):
                frow = row
            fwi = Int32(0)
            if cutlass.const_expr(widx is not None):
                fwi = widx
            held = self.fault_host._held(edge)
            q0 = _ll_ld1(src)
            fok = q0[0] * (Int32(1) - held)
            word = q0[1]
            if fok == 0:
                t0 = _globaltimer()
                polls = Int32(0)
                while fok == 0:
                    q1 = _ll_ld1(src)
                    fok = q1[0] * (Int32(1) - held)
                    word = q1[1]
                    polls, t0 = self._fcheck(
                        polls, t0, fok, held, edge, frow, fwi, Int32(0)
                    )
        return word

    @cute.jit
    def _select_fast(self, words, vals, top, total, inv, lane):
        """Top-8 by bf16 logit, ties to the lowest id: one u32 key a logit
        (order-preserving logit bits, -0 as +0, over 0xFFFF - id), one redux a
        round. Returns (slow, key, p): lane k < 8 holds pick k's key and
        probability (exp(logit - top) * inv, topk_softmax's product); `slow` is 1
        (warp-uniform) when the probability order could differ: a non-finite
        sum, two picks in a row with equal probabilities but different logits,
        or an unpicked logit other than the 8th's with the 8th's probability.
        Then the caller ranks by probability."""
        fk = cute.make_rmem_tensor((8,), Uint32)
        for q in cutlass.range_constexpr(4):
            for hh in cutlass.range_constexpr(2):
                b = (Uint32(words[q]) >> Uint32(16 * hh)) & Uint32(0xFFFF)
                if b == Uint32(0x8000):
                    b = Uint32(0)
                o = b | Uint32(0x8000)
                if (b & Uint32(0x8000)) != Uint32(0):
                    o = b ^ Uint32(0xFFFF)  # negative: bits inverted (16-bit)
                fk[2 * q + hh] = (o << Uint32(16)) | Uint32(
                    Int32(0xFFFF) - (lane * 8 + 2 * q + hh)
                )
        mine = Uint32(0)
        for k in cutlass.range_constexpr(TOP_K):
            m0 = _max_u32(_max_u32(fk[0], fk[1]), _max_u32(fk[2], fk[3]))
            m1 = _max_u32(_max_u32(fk[4], fk[5]), _max_u32(fk[6], fk[7]))
            gk = _redux_max_u32(_max_u32(m0, m1))
            for i in cutlass.range_constexpr(8):
                if fk[i] == gk:
                    fk[i] = Uint32(0)
            if lane == k:
                mine = gk
        my_v = self._key_value(mine)
        my_p = cute.math.exp(my_v - top, fastmath=False) * inv
        p8 = cute.arch.shuffle_sync(my_p, 7)
        v8 = cute.arch.shuffle_sync(my_v, 7)
        p_up = cute.arch.shuffle_sync_up(my_p, offset=1, mask_and_clamp=0)
        v_up = cute.arch.shuffle_sync_up(my_v, offset=1, mask_and_clamp=0)
        bad = Uint32(0)
        if (Uint32(float_bits(total)) & Uint32(0x7F800000)) == Uint32(0x7F800000):
            bad = Uint32(1)
        if lane >= 1:  # noqa: SIM102
            if lane < TOP_K:  # noqa: SIM102
                if my_p == p_up:  # noqa: SIM102
                    if my_v != v_up:
                        bad = Uint32(1)
        for q in cutlass.range_constexpr(4):
            for hh in cutlass.range_constexpr(2):
                i = 2 * q + hh
                lv = _bf16_lo(words[q])
                if cutlass.const_expr(hh == 1):
                    lv = _bf16_hi(words[q])
                if fk[i] != Uint32(0):  # noqa: SIM102
                    if vals[i] * inv == p8:  # noqa: SIM102
                        if lv != v8:
                            bad = Uint32(1)
        return _redux_max_u32(bad), mine, my_p

    @cute.jit
    def _merge_select(self, words, ok, lane):
        """The fast keys' top 8 by a bitonic merge (no softmax input, so it can
        overlap the softmax): each lane sorts its 8 keys (descending), then 5
        butterfly levels each take the top 8 of the lane's and its partner's
        lists (max(A[i], B[7 - i]) is bitonic) and re-sort them (distances 4, 2,
        1). Every lane ends with the top 8 in order; keys are distinct (the id is
        in the low bits). Fills `ok` with the lane's own keys; returns (pick
        `lane`'s key for lanes < 8, the 8th key)."""
        fk = cute.make_rmem_tensor((8,), Uint32)
        pk = cute.make_rmem_tensor((8,), Uint32)
        for q in cutlass.range_constexpr(4):
            for hh in cutlass.range_constexpr(2):
                b = (Uint32(words[q]) >> Uint32(16 * hh)) & Uint32(0xFFFF)
                if b == Uint32(0x8000):
                    b = Uint32(0)
                o = b | Uint32(0x8000)
                if (b & Uint32(0x8000)) != Uint32(0):
                    o = b ^ Uint32(0xFFFF)  # negative: bits inverted (16-bit)
                key = (o << Uint32(16)) | Uint32(
                    Int32(0xFFFF) - (lane * 8 + 2 * q + hh)
                )
                ok[2 * q + hh] = key
                fk[2 * q + hh] = key
        # the lane's 8 keys, descending (bitonic sort)
        for sz in cutlass.range_constexpr(1, 4):
            for dd in cutlass.range_constexpr(sz):
                d = (1 << sz) >> (dd + 1)
                for i in cutlass.range_constexpr(8):
                    if cutlass.const_expr((i ^ d) > i):
                        hi = _max_u32(fk[i], fk[i ^ d])
                        lo = _min_u32(fk[i], fk[i ^ d])
                        if cutlass.const_expr((i & (1 << sz)) == 0):
                            fk[i] = hi
                            fk[i ^ d] = lo
                        else:
                            fk[i] = lo
                            fk[i ^ d] = hi
        # the warp's top 8: 5 butterfly merges
        for lvl in cutlass.range_constexpr(5):
            for i in cutlass.range_constexpr(8):
                pk[i] = cute.arch.shuffle_sync_bfly(fk[i], offset=16 >> lvl)
            for i in cutlass.range_constexpr(8):
                fk[i] = _max_u32(fk[i], pk[7 - i])
            for dd in cutlass.range_constexpr(3):
                d = 4 >> dd
                for i in cutlass.range_constexpr(8):
                    if cutlass.const_expr((i ^ d) > i):
                        hi = _max_u32(fk[i], fk[i ^ d])
                        lo = _min_u32(fk[i], fk[i ^ d])
                        fk[i] = hi
                        fk[i ^ d] = lo
        mine = fk[0]
        for k in cutlass.range_constexpr(1, TOP_K):
            if lane == k:
                mine = fk[k]
        return mine, fk[TOP_K - 1]

    @cute.jit
    def _merge_guard(self, words, vals, ok, mine, k8, top, total, inv, lane):
        """`_select_fast`'s exactness guard on `_merge_select`'s picks: (slow,
        pick `lane`'s probability for lanes < 8); `slow` is 1 (warp-uniform) when
        the probability order could differ."""
        my_v = self._key_value(mine)
        my_p = cute.math.exp(my_v - top, fastmath=False) * inv
        p8 = cute.arch.shuffle_sync(my_p, 7)
        v8 = cute.arch.shuffle_sync(my_v, 7)
        p_up = cute.arch.shuffle_sync_up(my_p, offset=1, mask_and_clamp=0)
        v_up = cute.arch.shuffle_sync_up(my_v, offset=1, mask_and_clamp=0)
        bad = Uint32(0)
        if (Uint32(float_bits(total)) & Uint32(0x7F800000)) == Uint32(0x7F800000):
            bad = Uint32(1)
        if lane >= 1:  # noqa: SIM102
            if lane < TOP_K:  # noqa: SIM102
                if my_p == p_up:  # noqa: SIM102
                    if my_v != v_up:
                        bad = Uint32(1)
        for q in cutlass.range_constexpr(4):
            for hh in cutlass.range_constexpr(2):
                i = 2 * q + hh
                lv = _bf16_lo(words[q])
                if cutlass.const_expr(hh == 1):
                    lv = _bf16_hi(words[q])
                # unpicked: below the 8th key (unsigned; positive logits' keys have bit 31 set)
                if _max_u32(ok[i], k8) != ok[i]:  # noqa: SIM102
                    if vals[i] * inv == p8:  # noqa: SIM102
                        if lv != v8:
                            bad = Uint32(1)
        return _redux_max_u32(bad), my_p

    @cute.jit
    def _key_value(self, key):
        """The logit (float32) of a fast-rank key."""
        o = key >> Uint32(16)
        b = o ^ Uint32(0xFFFF)
        if (o & Uint32(0x8000)) != Uint32(0):
            b = o & Uint32(0x7FFF)
        return bits_float(b << Uint32(16))

    @cute.jit
    def _topk(self, words, gate, lane):
        """(one warp) A token's top-8 from its 256 bf16 logits (lane l: words
        4 l .. 4 l + 3, experts 8 l .. 8 l + 7) and the shared gate's logit, as
        vLLM's topk_softmax and sigmoid: (id, weight bits, slow) of slot `lane`
        for lanes < 9 (slot 8: id 256, the gate's sigmoid); `slow` is 1 when the
        probability-order path ran."""
        cfg = self.cfg
        merge = cfg.fast_rank and cfg.merge_rank
        ok = cute.make_rmem_tensor((8,), Uint32)
        m_mine = Uint32(0)
        m_k8 = Uint32(0)
        if cutlass.const_expr(merge):
            # the selection reads only the logits: first, so that its shuffles and
            # the softmax's can interleave (one basic block: no division calls)
            m_mine, m_k8 = self._merge_select(words, ok, lane)
        vals = cute.make_rmem_tensor((8,), Float32)
        for q in cutlass.range_constexpr(4):
            vals[2 * q] = _bf16_lo(words[q])
            vals[2 * q + 1] = _bf16_hi(words[q])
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
        inv = self._div(Float32(1), total)
        sel = Float32(0)
        my_id = Int32(0)
        my_w = Float32(0)
        slow = Uint32(1)
        wbits = Uint32(0)
        pk8 = cute.make_rmem_tensor((TOP_K,), Float32)
        if cutlass.const_expr(cfg.fast_rank):
            if cutlass.const_expr(cfg.merge_rank):
                slow, my_p = self._merge_guard(
                    words, vals, ok, m_mine, m_k8, top, total, inv, lane
                )
                mine = m_mine
            else:
                slow, mine, my_p = self._select_fast(words, vals, top, total, inv, lane)
            if slow == Uint32(0):
                # lane k < 8: pick k; the weights' sum in pick order, as topk_softmax
                my_id = Int32(Int32(0xFFFF) - Int32(mine & Uint32(0xFFFF)))
                my_w = my_p
                # 8 independent shuffles, then the sum in pick order
                for k2 in cutlass.range_constexpr(TOP_K):
                    pk8[k2] = cute.arch.shuffle_sync(my_p, k2)
                for k3 in cutlass.range_constexpr(TOP_K):
                    sel = add_rn(sel, pk8[k3])
        if slow != Uint32(0):
            # key = probability bits + 1; a picked entry's key is 0. NaN and Inf
            # probabilities count as 0, as in topk_softmax (no duplicate ids).
            keys = cute.make_rmem_tensor((8,), Uint32)
            for i in cutlass.range_constexpr(8):
                pbits = Uint32(float_bits(vals[i] * inv))
                if (pbits & Uint32(0x7F800000)) == Uint32(0x7F800000):
                    pbits = Uint32(0)
                keys[i] = pbits + Uint32(1)
            for k in cutlass.range_constexpr(TOP_K):
                lk = Uint32(0)
                li = Uint32(EXPERTS)
                for i in cutlass.range_constexpr(8):
                    if keys[i] > lk:
                        lk = keys[i]
                        li = Uint32(lane * 8 + i)
                gk = _redux_max_u32(lk)
                cand = Uint32(0xFFFFFFFF)
                if lk == gk:
                    cand = li
                gi = _redux_min_u32(cand)
                for i in cutlass.range_constexpr(8):
                    if Uint32(lane * 8 + i) == gi:
                        keys[i] = Uint32(0)
                bv = bits_float(gk - Uint32(1))
                sel = add_rn(sel, bv)
                if lane == k:
                    my_id = Int32(gi)
                    my_w = bv
        scale = Float32(1)
        if sel > Float32(0):
            scale = self._div(Float32(1), sel)
        sig = self._div(Float32(1), Float32(1) + cute.math.exp(-gate, fastmath=False))
        wbits = _canon_bits(my_w * scale)
        if lane == TOP_K:
            my_id = Int32(EXPERTS)
            wbits = _canon_bits(sig)
        return my_id, wbits, slow

    @cute.jit
    def _rank(
        self,
        ll,
        ids,
        tw,
        idl,
        tww,
        trace,
        pb,
        pw,
        pt,
        t,
        cta,
        lane,
        flags,
    ):
        """(one warp) Token t's top-8 and the shared expert's slot from the
        published logits; ids and weights to global, and on E_W the 8 ids packed
        in two Lamport words (byte k: pick k) and the 9 weights as Lamport words;
        the other parity's E_W words re-armed."""
        words = cute.make_rmem_tensor((4,), Uint32)
        # every lane polls the gate's word (one line): no broadcast needed
        if cutlass.const_expr(self.cfg.gate5):
            gate = _bf16_lo(
                self._poll5(
                    ll.iterator + pb + t * LLW + 4 * lane,
                    ll.iterator + pb + t * LLW + GATE_WORD,
                    words,
                    FAULT_E_LOGITS,
                    t,
                    4 * lane,
                )
            )
        else:
            self._poll4(
                ll.iterator + pb + t * LLW + 4 * lane,
                words,
                FAULT_E_LOGITS,
                t,
                4 * lane,
            )
            gate = _bf16_lo(
                self._poll1(
                    ll.iterator + pb + t * LLW + GATE_WORD,
                    FAULT_E_LOGITS,
                    t,
                    Int32(GATE_WORD),
                )
            )
        _sync_warp()
        if (flags & self.f_trace) != 0:  # noqa: SIM102
            if lane == 0:
                trace[cta, 6] = _globaltimer()
        my_id, wbits, _ = self._topk(words, gate, lane)
        row = t * SLOTS
        byte = Uint32(my_id) & Uint32(0xFF)
        w0 = Uint32(0)
        w1 = Uint32(0)
        for k in cutlass.range_constexpr(4):
            w0 = w0 | (cute.arch.shuffle_sync(byte, k) << Uint32(8 * k))
            w1 = w1 | (cute.arch.shuffle_sync(byte, 4 + k) << Uint32(8 * k))
        if lane == 0:
            # distinct ids: never the sentinel
            store_words(idl.iterator + pw + 2 * t, (w0, w1), scope="gpu")
        # the other parity's words of tokens t + j M (j < reps): 2 + 9 a token
        if lane < 2 * self.reps:
            store_words(
                idl.iterator
                + (MAX_TOKENS * 2 - pw)
                + 2 * (t + (lane // 2) * self.M)
                + lane % 2,
                (Uint32(SENTINEL),),
                scope="gpu",
            )
        for i in cutlass.range_constexpr(-(-(SLOTS * self.reps) // 32)):
            idx = lane + 32 * i
            if idx < SLOTS * self.reps:
                store_words(
                    tww.iterator
                    + (MAX_TOKENS * SLOTS - pt)
                    + (t + (idx // SLOTS) * self.M) * SLOTS
                    + idx % SLOTS,
                    (Uint32(SENTINEL),),
                    scope="gpu",
                )
        if lane < SLOTS:
            store_words(tww.iterator + pt + row + lane, (wbits,), scope="gpu")
            ids[row + lane] = my_id
            tw[row + lane] = bits_float(wbits)
        if (flags & self.f_trace) != 0:  # noqa: SIM102
            if lane == 0:
                trace[cta, 7] = _globaltimer()

    @cute.jit
    def _rank_self(self, ll, ids, tw, sid, tws, trace, tmx, pb, t, cta, lane, flags):
        """(self_rank: warp t of every CTA) Token t's top-8 and the shared expert's slot from the published
        logits (`_rank`'s poll and `_topk`) into this CTA's shared memory: sid[2 t], sid[2 t + 1] (byte k: pick
        k) and tws[t SLOTS + k]; CTA 0 also the global ids and weights. No E_W words. (trace) warp 0's polled
        time; every warp's ranked time into the shared maximum `tmx`."""
        words = cute.make_rmem_tensor((4,), Uint32)
        if cutlass.const_expr(self.cfg.gate5):
            gate = _bf16_lo(
                self._poll5(
                    ll.iterator + pb + t * LLW + 4 * lane,
                    ll.iterator + pb + t * LLW + GATE_WORD,
                    words,
                    FAULT_E_LOGITS,
                    t,
                    4 * lane,
                )
            )
        else:
            self._poll4(
                ll.iterator + pb + t * LLW + 4 * lane,
                words,
                FAULT_E_LOGITS,
                t,
                4 * lane,
            )
            gate = _bf16_lo(
                self._poll1(
                    ll.iterator + pb + t * LLW + GATE_WORD,
                    FAULT_E_LOGITS,
                    t,
                    Int32(GATE_WORD),
                )
            )
        _sync_warp()
        if (flags & self.f_trace) != 0:  # noqa: SIM102
            if t == 0:  # noqa: SIM102
                if lane == 0:
                    trace[cta, 6] = _globaltimer()
        my_id, wbits, _ = self._topk(words, gate, lane)
        byte = Uint32(my_id) & Uint32(0xFF)
        w0 = Uint32(0)
        w1 = Uint32(0)
        for k in cutlass.range_constexpr(4):
            w0 = w0 | (cute.arch.shuffle_sync(byte, k) << Uint32(8 * k))
            w1 = w1 | (cute.arch.shuffle_sync(byte, 4 + k) << Uint32(8 * k))
        if lane == 0:
            sid[2 * t] = Int32(w0)
            sid[2 * t + 1] = Int32(w1)
        row = t * SLOTS
        if lane < SLOTS:
            tws[row + lane] = bits_float(wbits)
            if cta == 0:
                ids[row + lane] = my_id
                tw[row + lane] = bits_float(wbits)
        if (flags & self.f_trace) != 0:  # noqa: SIM102
            if lane == 0:
                _red_shared_max_u64(tmx.iterator, _globaltimer())

    @cute.jit
    def _dump_srank(self, sid, tws, pr, cta, ltid):
        """(self_rank, ew_acquire; dump, after the last bar) This CTA's packed ids and weights to
        pr[SR_BASE + cta * SRW ..]."""
        base = SR_BASE + cta * SRW
        if ltid < 2 * self.M:
            pr[base + ltid] = bits_float(Uint32(sid[ltid]))
        for i in cutlass.range(ltid, self.slots, THREADS, unroll=1):
            pr[base + 2 * self.M + i] = tws[i]

    # ------------------------------------------------------------------ E_W
    @cute.jit
    def _scan_all(self, hist, offs, ltid, warp, lane, trace, cta, stamp):
        """(all 8 warps; after the counts' bar) Every position's
        padded offset, offs[P] the padded total. Position 0 is the shared expert
        (M rows, a constant); thread e takes routed expert e (position e + 1).
        Warp totals in offs[WSUM + w] across one bar; ends on a second bar."""
        P = self.positions
        sh = NTOK.bit_length() - 1  # a power of two
        padm = -(-self.M // NTOK) * NTOK
        c = Uint32(hist[ltid + 1])
        local = Int32(((c + Uint32(NTOK - 1)) >> Uint32(sh)) << Uint32(sh))
        incl = warp_scan_inclusive_i32(local, lane)
        if lane == 31:
            offs[WSUM + warp] = incl
        if stamp:  # noqa: SIM102
            if ltid == 0:
                trace[cta, 14] = _globaltimer()
        self._bar()
        pre = Int32(padm)
        for w in cutlass.range_constexpr(WARPS):
            sw = offs[WSUM + w]
            if w < warp:
                pre = pre + sw
        offs[ltid + 1] = pre + incl - local
        if ltid == 0:
            offs[0] = Int32(0)
        if ltid == THREADS - 1:
            offs[P] = pre + incl
        if stamp:  # noqa: SIM102
            if ltid == 0:
                trace[cta, 10] = _globaltimer()  # thread 0's offsets (before the bar)
        self._bar()

    @cute.jit
    def _ew_stab(
        self,
        idl,
        tww,
        sid,
        hist,
        tws,
        pw,
        pt,
        ltid,
        counts: cutlass.Constexpr[bool] = True,
    ):
        """(stab; threads < pollers = 2 M) One packed-ids word (token ltid // 2,
        picks 4 (ltid % 2) ..) and the 16-byte weight chunks ltid and
        ltid + pollers, polled together; into `sid`, the counts and `tws`
        (ew_acquire: counts False, no counts)."""
        qb = ltid + self.pollers
        has_b = qb < self.tq
        qb2 = ltid
        if has_b:
            qb2 = qb
        a1 = idl.iterator + pw + ltid
        a4 = tww.iterator + pt + 4 * ltid
        b4 = tww.iterator + pt + 4 * qb2
        r0 = _ll_ld9(a1, a4, b4)
        ok = r0[0]
        words = cute.make_rmem_tensor((9,), Uint32)
        for i in cutlass.range_constexpr(9):
            words[i] = r0[i + 1]
        if cutlass.const_expr(self.fault_host is None):
            if ok == 0:
                since = _globaltimer()
                while ok == 0:
                    r1 = _ll_ld9(a1, a4, b4)
                    ok = r1[0]
                    for i2 in cutlass.range_constexpr(9):
                        words[i2] = r1[i2 + 1]
                    if _globaltimer() - since > Int64(WAIT_LIMIT_NS):
                        _trap()
        else:
            held = self.fault_host._held(FAULT_E_EW)
            fok = ok * (Int32(1) - held)
            if fok == 0:
                t0 = _globaltimer()
                polls = Int32(0)
                while fok == 0:
                    q1 = _ll_ld9(a1, a4, b4)
                    fok = q1[0] * (Int32(1) - held)
                    for j in cutlass.range_constexpr(9):
                        words[j] = q1[j + 1]
                    polls, t0 = self._fcheck(
                        polls, t0, fok, held, FAULT_E_EW, ltid, Int32(0), Int32(0)
                    )
        wd = words[0]
        sid[ltid] = Int32(wd)
        if cutlass.const_expr(counts):
            for b in cutlass.range_constexpr(4):
                e = Int32((wd >> Uint32(8 * b)) & Uint32(0xFF))
                _red_shared_add(hist.iterator + self._pos(e), 1)
        for i3 in cutlass.range_constexpr(4):
            tws[4 * ltid + i3] = bits_float(words[1 + i3])
        if has_b:
            for i4 in cutlass.range_constexpr(4):
                tws[4 * qb + i4] = bits_float(words[5 + i4])

    @cute.jit
    def _tables_smem(self, sid, hist, offs, bm, sid16, xc, ncs, ltid, tmx2, stamp):
        """(stab; all 8 warps, after the offsets' bar) The CTA's own copy of
        the routed experts' tables, the same in every CTA: each routed slot at its
        expert's offset plus the number of the expert's tokens below its token
        (from the token bitmaps), the shared expert's slots in token order,
        padding 9 M, each chunk's expert, nC. Readers wait on the next bar.
        (stamp) The last thread's placed and chunks-done times by shared max into tmx2[0], tmx2[1]."""
        P = self.positions
        mw = self.mw
        if ltid < self.pollers:
            wd = Uint32(sid[ltid])
            t = ltid // 2
            tw_ = t // 32
            below = (Uint32(1) << Uint32(t % 32)) - Uint32(1)
            for b in cutlass.range_constexpr(4):
                p = self._pos(Int32((wd >> Uint32(8 * b)) & Uint32(0xFF)))
                rank = Int32(0)
                for w in cutlass.range_constexpr(mw):
                    word = Uint32(bm[self._bmi(p, w)])
                    if w < tw_:
                        rank = rank + Int32(_popc(word))
                    if w == tw_:
                        rank = rank + Int32(_popc(word & below))
                sid16[offs[p] + rank] = cutlass.Int16(t * SLOTS + 4 * (ltid % 2) + b)
        if ltid < self.M:
            sid16[offs[0] + ltid] = cutlass.Int16(ltid * SLOTS + TOP_K)
        if stamp:
            _red_shared_max_u64(tmx2.iterator, _globaltimer())
        # the padding and the shared expert's chunks are written: one routed position a thread
        for p3 in cutlass.range(ltid + 1, P, THREADS, unroll=1):
            e3 = self._expert(p3)
            for ch3 in cutlass.range(offs[p3] // NTOK, offs[p3 + 1] // NTOK, unroll=1):
                xc[ch3] = cutlass.Int16(e3)
        if ltid == 0:
            ncs[0] = offs[P] // NTOK
        if stamp:
            _red_shared_max_u64(tmx2.iterator + 1, _globaltimer())

    @cute.jit
    def _bmi(self, p, w):
        """(stab) The token bitmaps' word index, [word][position]: a warp's random positions
        spread over all 32 banks at one word."""
        return w * self.positions + p

    @cute.jit
    def _stab_prefill(self, sid16, xc, ltid):
        """(stab; every thread, before the poll) sid16 [0, scap) as padding (9 M), and the shared
        expert's chunks [0, ceil(M / NTOK)) as its id. The placement's stores (after the poll's and
        the scan's bars) take the routed slots and chunks."""
        pad = Uint32(self.slots) | (Uint32(self.slots) << Uint32(16))
        base = cute.recast_ptr(sid16.iterator, dtype=cutlass.Uint8)
        for q in cutlass.range(ltid, self.scap // 8, THREADS, unroll=1):
            store_words(base + 16 * q, (pad, pad, pad, pad), shared=True)
        if ltid < -(-self.M // NTOK):
            xc[ltid] = cutlass.Int16(EXPERTS)

    @cute.jit
    def _stab_weights(self, tww, tws, wv, pt, ltid):
        """(stab; threads < pollers, after the placement) The weight chunks ltid and ltid +
        pollers, loaded after the ids' bar into `wv`: polled again until none is the sentinel (the
        rank stores a token's weights just after its ids), then into `tws`."""
        qb = ltid + self.pollers
        has_b = qb < self.tq
        qb2 = ltid
        if has_b:
            qb2 = qb
        ok = Int32(1)
        for i in cutlass.range_constexpr(8):
            if wv[i] == Uint32(SENTINEL):
                ok = Int32(0)
        if cutlass.const_expr(self.fault_host is None):
            if ok == 0:
                since = _globaltimer()
                while ok == 0:
                    r1 = _ll_ld8(
                        tww.iterator + pt + 4 * ltid, tww.iterator + pt + 4 * qb2
                    )
                    ok = r1[0]
                    for i2 in cutlass.range_constexpr(8):
                        wv[i2] = r1[i2 + 1]
                    if _globaltimer() - since > Int64(WAIT_LIMIT_NS):
                        _trap()
        else:
            held = self.fault_host._held(FAULT_E_EW_W)
            fok = ok * (Int32(1) - held)
            if fok == 0:
                t0 = _globaltimer()
                polls = Int32(0)
                while fok == 0:
                    q1 = _ll_ld8(
                        tww.iterator + pt + 4 * ltid, tww.iterator + pt + 4 * qb2
                    )
                    fok = q1[0] * (Int32(1) - held)
                    for j in cutlass.range_constexpr(8):
                        wv[j] = q1[j + 1]
                    polls, t0 = self._fcheck(
                        polls, t0, fok, held, FAULT_E_EW_W, ltid, Int32(0), Int32(0)
                    )
        for i3 in cutlass.range_constexpr(4):
            tws[4 * ltid + i3] = bits_float(wv[i3])
        if has_b:
            for i4 in cutlass.range_constexpr(4):
                tws[4 * qb + i4] = bits_float(wv[4 + i4])

    @cute.jit
    def _dump_stab(self, sid16, xc, tws, ncs, pr, cta, ltid):
        """(stab, dump; after the last bar) This CTA's tables to pr[cta * TDW ..]."""
        base = cta * TDW
        for i in cutlass.range(ltid, self.scap, THREADS, unroll=1):
            pr[base + TD_SID + i] = bits_float(Uint32(Int32(sid16[i])))
        for i2 in cutlass.range(ltid, self.ccap, THREADS, unroll=1):
            pr[base + TD_XC + i2] = bits_float(Uint32(Int32(xc[i2])))
        for i3 in cutlass.range(ltid, self.slots, THREADS, unroll=1):
            pr[base + TD_TW + i3] = tws[i3]
        if ltid == 0:
            pr[base + TD_NC] = bits_float(Uint32(ncs[0]))

    @cute.jit
    def _dump_x(self, xq_s, xs_s, pr, cta, ltid):
        """(x_local, dump; after the last bar) This CTA's local FP8 rows and scales to
        pr[PROBE_WORDS + cta * XDW ..]: row t's code words at t * HIDDEN / 4, then the scales."""
        base = PROBE_WORDS + cta * XDW
        rw = HIDDEN // 4
        xw = cute.make_tensor(
            cute.recast_ptr(xq_s, dtype=Int32), cute.make_layout(self.M * XQ_PITCH // 4)
        )
        for i in cutlass.range(ltid, self.M * rw, THREADS, unroll=1):
            pr[base + i] = bits_float(Uint32(xw[(i // rw) * (XQ_PITCH // 4) + i % rw]))
        for i2 in cutlass.range(ltid, self.M * GROUPS, THREADS, unroll=1):
            pr[base + self.M * rw + i2] = xs_s[i2]

    @cute.jit
    def _ew_ll(self, idl, sid, hist, pw, ltid):
        """(threads < `pollers` = 2 M) One packed-ids word (4 ids) a thread into
        `sid`, and its ids into the counts."""
        wd = self._poll1(idl.iterator + pw + ltid, FAULT_E_EW, ltid)
        sid[ltid] = Int32(wd)
        for b2 in cutlass.range_constexpr(4):
            e2 = Int32((wd >> Uint32(8 * b2)) & Uint32(0xFF))
            _red_shared_add(hist.iterator + self._pos(e2), 1)

    @cute.jit
    def _rows_ll(self, srt, eid, hist, offs, sid, p, lane):
        """(one warp) Position p's sorted rows from every token's packed ids
        in shared memory (ascending tokens), padding and block ids."""
        e = self._expert(p)
        beg = offs[p]
        end = offs[p + 1]
        cnt = hist[p]
        if e == EXPERTS:
            for t in cutlass.range(lane, self.M, 32, unroll=1):
                srt[beg + t] = t * SLOTS + TOP_K
        else:
            base = beg
            below = _lanemask_lt()
            ue = Uint32(e)
            for t0 in cutlass.range_constexpr(0, self.M, 32):
                t = t0 + lane
                k = Int32(-1)
                if t < self.M:
                    w0 = Uint32(sid[2 * t])
                    w1 = Uint32(sid[2 * t + 1])
                    for b in cutlass.range_constexpr(4):
                        if ((w0 >> Uint32(8 * b)) & Uint32(0xFF)) == ue:
                            k = Int32(b)
                        if ((w1 >> Uint32(8 * b)) & Uint32(0xFF)) == ue:
                            k = Int32(4 + b)
                flag = Uint32(0)
                if k >= 0:
                    flag = Uint32(1)
                hit = _ballot(flag)
                if k >= 0:
                    srt[base + Int32(_popc(hit & below))] = t * SLOTS + k
                base = base + Int32(_popc(hit))
        for qp in cutlass.range(beg + cnt + lane, end, 32, unroll=1):
            srt[qp] = Int32(self.slots)
        for bp in cutlass.range(beg // NTOK + lane, end // NTOK, 32, unroll=1):
            eid[bp] = e

    @cute.jit
    def _probe_ll(self, sid, tww, pr, pt, ltid):
        """(PROBE_CTA, dump) Every token's ids from the packed words in shared
        memory and weights from their Lamport words."""
        for pq in cutlass.range(ltid, self.slots, THREADS, unroll=1):
            t = pq // SLOTS
            k = pq % SLOTS
            idv = Uint32(EXPERTS)
            if k < TOP_K:
                wd = Uint32(sid[2 * t + k // 4])
                idv = (wd >> Uint32(8 * (k % 4))) & Uint32(0xFF)
            wb = self._poll1(tww.iterator + pt + pq, FAULT_E_EW, pq)
            pr[pq] = bits_float(idv)
            pr[MAX_TOKENS * SLOTS + pq] = bits_float(wb)

    # ------------------------------------------------------------------ post
    @cute.jit
    def post(
        self,
        s,
        xq,
        xs,
        ids,
        tw,
        srt,
        eid,
        npost,
        hn,
        ll,
        idl,
        tww,
        xcnt,
        pword,
        lg,
        trace,
        pr,
        ybuf,
        wsm,
        part,
        hist,
        offs,
        mbar,
        sid,
        sid16,
        xc,
        tws,
        ncs,
        gw,
        sv,
        cta,
        ltid,
        eps,
        flags,
        xq_s=None,
        xs_s=None,
        tmb=None,
        rin=None,
        rout=None,
        nw=None,
    ):
        """After griddepcontrol.wait: rows, router, gate, rank, E_W, sorted rows.
        `pair`: `s` is x, `rin` the residual r, `rout` bf16(x + r) (out of
        place; None without `pair`). `nw` (x_local at 16 tokens): the norm weight,
        reloaded for the other block's rows.
        Ends on the front barrier with every output written; in shared memory:
        every position's count `hist` and padded offset `offs` (`tables` off: ends
        after the rank; ids, weights and the E_W words written; `stab`: the
        CTA's sid16 / xc / tws / nC instead of the global sorted rows and block
        ids). `pword` (Int32): bit 0 is the call's Lamport parity; consecutive
        calls must alternate it. The caller's regions: `xq_s` / `xs_s` (x_local:
        every row's FP8 codes and scales, complete at the last bar) and `tmb`
        (tready: one arrive after the last bar). `self_rank` (`ew_acquire`):
        every token's packed ids in `sid` and weights in `tws`, ranked by the
        CTA itself (acquired from the E_W words), complete at the last bar."""
        cfg = self.cfg
        M = self.M
        warp = cute.arch.make_warp_uniform(ltid // 32)
        lane = ltid % 32
        stamp = (flags & self.f_trace) != 0
        router = cta < ROUTER_CTAS
        ebi = cta % self.ne
        tb = cta // self.ne
        t_row = tb * self.tb + warp
        hp = self.hp
        P = self.positions
        G = cfg.ctas
        tmx = cute.make_tensor(
            mbar + 1, cute.make_layout(1)
        )  # (trace) the last poller's done time
        if cutlass.const_expr(cfg.tables):
            # counts start at 0, the shared expert's at M (every token)
            for q in cutlass.range_constexpr(HIST // THREADS + 1):
                ph = ltid + q * THREADS
                if ph < HIST:
                    hv = Int32(0)
                    if ph == self._pos(Int32(EXPERTS)):
                        hv = Int32(M)
                    hist[ph] = hv
            if stamp:  # noqa: SIM102
                if ltid == 0:
                    tmx[0] = Int64(0)
        if cutlass.const_expr(self.own_ranks):  # noqa: SIM102
            if stamp:  # noqa: SIM102
                if ltid == 0:
                    tmx[0] = Int64(
                        0
                    )  # (trace) the last warp's ranked time / the last poller's acquire time
        x2 = cfg.x_local and M == X_LOCAL_MAX  # x_local over two token blocks
        if cutlass.const_expr(x2):  # noqa: SIM102
            if stamp:  # noqa: SIM102
                if ltid == 0:
                    tmx[0] = Int64(
                        0
                    )  # (trace) the last warp's other-block rows time (tables off: free)
        # (pair) the row's rout writer: the block-head CTA (x_local at 8 tokens: CTA 0)
        wr = None
        if cutlass.const_expr(cfg.pair):
            wr = Int32(0)
            if router:  # noqa: SIM102
                if ebi == 0:
                    wr = Int32(1)
        v = cute.make_rmem_tensor((4 * JB,), Float32)
        if cutlass.const_expr(cfg.x_local and not x2):
            # every CTA, every warp: row warp (one token block: t_row = warp in the router CTAs)
            self._norm(
                s,
                gw,
                v,
                ybuf,
                hn,
                trace,
                cta,
                warp,
                lane,
                warp,
                eps,
                flags,
                rin,
                rout,
                wr,
            )
            if cta >= ROUTER_CTAS:
                self._quant(v, xq_s, xs_s, xcnt, warp, lane, Int32(0), local=True)
        elif cutlass.const_expr(x2):
            # router CTAs: their block's row t_row (the router's); every other row (the router CTAs'
            # other block, both blocks in CTAs from ROUTER_CTAS on) after the publish, below
            if router:  # noqa: SIM102
                self._norm(
                    s,
                    gw,
                    v,
                    ybuf,
                    hn,
                    trace,
                    cta,
                    warp,
                    lane,
                    t_row,
                    eps,
                    flags,
                    rin,
                    rout,
                    wr,
                )
        else:
            if router:  # noqa: SIM102
                if warp < self.tb:
                    self._norm(
                        s,
                        gw,
                        v,
                        ybuf,
                        hn,
                        trace,
                        cta,
                        warp,
                        lane,
                        t_row,
                        eps,
                        flags,
                        rin,
                        rout,
                        wr,
                    )
        # the call's parity: bit 0 of `pword` (the megakernel stage's layer index;
        # the standalone kernel's call counter, whose load is in flight through the norm)
        parity = pword & 1
        pb = parity * (MAX_TOKENS * LLW)
        ob = (1 - parity) * (MAX_TOKENS * LLW)
        pw = parity * (MAX_TOKENS * 2)
        pt = parity * (MAX_TOKENS * SLOTS)
        # re-arm the other parity's logit words of this CTA's experts. The launch that
        # used them has completed; the next one reads them only after its own wait.
        if router:
            # tb * hp = M words a CTA a pass, MAX_TOKENS // M passes (token
            # 8 tb + r // hp + j * M): 128 stores a CTA at every M
            if ltid < self.tb * hp * self.reps:
                jr = ltid // (self.tb * hp)
                rr = ltid % (self.tb * hp)
                at = jr * M + tb * self.tb + rr // hp
                store_words(
                    ll.iterator + ob + at * LLW + ebi * hp + rr % hp,
                    (Uint32(SENTINEL),),
                    scope="gpu",
                )
            if ebi < self.tb:  # noqa: SIM102
                if ltid >= THREADS - self.reps:
                    jg = THREADS - 1 - ltid
                    store_words(
                        ll.iterator
                        + ob
                        + (jg * M + tb * self.tb + ebi) * LLW
                        + GATE_WORD,
                        (Uint32(SENTINEL),),
                        scope="gpu",
                    )
        if cutlass.const_expr(cfg.ex_par):  # noqa: SIM102
            # the other parity's E_X counter (the launch that used it has completed); ordered before
            # this call's releases into xcnt[parity] by the bars and the gate warp's release
            if cta == 0:  # noqa: SIM102
                if (
                    ltid == THREADS // 2
                ):  # (the re-arm stores use ltid < 128 and ltid >= THREADS - 16)
                    store_words(xcnt.iterator + (1 - parity), (Uint32(0),), scope="gpu")
        if stamp:  # noqa: SIM102
            if ltid == 0:
                trace[cta, 3] = _globaltimer()
        self._bar()
        if router:
            if cutlass.const_expr(self.fault_host is None):
                wait(mbar, 0, scope="cta")
            else:
                self.fault_host._bwait(mbar, 0, FAULT_E_POST, Int32(0), Int32(0))
            if stamp:  # noqa: SIM102
                if ltid == 0:
                    trace[cta, 4] = _globaltimer()
            self._mma(ybuf, wsm, part, warp, lane)
        self._bar()
        if router:
            if ltid < self.tb * hp:
                self._publish(part, ll, lg, pb, tb, ebi, ltid, flags)
            if stamp:  # noqa: SIM102
                if ltid == 0:
                    trace[cta, 5] = _globaltimer()
            if cutlass.const_expr(cfg.x_local):
                # the gate warp: gate, (x_global) its row to global, its local row; the rank warp:
                # its local row, then the rank (the logits are still in flight); the others: their rows
                if ebi < self.tb:  # noqa: SIM102
                    if warp == ebi:
                        self._gate(v, sv, ll, lg, pb, t_row, lane, flags)
                        if cutlass.const_expr(cfg.x_global):
                            self._quant(v, xq, xs, xcnt, t_row, lane, parity)
                if cutlass.const_expr(x2):
                    self._quant(v, xq_s, xs_s, xcnt, t_row, lane, parity, local=True)
                else:
                    self._quant(v, xq_s, xs_s, xcnt, warp, lane, parity, local=True)
                if cutlass.const_expr(not cfg.self_rank):  # noqa: SIM102
                    if ebi < self.tb:  # noqa: SIM102
                        if warp == (ebi + 1) % WARPS:
                            self._rank(
                                ll,
                                ids,
                                tw,
                                idl,
                                tww,
                                trace,
                                pb,
                                pw,
                                pt,
                                tb * self.tb + ebi,
                                cta,
                                lane,
                                flags,
                            )
            else:
                if ebi < self.tb:
                    if warp == ebi:
                        self._gate(v, sv, ll, lg, pb, t_row, lane, flags)
                        self._quant(v, xq, xs, xcnt, t_row, lane, parity)
                    if cutlass.const_expr(not cfg.self_rank):  # noqa: SIM102
                        if warp == (ebi + 1) % WARPS:
                            self._rank(
                                ll,
                                ids,
                                tw,
                                idl,
                                tww,
                                trace,
                                pb,
                                pw,
                                pt,
                                tb * self.tb + ebi,
                                cta,
                                lane,
                                flags,
                            )
        if cutlass.const_expr(x2):
            # the rows not normalized for the router, one call site: row o0 + warp + k dk, k < nrow.
            # Router CTAs, inside the logit exchange and the rank: the other block's row o0 + warp; a
            # CTA with a rank warp hands that warp's row to warp (ebi + 2) % 8 (the rank stays first).
            # CTAs from ROUTER_CTAS on: rows warp and X_LOCAL_M + warp.
            o0 = Int32(0)
            dk = Int32(X_LOCAL_M)
            nrow = Int32(2)
            if router:
                rkw = (ebi + 1) % WARPS
                o0 = (1 - tb) * X_LOCAL_M
                dk = rkw - warp
                nrow = Int32(1)
                if ebi < self.tb:
                    if warp == rkw:
                        nrow = Int32(0)
                    if warp == (ebi + 2) % WARPS:
                        nrow = Int32(2)
            for k in cutlass.range(nrow, unroll=1):
                self._other_row(
                    s,
                    nw,
                    v,
                    ybuf,
                    hn,
                    trace,
                    tmx,
                    xq_s,
                    xs_s,
                    xcnt,
                    cta,
                    warp,
                    lane,
                    o0 + warp + k * dk,
                    eps,
                    flags,
                    rin,
                    stamp,
                )
        if cutlass.const_expr(cfg.self_rank):
            # every CTA, every warp: token `warp` (one token block of 8), from the published logits
            self._rank_self(
                ll, ids, tw, sid, tws, trace, tmx, pb, warp, cta, lane, flags
            )
        if cutlass.const_expr(cfg.ew_acquire):  # noqa: SIM102
            # every CTA: every token's E_W words into sid / tws
            if ltid < self.pollers:
                self._ew_stab(idl, tww, sid, hist, tws, pw, pt, ltid, counts=False)
                if stamp:
                    _red_shared_max_u64(tmx.iterator, _globaltimer())
        if cutlass.const_expr(cfg.tables):
            # E_W, counts, offsets, sorted rows (moe_align's outputs); without
            # `tables` the front ends after the rank (a caller's own tables read
            # idl / tww)
            p_own = cta + warp * G
            # (stab) the token bitmaps [mw words][position] on the y rows, dead since
            # the router's bar
            bm = cute.make_tensor(
                cute.recast_ptr(ybuf, dtype=Int32),
                cute.make_layout(self.positions * self.mw),
            )
            # (stab, stamp) two shared Int64 maxima on the router partials, dead since the publish
            tmx2 = cute.make_tensor(
                cute.recast_ptr(part.iterator, dtype=Int64), cute.make_layout(3)
            )
            wv = cute.make_rmem_tensor(
                (8,), Uint32
            )  # (stab) the poller's weight chunks
            if cutlass.const_expr(self.stab):
                for qz in cutlass.range_constexpr(
                    -(-(self.positions * self.mw) // THREADS)
                ):
                    iz = ltid + qz * THREADS
                    if iz < self.positions * self.mw:
                        bm[iz] = Int32(0)
                self._stab_prefill(sid16, xc, ltid)
            if ltid < self.pollers:
                self._ew_ll(idl, sid, hist, pw, ltid)
                if stamp:
                    _red_shared_max_u64(mbar + 1, _globaltimer())
            if stamp:  # noqa: SIM102
                if ltid == 0:
                    trace[cta, 8] = _globaltimer()
            self._bar()
            if cutlass.const_expr(self.stab):
                if stamp:  # noqa: SIM102
                    if ltid == 0:
                        for iz2 in cutlass.range_constexpr(3):
                            tmx2[iz2] = Int64(0)
                # every token's bit in its experts' bitmaps (OR: the same words in every CTA)
                if ltid < self.pollers:
                    # every token's ids are in: its weights were stored just after them; the loads
                    # land under the scan and the placement
                    qw = ltid + self.pollers
                    if qw >= self.tq:
                        qw = ltid
                    ra = load_words(tww.iterator + pt + 4 * ltid, count=4, scope="gpu")
                    rb = load_words(tww.iterator + pt + 4 * qw, count=4, scope="gpu")
                    for iw in cutlass.range_constexpr(4):
                        wv[iw] = ra[iw]
                        wv[4 + iw] = rb[iw]
                    wo = Uint32(sid[ltid])
                    to = ltid // 2
                    bit = Uint32(1) << Uint32(to % 32)
                    for bo in cutlass.range_constexpr(4):
                        po = self._pos(Int32((wo >> Uint32(8 * bo)) & Uint32(0xFF)))
                        _red_shared_or(bm.iterator + self._bmi(po, to // 32), bit)
            if stamp:  # noqa: SIM102
                if ltid == 0:
                    trace[cta, 13] = _globaltimer()
            self._scan_all(hist, offs, ltid, warp, lane, trace, cta, stamp)
            if cutlass.const_expr(self.stab):
                self._tables_smem(
                    sid, hist, offs, bm, sid16, xc, ncs, ltid, tmx2, stamp
                )
                if ltid < self.pollers:
                    self._stab_weights(tww, tws, wv, pt, ltid)
                    if stamp:
                        _red_shared_max_u64(tmx2.iterator + 2, _globaltimer())
            else:
                if warp < self.own:  # noqa: SIM102
                    if p_own < P:
                        self._rows_ll(srt, eid, hist, offs, sid, p_own, lane)
            if cta == 0:  # noqa: SIM102
                if ltid == 0:
                    npost[0] = offs[P]
            if stamp:  # noqa: SIM102
                if ltid == 0:
                    trace[cta, 11] = _globaltimer()
            if cutlass.const_expr(not self.stab):
                if (flags & self.f_dump) != 0:  # noqa: SIM102
                    if cta == PROBE_CTA:
                        self._probe_ll(sid, tww, pr, pt, ltid)
        self._bar()
        if cutlass.const_expr(cfg.tready):  # noqa: SIM102
            # every shared-memory output (tables, x_local's rows) is behind the bar; the arrive
            # releases them at CTA scope to the caller's warps
            if ltid == 0:
                cute.arch.mbarrier_arrive(tmb)
        if cutlass.const_expr(self.stab):
            if (flags & self.f_dump) != 0:
                self._dump_stab(sid16, xc, tws, ncs, pr, cta, ltid)
        if cutlass.const_expr(cfg.x_local):
            if (flags & self.f_dump) != 0:
                self._dump_x(xq_s, xs_s, pr, cta, ltid)
        if cutlass.const_expr(self.own_ranks):
            if (flags & self.f_dump) != 0:
                self._dump_srank(sid, tws, pr, cta, ltid)
        if ltid == 0:  # noqa: SIM102
            if stamp:
                trace[cta, 12] = _globaltimer()
                if cutlass.const_expr(cfg.self_rank):
                    trace[cta, 7] = tmx[0]  # (self_rank) the last warp's ranked time
                if cutlass.const_expr(cfg.ew_acquire):
                    trace[cta, 8] = tmx[
                        0
                    ]  # (ew_acquire) the last poller's acquire time
                if cutlass.const_expr(x2):
                    trace[cta, 18] = tmx[
                        0
                    ]  # (x_local at 16 tokens) the last warp's other-block rows
                if cutlass.const_expr(cfg.tables):
                    # the last poller's ids-and-counts time (data, read after the bar)
                    trace[cta, 9] = tmx[0]
                if cutlass.const_expr(self.stab):
                    # (stab) the last thread's placed / chunks-done / weights-stored times
                    tmr = cute.make_tensor(
                        cute.recast_ptr(part.iterator, dtype=Int64), cute.make_layout(3)
                    )
                    trace[cta, 15] = tmr[0]
                    trace[cta, 16] = tmr[1]
                    trace[cta, 17] = tmr[2]

    # ------------------------------------------------------------------ host
    @cute.jit
    def __call__(
        self,
        s,
        nw,
        rw,
        sgr,
        xq,
        xs,
        ids,
        tw,
        srt,
        eid,
        npost,
        hn,
        ll,
        idl,
        tww,
        xcnt,
        state,
        lg,
        trace,
        pr,
        eps: Float32,
        flags: Int32,
        rin,
        rout,
        stream: cuda.CUstream,
    ):
        self.kernel(
            s,
            nw,
            rw,
            sgr,
            xq,
            xs,
            ids,
            tw,
            srt,
            eid,
            npost,
            hn,
            ll,
            idl,
            tww,
            xcnt,
            state,
            lg,
            trace,
            pr,
            eps,
            flags,
            rin,
            rout,
        ).launch(
            grid=(self.cfg.ctas, 1, 1),
            block=(THREADS, 1, 1),
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.cfg.use_pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        s,
        nw,
        rw,
        sgr,
        xq,
        xs,
        ids,
        tw,
        srt,
        eid,
        npost,
        hn,
        ll,
        idl,
        tww,
        xcnt,
        state,
        lg,
        trace,
        pr,
        eps: Float32,
        flags: Int32,
        rin,
        rout,
    ):
        cfg = self.cfg
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        stamp = (flags & self.f_trace) != 0
        if stamp:  # noqa: SIM102
            if tid == 0:
                trace[cta, 0] = _globaltimer()
        if cutlass.const_expr(cfg.trigger_entry):
            # Dependents still wait for this grid's completion (griddepcontrol.wait)
            # before they read its output.
            cute.arch.griddepcontrol_launch_dependents()
        smem = cutlass.memory.SmemAllocator()
        ybuf, wsm, part, hist, offs, mbar, sid, sid16, xc, tws, ncs = self.carve(smem)
        xq_s, xs_s, tmb = self.carve_x(smem)
        if cutlass.const_expr(cfg.tready):  # noqa: SIM102
            if tid == 0:  # (pre's init fence and bar publish it)
                cute.arch.mbarrier_init(tmb, 1)
        gw = cute.make_rmem_tensor((2 * JB,), Uint32)
        sv = cute.make_rmem_tensor((2 * JB,), Uint32)
        self.pre(rw, nw, sgr, wsm, mbar, gw, sv, cta, tid)
        cute.arch.griddepcontrol_wait()
        if stamp:  # noqa: SIM102
            if tid == 0:
                trace[cta, 1] = _globaltimer()
        # the standalone launch's parity word: this CTA's call counter
        ncall = Int32(load_words(state.iterator + cta, count=1, mutable=True)[0])
        self.post(
            s,
            xq,
            xs,
            ids,
            tw,
            srt,
            eid,
            npost,
            hn,
            ll,
            idl,
            tww,
            xcnt,
            ncall,
            lg,
            trace,
            pr,
            ybuf,
            wsm,
            part,
            hist,
            offs,
            mbar,
            sid,
            sid16,
            xc,
            tws,
            ncs,
            gw,
            sv,
            cta,
            tid,
            eps,
            flags,
            xq_s=xq_s,
            xs_s=xs_s,
            tmb=tmb,
            rin=rin,
            rout=rout,
            nw=nw,
        )
        if cutlass.const_expr(cfg.tready):
            wait(tmb, 0, scope="cta")
            if cutlass.const_expr(cfg.tables):  # noqa: SIM102
                if tid == 0:  # noqa: SIM102
                    if cta == cfg.ctas - 1:
                        npost[1] = offs[
                            self.positions
                        ]  # (tests) the last CTA's total, read after the wait
        if tid == 0:
            # post ends on the front barrier: every read of this call's parity is behind it
            store_words(state.iterator + cta, (Uint32(ncall + 1),))
        if cutlass.const_expr(not cfg.trigger_entry):
            cute.arch.griddepcontrol_launch_dependents()


class WideWorkspace:
    """E_R (the Lamport logits) and E_W (the packed ids and the weights), two
    parities each, sentinel-filled; the E_X counters; the per-CTA call counters;
    the dumps and the trace. Shareable across layers and M: one call at a time,
    every call on the same grid."""

    def __init__(self, device):
        i32 = torch.int32
        self.ll = torch.full((2 * MAX_TOKENS * LLW,), -1, dtype=i32, device=device)
        self.idl = torch.full((2 * MAX_TOKENS * 2,), -1, dtype=i32, device=device)
        self.tww = torch.full((2 * MAX_TOKENS * SLOTS,), -1, dtype=i32, device=device)
        self.xcnt = torch.zeros(4, dtype=i32, device=device)
        self.state = torch.zeros(MAX_CTAS, dtype=i32, device=device)
        self.lg = torch.zeros(
            MAX_TOKENS * LOGIT_COLS, dtype=torch.float32, device=device
        )
        self.trace = torch.zeros(
            MAX_CTAS, TRACE_FIELDS, dtype=torch.int64, device=device
        )
        self.pr = torch.zeros(
            PR_WORDS, dtype=torch.float32, device=device
        )  # (dump) probe words

    def reset(self) -> None:
        for t in (self.ll, self.idl, self.tww):
            t.fill_(-1)
        for t in (self.xcnt, self.state):
            t.zero_()


class WideOutputs:
    """The ids and weights [M, 9] (the shared expert as id 256 in slot 8),
    `moe_align_block_size`'s tables (blocks of NTOK rows), the FP8 rows and
    float32 scales, (dump) the normalized rows and (pair) the next residual."""

    def __init__(self, device, max_tokens: int = MAX_TOKENS):
        i32, f32 = torch.int32, torch.float32
        self.max_tokens = max_tokens
        cap = sorted_capacity(max_tokens, NTOK)
        self.ids = torch.zeros(max_tokens * SLOTS, dtype=i32, device=device)
        self.tw = torch.zeros(max_tokens * SLOTS, dtype=f32, device=device)
        self.srt = torch.zeros(cap, dtype=i32, device=device)
        self.eid = torch.zeros(cap, dtype=i32, device=device)
        self.npost = torch.zeros(4, dtype=i32, device=device)
        self.xq = torch.zeros(max_tokens, HIDDEN, dtype=torch.uint8, device=device)
        self.xs = torch.zeros(max_tokens * GROUPS, dtype=f32, device=device)
        self.hn = torch.zeros(max_tokens, HIDDEN, dtype=torch.bfloat16, device=device)
        # (pair) the next residual bf16(x + r)
        self.rout = torch.zeros(max_tokens, HIDDEN, dtype=torch.bfloat16, device=device)

    def views(self, T: int) -> dict:
        assert 1 <= T <= self.max_tokens
        cap = sorted_capacity(T, NTOK)
        return {
            "ids": self.ids[: T * SLOTS].view(T, SLOTS),
            "weights": self.tw[: T * SLOTS].view(T, SLOTS),
            "shared_gate": None,
            "sorted": self.srt[:cap],
            "expert_ids": self.eid[: cap // NTOK],
            "num_post": self.npost[:1],
            "xq": self.xq[:T].view(torch.float8_e4m3fn),
            "xs": self.xs[: T * GROUPS].view(T, GROUPS),
            "h": self.hn[:T],
            "residual": self.rout[:T],
        }


_COMPILED: dict = {}
KERNEL_INFO: dict = {}


def _kernel_info(compiled, device_index: int, smem: int) -> dict:
    """Registers, local memory, shared memory and CTAs an SM holds."""
    info = {"launch_smem": smem}
    _, function = resolve_kernel(compiled, device_index)
    attribute = cuda.CUfunction_attribute
    for name in (
        "NUM_REGS",
        "LOCAL_SIZE_BYTES",
        "SHARED_SIZE_BYTES",
        "MAX_DYNAMIC_SHARED_SIZE_BYTES",
    ):
        status, value = cuda.cuFuncGetAttribute(
            getattr(attribute, f"CU_FUNC_ATTRIBUTE_{name}"), function
        )
        info[name.lower()] = value if status == cuda.CUresult.CUDA_SUCCESS else None
    carveout = attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
    cuda.cuFuncSetAttribute(function, carveout, 100)
    status, per_sm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        function, THREADS, smem
    )
    info["ctas_per_sm"] = per_sm if status == cuda.CUresult.CUDA_SUCCESS else None
    return info


def compile_front(config: WideConfig, device, fault_host=None):
    """The standalone front for `config` on `device`, compiled once. `fault_host`:
    the launch with the fault path (tests), keyed by the host object as well."""
    device = torch.device(device)
    key = (
        (config, device.index)
        if fault_host is None
        else (config, device.index, id(fault_host))
    )
    if key in _COMPILED:
        return _COMPILED[key]
    kernel = Sm90MoEFrontWide(config)
    if fault_host is not None:
        kernel.fault_host = fault_host
    m, M = MAX_TOKENS, config.tokens
    cap = sorted_capacity(m, NTOK)
    args = (
        fake(
            (M, HIDDEN), dtype=torch.bfloat16 if config.pair else torch.float32
        ),  # s (pair: x)
        fake((HIDDEN,), dtype=torch.bfloat16),  # norm weight w
        fake((EXPERTS, HIDDEN), dtype=torch.bfloat16),  # router
        fake((HIDDEN,), dtype=torch.bfloat16),  # shared gate
        fake((m, HIDDEN), dtype=torch.uint8),  # xq
        fake((m * GROUPS,), dtype=torch.float32),  # xs
        fake((m * SLOTS,), dtype=torch.int32),  # ids
        fake((m * SLOTS,), dtype=torch.float32),  # tw
        fake((cap,), dtype=torch.int32),  # sorted
        fake((cap,), dtype=torch.int32),  # block expert ids
        fake((4,), dtype=torch.int32),  # padded total
        fake((m, HIDDEN), dtype=torch.bfloat16),  # h (dump)
        fake((2 * MAX_TOKENS * LLW,), dtype=torch.int32),  # Lamport logits
        fake((2 * MAX_TOKENS * 2,), dtype=torch.int32),  # E_W packed ids
        fake((2 * MAX_TOKENS * SLOTS,), dtype=torch.int32),  # E_W weights
        fake((4,), dtype=torch.int32),  # E_X counter
        fake((MAX_CTAS,), dtype=torch.int32),  # call counters
        fake((m * LOGIT_COLS,), dtype=torch.float32),  # logits (dump)
        fake((MAX_CTAS, TRACE_FIELDS), dtype=torch.int64),
        fake((PR_WORDS,), dtype=torch.float32),  # probe words (dump)
    )
    with torch.accelerator.device_index(device.index):
        compiled = cute.compile(
            kernel,
            *args,
            Float32(1e-6),
            Int32(0),
            fake((M, HIDDEN), dtype=torch.bfloat16),  # (pair) r; else unread
            fake(
                (M, HIDDEN), dtype=torch.bfloat16
            ),  # (pair) bf16(x + r); else unwritten
            cuda.CUstream(0),
        )
    info = _kernel_info(compiled, device.index, kernel.smem_bytes())
    info["grid"] = config.ctas
    info["shape"] = {
        "nb": kernel.nb,
        "ne": kernel.ne,
        "eb": kernel.eb,
        "kp": kernel.kp,
        "ks": kernel.ks,
        "scratch_bytes": kernel.scratch_bytes(),
        "router_bytes": kernel.eb * ROW,
    }
    KERNEL_INFO[key] = info
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    if info["ctas_per_sm"] is not None and info["ctas_per_sm"] * sms < config.ctas:
        # The CTAs wait on one another: every one must be resident.
        raise RuntimeError(
            f"MoE front: {config.ctas} CTAs cannot be co-resident: {info}"
        )
    _COMPILED[key] = compiled
    return compiled


class MoEFrontWide:
    """One layer's front: router, shared-gate and norm weights (the norm
    weight w as shipped: the kernel forms 1 + w), epsilon, a workspace and
    outputs (shareable across layers: one call at a time)."""

    UE8M0_REASON = (
        "the engine uses UE8M0 activation scales (VLLM_USE_DEEP_GEMM_E8M0); "
        "this path takes fp32 scales only"
    )

    @staticmethod
    def unsupported(
        router_w, shared_gate_w, norm_w, tokens=(), device=None
    ) -> list[str]:
        """Why these weights cannot run on the front, or [] (startup refuses
        by name). `tokens`: the captured widths; `device`: also its compute
        capability and whether the grid's CTAs can all be resident. The front
        writes float32 activation scales, and one xq/xs pair feeds the routed
        and the shared experts: it refuses while the engine uses UE8M0 scales."""
        from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

        reasons = []
        if is_deep_gemm_e8m0_used():
            reasons.append(MoEFrontWide.UE8M0_REASON)
        for name, t, shape in (
            ("router weight", router_w, (EXPERTS, HIDDEN)),
            ("shared expert gate weight", shared_gate_w, None),
            ("norm weight", norm_w, None),
        ):
            if not isinstance(t, torch.Tensor) or t.dtype != torch.bfloat16:
                reasons.append(f"{name} is not bfloat16")
            elif shape is not None and tuple(t.shape) != shape:
                reasons.append(f"{name} shape {tuple(t.shape)} is not {shape}")
            elif shape is None and t.numel() != HIDDEN:
                reasons.append(f"{name} has {t.numel()} elements, not {HIDDEN}")
        bad = sorted({int(m) for m in tokens} - {8, 16, 32, 64, 128})
        if bad:
            reasons.append(
                f"captured widths {bad} (the front serves 8, 16, 32, 64, 128)"
            )
        if device is not None:
            device = torch.device(device)
            props = torch.cuda.get_device_properties(device)
            if (props.major, props.minor) != (9, 0):
                reasons.append(
                    f"compute capability {props.major}.{props.minor} (SM90 only)"
                )
            elif props.multi_processor_count < ROUTER_CTAS:
                reasons.append(
                    f"{props.multi_processor_count} SMs: the front's {ROUTER_CTAS} CTAs must all be resident"
                )
        return reasons

    def __init__(self, router_w, shared_gate_w, norm_w, eps, ws, outs):
        reasons = self.unsupported(router_w, shared_gate_w, norm_w)
        if reasons:
            raise ValueError("; ".join(reasons))
        self.router_w = router_w.contiguous()
        self.shared_gate_w = shared_gate_w.reshape(HIDDEN).contiguous()
        self.norm_w = norm_w.reshape(HIDDEN).contiguous()
        self.eps = float(eps)
        self.ws, self.outs = ws, outs
        o = outs
        self._head = tuple(
            to_cute(t) for t in (self.norm_w, self.router_w, self.shared_gate_w)
        )
        self._tail = tuple(
            to_cute(t)
            for t in (
                o.xq,
                o.xs,
                o.ids,
                o.tw,
                o.srt,
                o.eid,
                o.npost,
                o.hn,
                ws.ll,
                ws.idl,
                ws.tww,
                ws.xcnt,
                ws.state,
                ws.lg,
                ws.trace,
                ws.pr,
            )
        )
        self._s = {}

    def __call__(
        self, s, config: WideConfig, *, r=None, dump=False, trace=False
    ) -> None:
        """Route the fp32 rows s (M = config.tokens, the residual sum); `pair`: s
        is x and `r` the residual (bf16 each), and outs.rout[:M] gets bf16(x + r)."""
        assert config.instrument or not (dump or trace), (
            "dump and trace need an instrumented build"
        )
        M = config.tokens
        dt = torch.bfloat16 if config.pair else torch.float32
        assert s.shape == (M, HIDDEN) and s.dtype == dt
        assert s.is_contiguous() and s.data_ptr() % 16 == 0
        assert (r is not None) == config.pair
        if config.pair:
            assert r.shape == (M, HIDDEN) and r.dtype == torch.bfloat16
            assert r.is_contiguous() and r.data_ptr() % 16 == 0
        compiled = compile_front(config, s.device)
        key = (s.data_ptr(), M)
        if key not in self._s:
            self._s[key] = to_cute(s)
        if config.pair:
            rk = ("r", r.data_ptr(), M)
            if rk not in self._s:
                self._s[rk] = to_cute(r)
            ok_ = ("rout", M)
            if ok_ not in self._s:
                self._s[ok_] = to_cute(self.outs.rout[:M])
            rin_c, rout_c = self._s[rk], self._s[ok_]
        else:
            dk = ("dummy", M)
            if dk not in self._s:
                # unread and unwritten without pair: the compiled layout's shape (the tensor kept alive)
                dummy = torch.zeros(M, HIDDEN, dtype=torch.bfloat16, device=s.device)
                self._s[dk] = (dummy, to_cute(dummy))
            rin_c = rout_c = self._s[dk][1]
        stream = cuda.CUstream(torch.cuda.current_stream(s.device).cuda_stream)
        compiled(
            self._s[key],
            *self._head,
            *self._tail,
            Float32(self.eps),
            Int32(int(dump) | (int(trace) << 1)),
            rin_c,
            rout_c,
            stream,
        )


class RankProbe:
    """Test harness: the front's `_topk` on given logits, one warp a token
    (`n` tokens, a multiple of 8). Outputs: ids and weights [n][9] and the
    per-token flag of the probability-order path."""

    def __init__(self, fast: bool, n: int, merge: bool = False):
        assert n % TB == 0
        self.front = Sm90MoEFrontWide(
            WideConfig(tokens=8, fast_rank=fast, merge_rank=merge)
        )
        self.n = n

    @cute.jit
    def __call__(self, lw, gw, ids, tw, slow, stream: cuda.CUstream):
        self.kernel(lw, gw, ids, tw, slow).launch(
            grid=(self.n // TB, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, lw, gw, ids, tw, slow):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        t = cta * TB + warp
        words = cute.make_rmem_tensor((4,), Uint32)
        w4 = load_words(lw.iterator + t * (EXPERTS // 2) + 4 * lane, count=4)
        for i in cutlass.range_constexpr(4):
            words[i] = w4[i]
        my_id, wbits, sl = self.front._topk(words, gw[t], lane)
        if lane < SLOTS:
            ids[t * SLOTS + lane] = my_id
            tw[t * SLOTS + lane] = bits_float(wbits)
        if lane == 0:
            slow[t] = Int32(sl)


_PROBES: dict = {}


def rank_probe(logits, gate, fast: bool, merge: bool = False):
    """(ids [n][9] int32, weights [n][9] float32, slow [n] int32) of the front's
    top-8 on bf16 `logits` [n][256] and float32 shared-gate logits `gate` [n]."""
    n = logits.shape[0]
    assert logits.dtype == torch.bfloat16 and logits.shape[1] == EXPERTS and n % TB == 0
    device = logits.device
    key = (fast, merge, n, device.index)
    if key not in _PROBES:
        probe = RankProbe(fast, n, merge)
        args = (
            fake((n * (EXPERTS // 2),), dtype=torch.int32),
            fake((n,), dtype=torch.float32),
            fake((n * SLOTS,), dtype=torch.int32),
            fake((n * SLOTS,), dtype=torch.float32),
            fake((n,), dtype=torch.int32),
        )
        with torch.accelerator.device_index(device.index):
            _PROBES[key] = cute.compile(probe, *args, cuda.CUstream(0))
    lw = logits.contiguous().view(torch.int32).reshape(-1)
    gw = gate.float().contiguous()
    ids = torch.zeros(n * SLOTS, dtype=torch.int32, device=device)
    tw = torch.zeros(n * SLOTS, dtype=torch.float32, device=device)
    slow = torch.zeros(n, dtype=torch.int32, device=device)
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    _PROBES[key](
        to_cute(lw), to_cute(gw), to_cute(ids), to_cute(tw), to_cute(slow), stream
    )
    return ids.view(n, SLOTS), tw.view(n, SLOTS), slow


__all__ = [
    "MAX_CTAS",
    "PROBE_CTA",
    "TRACE_NAMES",
    "MoEFrontWide",
    "Sm90MoEFrontWide",
    "WideConfig",
    "WideOutputs",
    "WideWorkspace",
    "compile_front",
    "rank_probe",
    "sorted_capacity",
]
