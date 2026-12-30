# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501,SIM102,SIM108
"""Persistent CuTe DSL kernel for the GDN layer's speculative-verify core under
ReplaySSM on SM90: conv update + SiLU, gating, q/k L2 norm, the replay of the
committed ring rows over the fp16 checkpoint, the delta-rule solve over the
verified tokens, the ring appends, the checkpoint fold on a flush, and the gated
RMSNorm, in one launch. Same operands, buffers and semantics as
the stock sequence (conv update, gates, `gdn_replayssm_verify`, norm).

Work item = (request, key head): the two value heads of a key head share its q/k
channels, so one CTA owns both and no other CTA touches those conv-state channels.
The grid is a multiple of 16, at most 128 CTAs and at most the device's SM
count (rounded down to 16, at least 16), so CTA `c` walks items
`c, c + grid, ...` that all have key head `c % 16` and loads that head's conv
weights once. Two roles:

- a **producer warp** reads an item's trackers and streams everything the item
  reads: the two checkpoint tiles (64 KiB, two TMA tiles with the 128-byte
  swizzle) into one of two checkpoint slots on its `fullh` mbarrier, and into
  one of `NS` small-load stages (three where they fit, i.e. up to 4 tokens per
  request, else two) on its `full` mbarrier the committed `d`/`k` ring rows (one
  bulk copy per row, padded rows), the `G` rings, the projection rows (q, k, v,
  z), the conv window and the gate rows. Loads the previous kernel in the stream
  does not write go out before `griddepcontrol.wait`, for the first two items;
  the projection rows after it. The consumers run the conv, norms and gates on
  `full` and wait on `fullh` only before the checkpoint product;
- eight **consumer warps** run the item from shared memory: conv + SiLU and the
  new conv state, the norms and gates, then the tensor-core products
  (`[q; k] @ h0^T` per value head, `[q; k] @ [K_hist; k]^T`, the history
  coefficients @ `D_hist`, and on a flush `D_c^T @ K_hist`), the solve,
  the output norm and the ring appends. Right after its checkpoint product a
  warp folds its 32 checkpoint rows on a flush and releases them (`hfree`);
  the producer TMA-stores a folded checkpoint and streams item `j + 2`'s tiles
  into the slot while item `j`'s solve and output still run. A small stage is
  refilled when its item ends (`empty`): with three stages, item `j + 3`'s
  small loads go out when item `j` ends.

The `two_cta` form serves grids where this one would give some CTA a second
item while two CTAs per SM give each at most one (`use_two_cta`: 9 to 16
requests on a 132-SM GPU). It runs two 256-thread CTAs per SM (128 registers)
and no producer warp: one checkpoint slot, one small-load stage, the d/k/G ring
rows in a buffer of their own, the conv weights read through L1, and a per-CTA
item table filled at kernel start. Consumer warp 6 issues item `j + 1`'s loads:
the checkpoint tiles once item `j`'s slot is free (after its checkpoint product,
or after the folded checkpoint's store on a flush), the ring rows once item
`j`'s last ring read is done, and the small loads when item `j` ends. The
per-item arithmetic is the same code as the one-CTA form's, so both forms give
the same bits.

Two compile-time options fuse the layer's neighbours:

- `ba_in`: b and a (in_proj_ba, bf16 `[2 * HV, hidden]`) are computed here from
  the layer's normed hidden rows: each consumer thread keeps 8 columns of its
  key head's four weight rows in registers, loads the item's hidden rows before
  waiting on `full`, and the per-token dots go through one warp reduce-scatter
  and a sum over the eight warps (fp32 accumulation, rounded to bf16 as the
  stock linear stores them);
- `qout`: the output is written as FP8 e4m3 codes plus one fp32 scale per
  (token, value head), i.e. per 128-channel group, in the column-major,
  TMA-aligned layout `per_token_group_quant_fp8` produces (plain or UE8M0
  scales), computed from the bf16-rounded output so the codes are those of
  quantizing the bf16 output.

`vsplit` (small batches, `use_vsplit`: up to 2 requests of 8 tokens) makes the
work item (request, value head): twice the items, each with one value head's
32 KiB checkpoint (TMA tiles of 128 rows) and 16 V columns per consumer warp.
Both items of a key head read its q/k conv window and compute its q/k conv,
norms and S products; the even item writes the q/k conv state and the k ring.
The odd item releases a per-(token, key head) flag once its window has landed
and the even item's q/k writers acquire it first, so the grid is a multiple of
32 and at most the SM count. Results are bitwise those of the key-head item
(the output norm's sum of squares keeps its order: a warp pair hands its
running sums over).

So item `j + 1`'s 64 KiB checkpoint streams in while item `j` computes. The
arithmetic follows the stock kernels (fp16 tensor-core dots with fp32
accumulation, gates in fp32, the conv output and the core output rounded to
bf16 where the stock kernels store them); reduction orders differ.

Constraints: SM90, H = 16 key heads, HV = 32 value heads, K = V = 128, conv
width 4, fp16 state, 1 <= T <= 8, a ReplaySSM window of at most 16 (any ring
length R = window + T).
"""

from functools import cache, wraps

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import dsl_user_op

H, HV, K, V = 16, 32, 128, 128
CONV_DIM = 2 * H * K + HV * V  # 8192
# At most 8 CTAs per key head: the grid is a multiple of H, so every item of a
# CTA has the same key head and the CTA loads that head's conv weights once.
GRID_MAX = 8 * 16
SMEM_MAX = 227 * 1024
# two_cta: two CTAs per SM (228 KiB per SM, 1 KiB reserved per CTA); IW: the
# consumer warp that issues the loads (idle in the norms / gates and the S
# products); the item table: MTAB_ROWS rows of MROW bytes, laid out as a stage's
# meta.
SMEM_B = (228 * 1024 - 2 * 1024) // 2
IW = 6
MTAB_ROWS = 32
MROW = 48
RBAR = 80  # two_cta: the ring buffer's barrier, at bars + RBAR
CONSUMERS = 256
THREADS = CONSUMERS + 32
NULL_SLOT = 0
HIDDEN = 2048  # in_proj_ba input width
FP8_MAX = 448.0
QUANT_EPS = 1e-10  # per_token_group_quant_fp8's eps (and its UE8M0 floor)

# Shared-memory layout (bytes): two checkpoint slots (1024-aligned), the conv
# weights, NS small-load stages, then the consumers' scratch.
H0_BYTES = 2 * V * K * 2  # both value heads, fp16
BOX_BYTES = 2 * V * 64 * 2  # one TMA tile: 256 rows x 64 columns
ROW_PITCH = 272  # padded 128 x fp16 row (conflict-free ldmatrix)
X_PITCH = 1552  # one token's q, k, v (both heads), z (both heads), padded
CS_PITCH = 1040  # one conv-state row's q, k, v channels, padded
V_PITCH = 528  # post-conv v of both heads, bf16, padded
XP_PITCH = 40  # fp32 row of a warp's 8 x 32 transpose buffer (conflict-free v2 rows)
# vsplit (item = request x value head): one value head's checkpoint, as two TMA
# tiles of 128 rows x 64 columns; the stage's rows hold one value head's v and z.
H0V_BYTES = V * K * 2
BOXV_BYTES = V * 64 * 2
X_PITCH_V = 1040  # one token's q, k, v, z of one value head, padded
CS_PITCH_V = 784  # one conv-state row's q, k, v channels of one value head, padded
V_PITCH_V = 272  # post-conv v of one value head, bf16, padded
XP_PITCH_V = 24  # fp32 row of a warp's 8 x 16 transpose buffer (conflict-free v2 rows)

# Optional in-kernel phase timeline (`prof=True` builds only): per CTA one header
# row [globaltimer, clock64 at start; at end; items] and one row per item, int64
# clock64 stamps (thread 0 unless noted): 0 before the `full` wait, 1 after it,
# 2 after the norms, 3 after the checkpoint product, 4 after the coefficients,
# 5 after the solve, 6 before the flush, 7 after the item, 8 producer issue,
# 9 nc + 256 n_tok + 65536 valid, 10 after the `fullh` wait, 11 / 12 thread 0 /
# warp 7 at the gates barrier, 13 after it, 14 / 15 thread 0 / warp 7 at the
# solve barrier.
PROF_W = 16
PROF_ROWS = 33


def _align(x, a):
    return (x + a - 1) // a * a


def _stage_regions(T, R, ba_in, vsplit=False):
    if vsplit:
        return (
            ("dh", 16 * ROW_PITCH),
            ("kh", 16 * ROW_PITCH),
            # one value head's G row from its 16-byte aligned superset
            ("gh", _align(R * 4, 16) + 16),
            ("xs", T * X_PITCH_V),
            ("cs", 3 * CS_PITCH_V),
            ("ba", 0 if ba_in else T * 2 * HV * 2),
            ("meta", 64),
        )
    return (
        ("dh", 2 * 16 * ROW_PITCH),
        ("kh", 16 * ROW_PITCH),
        # odd R: the G rows of a value-head pair start 8 bytes into a 16-byte
        # line, so the copy takes the aligned superset (one line more)
        ("gh", _align(2 * R * 4, 16) + (16 if R % 2 else 0)),
        ("xs", T * X_PITCH),
        ("cs", 3 * CS_PITCH),
        ("ba", 0 if ba_in else T * 2 * HV * 2),
        ("meta", 64),
    )


def _scratch_regions(ba_in, qout, vsplit=False):
    if vsplit:
        return (
            ("qka", 16 * ROW_PITCH),
            ("vpost", 8 * V_PITCH_V),
            ("sqk", 16 * 24 * 4),
            ("coef", 16 * 48),
            ("tt", 2 * 8 * 8 * 4),
            ("gate", 4 * 8 * 4),
            ("gstart", 16),
            ("red", 8 * 8 * 4),
            ("red2", 8 * 8 * 4),
            ("gtab", 2 * HV * 4),
            ("xpose", 8 * 8 * XP_PITCH_V * 4),  # per consumer warp: tokens x 16 columns
            ("bared", 8 * 32 * 4 if ba_in else 0),
            ("red3", 8 * 8 * 4 if qout else 0),
            ("bars", 16 * 8),
        )
    return (
        ("qka", 16 * ROW_PITCH),
        ("vpost", 8 * V_PITCH),
        ("sqk", 16 * 24 * 4),
        ("coef", 2 * 16 * 48),
        ("tt", 2 * 2 * 8 * 8 * 4),
        ("gate", 2 * 4 * 8 * 4),
        ("gstart", 16),
        ("red", 8 * 8 * 4),
        ("red2", 8 * 8 * 4),
        ("gtab", 2 * HV * 4),  # -exp(A_log), dt_bias per value head
        ("xpose", 8 * 8 * XP_PITCH * 4),  # per consumer warp: tokens x 32 columns
        ("bared", 8 * 32 * 4 if ba_in else 0),  # per warp: its b / a dot partials
        ("red3", 8 * 8 * 4 if qout else 0),  # per warp and token: output absmax
        ("bars", 16 * 8),
    )


def stage_layout(T, R, ba_in=False, vsplit=False):
    """One small-load stage: everything an item reads except its checkpoint
    tiles and the conv weights."""
    off = {}
    o = 0
    for name, size in _stage_regions(T, R, ba_in, vsplit):
        off[name] = o
        o += _align(size, 16)
    return off, _align(o, 128)


def _h0_cw_bytes(vsplit):
    """One checkpoint slot and the conv weights (q, k and the v channels of the
    item's value heads, 4 bf16 taps each)."""
    if vsplit:
        return H0V_BYTES, (2 * K + V) * 4 * 2
    return H0_BYTES, (2 * K + 2 * V) * 4 * 2


def shared_layout(T, R, ba_in=False, qout=0, vsplit=False):
    """Three small-load stages where they fit (T <= 4), else two. `off["ns"]` is
    the stage count."""
    st_off, st_bytes = stage_layout(T, R, ba_in, vsplit)
    h0b, cwb = _h0_cw_bytes(vsplit)
    for ns in (3, 2):
        off = {
            "ns": ns,
            "h0": 0,
            "cw": 2 * h0b,
            "stages": 2 * h0b + cwb,
        }
        o = off["stages"] + ns * st_bytes
        for name, size in _scratch_regions(ba_in, qout, vsplit):
            off[name] = o
            o += _align(size, 16)
        if o + 1024 <= SMEM_MAX:
            return st_off, st_bytes, off, o + 1024  # + base alignment slack
    raise AssertionError(f"no shared-memory layout fits T={T}, R={R}")


def two_cta_shared_layout(T, R, ba_in=False, qout=0):
    """two_cta: one checkpoint slot, the ring rows (d, k, G), one small-load
    stage (projection rows, conv window, gate rows; `off["ns"]` = 1), the scratch
    without its own transpose buffer (it aliases the d / k rows), the item table.
    Stage offsets: dh, kh, gh from the ring buffer; xs, cs, ba from the stage."""
    regs = dict(_stage_regions(T, R, ba_in))
    st_off = {}
    o = 0
    for name in ("dh", "kh", "gh"):
        st_off[name] = o
        o += _align(regs[name], 16)
    ring_bytes = _align(o, 128)
    o = 0
    for name in ("xs", "cs", "ba"):
        st_off[name] = o
        o += _align(regs[name], 16)
    front_bytes = _align(o, 128)
    off = {"ns": 1, "h0": 0, "ring": H0_BYTES, "stages": H0_BYTES + ring_bytes}
    o = off["stages"] + front_bytes
    for name, size in _scratch_regions(ba_in, qout):
        off[name] = o
        o += _align(0 if name == "xpose" else size, 16)
    off["mtab"] = o
    o += MTAB_ROWS * MROW
    assert o + 1024 <= SMEM_B, f"no two_cta layout fits T={T}, R={R}: {o + 1024}"
    return st_off, front_bytes, off, o + 1024


def layout_sizes(T, R, ba_in=False, qout=0, vsplit=False):
    """Bytes of each region of `stage_layout` and `shared_layout` (same keys;
    each region starts 16-byte aligned), for a caller that places them."""
    _, st_bytes, off, _ = shared_layout(T, R, ba_in, qout, vsplit)
    h0b, cwb = _h0_cw_bytes(vsplit)
    sizes = {"h0": 2 * h0b, "cw": cwb, "stages": off["ns"] * st_bytes}
    sizes.update(_scratch_regions(ba_in, qout, vsplit))
    return dict(_stage_regions(T, R, ba_in, vsplit)), sizes


# --------------------------------------------------------------------------- PTX


def _ptx(assembly, constraints, operands, result, effects, loc=None, ip=None):
    if result is None:
        ir_type = None
    elif isinstance(result, tuple):
        ir_type = llvm.StructType.get_literal([d.mlir_type for d in result])
    else:
        ir_type = result.mlir_type
    value = llvm.inline_asm(
        ir_type,
        [o.ir_value(loc=loc, ip=ip) for o in operands],
        assembly,
        constraints,
        has_side_effects=effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if result is None:
        return None
    if isinstance(result, tuple):
        return tuple(
            d(llvm.extractvalue(d.mlir_type, value, [i], loc=loc, ip=ip))
            for i, d in enumerate(result)
        )
    return result(value)


def asm(result=None, *, pure=False):
    """`f(*args) -> (code, constraints, operands)` as one inline-PTX op. "r"
    operands are 32-bit (shared addresses, ints), "l" 64-bit (global addresses)."""

    def wrap(fn):
        @dsl_user_op
        @wraps(fn)
        def op(*args, loc=None, ip=None, **kwargs):
            code, constraints, operands = fn(*args, **kwargs)
            kinds = [c for c in constraints.split(",") if c[:1] not in ("=", "~", "")]
            values = []
            for kind, v in zip(kinds, operands):
                if kind == "r" and not isinstance(v, (Float32, Uint32)):
                    v = Int32(v)
                elif kind == "l":
                    v = Int64(v)
                values.append(v)
            return _ptx(code, constraints, values, result, not pure, loc=loc, ip=ip)

        return op

    return wrap


# global memory
@asm(Int32)
def ld_s32(addr):
    return "ld.global.b32 $0,[$1];", "=r,l,~{memory}", (addr,)


@asm(Float32)
def ld_f32(addr):
    return "ld.global.f32 $0,[$1];", "=f,l,~{memory}", (addr,)


@asm()
def st_u32(addr, v):
    return "st.global.b32 [$0],$1;", "l,r,~{memory}", (addr, Uint32(v))


@asm()
def st_f32(addr, v):
    return "st.global.f32 [$0],$1;", "l,f,~{memory}", (addr, v)


@asm()
def st_v4(addr, a, b, c, d):
    return (
        "st.global.v4.b32 [$0],{$1,$2,$3,$4};",
        "l,r,r,r,r,~{memory}",
        (addr, a, b, c, d),
    )


@asm()
def st_u64(addr, v):
    return "st.global.b64 [$0],$1;", "l,l,~{memory}", (addr, v)


@asm(Int64)
def clock64():
    return "mov.u64 $0, %clock64;", "=l", ()


@asm(Int64)
def globaltimer():
    return "mov.u64 $0, %globaltimer;", "=l", ()


# shared memory
@asm(Uint32)
def lds_u32(addr):
    return "ld.shared.b32 $0,[$1];", "=r,r,~{memory}", (addr,)


@asm(Float32)
def lds_f32(addr):
    return "ld.shared.f32 $0,[$1];", "=f,r,~{memory}", (addr,)


@asm(Int32)
def lds_s32(addr):
    return "ld.shared.b32 $0,[$1];", "=r,r,~{memory}", (addr,)


@asm((Uint32, Uint32, Uint32, Uint32))
def lds_v4(addr):
    return "ld.shared.v4.b32 {$0,$1,$2,$3},[$4];", "=r,=r,=r,=r,r,~{memory}", (addr,)


@asm((Float32, Float32))
def lds_v2f(addr):
    return "ld.shared.v2.f32 {$0,$1},[$2];", "=f,=f,r,~{memory}", (addr,)


@asm()
def sts_v2f(addr, a, b):
    return "st.shared.v2.f32 [$0],{$1,$2};", "r,f,f,~{memory}", (addr, a, b)


@asm()
def sts_u32(addr, v):
    return "st.shared.b32 [$0],$1;", "r,r,~{memory}", (addr, Uint32(v))


@asm()
def sts_f32(addr, v):
    return "st.shared.f32 [$0],$1;", "r,f,~{memory}", (addr, v)


@asm()
def sts_s32(addr, v):
    return "st.shared.b32 [$0],$1;", "r,r,~{memory}", (addr, Int32(v))


@asm()
def sts_v4(addr, a, b, c, d):
    return (
        "st.shared.v4.b32 [$0],{$1,$2,$3,$4};",
        "r,r,r,r,r,~{memory}",
        (addr, a, b, c, d),
    )


# packing
@asm((Float32, Float32), pure=True)
def unpack_bf16x2(word):
    return "shl.b32 $0,$2,16; and.b32 $1,$2,0xffff0000;", "=f,=f,r", (Uint32(word),)


@asm((Float32, Float32), pure=True)
def unpack_f16x2(word):
    code = "{ .reg .f16 l,h; mov.b32 {l,h},$2; cvt.f32.f16 $0,l; cvt.f32.f16 $1,h; }"
    return code, "=f,=f,r", (Uint32(word),)


@asm(Uint32, pure=True)
def pack_bf16x2(lo, hi):
    return "cvt.rn.bf16x2.f32 $0,$2,$1;", "=r,f,f", (lo, hi)


@asm(Uint32, pure=True)
def pack_f16x2(lo, hi):
    return "cvt.rn.f16x2.f32 $0,$2,$1;", "=r,f,f", (lo, hi)


@asm(Uint32, pure=True)
def mul_bf16x2(a, b):
    """Lane-wise bf16 products of two bf16x2 words, each rounded once to bf16:
    the same value as an fp32 product rounded to bf16 (the exact product of two
    bf16 values fits in fp32), in one packed instruction."""
    return "mul.rn.bf16x2 $0,$1,$2;", "=r,r,r", (Uint32(a), Uint32(b))


def prmt(a, b, sel):
    """prmt.b32 with a constant selector."""

    @asm(Uint32, pure=True)
    def _prmt(x, y):
        return f"prmt.b32 $0,$1,$2,{sel:#x};", "=r,r,r", (Uint32(x), Uint32(y))

    return _prmt(a, b)


# the stock kernels' Triton math (see Kimi K3's cutedsl/kda/kernel.py)
@asm(Float32, pure=True)
def triton_exp(x):
    code = "{ .reg .f32 t; mul.f32 t,$1,0f3FB8AA3B; ex2.approx.ftz.f32 $0,t; }"
    return code, "=f,f", (x,)


@asm(Float32, pure=True)
def div_full(a, b):
    """A / b as div.full.f32 computes it for b > 0."""
    code = "{ .reg .f32 a,b,r; .reg .pred big; mov.f32 a,$1; mov.f32 b,$2; "
    code += "setp.gt.f32 big,b,0f7E800000; @big mul.f32 a,a,0f3E800000; "
    code += "@big mul.f32 b,b,0f3E800000; rcp.approx.ftz.f32 r,b; mul.f32 $0,a,r; }"
    return code, "=f,f,f", (a, b)


@asm(Float32, pure=True)
def rsqrt_approx(x):
    return "rsqrt.approx.ftz.f32 $0,$1;", "=f,f", (x,)


# ln(x) as libdevice's logf computes it with flush-to-zero: the instructions
# Triton inlines for tl.log, so softplus takes the same logarithm as the
# stock verify kernel's.
_LOGF = (
    "{ .reg .b32 a,t,e,k,m,f,p,r; .reg .pred sm,fin,zr; "
    "mov.b32 a,$1; "
    "setp.lt.f32 sm,a,0f00800000; "
    "mul.f32 t,a,0f4B000000; "
    "selp.b32 a,t,a,sm; "
    "selp.f32 e,0fC1B80000,0f00000000,sm; "
    "add.s32 k,a,-1059760811; "
    "and.b32 k,k,-8388608; "
    "sub.s32 m,a,k; "
    "cvt.rn.f32.s32 f,k; "
    "fma.rn.ftz.f32 e,f,0f34000000,e; "
    "add.f32 m,m,0fBF800000; "
    "fma.rn.ftz.f32 p,0fBE055027,m,0f3E1039F6; "
    "fma.rn.ftz.f32 p,p,m,0fBDF8CDCC; "
    "fma.rn.ftz.f32 p,p,m,0f3E0F2955; "
    "fma.rn.ftz.f32 p,p,m,0fBE2AD8B9; "
    "fma.rn.ftz.f32 p,p,m,0f3E4CED0B; "
    "fma.rn.ftz.f32 p,p,m,0fBE7FFF22; "
    "fma.rn.ftz.f32 p,p,m,0f3EAAAA78; "
    "fma.rn.ftz.f32 p,p,m,0fBF000000; "
    "mul.f32 t,m,p; "
    "fma.rn.ftz.f32 t,t,m,m; "
    "fma.rn.ftz.f32 r,e,0f3F317218,t; "
    "setp.lt.u32 fin,a,2139095040; "
    "@!fin fma.rn.ftz.f32 r,a,0f7F800000,0f7F800000; "
    "setp.eq.f32 zr,a,0f00000000; "
    "selp.f32 r,0fFF800000,r,zr; "
    "mov.b32 $0,r; }"
)


@asm(Float32, pure=True)
def log_f32(x):
    return _LOGF, "=f,f", (x,)


@asm(Float32, pure=True)
def selp_f32(cond, a, b):
    code = "{ .reg .pred p; setp.ne.s32 p,$3,0; selp.f32 $0,$1,$2,p; }"
    return code, "=f,f,f,r", (a, b, Int32(cond))


@asm((Uint32, Uint32, Uint32, Uint32))
def ldg_v4(addr):
    code = "ld.global.nc.v4.u32 {$0,$1,$2,$3},[$4];"
    return code, "=r,=r,=r,=r,l,~{memory}", (addr,)


@asm()
def st_u16(addr, v):
    code = "{ .reg .b16 t; cvt.u16.u32 t,$1; st.global.b16 [$0],t; }"
    return code, "l,r,~{memory}", (addr, Uint32(v))


@asm(Float32, pure=True)
def div_rn(a, b):
    return "div.rn.f32 $0,$1,$2;", "=f,f,f", (a, b)


@asm(Float32, pure=True)
def pow2_ceil(x):
    """The smallest power of two >= x (x a positive normal fp32)."""
    code = "{ .reg .b32 b, m, e; .reg .pred p; mov.b32 b,$1; and.b32 m,b,0x7fffff; "
    code += "shr.u32 e,b,23; setp.ne.u32 p,m,0; @p add.u32 e,e,1; shl.b32 b,e,23; mov.b32 $0,b; }"
    return code, "=f,f", (x,)


@asm(Uint32, pure=True)
def e4m3x2(lo, hi):
    """Two fp32 values as e4m3 codes (round to nearest even, saturating): `lo`
    in bits 0-7, `hi` in bits 8-15."""
    code = "{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t,$2,$1; cvt.u32.u16 $0,t; }"
    return code, "=r,f,f", (lo, hi)


@asm(Float32, pure=True)
def fmax_f32(a, b):
    return "max.f32 $0,$1,$2;", "=f,f,f", (a, b)


@asm(Float32, pure=True)
def fmin_f32(a, b):
    return "min.f32 $0,$1,$2;", "=f,f,f", (a, b)


@asm(Float32, pure=True)
def fabs_f32(a):
    return "abs.f32 $0,$1;", "=f,f", (a,)


@asm(Uint32, pure=True)
def selp_u32(cond, a, b):
    code = "{ .reg .pred p; setp.ne.s32 p,$3,0; selp.b32 $0,$1,$2,p; }"
    return code, "=r,r,r,r", (Uint32(a), Uint32(b), Int32(cond))


# tensor cores
@asm((Float32, Float32, Float32, Float32), pure=True)
def mma_f16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    code = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    code += "{$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};"
    return (
        code,
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        (a0, a1, a2, a3, b0, b1, c0, c1, c2, c3),
    )


@asm((Uint32, Uint32, Uint32, Uint32))
def ldsm_x4(addr):
    code = "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0,$1,$2,$3},[$4];"
    return code, "=r,=r,=r,=r,r,~{memory}", (addr,)


@asm((Uint32, Uint32, Uint32, Uint32))
def ldsm_x4_t(addr):
    code = "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0,$1,$2,$3},[$4];"
    return code, "=r,=r,=r,=r,r,~{memory}", (addr,)


@asm()
def stsm_x4(addr, r0, r1, r2, r3):
    code = "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0],{$1,$2,$3,$4};"
    return (
        code,
        "r,r,r,r,r,~{memory}",
        (addr, Uint32(r0), Uint32(r1), Uint32(r2), Uint32(r3)),
    )


# barriers, bulk copies, TMA
@asm()
def bar_sync(bar_id, count):
    return f"bar.sync {bar_id},{count};", "~{memory}", ()


@asm()
def bar_arrive(bar_id, count):
    return f"bar.arrive {bar_id},{count};", "~{memory}", ()


@asm()
def fence_async_shared():
    return "fence.proxy.async.shared::cta;", "~{memory}", ()


@asm()
def acquire_tensormap(addr):
    code = "fence.proxy.tensormap::generic.acquire.gpu [$0],128;"
    return code, "l,~{memory}", (addr,)


@asm()
def mbar_init(bar, count):
    return (
        "mbarrier.init.shared::cta.b64 [$0],$1;",
        "r,r,~{memory}",
        (bar, Int32(count)),
    )


@asm()
def mbar_fence_init():
    return "fence.mbarrier_init.release.cluster;", "~{memory}", ()


@asm()
def mbar_arrive(bar):
    code = "{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st,[$0]; }"
    return code, "r,~{memory}", (bar,)


@asm()
def mbar_arrive_tx(bar, nbytes):
    code = "{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st,[$0],$1; }"
    return code, "r,r,~{memory}", (bar, Int32(nbytes))


@asm(Int32)
def mbar_try_wait(bar, parity):
    code = "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[$1],$2; "
    code += "selp.u32 $0,1,0,p; }"
    return code, "=r,r,r,~{memory}", (bar, Int32(parity))


@asm()
def trap():
    return "trap;", "~{memory}", ()


@asm(Int32)
def ld_acquire_s32(addr):
    return "ld.acquire.gpu.global.b32 $0,[$1];", "=r,l,~{memory}", (addr,)


@asm()
def st_release_u32(addr, v):
    return "st.release.gpu.global.b32 [$0],$1;", "l,r,~{memory}", (addr, Uint32(v))


@cute.jit
def flag_wait(addr):
    """Wait until the global flag at `addr` is nonzero (acquire); traps after
    ~2^30 probes instead of hanging."""
    v = ld_acquire_s32(addr)
    spins = Int32(0)
    while v == 0:
        v = ld_acquire_s32(addr)
        spins = spins + 1
        if spins > (1 << 30):
            trap()


@cute.jit
def mbar_wait(bar, parity):
    """Wait for the phase of parity `parity`; a wait of ~2^30 probes (seconds,
    far past any legal wait) traps instead of hanging."""
    done = mbar_try_wait(bar, parity)
    spins = Int32(0)
    while done == 0:
        done = mbar_try_wait(bar, parity)
        spins = spins + 1
        if spins > (1 << 30):
            trap()


@asm()
def bulk_g2s(dst, src, nbytes, bar):
    code = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0],[$1],$2,[$3];"
    return code, "r,l,r,r,~{memory}", (dst, src, Int32(nbytes), bar)


@asm()
def tma_load_3d(dst, tmap, bar, c0, c1, c2):
    code = "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
    code += "[$0],[$1,{$3,$4,$5}],[$2];"
    return (
        code,
        "r,l,r,r,r,r,~{memory}",
        (dst, tmap, bar, Int32(c0), Int32(c1), Int32(c2)),
    )


@asm()
def tma_store_3d(tmap, src, c0, c1, c2):
    code = "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [$0,{$2,$3,$4}],[$1];"
    return code, "l,r,r,r,r,~{memory}", (tmap, src, Int32(c0), Int32(c1), Int32(c2))


@asm()
def bulk_commit():
    return "cp.async.bulk.commit_group;", "~{memory}", ()


@asm()
def bulk_wait_read():
    return "cp.async.bulk.wait_group.read 0;", "~{memory}", ()


@asm()
def bulk_wait_all():
    return "cp.async.bulk.wait_group 0;", "~{memory}", ()


@dsl_user_op
def smem_base(ptr, *, loc=None, ip=None):
    return Int32(ptr.toint(loc=loc, ip=ip))


def h0_addr(base, row, col, box_bytes=BOX_BYTES):
    """Byte address of checkpoint element (row, col) of a stage's two TMA tiles
    (row = 128 * value head (0, 1) + V index, col = K index), 128-byte swizzle.
    vsplit: one value head (row = V index), tiles of `BOXV_BYTES`."""
    box = col // 64
    chunk = (col % 64) // 8
    return (
        base + box * box_bytes + row * 128 + ((chunk ^ (row % 8)) * 16) + (col % 8) * 2
    )


# --------------------------------------------------------------------------- kernel


class GdnVerifyCute:
    """One compiled kernel for `T` verified tokens per request, ring length `R`
    and logical window `B`."""

    def __init__(
        self,
        T,
        R,
        B,
        prof=False,
        ba_in=False,
        qout=0,
        conv_silu=True,
        two_cta=False,
        vsplit=False,
    ):
        assert 1 <= T <= 8 and B + T <= R and B <= 16 and qout in (0, 1, 2)
        assert not (two_cta and vsplit)
        self.two_cta = two_cta
        # P: checkpoint slots; threads per CTA; two_cta launches two CTAs per SM
        self.P = 1 if two_cta else 2
        self.threads = CONSUMERS if two_cta else THREADS
        self.launch_kw = (
            {
                "max_number_threads": (CONSUMERS, 1, 1),
                "min_blocks_per_mp": 2,
                "preferred_smem_carveout": 100,
            }
            if two_cta
            else {}
        )
        self.T, self.R, self.B, self.prof = T, R, B, prof
        self.ba_in, self.qout, self.conv_silu = ba_in, qout, conv_silu
        # vsplit: item = (request, value head), so twice the items, each with
        # one value head's checkpoint (see `gdn_item`)
        self.vsplit = vsplit
        self.h0_bytes, self.cw_bytes = _h0_cw_bytes(vsplit)
        self.box_bytes = BOXV_BYTES if vsplit else BOX_BYTES
        self.heads = HV if vsplit else H  # items per request
        # ba_in reduce-scatter: 4 T values padded to a power of two NV; after
        # it, lane L holds value L >> SHIFT
        self.NV = 4
        while self.NV < 4 * T:
            self.NV *= 2
        self.SHIFT = {4: 3, 8: 2, 16: 1, 32: 0}[self.NV]
        if two_cta:
            lay = two_cta_shared_layout(T, R, ba_in, qout)
            self.st_off, self.st_bytes, self.off, self.smem_bytes = lay
        else:
            self.st_off, self.st_bytes, self.off, self.smem_bytes = shared_layout(
                T, R, ba_in, qout, vsplit
            )
        self.NS = self.off["ns"]
        self.st_sizes, self.sizes = layout_sizes(T, R, ba_in, qout, vsplit)

    @cute.jit
    def __call__(
        self,
        qkvz: Int64, ba: Int64, conv_w: Int64, conv_state: Int64, nacc: Int64,
        a_log: Int64, dt_bias: Int64, norm_w: Int64, tmap: Int64,
        d_ring: Int64, k_ring: Int64, g_ring: Int64, trk: Int64, slots: Int64,
        cu: Int64, out: Int64, prof_buf: Int64, hid: Int64, w_ba: Int64, out_q: Int64, out_s: Int64,
        flags: Int64,
        s_x: Int64, s_ba: Int64, s_out: Int64, s_cs: Int64, s_d: Int64, s_k: Int64,
        s_g: Int64, s_trk: Int64, s_slot: Int64, s_hid: Int64, s_q: Int64, s_sm: Int64,
        n_req: Int32, grid: Int32, scale: Float32, eps: Float32,
        stream: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(
            qkvz,
            ba,
            conv_w,
            conv_state,
            nacc,
            a_log,
            dt_bias,
            norm_w,
            tmap,
            d_ring,
            k_ring,
            g_ring,
            trk,
            slots,
            cu,
            out,
            prof_buf,
            hid,
            w_ba,
            out_q,
            out_s,
            flags,
            s_x,
            s_ba,
            s_out,
            s_cs,
            s_d,
            s_k,
            s_g,
            s_trk,
            s_slot,
            s_hid,
            s_q,
            s_sm,
            n_req,
            grid,
            scale,
            eps,
        ).launch(  # fmt: skip
            grid=(grid, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=True,
            **self.launch_kw,
        )

    @cute.kernel
    def kernel(
        self,
        qkvz: Int64, ba: Int64, conv_w: Int64, conv_state: Int64, nacc: Int64,
        a_log: Int64, dt_bias: Int64, norm_w: Int64, tmap: Int64,
        d_ring: Int64, k_ring: Int64, g_ring: Int64, trk: Int64, slots: Int64,
        cu: Int64, out: Int64, prof_buf: Int64, hid: Int64, w_ba: Int64, out_q: Int64, out_s: Int64,
        flags: Int64,
        s_x: Int64, s_ba: Int64, s_out: Int64, s_cs: Int64, s_d: Int64, s_k: Int64,
        s_g: Int64, s_trk: Int64, s_slot: Int64, s_hid: Int64, s_q: Int64, s_sm: Int64,
        n_req: Int32, grid: Int32, scale: Float32, eps: Float32,
    ):  # fmt: skip
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        total = n_req * self.heads
        count = (total - cta + grid - 1) // grid

        smem = cutlass.utils.SmemAllocator()
        raw = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout(self.smem_bytes - 1024), byte_alignment=1024
        )
        base = smem_base(raw.iterator)
        bars = base + self.off["bars"]
        # small stage s: full[s] (filled by the producer), empty[s] (the item is
        # done); checkpoint slot c: fullh[c] (the two tiles landed), hfree[c]
        # (each consumer warp is done with its checkpoint rows).
        full0, empty0, fullh0, hfree0 = bars, bars + 24, bars + 48, bars + 64

        if tid == 0:
            for b_ in cutlass.range_constexpr(self.NS):
                mbar_init(full0 + 8 * b_, 1)
                mbar_init(empty0 + 8 * b_, 1)
            for b_ in cutlass.range_constexpr(2):
                mbar_init(fullh0 + 8 * b_, 1)
                mbar_init(hfree0 + 8 * b_, CONSUMERS // 32)
            if const_expr(self.two_cta):
                mbar_init(bars + RBAR, 1)
            mbar_fence_init()
        # q/k operand rows of tokens >= T stay zero for the whole kernel.
        qka = base + self.off["qka"]
        if const_expr(self.two_cta):
            # 272 16-byte chunks, 256 threads
            for rep_ in cutlass.range_constexpr(2):
                zi = tid + CONSUMERS * rep_
                if zi < 16 * 17:
                    sts_v4(qka + zi * 16, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        else:
            if tid < 16 * 17:
                sts_v4(qka + tid * 16, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        if const_expr(self.two_cta):
            # two_cta: item i's trackers and offsets into table row i (count <= MTAB_ROWS)
            if tid < count:
                self.b_table(
                    tid, cta, grid, base + self.off["mtab"], cu, slots, nacc, trk,
                    g_ring, s_slot, s_trk, s_g,
                )  # fmt: skip
        gtab = base + self.off["gtab"]
        if tid < HV:
            sts_f32(gtab + tid * 4, -triton_exp(ld_f32(a_log + Int64(tid) * 4)))
            sts_f32(gtab + (HV + tid) * 4, ld_f32(dt_bias + Int64(tid) * 4))
        cute.arch.barrier()
        prow = prof_buf + Int64(cta) * (PROF_ROWS * PROF_W * 8)
        if const_expr(self.prof):
            if tid == 0:
                st_u64(prow, globaltimer())
                st_u64(prow + 8, clock64())
        # Triggers before the wait: dependents may start while this kernel's
        # predecessor still runs.
        cute.arch.griddepcontrol_launch_dependents()

        if const_expr(self.two_cta):
            # two_cta: warp IW issues item 0's loads; the ones the previous kernel in
            # the stream does not write go out before griddepcontrol.wait.
            warp_ = tid // 32
            lane_ = tid % 32
            if warp_ == IW:
                if count > 0:
                    if lane_ == 0:
                        acquire_tensormap(tmap)
                    m0 = base + self.off["mtab"]
                    self.b_front(
                        lane_, 1, m0, base + self.off["stages"], full0,
                        conv_state, qkvz, ba, s_cs, s_x, s_ba,
                    )  # fmt: skip
                    self.b_ring(
                        lane_, m0, base + self.off["ring"], bars + RBAR,
                        d_ring, k_ring, g_ring, s_d, s_k, s_g,
                    )  # fmt: skip
                    self.b_h0(lane_, m0, base, fullh0, tmap)
            cute.arch.griddepcontrol_wait()
            if warp_ == IW:
                if count > 0:
                    self.b_front(
                        lane_, 2, base + self.off["mtab"], base + self.off["stages"],
                        full0, conv_state, qkvz, ba, s_cs, s_x, s_ba,
                    )  # fmt: skip
            self.consumer(
                tid, cta, grid, count, base, full0, fullh0, empty0, hfree0,
                conv_state, a_log, dt_bias, norm_w, tmap, d_ring, k_ring, g_ring,
                out, s_out, s_cs, s_d, s_k, s_g, scale, eps, prow,
                cu, hid, w_ba, out_q, out_s, s_hid, s_q, s_sm, flags,
                qkvz, ba, s_x, s_ba, conv_w,
            )  # fmt: skip
        else:
            if tid >= CONSUMERS:
                self.producer(
                    tid - CONSUMERS, cta, grid, count, base, full0, fullh0, empty0, hfree0,
                    qkvz, ba, conv_w, conv_state, nacc, tmap, d_ring, k_ring, g_ring,
                    trk, slots, cu, s_x, s_ba, s_cs, s_d, s_k, s_g, s_trk, s_slot, prow,
                )  # fmt: skip
            else:
                # Everything the consumers read from global memory or write comes
                # after the previous kernel in the stream.
                cute.arch.griddepcontrol_wait()
                self.consumer(
                    tid, cta, grid, count, base, full0, fullh0, empty0, hfree0,
                    conv_state, a_log, dt_bias, norm_w, tmap, d_ring, k_ring, g_ring,
                    out, s_out, s_cs, s_d, s_k, s_g, scale, eps, prow,
                    cu, hid, w_ba, out_q, out_s, s_hid, s_q, s_sm, flags,
                    qkvz, ba, s_x, s_ba, conv_w,
                )  # fmt: skip

    # ------------------------------------------------------------ producer
    @cute.jit
    def producer(
        self, lane, cta, grid, count, base, full0, fullh0, empty0, hfree0,
        qkvz, ba, conv_w, conv_state, nacc, tmap, d_ring, k_ring, g_ring,
        trk, slots, cu, s_x, s_ba, s_cs, s_d, s_k, s_g, s_trk, s_slot, prow,
    ):  # fmt: skip
        NS: cutlass.Constexpr = self.NS
        stages = base + self.off["stages"]
        cwp = base + self.off["cw"]
        if lane == 0:
            acquire_tensormap(tmap)
        # Two extra turns store the last two items' folded checkpoints.
        for j in cutlass.range(count + 2, unroll=1):
            ss = j % NS
            sh = j % 2
            stage = stages + ss * self.st_bytes
            hslot = base + sh * self.h0_bytes
            # Item j's trackers and offsets: loaded before the stage is free, so
            # their latency hides behind the waits.
            item = cta + j * grid
            r = item // self.heads
            h = item % H
            hv = item % HV  # vsplit: the item's value head
            hrow = 256 * h  # the checkpoint tiles' first row
            if const_expr(self.vsplit):
                h = hv // 2
                hrow = 128 * hv
            bos = Int32(0)
            n_tok = Int32(0)
            slot = Int32(NULL_SLOT)
            off = Int32(0)
            if j < count:
                bos = ld_s32(cu + Int64(r) * 4)
                n_tok = ld_s32(cu + Int64(r) * 4 + 4) - bos
                slot = ld_s32(slots + Int64(r) * s_slot * 4)
                off = ld_s32(nacc + Int64(r) * 4) - 1
            valid = Int32(0)
            start = Int32(0)
            nc = Int32(0)
            if slot != NULL_SLOT:
                if n_tok > 0:
                    valid = Int32(1)
                    start = ld_s32(trk + Int64(slot) * s_trk * 4)
                    nc = ld_s32(trk + Int64(slot) * s_trk * 4 + 4)
            if j < 2:
                # The first two items: every stage is free. Ahead of
                # griddepcontrol.wait, only what was written before this step's
                # graph launched (conv weights and window, rings, checkpoint,
                # tracking and slots): this layer's state and the runner's
                # metadata, the small loads first. The projection rows come
                # after the wait. See the package README, "PDL ordering".
                if j < count:
                    self.produce_old(
                        lane, j, stage, full0 + 8 * ss, cwp,
                        valid, h, slot, bos, n_tok, off, start, nc,
                        conv_w, conv_state, d_ring, k_ring, g_ring,
                        s_cs, s_d, s_k, s_g, prow, hv,
                    )  # fmt: skip
                    self.load_h0(lane, hslot, fullh0 + 8 * sh, valid, hrow, slot, tmap)
                if j == 1:
                    cute.arch.griddepcontrol_wait()
                    self.produce_new(lane, stages, full0, qkvz, ba, s_x, s_ba)
                    if count > 1:
                        self.produce_new(
                            lane, stages + self.st_bytes, full0 + 8, qkvz, ba, s_x, s_ba
                        )
            if j >= 2:
                if const_expr(NS == 3):
                    # A small stage frees (end of item j - 3) before a checkpoint
                    # slot does (item j - 2's checkpoint product).
                    if j < count:
                        if j >= 3:
                            mbar_wait(empty0 + 8 * ss, ((j // 3) + 1) % 2)
                        self.produce_old(
                            lane, j, stage, full0 + 8 * ss, cwp,
                            valid, h, slot, bos, n_tok, off, start, nc,
                            conv_w, conv_state, d_ring, k_ring, g_ring,
                            s_cs, s_d, s_k, s_g, prow, hv,
                        )  # fmt: skip
                        self.produce_new(
                            lane, stage, full0 + 8 * ss, qkvz, ba, s_x, s_ba
                        )
                    self.h0_turn(
                        lane, j, count, sh, hslot, stages + ((j - 2) % NS) * self.st_bytes,
                        fullh0, hfree0, valid, hrow, slot, tmap,
                    )  # fmt: skip
                else:
                    # The checkpoint slot frees (item j - 2's checkpoint product)
                    # before the small stage (end of item j - 2); item j - 2's
                    # metadata in the stage is read before it is overwritten.
                    self.h0_turn(
                        lane, j, count, sh, hslot, stages + ((j - 2) % NS) * self.st_bytes,
                        fullh0, hfree0, valid, hrow, slot, tmap,
                    )  # fmt: skip
                    if j < count:
                        mbar_wait(empty0 + 8 * ss, ((j // NS) + 1) % 2)
                        self.produce_old(
                            lane, j, stage, full0 + 8 * ss, cwp,
                            valid, h, slot, bos, n_tok, off, start, nc,
                            conv_w, conv_state, d_ring, k_ring, g_ring,
                            s_cs, s_d, s_k, s_g, prow, hv,
                        )  # fmt: skip
                        self.produce_new(
                            lane, stage, full0 + 8 * ss, qkvz, ba, s_x, s_ba
                        )
        if lane == 0:
            bulk_wait_all()

    @cute.jit
    def h0_turn(
        self, lane, j, count, sh, hslot, pstage, fullh0, hfree0, valid, hrow, slot, tmap
    ):
        """Checkpoint slot `sh` for item j: wait until item j - 2 released it, store
        item j - 2's folded checkpoint if it flushed (its metadata is in `pstage`),
        then load item j's tiles."""
        B: cutlass.Constexpr = self.B
        so = self.st_off
        mbar_wait(hfree0 + 8 * sh, ((j // 2) + 1) % 2)
        if lane == 0:
            pm = pstage + so["meta"]
            if lds_s32(pm + 0) != 0:
                if lds_s32(pm + 28) + lds_s32(pm + 16) > B:
                    prw = 256 * lds_s32(pm + 4)
                    if const_expr(self.vsplit):
                        prw = 128 * lds_s32(pm + 36)
                    pslot = lds_s32(pm + 8)
                    tma_store_3d(tmap, hslot, 0, prw, pslot)
                    tma_store_3d(tmap, hslot + self.box_bytes, 64, prw, pslot)
                    bulk_commit()
        cute.arch.sync_warp()
        if j < count:
            self.load_h0(lane, hslot, fullh0 + 8 * sh, valid, hrow, slot, tmap)

    @cute.jit
    def load_h0(self, lane, hslot, fullh, valid, hrow, slot, tmap):
        """The item's two checkpoint tiles (rows `hrow` ..) into `hslot` on its
        `fullh` barrier."""
        if lane == 0:
            hbytes = Int32(0)
            if valid != 0:
                hbytes = Int32(self.h0_bytes)
            mbar_arrive_tx(fullh, hbytes)
            if valid != 0:
                bulk_wait_read()  # a pending store has read the old tiles out
                tma_load_3d(hslot, tmap, fullh, 0, hrow, slot)
                tma_load_3d(hslot + self.box_bytes, tmap, fullh, 64, hrow, slot)
        cute.arch.sync_warp()

    @cute.jit
    def produce_old(
        self, lane, j, stage, full, cwp,
        valid, h, slot, bos, n_tok, off, start, nc,
        conv_w, conv_state, d_ring, k_ring, g_ring,
        s_cs, s_d, s_k, s_g, prow, hv,
    ):  # fmt: skip
        """Item j's metadata and the small loads the previous kernel in the stream
        does not write, into `stage` on its `full` barrier: the conv window, the
        committed ring rows and the G rings, and with the CTA's first item its key
        head's conv weights (into `cwp`, kept for the whole kernel). The barrier
        expects the projection rows too (`produce_new`); the checkpoint tiles go
        on `fullh`. vsplit: one value head's rows (`hv`)."""
        R: cutlass.Constexpr = self.R
        VS: cutlass.Constexpr = self.vsplit
        NVH: cutlass.Constexpr = 1 if VS else 2  # value heads per item
        so = self.st_off
        nbytes = Int32(0)
        gdl = Int32(0)  # G-row copy: bytes from its 16-byte aligned start
        hv0 = 2 * h  # the item's first value head
        if const_expr(VS):
            hv0 = hv
        if valid != 0:
            if const_expr(VS or R % 2 == 1):
                gdl = Int32((g_ring + (Int64(slot) * s_g + Int64(hv0 * R)) * 4) % 16)
                gbytes = (gdl + (NVH * R * 4 + 15)) // 16 * 16
                nbytes = (
                    nc * ((NVH + 1) * 256)
                    + gbytes
                    + n_tok * (512 + NVH * 512 + (0 if self.ba_in else 128))
                    + 3 * (512 + NVH * 256)
                )
            else:
                nbytes = (
                    nc * (3 * 256)
                    + 2 * R * 4
                    + n_tok * (1536 + (0 if self.ba_in else 128))
                    + 3 * 1024
                )
        if j == 0:
            nbytes = nbytes + self.cw_bytes
        if const_expr(self.prof):
            if lane == 0:
                if j < PROF_ROWS - 1:
                    st_u64(prow + Int64((1 + j) * PROF_W + 8) * 8, clock64())
        if lane == 0:
            meta = stage + so["meta"]
            sts_s32(meta + 0, valid)
            sts_s32(meta + 4, h)
            sts_s32(meta + 8, slot)
            sts_s32(meta + 12, bos)
            sts_s32(meta + 16, n_tok)
            sts_s32(meta + 20, off)
            sts_s32(meta + 24, start)
            sts_s32(meta + 28, nc)
            sts_s32(meta + 32, gdl)
            if const_expr(VS):
                sts_s32(meta + 36, hv)
            mbar_arrive_tx(full, nbytes)
        cute.arch.sync_warp()
        if valid != 0:
            slot64 = Int64(slot)
            if lane >= 1:
                if lane <= 16:
                    jj = lane - 1
                    if jj < nc:
                        row = (start + jj) % R
                        for e in cutlass.range_constexpr(NVH):
                            src = (
                                d_ring
                                + (slot64 * s_d + Int64(((hv0 + e) * R + row) * V)) * 2
                            )
                            bulk_g2s(
                                stage + so["dh"] + (e * 16 + jj) * ROW_PITCH,
                                src,
                                256,
                                full,
                            )
                        src = k_ring + (slot64 * s_k + Int64((h * R + row) * K)) * 2
                        bulk_g2s(stage + so["kh"] + jj * ROW_PITCH, src, 256, full)
            if lane == 17:
                src = g_ring + (slot64 * s_g + Int64(hv0 * R)) * 4
                if const_expr(VS or R % 2 == 1):
                    bulk_g2s(
                        stage + so["gh"],
                        src - Int64(gdl),
                        (gdl + (NVH * R * 4 + 15)) // 16 * 16,
                        full,
                    )
                else:
                    bulk_g2s(stage + so["gh"], src, 2 * R * 4, full)
            if lane >= 29:
                i = lane - 29
                rowp = conv_state + (slot64 * s_cs + Int64((off + i) * CONV_DIM)) * 2
                cs = stage + so["cs"] + i * (CS_PITCH_V if VS else CS_PITCH)
                bulk_g2s(cs, rowp + Int64(h * K * 2), 256, full)
                bulk_g2s(cs + 256, rowp + Int64((H * K + h * K) * 2), 256, full)
                bulk_g2s(
                    cs + 512, rowp + Int64((2 * H * K + hv0 * V) * 2), NVH * 256, full
                )
        if j == 0:
            if lane == 17:
                hw0 = 2 * h
                if const_expr(VS):
                    hw0 = hv
                bulk_g2s(cwp, conv_w + Int64(h * K * 4 * 2), K * 8, full)
                bulk_g2s(
                    cwp + K * 8, conv_w + Int64((H * K + h * K) * 4 * 2), K * 8, full
                )
                bulk_g2s(
                    cwp + 2 * K * 8,
                    conv_w + Int64((2 * H * K + hw0 * V) * 4 * 2),
                    NVH * V * 8,
                    full,
                )

    @cute.jit
    def produce_new(self, lane, stage, full, qkvz, ba, s_x, s_ba):
        """The projection rows (q, k, v, z and b, a per token) of the item in
        `stage`, which the previous kernel in the stream writes: issued after
        griddepcontrol.wait, on the `full` barrier `produce_old` armed."""
        so = self.st_off
        meta = stage + so["meta"]
        valid = lds_s32(meta + 0)
        h = lds_s32(meta + 4)
        bos = lds_s32(meta + 12)
        n_tok = lds_s32(meta + 16)
        VS: cutlass.Constexpr = self.vsplit
        NVH: cutlass.Constexpr = 1 if VS else 2  # value heads per item
        if valid != 0:
            hv0 = 2 * h
            if const_expr(VS):
                hv0 = lds_s32(meta + 36)
            if lane >= 18:
                t = lane - 18
                if t < n_tok:
                    rowp = qkvz + (Int64(bos + t) * s_x) * 2
                    xs = stage + so["xs"] + t * (X_PITCH_V if VS else X_PITCH)
                    bulk_g2s(xs, rowp + Int64(h * K * 2), 256, full)
                    bulk_g2s(xs + 256, rowp + Int64((H * K + h * K) * 2), 256, full)
                    bulk_g2s(
                        xs + 512,
                        rowp + Int64((2 * H * K + hv0 * V) * 2),
                        NVH * 256,
                        full,
                    )
                    bulk_g2s(
                        xs + 512 + NVH * 256,
                        rowp + Int64((CONV_DIM + hv0 * V) * 2),
                        NVH * 256,
                        full,
                    )
                    if const_expr(not self.ba_in):
                        bulk_g2s(
                            stage + so["ba"] + t * 128,
                            ba + Int64(bos + t) * s_ba * 2,
                            128,
                            full,
                        )

    # ------------------------------------------------------------ consumers
    @cute.jit
    def consumer(
        self, tid, cta, grid, count, base, full0, fullh0, empty0, hfree0,
        conv_state, a_log, dt_bias, norm_w, tmap, d_ring, k_ring, g_ring,
        out, s_out, s_cs, s_d, s_k, s_g, scale, eps, prow,
        cu, hid, w_ba, out_q, out_s, s_hid, s_q, s_sm, flags,
        qkvz, ba, s_x, s_ba, conv_w,
    ):  # fmt: skip
        T: cutlass.Constexpr = self.T
        VS: cutlass.Constexpr = self.vsplit
        NTW: cutlass.Constexpr = 2 if VS else 4  # 8-column tiles per warp
        so = self.st_off
        sh = self.off
        warp = tid // 32
        lane = tid % 32
        g8 = lane // 4  # MMA row group = token
        q4 = lane % 4
        e = warp // 4  # value head of this warp (0, 1)
        c0 = 32 * (warp % 4)  # first V column of this warp
        if const_expr(VS):
            # every item of the CTA has value head cta % HV (the grid is a
            # multiple of HV): e is its parity; each warp owns 16 V columns
            e = (cta % HV) % 2
            c0 = 16 * warp
        qka = base + sh["qka"]
        vpost = base + sh["vpost"]
        sqk = base + sh["sqk"]
        coef = base + sh["coef"]
        tt = base + sh["tt"]
        gate = base + sh["gate"]
        gst = base + sh["gstart"]
        red = base + sh["red"]
        red2 = base + sh["red2"]
        gtab = base + sh["gtab"]
        xpose = base + sh["xpose"]
        bared = base + sh["bared"]
        red3 = base + sh["red3"]
        # ba_in: this thread's 8 columns (8 tid ..) of the CTA's key head's four
        # in_proj_ba rows b[2h], b[2h + 1], a[2h], a[2h + 1], for the whole kernel
        # (every item of the CTA has key head cta % H).
        wba = cute.make_rmem_tensor(16, Uint32)
        if const_expr(self.ba_in):
            hv0c = 2 * (cta % H)
            if const_expr(VS):
                hv0c = 2 * ((cta % HV) // 2)
            for r_ in cutlass.range_constexpr(4):
                wrow = hv0c + (r_ % 2) + HV * (r_ // 2)
                w4 = ldg_v4(w_ba + (Int64(wrow) * HIDDEN + Int64(8 * tid)) * 2)
                for i in cutlass.range_constexpr(4):
                    wba[4 * r_ + i] = w4[i]
        # this thread's 8 output columns are the same in every item
        nw = cute.make_rmem_tensor(8, Float32)
        for c in cutlass.range_constexpr(2 * NTW):
            nw[c] = ld_f32(norm_w + Int64(c0 + (c // 2) * 8 + 2 * q4 + c % 2) * 4)
        NS: cutlass.Constexpr = self.NS
        P: cutlass.Constexpr = self.P
        if const_expr(self.two_cta):
            cwp = self.cw_global(tid, cta, conv_w)
        else:
            cwp = base + sh["cw"]
        for j in cutlass.range(count, unroll=1):
            ss = j % NS
            hs = j % P
            stage = base + sh["stages"] + ss * self.st_bytes
            hslot = base + hs * self.h0_bytes
            if const_expr(self.two_cta):
                rst = base + sh["ring"]
                meta = base + sh["mtab"] + j * MROW
            else:
                rst = stage
                meta = stage + so["meta"]
            prec = Int64(0)
            prec7 = Int64(0)
            if const_expr(self.prof):
                if j < PROF_ROWS - 1:
                    if tid == 0:
                        prec = prow + Int64((1 + j) * PROF_W) * 8
                        st_u64(prec, clock64())
                    if tid == 7 * 32:
                        prec7 = prow + Int64((1 + j) * PROF_W) * 8
            hx = cute.make_rmem_tensor(4 * T, Uint32)
            if const_expr(self.ba_in):
                # The item's hidden rows (8 columns of each), from the previous
                # kernels' output: issued before the wait on `full`.
                r_it = (cta + j * grid) // self.heads
                bos_p = ld_s32(cu + Int64(r_it) * 4)
                ntok_p = ld_s32(cu + Int64(r_it) * 4 + 4) - bos_p
                for t in cutlass.range_constexpr(T):
                    for i in cutlass.range_constexpr(4):
                        hx[4 * t + i] = Uint32(0)
                    if t < ntok_p:
                        x4 = ldg_v4(
                            hid + (Int64(bos_p + t) * s_hid + Int64(8 * tid)) * 2
                        )
                        for i in cutlass.range_constexpr(4):
                            hx[4 * t + i] = x4[i]
            mbar_wait(full0 + 8 * ss, (j // NS) % 2)
            if const_expr(self.prof):
                if prec != 0:
                    st_u64(prec + 8, clock64())
            valid = lds_s32(meta + 0)
            h = lds_s32(meta + 4)
            slot = lds_s32(meta + 8)
            bos = lds_s32(meta + 12)
            n_tok = lds_s32(meta + 16)
            off = lds_s32(meta + 20)
            start = lds_s32(meta + 24)
            nc = lds_s32(meta + 28)
            fullh = fullh0 + 8 * hs
            hfree = hfree0 + 8 * hs
            if valid == 0:
                mbar_wait(fullh, (j // P) % 2)  # completes at once (no bytes)
                if lane == 0:
                    mbar_arrive(hfree)
                if const_expr(VS):
                    if n_tok > 0:  # a padding row: zero output (value head 2h + e)
                        hvz = 2 * h + e
                        for t in cutlass.range_constexpr(T):
                            if t < n_tok:
                                if tid < V:
                                    if tid % 2 == 0:
                                        if const_expr(self.qout != 0):
                                            st_u16(
                                                out_q
                                                + Int64(bos + t) * s_q
                                                + Int64(hvz * V + tid),
                                                Uint32(0),
                                            )
                                        else:
                                            st_u32(
                                                out
                                                + (
                                                    Int64(bos + t) * s_out
                                                    + Int64(hvz * V + tid)
                                                )
                                                * 2,
                                                Uint32(0),
                                            )
                                if const_expr(self.qout != 0):
                                    if tid == 0:
                                        ysz = div_rn(
                                            Float32(QUANT_EPS), Float32(FP8_MAX)
                                        )
                                        if const_expr(self.qout == 2):
                                            ysz = pow2_ceil(
                                                fmax_f32(ysz, Float32(QUANT_EPS))
                                            )
                                        st_f32(
                                            out_s
                                            + (Int64(hvz) * s_sm + Int64(bos + t)) * 4,
                                            ysz,
                                        )
                else:
                    if n_tok > 0:  # a padding row: zero output
                        for t in cutlass.range_constexpr(T):
                            if t < n_tok:
                                if const_expr(self.qout != 0):
                                    if tid % 2 == 0:
                                        st_u16(
                                            out_q
                                            + Int64(bos + t) * s_q
                                            + Int64(2 * h * V + tid),
                                            Uint32(0),
                                        )
                                    if tid < 2:
                                        ysz = div_rn(
                                            Float32(QUANT_EPS), Float32(FP8_MAX)
                                        )
                                        if const_expr(self.qout == 2):
                                            ysz = pow2_ceil(
                                                fmax_f32(ysz, Float32(QUANT_EPS))
                                            )
                                        st_f32(
                                            out_s
                                            + (
                                                Int64(2 * h + tid) * s_sm
                                                + Int64(bos + t)
                                            )
                                            * 4,
                                            ysz,
                                        )
                                else:
                                    addr = (
                                        out
                                        + (
                                            Int64(bos + t) * s_out
                                            + Int64(2 * h * V + tid)
                                        )
                                        * 2
                                    )
                                    if tid % 2 == 0:
                                        st_u32(addr, Uint32(0))
            else:
                if const_expr(VS):
                    # The pair's q / k conv-state channels: both items read the
                    # old window, the even item writes the new one. The odd item
                    # releases a flag once its window has landed; the even
                    # item's q / k writers (threads < 128) acquire it first.
                    fl = flags + Int64(bos * H + h) * 4
                    if e == 1:
                        if tid == 0:
                            st_release_u32(fl, 1)
                    else:
                        if tid < 128:
                            flag_wait(fl)
                if const_expr(self.ba_in):
                    self.ba_dots(warp, lane, hx, wba, bared)
                self.item(
                    tid, warp, lane, g8, q4, e, c0, stage, hslot, cwp, fullh, (j // P) % 2, hfree,
                    h, slot, bos, n_tok, off, start, nc,
                    qka, vpost, sqk, coef, tt, gate, gst, red, red2, gtab, xpose, nw,
                    conv_state, tmap, d_ring, k_ring, g_ring,
                    out, s_out, s_cs, s_d, s_k, s_g, scale, eps, prec, prec7,
                    bared, red3, out_q, out_s, s_q, s_sm,
                    rst, meta, j, count, base,
                )  # fmt: skip
            # phase 1a's zeroed history rows meet the next item's bulk copies
            fence_async_shared()
            bar_sync(1, CONSUMERS)
            if tid == 0:
                mbar_arrive(empty0 + 8 * ss)
                if const_expr(VS):
                    # vsplit: the even item consumed its pair's flag; every
                    # flag is zero again when the kernel ends
                    if valid != 0:
                        if e == 0:
                            st_u32(flags + Int64(bos * H + h) * 4, Uint32(0))
            if const_expr(self.two_cta):
                if warp == IW:
                    self.b_end(
                        lane, j, count, valid, base, fullh0, tmap,
                        conv_state, qkvz, ba, s_cs, s_x, s_ba,
                        d_ring, k_ring, g_ring, s_d, s_k, s_g,
                    )  # fmt: skip
            if const_expr(self.prof):
                if prec != 0:
                    st_u64(prec + 7 * 8, clock64())
                    st_u64(prec + 9 * 8, Int64(nc + 256 * n_tok + 65536 * valid))
        if const_expr(self.two_cta):
            if warp == IW:
                if lane == 0:
                    bulk_wait_all()  # the last folded checkpoint is out
        if const_expr(self.prof):
            if tid == 0:
                st_u64(prow + 16, globaltimer())
                st_u64(prow + 24, clock64())
                st_u64(prow + 32, Int64(count))

    # ------------------------------------------------------------ two_cta issue
    # two_cta: no producer warp. Warp IW of the 256 consumer threads issues the
    # loads from the item table, each after a consumer barrier past the last
    # read of the region it fills.
    @cute.jit
    def cw_global(self, tid, cta, conv_w):
        """two_cta: this thread's conv-weight words in global memory, offset so that the
        item's `cw + ch * 8` (ch = 2 tid, the shared-copy index) lands on them:
        channels [q | k | v_a v_b] of key head cta % H."""
        hk = cta % H
        ch = 2 * tid
        gch = 2 * H * K + 2 * hk * V + ch - 2 * K
        if tid < 128:
            gch = H * K + hk * K + ch - K
            if tid < 64:
                gch = hk * K + ch
        return conv_w + Int64(gch - ch) * 8

    @cute.jit
    def b_table(
        self, i, cta, grid, mtab, cu, slots, nacc, trk, g_ring, s_slot, s_trk, s_g
    ):
        """two_cta: item i's metadata into table row i, laid out as a stage's meta."""
        R: cutlass.Constexpr = self.R
        item = cta + i * grid
        r = item // H
        h = item % H
        bos = ld_s32(cu + Int64(r) * 4)
        n_tok = ld_s32(cu + Int64(r) * 4 + 4) - bos
        slot = ld_s32(slots + Int64(r) * s_slot * 4)
        off = ld_s32(nacc + Int64(r) * 4) - 1
        valid = Int32(0)
        start = Int32(0)
        nc = Int32(0)
        if slot != NULL_SLOT:
            if n_tok > 0:
                valid = Int32(1)
                start = ld_s32(trk + Int64(slot) * s_trk * 4)
                nc = ld_s32(trk + Int64(slot) * s_trk * 4 + 4)
        gdl = Int32(0)
        if const_expr(R % 2 == 1):
            gdl = Int32((g_ring + (Int64(slot) * s_g + Int64(2 * h * R)) * 4) % 16)
        meta = mtab + i * MROW
        sts_s32(meta + 0, valid)
        sts_s32(meta + 4, h)
        sts_s32(meta + 8, slot)
        sts_s32(meta + 12, bos)
        sts_s32(meta + 16, n_tok)
        sts_s32(meta + 20, off)
        sts_s32(meta + 24, start)
        sts_s32(meta + 28, nc)
        sts_s32(meta + 32, gdl)

    @cute.jit
    def b_front(
        self, lane, part: cutlass.Constexpr, meta, fst, fbar,
        conv_state, qkvz, ba, s_cs, s_x, s_ba,
    ):  # fmt: skip
        """two_cta: the item's small loads into the stage `fst` on `fbar`. part 0:
        all; 1: arm the barrier for all and issue the conv window (before
        griddepcontrol.wait); 2: the projection (and gate) rows only."""
        so = self.st_off
        valid = lds_s32(meta + 0)
        h = lds_s32(meta + 4)
        slot = lds_s32(meta + 8)
        bos = lds_s32(meta + 12)
        n_tok = lds_s32(meta + 16)
        off = lds_s32(meta + 20)
        hv0 = 2 * h
        if const_expr(part != 2):
            if lane == 0:
                nbytes = Int32(0)
                if valid != 0:
                    nbytes = n_tok * (1536 + (0 if self.ba_in else 128)) + 3 * 1024
                mbar_arrive_tx(fbar, nbytes)
            cute.arch.sync_warp()
            if valid != 0:
                if lane >= 29:
                    i = lane - 29
                    rowp = (
                        conv_state
                        + (Int64(slot) * s_cs + Int64((off + i) * CONV_DIM)) * 2
                    )
                    cs = fst + so["cs"] + i * CS_PITCH
                    bulk_g2s(cs, rowp + Int64(h * K * 2), 256, fbar)
                    bulk_g2s(cs + 256, rowp + Int64((H * K + h * K) * 2), 256, fbar)
                    bulk_g2s(
                        cs + 512, rowp + Int64((2 * H * K + hv0 * V) * 2), 512, fbar
                    )
        if const_expr(part != 1):
            if valid != 0:
                if lane >= 18:
                    t = lane - 18
                    if t < n_tok:
                        rowp = qkvz + (Int64(bos + t) * s_x) * 2
                        xs = fst + so["xs"] + t * X_PITCH
                        bulk_g2s(xs, rowp + Int64(h * K * 2), 256, fbar)
                        bulk_g2s(xs + 256, rowp + Int64((H * K + h * K) * 2), 256, fbar)
                        bulk_g2s(
                            xs + 512, rowp + Int64((2 * H * K + hv0 * V) * 2), 512, fbar
                        )
                        bulk_g2s(
                            xs + 1024, rowp + Int64((CONV_DIM + hv0 * V) * 2), 512, fbar
                        )
                        if const_expr(not self.ba_in):
                            bulk_g2s(
                                fst + so["ba"] + t * 128,
                                ba + Int64(bos + t) * s_ba * 2,
                                128,
                                fbar,
                            )

    @cute.jit
    def b_ring(self, lane, meta, rst, rbar, d_ring, k_ring, g_ring, s_d, s_k, s_g):
        """two_cta: the item's committed d / k ring rows and G rows into the ring
        buffer `rst` on `rbar`."""
        R: cutlass.Constexpr = self.R
        so = self.st_off
        valid = lds_s32(meta + 0)
        h = lds_s32(meta + 4)
        slot = lds_s32(meta + 8)
        start = lds_s32(meta + 24)
        nc = lds_s32(meta + 28)
        gdl = lds_s32(meta + 32)
        if lane == 0:
            nbytes = Int32(0)
            if valid != 0:
                if const_expr(R % 2 == 1):
                    nbytes = nc * (3 * 256) + (gdl + (2 * R * 4 + 15)) // 16 * 16
                else:
                    nbytes = nc * (3 * 256) + 2 * R * 4
            mbar_arrive_tx(rbar, nbytes)
        cute.arch.sync_warp()
        if valid != 0:
            slot64 = Int64(slot)
            hv0 = 2 * h
            if lane >= 1:
                if lane <= 16:
                    jj = lane - 1
                    if jj < nc:
                        row = (start + jj) % R
                        for e in cutlass.range_constexpr(2):
                            src = (
                                d_ring
                                + (slot64 * s_d + Int64(((hv0 + e) * R + row) * V)) * 2
                            )
                            bulk_g2s(
                                rst + so["dh"] + (e * 16 + jj) * ROW_PITCH,
                                src,
                                256,
                                rbar,
                            )
                        src = k_ring + (slot64 * s_k + Int64((h * R + row) * K)) * 2
                        bulk_g2s(rst + so["kh"] + jj * ROW_PITCH, src, 256, rbar)
            if lane == 17:
                src = g_ring + (slot64 * s_g + Int64(hv0 * R)) * 4
                if const_expr(R % 2 == 1):
                    bulk_g2s(
                        rst + so["gh"],
                        src - Int64(gdl),
                        (gdl + (2 * R * 4 + 15)) // 16 * 16,
                        rbar,
                    )
                else:
                    bulk_g2s(rst + so["gh"], src, 2 * R * 4, rbar)

    @cute.jit
    def b_h0(self, lane, meta, hslot, fullh, tmap):
        """two_cta: the item's checkpoint tiles into the slot (after any pending store
        has read it out)."""
        # load_h0 takes the tiles' first row: 256 x the item's key head
        self.load_h0(
            lane, hslot, fullh, lds_s32(meta + 0), 256 * lds_s32(meta + 4),
            lds_s32(meta + 8), tmap,
        )  # fmt: skip

    @cute.jit
    def b_store(self, lane, hslot, h, slot, tmap):
        """two_cta: TMA-store the item's folded checkpoint from the slot."""
        if lane == 0:
            tma_store_3d(tmap, hslot, 0, 256 * h, slot)
            tma_store_3d(tmap, hslot + BOX_BYTES, 64, 256 * h, slot)
            bulk_commit()
        cute.arch.sync_warp()

    @cute.jit
    def b_end(
        self, lane, j, count, valid, base, fullh0, tmap,
        conv_state, qkvz, ba, s_cs, s_x, s_ba, d_ring, k_ring, g_ring, s_d, s_k, s_g,
    ):  # fmt: skip
        """two_cta, warp IW after item j's last barrier: item j + 1's small loads,
        and after an invalid item (whose body does not run) also the ring rows and
        checkpoint tiles the body would have issued."""
        sh = self.off
        if j + 1 < count:
            nmeta = base + sh["mtab"] + (j + 1) * MROW
            self.b_front(
                lane, 0, nmeta, base + sh["stages"], base + sh["bars"],
                conv_state, qkvz, ba, s_cs, s_x, s_ba,
            )  # fmt: skip
            if valid == 0:
                self.b_ring(
                    lane, nmeta, base + sh["ring"], base + sh["bars"] + RBAR,
                    d_ring, k_ring, g_ring, s_d, s_k, s_g,
                )  # fmt: skip
                self.b_h0(lane, nmeta, base, fullh0, tmap)

    def item(self, *args):
        """Forwards to the device function `gdn_item_ex` (cfg = this kernel)."""
        return gdn_item_ex(self, *args)

    def ba_dots(self, *args):
        """Forwards to the device function `gdn_ba_dots` (cfg = this kernel)."""
        return gdn_ba_dots(self, *args)

    def s_products(self, *args):
        """Forwards to the device function `gdn_s_products` (cfg = this kernel)."""
        return gdn_s_products(self, *args)

    def flush_fold(self, *args):
        """Forwards to the device function `gdn_flush_fold` (cfg = this kernel)."""
        return gdn_flush_fold(self, *args)


# ---------------------------------------------------------- device functions
# The per-item work of the consumer warpgroups as module-level device functions,
# so that a persistent kernel can run GDN items next to other work. `cfg` is
# compile-time: any object with T, R, B, prof, ba_in, qout, NV, SHIFT and st_off
# (the stage layout of `stage_layout`), and optionally conv_silu (default True),
# store_out (`_store_out`) and vsplit (default False); a GdnVerifyCute instance
# is one. The caller owns the shared-memory regions it passes (sizes in
# `shared_layout`), named barriers 1 and 2 (2 only with ba_in) over the 256
# consumer threads, and the checkpoint-slot barriers fullh / hfree.
#
# vsplit: the item is value head 2h + e of a request. The caller passes that e
# (the same in every warp) and c0 = 16 * warp, the stage and scratch of
# `layout_sizes(..., vsplit=True)`, the head's checkpoint tiles (two tiles of
# 128 rows x 64 columns, 128-byte swizzle) and the stage rows of its v and z,
# and orders the pair: the even item's q/k conv-state stores (phase 1b, threads
# 0-127) after the odd item's window has landed.
#
# `gdn_item` runs an item whose ring rows and metadata are in its stage (the
# one-CTA form, vsplit included, and a persistent kernel that loads one item
# per stage). `gdn_item_ex` also takes where they are (rst, mrow) and the
# two_cta item table (jb, cnt, smb); two_cta calls it.


def _store_out(cfg, addr, word):
    """The store of one bf16 output word (two channels): `cfg.store_out(addr,
    word)` where the caller has one (e.g. a handoff another CTA polls), else a
    plain global store."""
    store = getattr(cfg, "store_out", None)
    if store is None:
        st_u32(addr, word)
    else:
        store(addr, word)


def _bcall(cfg, name, *args):
    """two_cta: `cfg.<name>(*args)`. A method call on `cfg` inside a dynamic `if`
    would make the DSL carry `cfg` through the region; a plain call does not."""
    return getattr(cfg, name)(*args)


@cute.jit
def gdn_item_ex(
    cfg: cutlass.Constexpr,
    tid, warp, lane, g8, q4, e, c0, stage, hslot, cwp, fullh, hpar, hfree,
    h, slot, bos, n_tok, off, start, nc,
    qka, vpost, sqk, coef, tt, gate, gst, red, red2, gtab, xpose, nw,
    conv_state, tmap, d_ring, k_ring, g_ring,
    out, s_out, s_cs, s_d, s_k, s_g, scale, eps, prec, prec7,
    bared, red3, out_q, out_s, s_q, s_sm,
    rst, mrow, jb, cnt, smb,
):  # fmt: skip
    T: cutlass.Constexpr = cfg.T
    R: cutlass.Constexpr = cfg.R
    B: cutlass.Constexpr = cfg.B
    # vsplit: the item is one value head (2h + e) of the request; its stage
    # and scratch arrays hold that head alone (index ei = 0), each warp owns
    # 16 of its 128 V columns (c0 = 16 warp)
    VS: cutlass.Constexpr = getattr(cfg, "vsplit", False)
    NVH: cutlass.Constexpr = 1 if VS else 2  # value heads per item
    NTW: cutlass.Constexpr = 2 if VS else 4  # 8-column tiles per warp
    WPH: cutlass.Constexpr = 8 if VS else 4  # warps per value head
    BOXB: cutlass.Constexpr = BOXV_BYTES if VS else BOX_BYTES
    XPI: cutlass.Constexpr = X_PITCH_V if VS else X_PITCH
    CSP: cutlass.Constexpr = CS_PITCH_V if VS else CS_PITCH
    VPP: cutlass.Constexpr = V_PITCH_V if VS else V_PITCH
    XPP: cutlass.Constexpr = XP_PITCH_V if VS else XP_PITCH
    ZOFF: cutlass.Constexpr = 512 + NVH * 256  # z in a token's projection row
    so = cfg.st_off
    h0 = hslot
    # the ring rows: in the stage (rst = stage) or, under two_cta, their own
    # buffer; mrow: the item's meta (the stage's, or the item table's row)
    two_cta: cutlass.Constexpr = getattr(cfg, "two_cta", False)
    dh = rst + so["dh"]
    kh = rst + so["kh"]
    gh = rst + so["gh"]
    if const_expr(VS or R % 2 == 1):
        gh = gh + lds_s32(mrow + 32)
    xs = stage + so["xs"]
    cs = stage + so["cs"]
    cw = cwp
    bab = stage + so["ba"]
    slot64 = Int64(slot)
    hv0 = 2 * h
    ei = e  # the value head's index in the stage / scratch arrays
    hvb = hv0  # the first value head of the item's v channels
    if const_expr(VS):
        ei = 0
        hvb = hv0 + e
    flush = Int32(0)
    if nc + n_tok > B:
        flush = Int32(1)

    # ---- 1a. zero the uncommitted d/k history rows (48 rows x 16 chunks;
    # vsplit 32)
    for rep in cutlass.range_constexpr(NVH + 1):
        idx = tid + CONSUMERS * rep
        rr = idx // 16  # 0..47: d head 0, d head 1, k
        jj = rr % 16
        if jj >= nc:
            if rr < 16 * NVH:
                sts_v4(
                    dh + rr * ROW_PITCH + (idx % 16) * 16,
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )
            else:
                sts_v4(
                    kh + jj * ROW_PITCH + (idx % 16) * 16,
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )

    # ---- 1b. conv + SiLU: thread owns channels 2 tid, 2 tid + 1 of [q | k | v_a v_b]
    # The two channels travel as bf16x2 words (channel 2 tid in the low half):
    # one packed multiply per tap, fp32 accumulation, one packed rounding.
    ch = 2 * tid
    if const_expr(two_cta):
        w_words = ldg_v4(cw + Int64(ch * 8))  # global (L1 after the first item)
    else:
        w_words = lds_v4(cw + ch * 8)  # 2 channels x 4 taps bf16
    wp = [prmt(w_words[0], w_words[2], 0x5410), prmt(w_words[0], w_words[2], 0x7632),
          prmt(w_words[1], w_words[3], 0x5410), prmt(w_words[1], w_words[3], 0x7632)]  # fmt: skip
    win = []
    for i in cutlass.range_constexpr(3):
        win.append(lds_u32(cs + i * CSP + ch * 2))
    x_words = []
    for t in cutlass.range_constexpr(T):
        word = Uint32(0)
        if t < n_tok:
            word = lds_u32(xs + t * XPI + ch * 2)
        x_words.append(word)
        win.append(word)
    conv_a = []
    conv_b = []
    y_words = []
    for t in cutlass.range_constexpr(T):
        acc_a = Float32(0)
        acc_b = Float32(0)
        for i in cutlass.range_constexpr(4):
            pa, pb = unpack_bf16x2(mul_bf16x2(win[t + i], wp[i]))
            acc_a = acc_a + pa
            acc_b = acc_b + pb
        if const_expr(getattr(cfg, "conv_silu", True)):
            yw = pack_bf16x2(div_full(acc_a, Float32(1) + triton_exp(-acc_a)),
                             div_full(acc_b, Float32(1) + triton_exp(-acc_b)))  # fmt: skip
        else:
            yw = pack_bf16x2(acc_a, acc_b)
        # padded tokens contribute nothing (the stock verify masks them to 0)
        yw = selp_u32(t < n_tok, yw, Uint32(0))
        ya, yb = unpack_bf16x2(yw)
        y_words.append(yw)
        conv_a.append(ya)
        conv_b.append(yb)
    # new conv state rows: [old[off + 1], old[off + 2], x_0 .. x_{n-1}]
    gch = Int32(0)
    if ch < K:
        gch = h * K + ch
    elif ch < 2 * K:
        gch = H * K + h * K + (ch - K)
    else:
        gch = 2 * H * K + hvb * V + (ch - 2 * K)
    cs_row = conv_state + (slot64 * s_cs + Int64(gch)) * 2
    if const_expr(VS):
        # 384 channels on threads 0-191 (the rest computed on padding, not
        # stored); the q / k channels are the even item's to write (after its
        # pair's odd item has read the old window: the caller orders that)
        wr_cs = Int32(0)
        if tid < 128:
            if e == 0:
                wr_cs = Int32(1)
        elif tid < 192:
            wr_cs = Int32(1)
        if wr_cs != 0:
            st_u32(cs_row, lds_u32(cs + 1 * CSP + ch * 2))
            st_u32(cs_row + CONV_DIM * 2, lds_u32(cs + 2 * CSP + ch * 2))
            for t in cutlass.range_constexpr(T):
                if t < n_tok:
                    st_u32(cs_row + Int64((2 + t) * CONV_DIM * 2), x_words[t])
        if tid >= 128:
            if tid < 192:
                for t in cutlass.range_constexpr(T):
                    sts_u32(vpost + t * VPP + (ch - 2 * K) * 2, y_words[t])
    else:
        st_u32(cs_row, lds_u32(cs + 1 * CS_PITCH + ch * 2))
        st_u32(cs_row + CONV_DIM * 2, lds_u32(cs + 2 * CS_PITCH + ch * 2))
        for t in cutlass.range_constexpr(T):
            if t < n_tok:
                st_u32(cs_row + Int64((2 + t) * CONV_DIM * 2), x_words[t])
        if tid >= 128:  # v channels: post-conv v (bf16) for the solve
            for t in cutlass.range_constexpr(T):
                sts_u32(vpost + t * V_PITCH + (ch - 2 * K) * 2, y_words[t])

    # ---- 1c. q / k L2 norms (warps 0-1: q, 2-3: k), gates (warp 7)
    if tid < 128:
        for t in cutlass.range_constexpr(T):
            part = conv_a[t] * conv_a[t] + conv_b[t] * conv_b[t]
            for sh_ in cutlass.range_constexpr(5):
                part = part + cute.arch.shuffle_sync_bfly(part, 16 >> sh_)
            if lane == 0:
                sts_f32(red + (warp * 8 + t) * 4, part)
    if (
        warp == 7
    ):  # gates: lane (eg, tg) = (lane // 8 % 2, lane % 8); lanes >= 16 mirror
        eg = (lane // 8) % 2
        tg = lane % 8
        egv = eg  # the value head (parity) these lanes gate
        egi = eg  # its index in the gate and G-row arrays
        if const_expr(VS):
            egv = e
            egi = 0
        hvg = hv0 + egv
        gvg = Float32(0)
        btg = Float32(0)
        if const_expr(cfg.ba_in):
            bar_sync(2, CONSUMERS)  # every warp's b / a partials are in `bared`
        if tg < n_tok:
            bg_raw = Float32(0)
            ag_raw = Float32(0)
            if const_expr(cfg.ba_in):
                # sum of the eight warps' partials, rounded to bf16 as the
                # stock in_proj_ba stores b and a
                bsum = Float32(0)
                asum = Float32(0)
                for w_ in cutlass.range_constexpr(8):
                    bsum = bsum + lds_f32(bared + (w_ * 32 + tg * 4 + egv) * 4)
                    asum = asum + lds_f32(bared + (w_ * 32 + tg * 4 + 2 + egv) * 4)
                bg_raw = unpack_bf16x2(pack_bf16x2(bsum, bsum))[0]
                ag_raw = unpack_bf16x2(pack_bf16x2(asum, asum))[0]
            else:
                bglo, bghi = unpack_bf16x2(lds_u32(bab + tg * 128 + (hvg // 2) * 4))
                bg_raw = selp_f32(hvg % 2, bghi, bglo)
                aglo, aghi = unpack_bf16x2(
                    lds_u32(bab + tg * 128 + ((HV + hvg) // 2) * 4)
                )
                ag_raw = selp_f32(hvg % 2, aghi, aglo)
            xg = ag_raw + lds_f32(gtab + (HV + hvg) * 4)
            spg = xg
            if xg <= Float32(20.0):
                spg = log_f32(Float32(1) + triton_exp(xg))
            gvg = lds_f32(gtab + hvg * 4) * spg
            btg = div_full(Float32(1), Float32(1) + triton_exp(-bg_raw))
        glg = gvg  # inclusive scan over the 8 tokens of this head
        for d_ in cutlass.range_constexpr(3):
            otg = cute.arch.shuffle_sync_up(glg, offset=1 << d_, mask_and_clamp=0)
            if tg >= (1 << d_):
                glg = glg + otg
        gs0g = Float32(0)
        if const_expr(two_cta):
            mbar_wait(smb + cfg.off["bars"] + RBAR, hpar)  # two_cta: the ring rows
        if nc > 0:
            gs0g = lds_f32(gh + (egi * R + (start + nc - 1) % R) * 4)
        gabsg = gs0g + glg
        if lane < 8 * NVH:
            baseg = gate + egi * 128
            sts_f32(baseg + 0 * 32 + tg * 4, btg)
            sts_f32(baseg + 1 * 32 + tg * 4, gabsg)
            sts_f32(baseg + 2 * 32 + tg * 4, triton_exp(gabsg))
            sts_f32(baseg + 3 * 32 + tg * 4, glg)
            if tg == 0:
                sts_f32(gst + egi * 4, gs0g)
    if const_expr(cfg.prof):
        if prec != 0:
            st_u64(prec + 11 * 8, clock64())
        if prec7 != 0:
            st_u64(prec7 + 12 * 8, clock64())
    bar_sync(1, CONSUMERS)
    if const_expr(cfg.prof):
        if prec != 0:
            st_u64(prec + 13 * 8, clock64())
    if tid < 128:
        kpart = tid // 64  # 1: k rows
        wq0 = (warp // 2) * 2
        for t in cutlass.range_constexpr(T):
            totq = lds_f32(red + (wq0 * 8 + t) * 4) + lds_f32(
                red + ((wq0 + 1) * 8 + t) * 4
            )
            rinv = rsqrt_approx(totq + Float32(1e-6))
            rq = selp_f32(kpart, rinv, rinv * scale)
            sts_u32(qka + (8 * kpart + t) * ROW_PITCH + (ch - K * kpart) * 2,
                    pack_f16x2(conv_a[t] * rq, conv_b[t] * rq))  # fmt: skip
    bar_sync(1, CONSUMERS)
    if const_expr(cfg.prof):
        if prec != 0:
            st_u64(prec + 2 * 8, clock64())
    if const_expr(two_cta):
        mbar_wait(smb + cfg.off["bars"] + RBAR, hpar)  # two_cta: the ring rows
        if const_expr(cfg.prof):
            if prec != 0:
                st_u64(prec + 8 * 8, clock64())

    # ---- 2a. S = [q; k] @ [K_hist; k_new]^T (warp 0) -> sqk [16][24]
    if warp < 3:
        gdn_s_products(cfg, lane, g8, q4, qka, kh, sqk, warp)

    # ---- 2b. [q; k] @ h0^T for this warp's 32 V columns of value head e
    mbar_wait(fullh, hpar)
    if const_expr(cfg.prof):
        if prec != 0:
            st_u64(prec + 10 * 8, clock64())
    acc = cute.make_rmem_tensor((NTW, 4), Float32)
    acc.fill(0)
    for kk in cutlass.range_constexpr(8):
        arow = lane % 16
        acol = kk * 16 + (lane // 16) * 8
        a0, a1, a2, a3 = ldsm_x4(qka + arow * ROW_PITCH + acol * 2)
        for pair in cutlass.range_constexpr(NTW // 2):
            vrow = ei * V + c0 + pair * 16 + (lane // 16) * 8 + lane % 8
            kcol = kk * 16 + ((lane // 8) % 2) * 8
            b0, b1, b2, b3 = ldsm_x4(h0_addr(h0, vrow, kcol, BOXB))
            for half in cutlass.range_constexpr(2):
                nt = pair * 2 + half
                bb0, bb1 = b0, b1
                if cutlass.const_expr(half == 1):
                    bb0, bb1 = b2, b3
                res = mma_f16(
                    a0,
                    a1,
                    a2,
                    a3,
                    bb0,
                    bb1,
                    acc[nt, 0],
                    acc[nt, 1],
                    acc[nt, 2],
                    acc[nt, 3],
                )
                for z in cutlass.range_constexpr(4):
                    acc[nt, z] = res[z]
    # ---- 2b'. flush: fold the committed rows into this warp's checkpoint rows
    # (the rows its product just read), then hand the tiles back to the
    # producer, which stores a folded checkpoint and streams item j + 2's.
    if flush != 0:
        gdn_flush_fold(
            cfg,
            tid,
            lane,
            g8,
            q4,
            ei,
            c0,
            h,
            slot,
            start,
            nc,
            h0,
            dh,
            kh,
            gh,
            gst,
            tmap,
        )
        fence_async_shared()
    cute.arch.sync_warp()
    if lane == 0:
        mbar_arrive(hfree)
    bar_sync(1, CONSUMERS)
    if const_expr(cfg.prof):
        if prec != 0:
            st_u64(prec + 3 * 8, clock64())
    if const_expr(two_cta):
        # two_cta: the slot is free: store the folded checkpoint, or stream item
        # j + 1's tiles in (after a store, at the solve barrier)
        if warp == IW:
            if flush != 0:
                _bcall(cfg, "b_store", lane, h0, h, slot, tmap)
            else:
                if jb + 1 < cnt:
                    _bcall(
                        cfg,
                        "b_h0",
                        lane,
                        smb + cfg.off["mtab"] + (jb + 1) * MROW,
                        h0,
                        fullh,
                        tmap,
                    )

    # ---- 2c. coefficients per value head: history (fp16 operand) and T x T
    for rep in cutlass.range_constexpr(NVH):
        idx = tid + CONSUMERS * rep  # 512 = 2 heads x 16 rows x 16 cols
        ee = idx // 256
        row = (idx // 16) % 16
        jj = idx % 16
        t = row % 8
        val = Float32(0)
        if jj < nc:
            if t < n_tok:
                gt = lds_f32(gate + (ee * 128 + 32 + t * 4))
                gj = lds_f32(gh + (ee * R + (start + jj) % R) * 4)
                val = lds_f32(sqk + (row * 24 + jj) * 4) * triton_exp(gt - gj)
        # fp16 into coef[ee][row][jj] (48-byte rows)
        addr = coef + ee * 768 + row * 48 + jj * 2
        other = cute.arch.shuffle_sync_down(val, 1)
        if jj % 2 == 0:
            sts_u32(addr, pack_f16x2(val, other))
    if tid < NVH * 2 * 64:
        et = tid // 128
        wt = (tid // 64) % 2  # 0: A (btt k.k), 1: Cq (q.k)
        ti = (tid // 8) % 8
        si = tid % 8
        vt = Float32(0)
        if ti < n_tok:
            if si < n_tok:
                gtt = lds_f32(gate + (et * 128 + 32 + ti * 4))
                gst_ = lds_f32(gate + (et * 128 + 32 + si * 4))
                dect = triton_exp(gtt - gst_)
                if wt == 0:
                    if ti > si:
                        btt = lds_f32(gate + (et * 128 + ti * 4))
                        vt = btt * lds_f32(sqk + ((8 + ti) * 24 + 16 + si) * 4) * dect
                else:
                    if ti >= si:
                        vt = lds_f32(sqk + (ti * 24 + 16 + si) * 4) * dect
        sts_f32(tt + (((et * 2 + wt) * 8 + ti) * 8 + si) * 4, vt)
    bar_sync(1, CONSUMERS)
    if const_expr(cfg.prof):
        if prec != 0:
            st_u64(prec + 4 * 8, clock64())

    # ---- 3. history products, the solve, the output, the ring appends
    hacc = cute.make_rmem_tensor((NTW, 4), Float32)
    hacc.fill(0)
    crow = lane % 16
    ccol = (lane // 16) * 8
    a0, a1, a2, a3 = ldsm_x4(coef + ei * 768 + crow * 48 + ccol * 2)
    for pair in cutlass.range_constexpr(NTW // 2):
        jrow = ((lane // 8) % 2) * 8 + lane % 8
        vcol = c0 + pair * 16 + (lane // 16) * 8
        b0, b1, b2, b3 = ldsm_x4_t(dh + (ei * 16 + jrow) * ROW_PITCH + vcol * 2)
        for half in cutlass.range_constexpr(2):
            nt = pair * 2 + half
            bb0, bb1 = b0, b1
            if cutlass.const_expr(half == 1):
                bb0, bb1 = b2, b3
            res = mma_f16(
                a0,
                a1,
                a2,
                a3,
                bb0,
                bb1,
                hacc[nt, 0],
                hacc[nt, 1],
                hacc[nt, 2],
                hacc[nt, 3],
            )
            for z in cutlass.range_constexpr(4):
                hacc[nt, z] = res[z]

    gbase = gate + ei * 128
    t_me = g8
    beta_me = lds_f32(gbase + 0 * 32 + t_me * 4)
    eg_me = lds_f32(gbase + 2 * 32 + t_me * 4)
    live = t_me < n_tok
    # rhs = beta (v - exp(G) kh0 - k_hist) for this thread's token and 8 columns
    rhs = cute.make_rmem_tensor(2 * NTW, Float32)
    for nt in cutlass.range_constexpr(NTW):
        col = c0 + nt * 8 + 2 * q4
        v0, v1 = unpack_bf16x2(lds_u32(vpost + t_me * VPP + (ei * V + col) * 2))
        r0 = beta_me * ((v0 - eg_me * acc[nt, 2]) - hacc[nt, 2])
        r1 = beta_me * ((v1 - eg_me * acc[nt, 3]) - hacc[nt, 3])
        rhs[2 * nt] = selp_f32(live, r0, Float32(0))
        rhs[2 * nt + 1] = selp_f32(live, r1, Float32(0))
    # The solve runs per column: lane L of the warp owns column c0 + L for all
    # T tokens. The right-hand sides go row -> column through the warp's
    # transpose buffer; the solution D and q_new's history part come back.
    # vsplit: 16 columns per warp; lanes L and L + 16 both solve column L
    # (same inputs, same values, same stores)
    lc = lane
    if const_expr(VS):
        lc = lane % 16
    if const_expr(two_cta):
        # two_cta: the transpose buffer aliases the d / k history rows: every
        # warp is past its history products before any warp writes it.
        bar_sync(1, CONSUMERS)
        xpose = rst + so["dh"]
    xp = xpose + warp * (8 * XPP * 4)
    for nt in cutlass.range_constexpr(NTW):
        sts_v2f(xp + (g8 * XPP + nt * 8 + 2 * q4) * 4, rhs[2 * nt], rhs[2 * nt + 1])
    cute.arch.sync_warp()
    dcol = cute.make_rmem_tensor(T, Float32)
    for t in cutlass.range_constexpr(T):
        dcol[t] = lds_f32(xp + (t * XPP + lc) * 4)
    ttA = tt + ((ei * 2 + 0) * 64) * 4
    ttC = tt + ((ei * 2 + 1) * 64) * 4
    for t in cutlass.range_constexpr(T):
        for s_ in cutlass.range_constexpr(t):
            a_ts = lds_f32(ttA + (t * 8 + s_) * 4)
            dcol[t] = dcol[t] - a_ts * dcol[s_]
    ocol = cute.make_rmem_tensor(T, Float32)
    for t in cutlass.range_constexpr(T):
        oc = Float32(0)
        for s_ in cutlass.range_constexpr(t + 1):  # Cq is lower triangular
            oc = oc + lds_f32(ttC + (t * 8 + s_) * 4) * dcol[s_]
        ocol[t] = oc
    cute.arch.sync_warp()
    for t in cutlass.range_constexpr(T):
        sts_f32(xp + (t * XPP + lc) * 4, dcol[t])
    cute.arch.sync_warp()
    dme = cute.make_rmem_tensor(
        2 * NTW, Float32
    )  # D of token t_me at this thread's 8 columns
    for nt in cutlass.range_constexpr(NTW):
        d0, d1 = lds_v2f(xp + (g8 * XPP + nt * 8 + 2 * q4) * 4)
        dme[2 * nt] = d0
        dme[2 * nt + 1] = d1
    cute.arch.sync_warp()
    for t in cutlass.range_constexpr(T):
        sts_f32(xp + (t * XPP + lc) * 4, ocol[t])
    cute.arch.sync_warp()
    # q_new for this thread's token; output before the norm (rounded to bf16)
    o = cute.make_rmem_tensor(2 * NTW, Float32)
    for nt in cutlass.range_constexpr(NTW):
        o0, o1 = lds_v2f(xp + (g8 * XPP + nt * 8 + 2 * q4) * 4)
        o[2 * nt] = o0
        o[2 * nt + 1] = o1
    if const_expr(VS):
        for nt in cutlass.range_constexpr(NTW):
            # the core output, rounded to bf16 as the stock verify stores it (packed)
            r0, r1 = unpack_bf16x2(pack_bf16x2((eg_me * acc[nt, 0] + hacc[nt, 0]) + o[2 * nt],
                                               (eg_me * acc[nt, 1] + hacc[nt, 1]) + o[2 * nt + 1]))  # fmt: skip
            o[2 * nt] = r0
            o[2 * nt + 1] = r1
        # The sum of squares in the full item's order: one thread's running sum
        # covers a warp pair's 32 columns (the even warp's 16, then the odd
        # warp's), so the even warp hands its sums to the odd warp, which goes
        # on, then reduces over its 4 lanes. `sqk` is dead here.
        hand = sqk + ((warp // 2) * 32 + lane) * 4
        if warp % 2 == 0:
            sqe = Float32(0)
            for nt in cutlass.range_constexpr(NTW):
                sqe = sqe + o[2 * nt] * o[2 * nt]
                sqe = sqe + o[2 * nt + 1] * o[2 * nt + 1]
            sts_f32(hand, sqe)
        bar_sync(1, CONSUMERS)
        if warp % 2 == 1:
            sqo = lds_f32(hand)
            for nt in cutlass.range_constexpr(NTW):
                sqo = sqo + o[2 * nt] * o[2 * nt]
                sqo = sqo + o[2 * nt + 1] * o[2 * nt + 1]
            sqo = sqo + cute.arch.shuffle_sync_bfly(sqo, 1)
            sqo = sqo + cute.arch.shuffle_sync_bfly(sqo, 2)
            if q4 == 0:
                sts_f32(red2 + ((warp // 2) * 8 + t_me) * 4, sqo)
    else:
        sq = Float32(0)
        for nt in cutlass.range_constexpr(4):
            # the core output, rounded to bf16 as the stock verify stores it (packed)
            r0, r1 = unpack_bf16x2(pack_bf16x2((eg_me * acc[nt, 0] + hacc[nt, 0]) + o[2 * nt],
                                               (eg_me * acc[nt, 1] + hacc[nt, 1]) + o[2 * nt + 1]))  # fmt: skip
            o[2 * nt] = r0
            o[2 * nt + 1] = r1
            sq = sq + r0 * r0
            sq = sq + r1 * r1
        sq = sq + cute.arch.shuffle_sync_bfly(sq, 1)
        sq = sq + cute.arch.shuffle_sync_bfly(sq, 2)
        if q4 == 0:
            sts_f32(red2 + (warp * 8 + t_me) * 4, sq)
    if const_expr(cfg.prof):
        if prec != 0:
            st_u64(prec + 14 * 8, clock64())
        if prec7 != 0:
            st_u64(prec7 + 15 * 8, clock64())
    if const_expr(two_cta):
        # two_cta: this item's zeroed history rows and transpose writes meet
        # item j + 1's bulk copies into the ring buffer
        fence_async_shared()
    bar_sync(1, CONSUMERS)
    if const_expr(cfg.prof):
        if prec != 0:
            st_u64(prec + 5 * 8, clock64())
    if const_expr(two_cta):
        # two_cta: the ring buffer is dead (last read: the history products and
        # the transpose): item j + 1's ring rows; its tiles after a store
        if warp == IW:
            if jb + 1 < cnt:
                nm_ = smb + cfg.off["mtab"] + (jb + 1) * MROW
                _bcall(
                    cfg, "b_ring", lane, nm_, rst, smb + cfg.off["bars"] + RBAR,
                    d_ring, k_ring, g_ring, s_d, s_k, s_g,
                )  # fmt: skip
                if flush != 0:
                    _bcall(cfg, "b_h0", lane, nm_, h0, fullh, tmap)
    w0 = 4 * ei
    tot = (
        lds_f32(red2 + (w0 * 8 + t_me) * 4) + lds_f32(red2 + ((w0 + 1) * 8 + t_me) * 4)
    ) + (
        lds_f32(red2 + ((w0 + 2) * 8 + t_me) * 4)
        + lds_f32(red2 + ((w0 + 3) * 8 + t_me) * 4)
    )
    rstd = rsqrt_approx(tot / Float32(V) + eps)
    hv = hv0 + e
    wrow = (start + nc + t_me) % R
    ow = cute.make_rmem_tensor(4, Uint32)  # qout: the bf16 output words
    amax = Float32(0)
    if live:
        orow = out + (Int64(bos + t_me) * s_out + Int64(hv * V)) * 2
        drow = d_ring + (slot64 * s_d + Int64((hv * R + wrow) * V)) * 2
        for nt in cutlass.range_constexpr(NTW):
            colo = c0 + nt * 8 + 2 * q4
            z0, z1 = unpack_bf16x2(
                lds_u32(xs + t_me * XPI + ZOFF + (ei * V + colo) * 2)
            )
            w0_, w1_ = nw[2 * nt], nw[2 * nt + 1]
            yo0 = o[2 * nt] * rstd * w0_
            yo1 = o[2 * nt + 1] * rstd * w1_
            yo0 = yo0 * (z0 * div_full(Float32(1), Float32(1) + triton_exp(-z0)))
            yo1 = yo1 * (z1 * div_full(Float32(1), Float32(1) + triton_exp(-z1)))
            if const_expr(cfg.qout != 0):
                yw_ = pack_bf16x2(yo0, yo1)
                ow[nt] = yw_
                r0_, r1_ = unpack_bf16x2(yw_)
                amax = fmax_f32(amax, fmax_f32(fabs_f32(r0_), fabs_f32(r1_)))
            else:
                _store_out(cfg, orow + Int64(colo * 2), pack_bf16x2(yo0, yo1))
            st_u32(drow + Int64(colo * 2), pack_f16x2(dme[2 * nt], dme[2 * nt + 1]))
    if const_expr(cfg.qout != 0):
        # absmax over the token's 128 channels of value head e: 4 lanes x 4 warps
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 2))
        if q4 == 0:
            sts_f32(red3 + (warp * 8 + t_me) * 4, amax)
        bar_sync(1, CONSUMERS)
        if live:
            w0q = 4 * e
            am = Float32(0)
            if const_expr(VS):  # 4 lanes x 8 warps
                am = fmax_f32(
                    fmax_f32(
                        fmax_f32(
                            lds_f32(red3 + t_me * 4), lds_f32(red3 + (8 + t_me) * 4)
                        ),
                        fmax_f32(
                            lds_f32(red3 + (16 + t_me) * 4),
                            lds_f32(red3 + (24 + t_me) * 4),
                        ),
                    ),
                    fmax_f32(
                        fmax_f32(
                            lds_f32(red3 + (32 + t_me) * 4),
                            lds_f32(red3 + (40 + t_me) * 4),
                        ),
                        fmax_f32(
                            lds_f32(red3 + (48 + t_me) * 4),
                            lds_f32(red3 + (56 + t_me) * 4),
                        ),
                    ),
                )
            else:
                am = fmax_f32(
                    fmax_f32(
                        lds_f32(red3 + (w0q * 8 + t_me) * 4),
                        lds_f32(red3 + ((w0q + 1) * 8 + t_me) * 4),
                    ),
                    fmax_f32(
                        lds_f32(red3 + ((w0q + 2) * 8 + t_me) * 4),
                        lds_f32(red3 + ((w0q + 3) * 8 + t_me) * 4),
                    ),
                )
            am = fmax_f32(am, Float32(QUANT_EPS))
            ys = div_rn(am, Float32(FP8_MAX))
            if const_expr(cfg.qout == 2):
                ys = pow2_ceil(fmax_f32(ys, Float32(QUANT_EPS)))
            inv = div_rn(Float32(1), ys)
            qrow = out_q + Int64(bos + t_me) * s_q + Int64(hv * V)
            for nt in cutlass.range_constexpr(NTW):
                colo = c0 + nt * 8 + 2 * q4
                r0_, r1_ = unpack_bf16x2(ow[nt])
                q0 = fmin_f32(fmax_f32(r0_ * inv, Float32(-FP8_MAX)), Float32(FP8_MAX))
                q1 = fmin_f32(fmax_f32(r1_ * inv, Float32(-FP8_MAX)), Float32(FP8_MAX))
                st_u16(qrow + Int64(colo), e4m3x2(q0, q1))
            if q4 == 0:
                if warp % WPH == 0:
                    st_f32(out_s + (Int64(hv) * s_sm + Int64(bos + t_me)) * 4, ys)
    if live:
        if q4 == 0:
            if warp % WPH == 0:
                glo = lds_f32(gbase + 3 * 32 + t_me * 4)
                gao = lds_f32(gbase + 1 * 32 + t_me * 4)
                st_f32(
                    g_ring + (slot64 * s_g + Int64(hv * R + wrow)) * 4,
                    selp_f32(flush, glo, gao),
                )
    klim = 128  # k ring rows from the normalized k operand (fp16)
    if const_expr(VS):
        klim = 128 - 128 * e  # the even item's to write
    if tid < klim:
        tk = tid // 16
        if tk < n_tok:
            wr = (start + nc + tk) % R
            w4 = lds_v4(qka + (8 + tk) * ROW_PITCH + (tid % 16) * 16)
            dst = (
                k_ring + (slot64 * s_k + Int64((h * R + wr) * K)) * 2 + (tid % 16) * 16
            )
            st_v4(dst, w4[0], w4[1], w4[2], w4[3])

    if const_expr(cfg.prof):
        if prec != 0:
            st_u64(prec + 6 * 8, clock64())


@cute.jit
def gdn_item(
    cfg: cutlass.Constexpr,
    tid, warp, lane, g8, q4, e, c0, stage, hslot, cwp, fullh, hpar, hfree,
    h, slot, bos, n_tok, off, start, nc,
    qka, vpost, sqk, coef, tt, gate, gst, red, red2, gtab, xpose, nw,
    conv_state, tmap, d_ring, k_ring, g_ring,
    out, s_out, s_cs, s_d, s_k, s_g, scale, eps, prec, prec7,
    bared, red3, out_q, out_s, s_q, s_sm,
):  # fmt: skip
    """`gdn_item_ex` with the ring rows and the metadata in `stage` (not for
    two_cta)."""
    gdn_item_ex(
        cfg,
        tid, warp, lane, g8, q4, e, c0, stage, hslot, cwp, fullh, hpar, hfree,
        h, slot, bos, n_tok, off, start, nc,
        qka, vpost, sqk, coef, tt, gate, gst, red, red2, gtab, xpose, nw,
        conv_state, tmap, d_ring, k_ring, g_ring,
        out, s_out, s_cs, s_d, s_k, s_g, scale, eps, prec, prec7,
        bared, red3, out_q, out_s, s_q, s_sm,
        stage, stage + cfg.st_off["meta"], Int32(0), Int32(0), Int32(0),
    )  # fmt: skip


@cute.jit
def gdn_ba_dots(cfg: cutlass.Constexpr, warp, lane, hx, wba, bared):
    """ba_in: this thread's partial dots (8 hidden columns) of the item's
    tokens with the four b / a weight rows, value `t * 4 + r`; one warp
    reduce-scatter leaves value `lane >> shift` summed over the warp in the
    writer lanes, which store it to `bared[warp]`. Warp 7 (the gates) waits
    on named barrier 2 for all eight warps; the others only arrive."""
    T: cutlass.Constexpr = cfg.T
    NV: cutlass.Constexpr = cfg.NV
    SHIFT: cutlass.Constexpr = cfg.SHIFT
    cur = cute.make_rmem_tensor(NV, Float32)
    for t in cutlass.range_constexpr(T):
        for r_ in cutlass.range_constexpr(4):
            acc = Float32(0)
            for i in cutlass.range_constexpr(4):
                hl, hh = unpack_bf16x2(hx[4 * t + i])
                wl, wh = unpack_bf16x2(wba[4 * r_ + i])
                acc = acc + hl * wl
                acc = acc + hh * wh
            cur[4 * t + r_] = acc
    for i in cutlass.range_constexpr(NV - 4 * T):
        cur[4 * T + i] = Float32(0)
    # halving steps: masks 16, 8, ... while more than one value is left
    for mi in cutlass.range_constexpr(5):
        m = 16 >> mi
        n_ = NV >> mi
        if const_expr(n_ > 1):
            half = n_ // 2
            up = Int32(0)
            if (lane & m) != 0:
                up = Int32(1)
            for i in cutlass.range_constexpr(half):
                send = selp_f32(up, cur[i], cur[half + i])
                keep = selp_f32(up, cur[half + i], cur[i])
                cur[i] = keep + cute.arch.shuffle_sync_bfly(send, m)
        else:
            cur[0] = cur[0] + cute.arch.shuffle_sync_bfly(cur[0], m)
    idx = lane >> SHIFT
    if (lane & ((1 << SHIFT) - 1)) == 0:
        if idx < 4 * T:
            sts_f32(bared + (warp * 32 + idx) * 4, cur[0])
    if warp != 7:
        bar_arrive(2, CONSUMERS)


@cute.jit
def gdn_s_products(cfg: cutlass.Constexpr, lane, g8, q4, qka, kh, sqk, nt):
    """Column tile `nt` of S = [q; k] @ [K_hist; k_new]^T -> `sqk[16][24]` fp32:
    tiles 0, 1 are the history rows 0-7, 8-15, tile 2 the new k (qka rows 8-15)."""
    sacc = cute.make_rmem_tensor(4, Float32)
    sacc.fill(0)
    brow0 = kh + nt * 8 * ROW_PITCH
    if nt == 2:
        brow0 = qka + 8 * ROW_PITCH
    for kk in cutlass.range_constexpr(8):
        arow = lane % 16
        acol = kk * 16 + (lane // 16) * 8
        a0, a1, a2, a3 = ldsm_x4(qka + arow * ROW_PITCH + acol * 2)
        bcol = kk * 16 + ((lane // 8) % 2) * 8
        b0, b1, _, _ = ldsm_x4(brow0 + (lane % 8) * ROW_PITCH + bcol * 2)
        res = mma_f16(a0, a1, a2, a3, b0, b1, sacc[0], sacc[1], sacc[2], sacc[3])
        for z in cutlass.range_constexpr(4):
            sacc[z] = res[z]
    col = nt * 8 + 2 * q4
    sts_f32(sqk + (g8 * 24 + col) * 4, sacc[0])
    sts_f32(sqk + (g8 * 24 + col + 1) * 4, sacc[1])
    sts_f32(sqk + ((g8 + 8) * 24 + col) * 4, sacc[2])
    sts_f32(sqk + ((g8 + 8) * 24 + col + 1) * 4, sacc[3])


@cute.jit
def gdn_flush_fold(
    cfg: cutlass.Constexpr,
    tid, lane, g8, q4, e, c0, h, slot, start, nc, h0, dh, kh, gh, gst, tmap,
):  # fmt: skip
    """Fold the committed rows into the checkpoint tiles in shared memory:
    h0 <- h0 exp(g_start) + D_c^T K_hist with D_c = D_hist exp(g_start - G_hist)
    split into fp16 hi + lo parts. Each warp folds the 32 rows of value head
    `e` that its checkpoint product read; the producer warp TMA-stores both
    value heads' tiles once every warp has released them. vsplit: `e` is the
    array index (0) and each warp folds its 16 rows."""
    R: cutlass.Constexpr = cfg.R
    VS: cutlass.Constexpr = getattr(cfg, "vsplit", False)
    BOXB: cutlass.Constexpr = BOXV_BYTES if VS else BOX_BYTES
    g_start = lds_f32(gst + e * 4)
    eg0 = triton_exp(g_start)
    # decays of this thread's A-fragment columns j = 2 q4 + {0, 1} (+ 8)
    dec = cute.make_rmem_tensor(4, Float32)
    for z in cutlass.range_constexpr(4):
        jj = 2 * q4 + (z % 2) + 8 * (z // 2)
        dv = Float32(0)
        if jj < nc:
            dv = triton_exp(g_start - lds_f32(gh + (e * R + (start + jj) % R) * 4))
        dec[z] = dv
    for mt in cutlass.range_constexpr(1 if VS else 2):
        vb = c0 + mt * 16
        jrow = (lane // 16) * 8 + lane % 8
        vcol = vb + ((lane // 8) % 2) * 8
        f0, f1, f2, f3 = ldsm_x4_t(dh + (e * 16 + jrow) * ROW_PITCH + vcol * 2)
        frag = (f0, f1, f2, f3)
        hi = []
        lo = []
        for z in cutlass.range_constexpr(4):
            # fragment z: rows (v) g8 (+8 for z odd), cols j 2q4 (+8 for z >= 2)
            x0, x1 = unpack_f16x2(frag[z])
            dz0 = dec[2 * (z // 2)]
            dz1 = dec[2 * (z // 2) + 1]
            y0 = x0 * dz0
            y1 = x1 * dz1
            hw = pack_f16x2(y0, y1)
            h0f, h1f = unpack_f16x2(hw)
            hi.append(hw)
            lo.append(pack_f16x2(y0 - h0f, y1 - h1f))
        for nq in cutlass.range_constexpr(4):  # 32 K columns at a time
            facc = cute.make_rmem_tensor((4, 4), Float32)
            facc.fill(0)
            for pair in cutlass.range_constexpr(2):
                jrow2 = ((lane // 8) % 2) * 8 + lane % 8
                kcol = nq * 32 + pair * 16 + (lane // 16) * 8
                b0, b1, b2, b3 = ldsm_x4_t(kh + jrow2 * ROW_PITCH + kcol * 2)
                for half in cutlass.range_constexpr(2):
                    nt = pair * 2 + half
                    bb0, bb1 = b0, b1
                    if cutlass.const_expr(half == 1):
                        bb0, bb1 = b2, b3
                    res = mma_f16(hi[0], hi[1], hi[2], hi[3], bb0, bb1,
                                  facc[nt, 0], facc[nt, 1], facc[nt, 2], facc[nt, 3])  # fmt: skip
                    res = mma_f16(
                        lo[0],
                        lo[1],
                        lo[2],
                        lo[3],
                        bb0,
                        bb1,
                        res[0],
                        res[1],
                        res[2],
                        res[3],
                    )
                    for z in cutlass.range_constexpr(4):
                        facc[nt, z] = res[z]
            # h0 rows vb .. vb + 15, columns nq * 32 .. + 31 as two 16 x 16
            # blocks: ldmatrix hands each thread its accumulator positions
            # (row g8 / g8 + 8, columns 2 q4, 2 q4 + 1 of each n-tile).
            for px in cutlass.range_constexpr(2):
                vrow = e * V + vb + lane % 8 + 8 * ((lane // 8) % 2)
                addr = h0_addr(h0, vrow, nq * 32 + px * 16 + (lane // 16) * 8, BOXB)
                old = ldsm_x4(
                    addr
                )  # (g8, 2 px), (g8 + 8, 2 px), (g8, 2 px + 1), (g8 + 8, 2 px + 1)
                new = []
                for m in cutlass.range_constexpr(4):
                    nt = 2 * px + m // 2
                    up = m % 2
                    o0, o1 = unpack_f16x2(old[m])
                    n0_ = o0 * eg0 + facc[nt, 2 * up]
                    n1_ = o1 * eg0 + facc[nt, 2 * up + 1]
                    new.append(pack_f16x2(n0_, n1_))
                stsm_x4(addr, new[0], new[1], new[2], new[3])


# --------------------------------------------------------------------------- host

_KERNELS = {}


@cache
def _grid_max(device: torch.device) -> int:
    """GRID_MAX, and no more CTAs than the device has SMs (rounded down to a
    multiple of H, so each CTA keeps one key head): the kernel is persistent.
    At least H: CTAs hold no cross-CTA dependency, so a device with fewer SMs
    only queues them."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return min(GRID_MAX, max(H, sms // H * H))


@cache
def _grid_max_v(device: torch.device) -> int:
    """vsplit: a multiple of HV (each CTA keeps one value head), at most
    GRID_MAX and the SM count, at least HV. The even item of a pair waits on
    its odd item, which never waits: CTAs that do not fit only queue."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return min(GRID_MAX, max(HV, sms // HV * HV))


_FLAGS = {}


def _pair_flags(device, n):
    """The pair flags of vsplit, one int32 per (token, key head): zero
    between launches (the even item clears what the odd item set)."""
    hit = _FLAGS.get(device)
    if hit is None or hit.numel() < n:
        # a graph captured before would keep the old buffer's address
        assert not torch.cuda.is_current_stream_capturing(), (
            "vsplit's pair flags are allocated before capture (prepare_state_map)"
        )
        hit = torch.zeros(max(n, 4096), dtype=torch.int32, device=device)
        _FLAGS[device] = hit
    return hit


_TMAPS = {}


def _state_tensor_map(state, rows=2 * V):
    """3-D TMA map over the checkpoint [slots, HV, V, K] fp16: (K, HV*V rows, slot),
    tile (64, rows, 1) with the 128-byte swizzle: two value heads x half of K, or
    one value head (rows = V, vsplit)."""
    key = (state.data_ptr(), tuple(state.shape), tuple(state.stride()), rows)
    hit = _TMAPS.get(key)
    if hit is not None:
        return hit
    import ctypes

    assert state.dtype == torch.float16 and state.stride()[1:] == (V * K, K, 1)
    dims = [cuda.cuuint64_t(v) for v in (K, HV * V, state.shape[0])]
    strides = [cuda.cuuint64_t(v) for v in (K * 2, state.stride(0) * 2)]
    box = [cuda.cuuint32_t(v) for v in (64, rows, 1)]
    elem = [cuda.cuuint32_t(1)] * 3
    status, tmap = cuda.cuTensorMapEncodeTiled(
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
        3,
        state.data_ptr(),
        dims,
        strides,
        box,
        elem,
        cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {status}")
    raw = bytes((ctypes.c_ubyte * 128).from_address(tmap.getPtr()))
    # A pinned source keeps the upload legal inside CUDA-graph capture (it becomes a memcpy node); the
    # serving path builds every layer's map in its eager warm-up, before capture, so it never takes that path.
    host = torch.frombuffer(bytearray(raw), dtype=torch.uint8).pin_memory()
    dev = torch.empty(128, dtype=torch.uint8, device=state.device)
    dev.copy_(host, non_blocking=True)
    _TMAPS[key] = (dev, host)
    return dev, host


def prepare_state_map(state, vsplit=False):
    """Build (and cache) the checkpoint's TMA map ahead of CUDA-graph capture,
    and with `vsplit` the form's pair flags."""
    _state_tensor_map(state, V if vsplit else 2 * V)
    if vsplit:
        _pair_flags(state.device, 0)


def _compiled(
    T,
    R,
    B,
    prof=False,
    ba_in=False,
    qout=0,
    conv_silu=True,
    two_cta=False,
    vsplit=False,
):
    key = (T, R, B, prof, ba_in, qout, conv_silu, two_cta, vsplit)
    hit = _KERNELS.get(key)
    if hit is None:
        kern = GdnVerifyCute(T, R, B, prof, ba_in, qout, conv_silu, two_cta, vsplit)
        z64, z32, f = Int64(0), Int32(1), Float32(1.0)
        hit = cute.compile(kern, *([z64] * 34), z32, z32, f, f, make_fake_stream())
        _KERNELS[key] = hit
    return hit


@cache
def _two_cta_grid_max(device: torch.device) -> int:
    """two_cta: two CTAs per SM, rounded down to a multiple of H (at least H)."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(H, 2 * sms // H * H)


def use_two_cta(n, device=None) -> bool:
    """Whether `gdn_verify_cute` runs `n` requests in the two_cta form: where
    the one-CTA grid would give some CTA a second item and the two_cta grid
    gives each CTA one (9 to 16 requests on a 132-SM GPU)."""
    if device is None:
        device = torch.device("cuda", torch.accelerator.current_device_index())
    return _grid_max(device) < n * H <= _two_cta_grid_max(device)


VSPLIT_MIN_T = 8  # vsplit's dispatch: requests of 8 verified tokens ...
VSPLIT_MAX_REQUESTS = 2  # ... up to 2 of them


def use_vsplit(n, T) -> bool:
    """Whether `n` requests of `T` verified tokens run in the vsplit form: one
    work item per (request, value head), where the batch is too small to fill
    the GPU with whole items (8-token requests, up to 2 of them)."""
    return T >= VSPLIT_MIN_T and n <= VSPLIT_MAX_REQUESTS


def verify_form(n, T, device=None) -> tuple[bool, bool]:
    """`(two_cta, vsplit)`: the form `gdn_verify_cute` runs `n` requests of `T`
    verified tokens in (at most one of the two)."""
    two_cta = use_two_cta(n, device)
    return two_cta, not two_cta and use_vsplit(n, T)


def _flat(t):
    return t.data_ptr()


def gdn_verify_cute(
    mixed_qkvz, ba, conv_weight, conv_state, num_accepted_tokens, A_log_f32, dt_bias_f32,
    norm_weight_f32, state, d_cache, k_cache, g_cache, trackers, slot_indices, cu_seqlens,
    out, *, max_query_len, logical_window, scale, norm_eps, prof_buf=None,
    hidden=None, w_ba=None, out_q=None, out_scale=None, ue8m0=False,
    conv_activation="silu", two_cta=None, vsplit=None,
):  # fmt: skip
    """The stock GDN verify sequence as one persistent CuTe DSL kernel. `trackers`
    is the int32 `[slots, >= 2]` tracker view (ring_start, num_committed);
    A_log / dt_bias / norm weight are fp32 copies. `prof_buf` (int64, at least
    `grid * PROF_ROWS * PROF_W`) selects a build that records the phase timeline.

    With `hidden` (bf16 `[tokens, 2048]`, the layer's normed input) and `w_ba`
    (in_proj_ba's bf16 weight `[64, 2048]`), b and a are computed in the kernel
    and `ba` is not read (pass None). With `out_q` (fp8 e4m3 `[tokens, 4096]`)
    and `out_scale` (fp32 `[tokens, 32]`, strides `(1, tokens rounded up to 4)`),
    the output goes there as `per_token_group_quant_fp8(..., 128,
    column_major_scales=True, tma_aligned_scales=True, use_ue8m0=ue8m0)` would
    quantize it, and `out` is not written (pass None). `conv_activation` is
    "silu" (the model's) or None, as in `causal_conv1d_update`. `two_cta`
    and `vsplit` select the form (every form gives the same bits): both None
    takes `verify_form(n, max_query_len)`, and setting one leaves the other
    off. vsplit runs one work item per (request, value head): twice the items
    of half the size, for small batches (see `gdn_item`)."""
    n = cu_seqlens.numel() - 1
    if n == 0:
        return
    T, R = max_query_len, d_cache.shape[2]
    if two_cta is None and vsplit is None:
        two_cta, vsplit = verify_form(n, T, mixed_qkvz.device)
    two_cta, vsplit = bool(two_cta), bool(vsplit)
    assert not (two_cta and vsplit)
    ba_in = hidden is not None
    qout = 0 if out_q is None else (2 if ue8m0 else 1)
    assert conv_activation in ("silu", None), conv_activation
    assert mixed_qkvz.stride(-1) == 1
    assert conv_state.stride(2) == 1 and conv_state.shape[2] == CONV_DIM
    assert d_cache.stride()[1:] == (R * V, V, 1) and k_cache.stride()[1:] == (
        R * K,
        K,
        1,
    )
    assert g_cache.stride()[1:] == (R, 1) and trackers.stride(1) == 1
    # Even R copies each value-head pair's G rows from a 16-byte boundary.
    assert R % 2 or (g_cache.data_ptr() % 16 == 0 and g_cache.stride(0) % 4 == 0)
    assert conv_weight.is_contiguous() and conv_weight.shape == (CONV_DIM, 4)
    assert mixed_qkvz.stride(0) % 8 == 0
    ba_ptr = ba_stride = hid_ptr = hid_stride = w_ba_ptr = 0
    if hidden is not None:
        assert w_ba is not None
        assert (
            hidden.dtype == torch.bfloat16
            and hidden.stride(-1) == 1
            and hidden.stride(0) % 8 == 0
        )
        assert hidden.shape[-1] == HIDDEN and hidden.data_ptr() % 16 == 0
        assert (
            w_ba.dtype == torch.bfloat16
            and w_ba.is_contiguous()
            and w_ba.shape == (2 * HV, HIDDEN)
        )
        hid_ptr, hid_stride = hidden.data_ptr(), hidden.stride(0)
        w_ba_ptr = w_ba.data_ptr()
    else:
        assert ba is not None
        assert ba.stride(-1) == 1 and ba.stride(0) % 8 == 0
        ba_ptr, ba_stride = ba.data_ptr(), ba.stride(0)
    out_ptr = out_stride = q_ptr = q_stride = s_ptr = s_stride = 0
    if out_q is not None:
        assert out_scale is not None
        assert (
            out_q.dtype == torch.float8_e4m3fn
            and out_q.stride(-1) == 1
            and out_q.shape[-1] == HV * V
        )
        assert out_scale.dtype == torch.float32 and out_scale.stride(0) == 1
        assert out_scale.shape[-1] == HV and out_scale.stride(1) >= out_q.shape[0]
        q_ptr, q_stride = out_q.data_ptr(), out_q.stride(0)
        s_ptr, s_stride = out_scale.data_ptr(), out_scale.stride(1)
    else:
        assert out is not None
        assert out.stride(-1) == 1
        out_ptr, out_stride = out.data_ptr(), out.stride(0)
    kern = _compiled(
        T, R, logical_window, prof_buf is not None, ba_in, qout,
        conv_activation == "silu", two_cta, vsplit,
    )  # fmt: skip
    tmap, _ = _state_tensor_map(state, V if vsplit else 2 * V)
    flags_ptr = 0
    if two_cta:
        grid = min(_two_cta_grid_max(mixed_qkvz.device), n * H)
        assert (n * H + grid - 1) // grid <= MTAB_ROWS, (n, grid)
    elif vsplit:
        grid = min(_grid_max_v(mixed_qkvz.device), n * HV)
        flags_ptr = _pair_flags(mixed_qkvz.device, mixed_qkvz.shape[0] * H).data_ptr()
    else:
        grid = min(_grid_max(mixed_qkvz.device), n * H)
    if prof_buf is not None:
        assert (
            prof_buf.dtype == torch.int64
            and prof_buf.numel() >= grid * PROF_ROWS * PROF_W
        )
    kern(
        mixed_qkvz.data_ptr(), ba_ptr, conv_weight.data_ptr(), conv_state.data_ptr(),
        num_accepted_tokens.data_ptr(), A_log_f32.data_ptr(), dt_bias_f32.data_ptr(),
        norm_weight_f32.data_ptr(), tmap.data_ptr(), d_cache.data_ptr(), k_cache.data_ptr(),
        g_cache.data_ptr(), trackers.data_ptr(), slot_indices.data_ptr(), cu_seqlens.data_ptr(),
        out_ptr, 0 if prof_buf is None else prof_buf.data_ptr(),
        hid_ptr, w_ba_ptr, q_ptr, s_ptr, flags_ptr,
        mixed_qkvz.stride(0), ba_stride, out_stride,
        conv_state.stride(0), d_cache.stride(0),
        k_cache.stride(0), g_cache.stride(0), trackers.stride(0), slot_indices.stride(0),
        hid_stride, q_stride, s_stride,
        n, grid, scale, norm_eps,
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )  # fmt: skip
