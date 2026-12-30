# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused decode attention for the Qwen3.5/3.6 gated full-attention layer on SM90.

One launch takes the layer from the qkv projection's output to the o_proj
input, replacing the stock chain of q/k RMSNorm + partial M-RoPE + gate split,
FP8 KV-cache insert, query FP8 quantization, FlashAttention, its split-KV
combine and the sigmoid output gate with its FP8 quantization:

* work item = (request, KV head, split); the splits of one (request, KV head)
  form a thread-block cluster, and their partial results are combined in
  shared memory over the cluster (distributed shared memory), so there is no
  combine launch and no partial result in global memory;
* one producer warp streams the request's KV tokens of its split, 512 bytes
  (K | V of one head) per token, from the paged FP8 cache into a ring of
  shared-memory stages: one bulk copy per token row ("bulk"), a 16-byte
  cp.async gather ("cpasync"), or four 128B-swizzled boxes of a tensor map
  over the cache per 64-token tile ("tmap"). With `prefetch`, tiles
  of tokens older than this step's are issued before the PDL wait; that is
  correct only for a cache no earlier kernel of the same step writes (the
  default issues every tile after the wait);
* the consumer warps normalize and rotate the query rows of the request's 8
  query heads x q tokens straight from the qkv rows, and the CTAs whose split
  holds the step's new tokens normalize, rotate and FP8-quantize their K and V
  and write them to the cache (as the stock insert does) before those tiles are
  loaded;
* scores are computed swap-AB with fp16 `mma.sync`: KV tokens are the MMA M,
  the 8 heads x q tokens sharing a KV head are the MMA N (8, 32 or 64), so the
  grouped heads share every K/V load. FP8 K and V are upcast to fp16 in
  registers, which is exact; the query and the probabilities are fp16 and the
  accumulation fp32. The stock FA4 SM90 path quantizes both the query (static
  scale 1.0) and the probabilities to FP8;
* the epilogue combines the splits, applies sigmoid(gate), rounds to bf16 as the
  stock chain does and quantizes per (token, 128 columns) to FP8 for o_proj
  (or writes bf16).

Diagnostic: with `trace` the kernel's thread 0 stamps `%globaltimer` at its
phase boundaries into a buffer (`TRACE_SLOTS`); without it no code is added.

Fault path (`runtime/fault.py`): built with `fault` (the step's
`FaultAddresses`), the kernel's two waits are bounded. A wait here is one
CTA's own mbarrier: a KV tile landing (the consumer warps) or a stage released
by the consumers (the producer warp), each normally microseconds. The poll
loop is the plain wait's; every `CHECK_SPINS` polls a waiting thread reads the
clock (its wait's time counts from the first check) and the poison word.
Past `WAIT_LIMIT_NS` it claims the record (compare-and-swap of the claim word);
the winner writes the record's fields, fences at system scope, writes
`COMPLETE`, then traps. A thread that lost the claim, or saw the poison word
set by another kernel, waits (at most `COMPLETE_WAIT_NS`) for `COMPLETE` and
then traps, so no trap ends the grid before the record is complete. The kernel
issues no wgmma, so a `trap` costs its code nothing, and no warp exits on this
path: the trap ends the whole grid, peers waiting at a barrier included. The
wait sites, and the barriers still ahead of the warps that give up there:

    site                   edge  gives up            counted barriers ahead
    producer: stage free   1     the producer warp   none (barrier 1/all is
                                                     behind it)
    consumer: tile landed  2     each consumer warp  2/consumers, then the
                                                     cluster barrier (barrier
                                                     0 unsplit)

A warp at one of those barriers, or a CTA at its cluster barrier, waits for a
peer whose own wait is bounded: the peer's trap ends it, within
`WAIT_LIMIT_NS + COMPLETE_WAIT_NS` plus a check interval. With `fault_inject`
(tests only) each wait reads `FaultAddresses.inject` first; while it is
nonzero the wait's release is withheld and the wait gives up at its first
check. Without `fault` the waits are unchanged.

Constraints: SM90; 16 query heads and 2 KV heads of dimension 256; partial
rotary dimension 64 (NeoX halves, optional interleaved M-RoPE sections); FP8
E4M3 KV cache with per-tensor scales, token-major pages (`[blocks, tokens,
heads, K|V]`); 1 <= q <= 8 tokens per request, every request the same q.
"""

import ctypes
from functools import wraps
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import dsl_user_op

D = 256  # head dimension
HQ = 16  # query heads
HKV = 2  # KV heads
GQA = HQ // HKV  # query heads per KV head: one MMA n8 block
ROT = 64  # rotary dimension
QKV_K = HQ * 2 * D  # column of k in a qkv row (q and gate interleaved per head)
QKV_V = QKV_K + HKV * D
QKV_N = QKV_V + HKV * D
KV_ROW = 2 * D  # bytes of one token's K | V of one head in the FP8 cache
SROW = KV_ROW + 16  # stage row pitch: conflict-free K and V fragment loads
SWZ = 128  # bytes per 128B-swizzled line (the tensor-map loader's stage layout)
QP = 2 * D + 32  # fp16 query row pitch: conflict-free 8-byte loads
OP = 4 * D  # fp32 partial-output row pitch
LOG2E = 1.4426950408889634
NEG_INF = float("-inf")
# Phase timeline (diagnostic, `trace`): an int64 buffer whose first
# TRACE_HEADER bytes are a header with the u32 record counter at offset 0 (zero
# it before a run), then one record of TRACE_SLOTS int64 per CTA, claimed in
# arrival order (the CTAs of consecutive launches take consecutive ranges).
# Slots: 0 entry, 1 PDL wait returned, 2 first KV tile landed (0 if the CTA
# has none), 3 the CTA's tiles done, 4 thread 0's outputs stored, 5 exit (every
# warp of the CTA done), all `%globaltimer` ns by thread 0; 6 (smid << 32) |
# linear CTA id ((request * KV heads * groups + head group) * splits + split);
# 7 (cluster rank << 32) | the CTA's KV tiles.
TRACE_HEADER = 64
TRACE_SLOTS = 8

# The fault path (built with `fault`; see the module docstring).
WAIT_LIMIT_NS = 100_000_000  # a bounded wait gives up after 100 ms
CHECK_SPINS = 1024  # try_wait polls between reads of the clock and poison word
COMPLETE_WAIT_NS = 100_000_000  # a thread that did not claim waits this long
FAULT_COMPLETE = 2  # runtime/fault.py COMPLETE: the record's state word
# The record's `edge` field: which wait gave up.
EDGE_STAGE_FREE = 1  # the producer waits for the consumers to release a stage
EDGE_TILE_LANDED = 2  # the consumer warps wait for a KV tile to land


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
    operands are 32-bit, "l" 64-bit, "f" fp32."""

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
                elif kind == "f" and not isinstance(v, Float32):
                    v = Float32(v)
                values.append(v)
            return _ptx(code, constraints, values, result, not pure, loc=loc, ip=ip)

        return op

    return wrap


# global memory
@asm(Int32)
def ld_s32(addr):
    return "ld.global.b32 $0,[$1];", "=r,l,~{memory}", (addr,)


@asm(Int64)
def ld_s64(addr):
    return "ld.global.b64 $0,[$1];", "=l,l,~{memory}", (addr,)


@asm(Float32)
def ld_f32(addr):
    return "ld.global.f32 $0,[$1];", "=f,l,~{memory}", (addr,)


@asm(Uint32)
def ld_u16(addr):
    return (
        "{ .reg .b16 h; ld.global.b16 h,[$1]; cvt.u32.u16 $0,h; }",
        "=r,l,~{memory}",
        (addr,),
    )


@asm((Uint32, Uint32))
def ld_v2(addr):
    return "ld.global.v2.b32 {$0,$1},[$2];", "=r,=r,l,~{memory}", (addr,)


@asm((Uint32, Uint32, Uint32, Uint32))
def ld_v4(addr):
    return "ld.global.v4.b32 {$0,$1,$2,$3},[$4];", "=r,=r,=r,=r,l,~{memory}", (addr,)


# the phase timeline (`trace`)
@asm(Int64)
def gtimer():
    return "mov.u64 $0,%globaltimer;", "=l,~{memory}", ()


@asm(Int32)
def smid():
    return "mov.u32 $0,%smid;", "=r", ()


@asm(Int32)
def atom_inc(addr):
    return "atom.global.add.u32 $0,[$1],1;", "=r,l,~{memory}", (addr,)


@asm()
def st_s64(addr, v):
    return "st.global.b64 [$0],$1;", "l,l,~{memory}", (addr, v)


# the fault record (`runtime/fault.py`): device words at GPU scope, the record
# in pinned host memory (through its UVA view) at system scope
@asm(Int64)
def atom_cas_s64(addr, cmp, val):
    code = "atom.relaxed.gpu.global.cas.b64 $0,[$1],$2,$3;"
    return code, "=l,l,l,l,~{memory}", (addr, cmp, val)


@asm(Int64)
def ld_relaxed_gpu_s64(addr):
    return "ld.relaxed.gpu.global.b64 $0,[$1];", "=l,l,~{memory}", (addr,)


@asm(Int64)
def ld_relaxed_sys_s64(addr):
    return "ld.relaxed.sys.global.b64 $0,[$1];", "=l,l,~{memory}", (addr,)


@asm()
def st_relaxed_sys_s64(addr, v):
    return "st.relaxed.sys.global.b64 [$0],$1;", "l,l,~{memory}", (addr, v)


@asm()
def fence_sc_sys():
    return "fence.sc.sys;", "~{memory}", ()


@asm()
def nanosleep(ns):
    return "nanosleep.u32 $0;", "r,~{memory}", (ns,)


@asm((Float32, Float32, Float32, Float32))
def ld_v4f(addr):
    return "ld.global.v4.f32 {$0,$1,$2,$3},[$4];", "=f,=f,=f,=f,l,~{memory}", (addr,)


@asm()
def st_u32(addr, v):
    return "st.global.b32 [$0],$1;", "l,r,~{memory}", (addr, Uint32(v))


@asm()
def st_f32(addr, v):
    return "st.global.f32 [$0],$1;", "l,f,~{memory}", (addr, v)


@asm()
def st_v2(addr, a, b):
    return "st.global.v2.b32 [$0],{$1,$2};", "l,r,r,~{memory}", (addr, a, b)


# shared memory (32-bit addresses)
@asm(Uint32)
def lds_u32(addr):
    return "ld.shared.b32 $0,[$1];", "=r,r,~{memory}", (addr,)


@asm((Uint32, Uint32))
def lds_v2(addr):
    return "ld.shared.v2.b32 {$0,$1},[$2];", "=r,=r,r,~{memory}", (addr,)


@asm(Float32)
def lds_f32(addr):
    return "ld.shared.f32 $0,[$1];", "=f,r,~{memory}", (addr,)


@asm()
def sts_f32(addr, v):
    return "st.shared.f32 [$0],$1;", "r,f,~{memory}", (addr, v)


@asm()
def sts_v4(addr, a, b, c, d):
    return (
        "st.shared.v4.b32 [$0],{$1,$2,$3,$4};",
        "r,r,r,r,r,~{memory}",
        (addr, a, b, c, d),
    )


@asm()
def sts_v4f(addr, a, b, c, d):
    return (
        "st.shared.v4.f32 [$0],{$1,$2,$3,$4};",
        "r,f,f,f,f,~{memory}",
        (addr, a, b, c, d),
    )


@asm()
def sts_f16(addr, v):
    """One fp32 value rounded to fp16 and stored."""
    code = "{ .reg .b16 h; cvt.rn.f16.f32 h,$1; st.shared.b16 [$0],h; }"
    return code, "r,f,~{memory}", (addr, v)


# distributed shared memory
@asm(Int32, pure=True)
def mapa(addr, rank):
    return "mapa.shared::cluster.u32 $0,$1,$2;", "=r,r,r", (addr, rank)


@asm((Float32, Float32))
def ldc_v2(addr):
    return "ld.shared::cluster.v2.f32 {$0,$1},[$2];", "=f,=f,r,~{memory}", (addr,)


@asm((Float32, Float32, Float32, Float32))
def ldc_v4(addr):
    code = "ld.shared::cluster.v4.f32 {$0,$1,$2,$3},[$4];"
    return code, "=f,=f,=f,=f,r,~{memory}", (addr,)


# conversion and arithmetic
@asm((Float32, Float32), pure=True)
def unpack_bf16x2(word):
    return "shl.b32 $0,$2,16; and.b32 $1,$2,0xffff0000;", "=f,=f,r", (Uint32(word),)


@asm(Uint32, pure=True)
def pack_f16x2(lo, hi):
    return "cvt.rn.f16x2.f32 $0,$2,$1;", "=r,f,f", (lo, hi)


@asm(Uint32, pure=True)
def pack_bf16x2(lo, hi):
    return "cvt.rn.bf16x2.f32 $0,$2,$1;", "=r,f,f", (lo, hi)


@asm(Float32, pure=True)
def round_bf16(x):
    code = "{ .reg .b16 b; cvt.rn.bf16.f32 b,$1; cvt.f32.bf16 $0,b; }"
    return code, "=f,f", (x,)


@asm((Uint32, Uint32), pure=True)
def e4m3x4_to_f16x2x2(word):
    """Four E4M3 bytes -> (fp16x2 of bytes 0, 1; fp16x2 of bytes 2, 3). Exact."""
    code = "{ .reg .b16 xlo,xhi; mov.b32 {xlo,xhi},$2; "
    code += "cvt.rn.f16x2.e4m3x2 $0,xlo; cvt.rn.f16x2.e4m3x2 $1,xhi; }"
    return code, "=r,=r,r", (Uint32(word),)


@asm(Uint32, pure=True)
def f32x4_to_e4m3x4(a, b, c, d):
    """Four fp32 -> four E4M3 bytes (a in byte 0), round to nearest, saturating."""
    code = "{ .reg .b16 xlo,xhi; cvt.rn.satfinite.e4m3x2.f32 xlo,$2,$1; "
    code += "cvt.rn.satfinite.e4m3x2.f32 xhi,$4,$3; mov.b32 $0,{xlo,xhi}; }"
    return code, "=r,f,f,f,f", (a, b, c, d)


@asm(Uint32, pure=True)
def prmt(a, b, sel):
    return f"prmt.b32 $0,$1,$2,{sel};", "=r,r,r", (Uint32(a), Uint32(b))


@asm(Int32, pure=True)
def xor32(a, b):
    return "xor.b32 $0,$1,$2;", "=r,r,r", (a, b)


@asm(Float32, pure=True)
def fmax(a, b):
    return "max.f32 $0,$1,$2;", "=f,f,f", (a, b)


@asm(Float32, pure=True)
def ex2(x):
    return "ex2.approx.ftz.f32 $0,$1;", "=f,f", (x,)


@asm(Float32, pure=True)
def rsqrt_approx(x):
    return "rsqrt.approx.ftz.f32 $0,$1;", "=f,f", (x,)


@asm(Float32, pure=True)
def div_rn(a, b):
    return "div.rn.f32 $0,$1,$2;", "=f,f,f", (a, b)


@asm(Float32, pure=True)
def ue8m0_up(x):
    """The smallest power of two >= x (x > 0, finite), as
    `per_token_group_quant_fp8(use_ue8m0=True)` rounds its scales."""
    code = "{ .reg .b32 b, e, m; .reg .pred p; mov.b32 b,$1; "
    code += "and.b32 m,b,0x7fffff; shr.u32 e,b,23; and.b32 e,e,0xff; "
    code += "setp.ne.u32 p,m,0; @p add.u32 e,e,1; shl.b32 b,e,23; mov.b32 $0,b; }"
    return code, "=f,f", (x,)


@asm(Float32, pure=True)
def abs_f32(x):
    return "abs.f32 $0,$1;", "=f,f", (x,)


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


# barriers, bulk copies
@asm()
def bar_sync(bar_id, count):
    return f"bar.sync {bar_id},{count};", "~{memory}", ()


@asm()
def fence_proxy_async_global():
    return "fence.proxy.async.global;", "~{memory}", ()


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


@cute.jit
def mbar_wait(bar, parity):
    done = mbar_try_wait(bar, parity)
    spins = Int32(0)
    while done == 0:
        done = mbar_try_wait(bar, parity)
        spins = spins + 1
        if spins > (1 << 30):
            trap()


@asm()
def bulk_g2s(dst, src, nbytes, bar):
    code = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
    code += "[$0],[$1],$2,[$3];"
    return code, "r,l,r,r,~{memory}", (dst, src, Int32(nbytes), bar)


@asm()
def tma_load_4d(dst, tmap, c0, c1, c2, c3, bar):
    """One box of a 4-D tensor map (generic address of the map in global
    memory) into shared memory, completing `bar`'s transaction bytes."""
    code = "cp.async.bulk.tensor.4d.shared::cluster.global.tile"
    code += ".mbarrier::complete_tx::bytes [$0],[$1,{$2,$3,$4,$5}],[$6];"
    return code, "r,l,r,r,r,r,r,~{memory}", (dst, tmap, c0, c1, c2, c3, bar)


@asm()
def prefetch_tensormap(tmap):
    return "prefetch.tensormap [$0];", "l,~{memory}", (tmap,)


@asm()
def cp_async16(dst, src, nbytes):
    """16 bytes global -> shared (zero-filled past `nbytes`, 0 or 16)."""
    return (
        "cp.async.cg.shared.global [$0],[$1],16,$2;",
        "r,l,r,~{memory}",
        (dst, src, nbytes),
    )


@asm()
def cp_async_arrive(bar):
    """`bar` waits for this thread's earlier cp.async (pending count +1, then an
    arrival when they complete: no net arrival)."""
    return "cp.async.mbarrier.arrive.shared::cta.b64 [$0];", "r,~{memory}", (bar,)


@asm()
def fence_proxy_async_shared():
    return "fence.proxy.async.shared::cta;", "~{memory}", ()


@dsl_user_op
def smem_base(ptr, *, loc=None, ip=None):
    return Int32(ptr.toint(loc=loc, ip=ip))


@cute.jit
def warp_max(v):
    for i in cutlass.range_constexpr(5):
        v = fmax(v, cute.arch.shuffle_sync_bfly(v, offset=16 >> i))
    return v


@cute.jit
def warp_sum(v):
    for i in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=16 >> i)
    return v


# --------------------------------------------------------------------------- kernel


def smem_layout(q, warps, stages, pitch=SROW):
    rows = GQA * q
    tile = 16 * warps
    pp = 2 * tile + 16  # fp16 probability row pitch
    off = {}
    o = 0
    for name, size in (
        ("stage", stages * tile * pitch),
        ("q", rows * QP),
        ("p", 2 * rows * pp),
        ("rmax", 2 * warps * rows * 4),
        ("rsum", warps * rows * 4),
        ("mrow", rows * 4),
        ("ml", rows * 8),
        ("bars", 2 * stages * 8),
    ):
        off[name] = o
        o += (size + 127) // 128 * 128
    assert rows * OP <= stages * tile * pitch, "partial output must fit the stages"
    return off, o, pp


class FusedAttentionDecode:
    """One compiled kernel for `q` tokens per request, `splits` CTAs (one
    cluster) per (request, KV head, row group), `groups` row groups, `warps`
    consumer warps (tiles of 16 x warps tokens), a ring of `stages` KV tiles,
    and the output format."""

    def __init__(
        self,
        q,
        splits,
        warps=4,
        stages=4,
        out_fp8=True,
        cs_bf16=True,
        pdl=True,
        ue8m0=False,
        groups=1,
        prefetch=False,
        loader="bulk",
        trace_addr=0,
        fault=None,
        fault_inject=False,
    ):
        assert 1 <= q <= 8 and splits in (1, 2, 4, 8, 16) and warps in (4, 8)
        # How the producer brings a KV tile into shared memory:
        # - "bulk": one 512-byte bulk copy per token row (padded row pitch);
        # - "cpasync": 16-byte cp.async per lane, one row per warp instruction;
        # - "tmap": four boxes of a 4-D tensor map (128 bytes x tile rows each,
        #   128B swizzle), the consumers reading through the swizzle.
        assert loader in ("bulk", "cpasync", "tmap"), loader
        self.loader = loader
        assert q % groups == 0, "row groups split the query tokens evenly"
        self.q, self.splits, self.warps, self.stages = q, splits, warps, stages
        self.out_fp8, self.cs_bf16, self.pdl, self.ue8m0 = out_fp8, cs_bf16, pdl, ue8m0
        # Row groups: `groups` CTAs per (request, KV head, split), each taking
        # q / groups of the query tokens (all 8 heads of each). They read the
        # same KV tiles (the second read hits L2) and each writes the step's
        # K/V of its split itself (identical bytes), so no CTA waits on
        # another: more CTAs, less MMA work each, at small batch.
        self.groups = groups
        # Issue the TMA loads of tiles older than this step's tokens before the
        # PDL wait. Only for caches whose older tokens were all written in
        # earlier steps: a drafter layer whose context K/V an earlier kernel
        # of the same step writes must issue every tile after the wait.
        self.prefetch = prefetch
        # Diagnostic: the address of a phase-timeline buffer (TRACE_SLOTS), or 0.
        self.trace_addr = int(trace_addr)
        # The fault path: the step's `FaultAddresses` (runtime/fault.py), or
        # None for unbounded waits; `fault_inject` (tests only) withholds each
        # wait's release while the inject word is nonzero.
        assert fault is not None or not fault_inject, "fault_inject needs fault"
        self.fault, self.fault_inject = fault, bool(fault_inject)
        self.ql = q // groups
        self.rows = GQA * self.ql
        self.tile = 16 * warps
        self.dw = D // warps  # output dimensions per warp in the PV product
        self.cons = 32 * warps
        self.threads = self.cons + 32
        self.pitch = (
            KV_ROW if loader == "tmap" else SROW
        )  # bytes per token row in a stage
        self.sub = (
            self.tile * SWZ
        )  # one swizzled box: 128 bytes of every row of the tile
        self.off, self.smem_bytes, self.pp = smem_layout(
            self.ql, warps, stages, self.pitch
        )
        assert self.smem_bytes + 1024 <= 227 * 1024, self.smem_bytes

    @cute.jit
    def __call__(
        self,
        qkv: Int64,
        pos: Int64,
        cos_sin: Int64,
        qw: Int64,
        kw: Int64,
        kv: Int64,
        tmap: Int64,
        block_table: Int64,
        seq_lens: Int64,
        slots: Int64,
        out: Int64,
        out_scale: Int64,
        qkv_stride: Int32,
        pos_sm: Int32,
        pos_st: Int32,
        sec_h: Int32,
        sec_w: Int32,
        s_blk: Int64,
        s_tok: Int32,
        s_head: Int32,
        bt_stride: Int32,
        blk_size: Int32,
        t_pad: Int32,
        n_req: Int32,
        qmul: Float32,
        inv_k_scale: Float32,
        inv_v_scale: Float32,
        v_scale: Float32,
        eps: Float32,
        layer: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            qkv,
            pos,
            cos_sin,
            qw,
            kw,
            kv,
            tmap,
            block_table,
            seq_lens,
            slots,
            out,
            out_scale,
            qkv_stride,
            pos_sm,
            pos_st,
            sec_h,
            sec_w,
            s_blk,
            s_tok,
            s_head,
            bt_stride,
            blk_size,
            t_pad,
            qmul,
            inv_k_scale,
            inv_v_scale,
            v_scale,
            eps,
            layer,
        ).launch(
            grid=(self.splits, HKV * self.groups, n_req),
            block=(self.threads, 1, 1),
            cluster=[self.splits, 1, 1],
            # The kernel's own size (plus the allocator's 1024-byte alignment):
            # the DSL's default dynamic size would hold one CTA per SM.
            smem=self.smem_bytes + 1024,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        qkv: Int64,
        pos: Int64,
        cos_sin: Int64,
        qw: Int64,
        kw: Int64,
        kv: Int64,
        tmap: Int64,
        block_table: Int64,
        seq_lens: Int64,
        slots: Int64,
        out: Int64,
        out_scale: Int64,
        qkv_stride: Int32,
        pos_sm: Int32,
        pos_st: Int32,
        sec_h: Int32,
        sec_w: Int32,
        s_blk: Int64,
        s_tok: Int32,
        s_head: Int32,
        bt_stride: Int32,
        blk_size: Int32,
        t_pad: Int32,
        qmul: Float32,
        inv_k_scale: Float32,
        inv_v_scale: Float32,
        v_scale: Float32,
        eps: Float32,
        layer: Int32,
    ):
        Q: cutlass.Constexpr = self.q
        S: cutlass.Constexpr = self.splits
        W: cutlass.Constexpr = self.warps
        ST: cutlass.Constexpr = self.stages
        TILE: cutlass.Constexpr = self.tile
        tid, _, _ = cute.arch.thread_idx()
        s, hg, r = cute.arch.block_idx()
        h = hg // self.groups
        rg = hg % self.groups
        warp = tid // 32
        lane = tid % 32
        TRACE: cutlass.Constexpr = self.trace_addr != 0
        rec: Any = None  # thread 0's trace record (Int64 in trace builds)
        if const_expr(TRACE):
            g0 = gtimer()
            rec = Int64(0)
            if tid == 0:
                rec = Int64(self.trace_addr + TRACE_HEADER) + Int64(
                    atom_inc(Int64(self.trace_addr))
                ) * (TRACE_SLOTS * 8)

        smem = cutlass.utils.SmemAllocator()
        raw = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout(self.smem_bytes), byte_alignment=1024
        )
        base = smem_base(raw.iterator)
        full0 = base + self.off["bars"]
        empty0 = full0 + 8 * ST
        if tid == 0:
            for i in cutlass.range_constexpr(ST):
                mbar_init(full0 + 8 * i, 1)
                mbar_init(empty0 + 8 * i, W)
            mbar_fence_init()
        cute.arch.barrier()

        # Without prefetch nothing written in this step is read before the PDL
        # wait, `seq_lens` included: a drafter's are written earlier in the
        # same step.
        if const_expr(not self.prefetch):
            cute.arch.griddepcontrol_wait()
            if const_expr(TRACE):  # noqa: SIM102
                if tid == 0:
                    st_s64(rec + 8, gtimer())
        # The split's tiles. Every CTA of the cluster sees the same request.
        L = ld_s32(seq_lens + Int64(r) * 4)
        nt = Int32(0)
        if L > 0:
            nt = (L + TILE - 1) // TILE
        t0 = s * nt // S
        t1 = (s + 1) * nt // S
        new_lo = L - Q
        if new_lo < 0:
            new_lo = Int32(0)
        tn = new_lo // TILE  # first tile holding a token of this step
        bt_row = block_table + Int64(r) * Int64(bt_stride) * 4

        if warp == W:
            self.producer(
                lane,
                h,
                L,
                t0,
                t1,
                tn,
                base,
                full0,
                empty0,
                kv,
                s_blk,
                s_tok,
                s_head,
                bt_row,
                blk_size,
                tmap,
                layer=layer,
            )
        else:
            self.consumer(
                warp,
                lane,
                s,
                h,
                r,
                rg * self.ql,
                L,
                t0,
                t1,
                new_lo,
                base,
                full0,
                empty0,
                qkv,
                pos,
                cos_sin,
                qw,
                kw,
                kv,
                slots,
                qkv_stride,
                pos_sm,
                pos_st,
                sec_h,
                sec_w,
                s_blk,
                s_tok,
                s_head,
                blk_size,
                qmul,
                inv_k_scale,
                inv_v_scale,
                eps,
                rec=rec,
                layer=layer,
            )
            if const_expr(TRACE):  # noqa: SIM102
                if tid == 0:
                    st_s64(rec + 24, gtimer())

        # Every CTA of the cluster holds its partial rows; combine them.
        if const_expr(S > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            cute.arch.barrier()
        if warp < W:
            self.combine(
                warp,
                lane,
                s,
                h,
                r,
                rg * self.ql,
                base,
                qkv,
                out,
                out_scale,
                qkv_stride,
                t_pad,
                v_scale,
            )
            if const_expr(TRACE):  # noqa: SIM102
                if tid == 0:
                    st_s64(rec + 32, gtimer())
        if const_expr(S > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            if const_expr(TRACE):
                cute.arch.barrier()  # "exit" covers every warp's stores
        if const_expr(TRACE):  # noqa: SIM102
            if tid == 0:
                cta = (r * (HKV * self.groups) + hg) * S + s
                st_s64(rec, g0)
                st_s64(rec + 40, gtimer())
                st_s64(rec + 48, (Int64(smid()) << 32) | Int64(cta))
                st_s64(rec + 56, (Int64(s) << 32) | Int64(t1 - t0))

    # ------------------------------------------------------------ producer
    @cute.jit
    def issue(
        self,
        lane,
        k,
        st,
        L,
        h,
        base,
        full0,
        kv,
        s_blk,
        s_tok,
        s_head,
        bt_row,
        blk_size,
        tmap,
        win,
        page0,
    ):
        """Tile k (tokens k*TILE ...) of the request into stage `st`."""
        blk = self.page_of(k * self.tile, win, page0, bt_row, blk_size)
        if const_expr(self.loader == "tmap"):
            self.issue_tmap(lane, k, st, h, base, full0, blk, blk_size, tmap)
        elif const_expr(self.loader == "cpasync"):
            self.issue_cpasync(
                lane, k, st, L, h, base, full0, kv, s_blk, s_tok, s_head, blk, blk_size
            )
        else:
            self.issue_bulk(
                lane, k, st, L, h, base, full0, kv, s_blk, s_tok, s_head, blk, blk_size
            )

    @cute.jit
    def page_of(self, pos0, win, page0, bt_row, blk_size):
        """Cache block of token pos0, from the block-table window `win` (lane j
        holds the request's page page0 + j) when it covers the page; every lane
        of the warp must call this."""
        pg = pos0 // blk_size
        d = pg - page0
        blk = cute.arch.shuffle_sync(win, d % 32)
        if d >= 32:
            blk = ld_s32(bt_row + Int64(pg) * 4)
        return blk

    @cute.jit
    def issue_tmap(self, lane, k, st, h, base, full0, blk, blk_size, tmap):
        """Four boxes (128 bytes of each of the tile's rows: K low, K high, V
        low, V high) from one lane. Every row of the tile lands, including rows
        past the sequence (they are real cache bytes of the page); the
        consumers mask those keys and zero those values."""
        TILE: cutlass.Constexpr = self.tile
        if lane == 0:
            pos0 = k * TILE
            dst = base + self.off["stage"] + st * (TILE * KV_ROW)
            full = full0 + 8 * st
            mbar_arrive_tx(full, TILE * KV_ROW)
            for c in cutlass.range_constexpr(KV_ROW // SWZ):
                tma_load_4d(
                    dst + c * self.sub, tmap, c * SWZ, h, pos0 % blk_size, blk, full
                )

    @cute.jit
    def issue_cpasync(
        self, lane, k, st, L, h, base, full0, kv, s_blk, s_tok, s_head, blk, blk_size
    ):
        """One 512-byte row per warp instruction, 16 bytes per lane; rows past
        the sequence are zero-filled."""
        TILE: cutlass.Constexpr = self.tile
        pos0 = k * TILE
        rows = L - pos0
        if rows > TILE:
            rows = Int32(TILE)
        dst = base + self.off["stage"] + st * (TILE * SROW) + lane * 16
        full = full0 + 8 * st
        src = (
            kv
            + Int64(blk) * s_blk
            + Int64(pos0 % blk_size) * Int64(s_tok)
            + Int64(h * s_head)
        )
        src = src + Int64(lane * 16)
        for row in cutlass.range_constexpr(TILE):
            nb = Int32(16)
            off = Int64(row) * Int64(s_tok)
            if row >= rows:
                nb = Int32(0)
                off = Int64(0)
            cp_async16(dst + row * SROW, src + off, nb)
        cp_async_arrive(full)
        cute.arch.sync_warp()
        if lane == 0:
            mbar_arrive(full)

    @cute.jit
    def issue_bulk(
        self, lane, k, st, L, h, base, full0, kv, s_blk, s_tok, s_head, blk, blk_size
    ):
        """One bulk copy per row; V of rows past the sequence zeroed."""
        TILE: cutlass.Constexpr = self.tile
        pos0 = k * TILE
        rows = L - pos0
        if rows > TILE:
            rows = Int32(TILE)
        dst = base + self.off["stage"] + st * (TILE * SROW)
        full = full0 + 8 * st
        if rows < TILE:
            # V rows past the sequence: zero, so that P = 0 never meets a NaN code.
            for rr in cutlass.range_constexpr(TILE // 32):
                row = lane + 32 * rr
                if row >= rows:
                    for c in cutlass.range_constexpr(D // 16):
                        z = Uint32(0)
                        sts_v4(dst + row * SROW + D + 16 * c, z, z, z, z)
        cute.arch.sync_warp()
        if lane == 0:
            mbar_arrive_tx(full, rows * KV_ROW)
        cute.arch.sync_warp()
        src = (
            kv
            + Int64(blk) * s_blk
            + Int64(pos0 % blk_size) * Int64(s_tok)
            + Int64(h * s_head)
        )
        for rr in cutlass.range_constexpr(TILE // 32):
            row = lane + 32 * rr
            if row < rows:
                bulk_g2s(
                    dst + row * SROW, src + Int64(row) * Int64(s_tok), KV_ROW, full
                )

    @cute.jit
    def wait(self, bar, parity, edge, row, value, layer):
        """`mbar_wait`, bounded when built with `fault` (the module docstring):
        `edge`, `row` (the stage), the parity and `value` (the tile) go to the
        record if this wait gives up."""
        if const_expr(self.fault is None):
            mbar_wait(bar, parity)
        else:
            # A test build (`fault_inject`) withholds this wait's release
            # while the inject word is nonzero, and gives up at the first
            # check as if its time had run out.
            held = Int32(0)
            if const_expr(self.fault_inject):  # noqa: SIM102
                if ld_relaxed_gpu_s64(Int64(self.fault.inject)) != Int64(0):
                    held = Int32(1)
            # The poll loop is the plain wait's (one counter); the clock
            # starts at the first check, so a wait that lands within
            # `CHECK_SPINS` polls reads neither the clock nor poison.
            ready = mbar_try_wait(bar, parity) * (1 - held)
            polls = Int32(0)
            t_start = Int64(0)
            while ready == 0:
                ready = mbar_try_wait(bar, parity) * (1 - held)
                polls = polls + 1
                if polls == CHECK_SPINS:
                    polls = Int32(0)
                    if ready == 0:
                        now = gtimer()
                        if t_start == Int64(0):
                            t_start = now
                        poison = ld_relaxed_gpu_s64(Int64(self.fault.poison))
                        stop = held
                        own = held
                        if now - t_start > Int64(WAIT_LIMIT_NS):
                            stop = Int32(1)
                            own = Int32(1)
                        if poison != Int64(0):
                            stop = Int32(1)
                            own = Int32(0)
                        if stop != 0:
                            self.give_up(own, edge, row, parity, value, layer)

    @cute.jit
    def give_up(self, own, edge, row, word, value, layer):
        """End the grid with a complete fault record (runtime/fault.py, item 3:
        this kernel issues no wgmma). `own`: this thread's wait expired, so it
        claims the record; the winner writes the fields, fences at system
        scope and writes the state word. Every other thread (lost the claim, or
        saw another kernel's poison) waits, bounded, for the state word. Then
        `trap`."""
        fa = self.fault
        rec = Int64(fa.record)
        won = Int32(0)
        if own != 0:  # noqa: SIM102
            if atom_cas_s64(Int64(fa.claim), Int64(0), Int64(1)) == Int64(0):
                won = Int32(1)
        if won != 0:
            s, hg, r = cute.arch.block_idx()
            cta = (r * (HKV * self.groups) + hg) * self.splits + s
            st_relaxed_sys_s64(rec + 8, Int64(fa.kernel))
            st_relaxed_sys_s64(rec + 16, Int64(layer))
            st_relaxed_sys_s64(rec + 24, Int64(edge))
            st_relaxed_sys_s64(rec + 32, Int64(row))
            st_relaxed_sys_s64(rec + 40, Int64(word))
            st_relaxed_sys_s64(rec + 48, Int64(value))
            st_relaxed_sys_s64(rec + 56, Int64(cta))
            st_relaxed_sys_s64(rec + 64, Int64(0))  # epoch: not a persistent kernel
            fence_sc_sys()
            st_relaxed_sys_s64(rec, Int64(FAULT_COMPLETE))
            fence_sc_sys()  # the state word is out before the trap
        else:
            t_lost = gtimer()
            pending = Int32(1)
            while pending != 0:
                if ld_relaxed_sys_s64(rec) == Int64(FAULT_COMPLETE):
                    pending = Int32(0)
                else:
                    if gtimer() - t_lost > Int64(COMPLETE_WAIT_NS):
                        pending = Int32(0)
                    else:
                        nanosleep(1000)
        trap()

    @cute.jit
    def producer(
        self,
        lane,
        h,
        L,
        t0,
        t1,
        tn,
        base,
        full0,
        empty0,
        kv,
        s_blk,
        s_tok,
        s_head,
        bt_row,
        blk_size,
        tmap,
        layer: Any = None,
    ):
        ST: cutlass.Constexpr = self.stages
        NT: cutlass.Constexpr = self.threads
        TILE: cutlass.Constexpr = self.tile
        if const_expr(self.loader == "tmap"):  # noqa: SIM102
            if lane == 0:
                prefetch_tensormap(tmap)
        # The split's block-table window, one load per lane: lane j holds page
        # page0 + j of the request (pages past the sequence are not read).
        # Without prefetch the kernel has passed the PDL wait already; with it,
        # the window (written before this step) is loaded before the wait.
        page0 = t0 * TILE // blk_size
        n_pages = (L + blk_size - 1) // blk_size
        win = Int32(0)
        if const_expr(not self.prefetch):
            cute.arch.griddepcontrol_wait()
        if page0 + lane < n_pages:
            win = ld_s32(bt_row + Int64(page0 + lane) * 4)
        n_old = tn - t0
        if t1 < tn:
            n_old = t1 - t0
        if n_old < 0:
            n_old = Int32(0)
        n_pre = n_old
        if const_expr(not self.prefetch):
            n_pre = Int32(0)
        if n_pre > ST:
            n_pre = Int32(ST)
        # Tiles of earlier steps' tokens: before the consumers' PDL wait.
        for i in cutlass.range(n_pre, unroll=1):
            self.issue(
                lane,
                t0 + i,
                i,
                L,
                h,
                base,
                full0,
                kv,
                s_blk,
                s_tok,
                s_head,
                bt_row,
                blk_size,
                tmap,
                win,
                page0,
            )
        # The consumers have written this step's K/V (if this split holds any).
        bar_sync(1, NT)
        for j in cutlass.range(t1 - t0 - n_pre, unroll=1):
            i = n_pre + j
            st = i % ST
            if i >= ST:
                self.wait(
                    empty0 + 8 * st,
                    ((i // ST) - 1) % 2,
                    EDGE_STAGE_FREE,
                    st,
                    t0 + i,
                    layer,
                )
            self.issue(
                lane,
                t0 + i,
                st,
                L,
                h,
                base,
                full0,
                kv,
                s_blk,
                s_tok,
                s_head,
                bt_row,
                blk_size,
                tmap,
                win,
                page0,
            )
        cute.arch.griddepcontrol_launch_dependents()

    # ------------------------------------------------------------ consumers
    @cute.jit
    def rope_table(self, lane, cos_sin, pos, pos_sm, pos_st, token, sec_h, sec_w, cs):
        """cs[e], cs[8 + e] = cos, sin of rotary pair j = 8 (lane % 4) + e of
        `token` (used on lanes 0-7). Interleaved M-RoPE: pair j takes the h
        position if j % 3 == 1 and j < 3 sec_h, the w position if j % 3 == 2
        and j < 3 sec_w, else t (1-D positions: pos_sm = 0, sections 0). Each
        stage's loads are all issued before any is used."""
        tb = Int64(token) * Int64(pos_st) * 8
        p0 = ld_s64(pos + tb)
        p1 = ld_s64(pos + tb + Int64(pos_sm) * 8)
        p2 = ld_s64(pos + tb + Int64(pos_sm) * 16)
        j0 = (lane % 4) * 8
        tabs = []
        ps = (p0, p1, p2)
        for pi in cutlass.range_constexpr(3):
            p = ps[pi]
            if const_expr(self.cs_bf16):
                row = cos_sin + p * (ROT * 2) + Int64(j0) * 2
                tabs.append((ld_v4(row), ld_v4(row + ROT)))
            else:
                row = cos_sin + p * (ROT * 4) + Int64(j0) * 4
                tabs.append(
                    (
                        (ld_v4f(row), ld_v4f(row + 16)),
                        (ld_v4f(row + ROT * 2), ld_v4f(row + ROT * 2 + 16)),
                    )
                )
        vals = []
        for ti in cutlass.range_constexpr(3):
            c_w, s_w = tabs[ti]
            cv = []
            sv = []
            if const_expr(self.cs_bf16):
                for k in cutlass.range_constexpr(4):
                    a, b = unpack_bf16x2(c_w[k])
                    cv += [a, b]
                    a, b = unpack_bf16x2(s_w[k])
                    sv += [a, b]
            else:
                cv = list(c_w[0]) + list(c_w[1])
                sv = list(s_w[0]) + list(s_w[1])
            vals.append((cv, sv))
        for e in cutlass.range_constexpr(8):
            j = j0 + e
            cs[e] = vals[0][0][e]
            cs[8 + e] = vals[0][1][e]
            if j % 3 == 1:  # noqa: SIM102
                if j < 3 * sec_h:
                    cs[e] = vals[1][0][e]
                    cs[8 + e] = vals[1][1][e]
            if j % 3 == 2:  # noqa: SIM102
                if j < 3 * sec_w:
                    cs[e] = vals[2][0][e]
                    cs[8 + e] = vals[2][1][e]

    @cute.jit
    def norm_rope(self, lane, wv, cs, eps, x, k_round):
        """Gemma RMSNorm (weights already 1 + w, fp32) of one 256-wide head row
        held 8 per lane, then the partial NeoX RoPE on dimensions [0, 64)
        (lanes 0-3 hold dims 0-31, lanes 4-7 dims 32-63). `k_round` rounds to
        bf16 where the stock kernel stores (the cache path)."""
        ss = Float32(0.0)
        for e in cutlass.range_constexpr(8):
            ss = ss + x[e] * x[e]
        ss = warp_sum(ss)
        inv = rsqrt_approx(ss / D + eps)
        for e in cutlass.range_constexpr(8):
            v = x[e] * inv * wv[e]
            if const_expr(k_round):
                v = round_bf16(v)
            x[e] = v
        for e in cutlass.range_constexpr(8):
            other = cute.arch.shuffle_sync_bfly(x[e], offset=4)
            if lane < 8:
                v = x[e] * cs[e] + other * cs[8 + e]
                if lane < 4:
                    v = x[e] * cs[e] - other * cs[8 + e]
                if const_expr(k_round):
                    v = round_bf16(v)
                x[e] = v

    @cute.jit
    def unpack_row(self, words, x):
        for i in cutlass.range_constexpr(4):
            lo, hi = unpack_bf16x2(words[i])
            x[2 * i] = lo
            x[2 * i + 1] = hi

    @cute.jit
    def consumer(
        self,
        warp,
        lane,
        s,
        h,
        r,
        q0,
        L,
        t0,
        t1,
        new_lo,
        base,
        full0,
        empty0,
        qkv,
        pos,
        cos_sin,
        qw,
        kw,
        kv,
        slots,
        qkv_stride,
        pos_sm,
        pos_st,
        sec_h,
        sec_w,
        s_blk,
        s_tok,
        s_head,
        blk_size,
        qmul,
        inv_k_scale,
        inv_v_scale,
        eps,
        rec: Any = None,
        layer: Any = None,
    ):
        Q: cutlass.Constexpr = self.q
        W: cutlass.Constexpr = self.warps
        ST: cutlass.Constexpr = self.stages
        TILE: cutlass.Constexpr = self.tile
        NT: cutlass.Constexpr = self.threads
        CONS: cutlass.Constexpr = self.cons
        TRACE: cutlass.Constexpr = self.trace_addr != 0
        ROWS: cutlass.Constexpr = self.rows
        QL: cutlass.Constexpr = self.ql
        NB: cutlass.Constexpr = self.ql  # n8 blocks: one per query token of this CTA
        DW: cutlass.Constexpr = self.dw
        NBLK: cutlass.Constexpr = self.dw // 16
        PP: cutlass.Constexpr = self.pp
        off = self.off
        g = lane // 4
        t = lane % 4
        q_s = base + off["q"]
        x = cute.make_rmem_tensor(8, Float32)
        cs = cute.make_rmem_tensor(16, Float32)
        xw = cute.make_rmem_tensor(4 * GQA, Uint32)
        # Ahead of griddepcontrol.wait, only what was written before this
        # step's graph launched: the q/k norm weights. Positions, slot
        # mappings and the qkv rows are read after it (the MTP draft-decode
        # graph rewrites positions and slot mappings in-graph). See the
        # package README, "PDL ordering".
        qw0 = ld_v4f(qw + Int64(lane) * 32)
        qw1 = ld_v4f(qw + Int64(lane) * 32 + 16)
        kw0 = ld_v4f(kw + Int64(lane) * 32)
        kw1 = ld_v4f(kw + Int64(lane) * 32 + 16)
        qwv = list(qw0) + list(qw1)
        kwv = list(kw0) + list(kw1)

        cute.arch.griddepcontrol_wait()
        if const_expr(TRACE and self.prefetch):  # noqa: SIM102
            if warp + lane == 0:
                st_s64(rec + 8, gtimer())

        # ---- one pass over the request's Q tokens (warp w takes tokens w,
        # w + W, ...): the query rows of this CTA's row group (fp16 [row][d],
        # row = token * 8 + head, normalized and rotated) and, for tokens whose
        # position falls in this split, the token's K and V (normalized and
        # rotated K, both FP8) into the cache. Every load of a token is issued
        # before any is used; its query rows and its key share one RoPE table.
        p_lo = new_lo
        if p_lo < t0 * TILE:
            p_lo = t0 * TILE
        p_hi = L
        if p_hi > t1 * TILE:
            p_hi = t1 * TILE
        i_lo = p_lo - (L - Q)  # the request's tokens [i_lo, i_hi) write K/V here
        i_hi = p_hi - (L - Q)
        kvw = cute.make_rmem_tensor(8, Uint32)
        for ii in cutlass.range_constexpr((Q + W - 1) // W):
            ti = warp + W * ii
            in_q = Int32(0)
            if ti >= q0:  # noqa: SIM102
                if ti < q0 + QL:
                    in_q = Int32(1)
            in_kv = Int32(0)
            if ti >= i_lo:  # noqa: SIM102
                if ti < i_hi:
                    in_kv = Int32(1)
            if ti >= Q:
                in_q = Int32(0)
                in_kv = Int32(0)
            if in_q + in_kv > 0:
                token = r * Q + ti
                trow = qkv + Int64(token) * Int64(qkv_stride) * 2
                if in_q == 1:
                    src = trow + Int64(h * GQA * 2 * D + lane * 8) * 2
                    for hh in cutlass.range_constexpr(GQA):
                        a0, a1, a2, a3 = ld_v4(src + hh * (2 * D * 2))
                        xw[4 * hh] = a0
                        xw[4 * hh + 1] = a1
                        xw[4 * hh + 2] = a2
                        xw[4 * hh + 3] = a3
                if in_kv == 1:
                    # Every CTA of a row group writes the same bytes: each one
                    # reads back the tiles it wrote, so none waits on another.
                    for e in cutlass.range_constexpr(2):
                        col = QKV_K + e * (QKV_V - QKV_K) + h * D + lane * 8
                        c0, c1, c2, c3 = ld_v4(trow + Int64(col) * 2)
                        kvw[4 * e] = c0
                        kvw[4 * e + 1] = c1
                        kvw[4 * e + 2] = c2
                        kvw[4 * e + 3] = c3
                slot = ld_s64(slots + Int64(token) * 8)
                self.rope_table(
                    lane, cos_sin, pos, pos_sm, pos_st, token, sec_h, sec_w, cs
                )
                if in_q == 1:
                    for hh in cutlass.range_constexpr(GQA):
                        self.unpack_row(
                            (
                                xw[4 * hh],
                                xw[4 * hh + 1],
                                xw[4 * hh + 2],
                                xw[4 * hh + 3],
                            ),
                            x,
                        )
                        self.norm_rope(lane, qwv, cs, eps, x, False)
                        sts_v4(
                            q_s + (GQA * (ti - q0) + hh) * QP + lane * 16,
                            pack_f16x2(x[0], x[1]),
                            pack_f16x2(x[2], x[3]),
                            pack_f16x2(x[4], x[5]),
                            pack_f16x2(x[6], x[7]),
                        )
                if in_kv == 1:
                    self.unpack_row((kvw[0], kvw[1], kvw[2], kvw[3]), x)
                    self.norm_rope(lane, kwv, cs, eps, x, True)
                    k_lo = f32x4_to_e4m3x4(
                        x[0] * inv_k_scale,
                        x[1] * inv_k_scale,
                        x[2] * inv_k_scale,
                        x[3] * inv_k_scale,
                    )
                    k_hi = f32x4_to_e4m3x4(
                        x[4] * inv_k_scale,
                        x[5] * inv_k_scale,
                        x[6] * inv_k_scale,
                        x[7] * inv_k_scale,
                    )
                    self.unpack_row((kvw[4], kvw[5], kvw[6], kvw[7]), x)
                    v_lo = f32x4_to_e4m3x4(
                        x[0] * inv_v_scale,
                        x[1] * inv_v_scale,
                        x[2] * inv_v_scale,
                        x[3] * inv_v_scale,
                    )
                    v_hi = f32x4_to_e4m3x4(
                        x[4] * inv_v_scale,
                        x[5] * inv_v_scale,
                        x[6] * inv_v_scale,
                        x[7] * inv_v_scale,
                    )
                    if slot >= 0:
                        blk = slot // Int64(blk_size)
                        dst = (
                            kv
                            + blk * s_blk
                            + (slot - blk * Int64(blk_size)) * Int64(s_tok)
                        )
                        dst = dst + Int64(h * s_head + lane * 8)
                        st_v2(dst, k_lo, k_hi)
                        st_v2(dst + D, v_lo, v_hi)
        fence_proxy_async_global()
        bar_sync(1, NT)

        # ---- main loop over the split's tiles
        acc = cute.make_rmem_tensor((NB, 4), Float32)
        o = cute.make_rmem_tensor((NBLK, NB, 4), Float32)
        m = cute.make_rmem_tensor((NB, 2), Float32)
        lsum = cute.make_rmem_tensor((NB, 2), Float32)
        o.fill(0.0)
        m.fill(NEG_INF)
        lsum.fill(0.0)
        dbase = DW * warp
        TMAP: cutlass.Constexpr = self.loader == "tmap"
        RP: cutlass.Constexpr = (
            SWZ if TMAP else SROW
        )  # row pitch within a stage (or a box)
        SUB: cutlass.Constexpr = self.sub
        gx = g * 16
        # Tensor-map stages hold four 128B-swizzled boxes (K lo, K hi, V lo, V
        # hi): 16-byte unit u of row r sits at unit u ^ (r % 8). Offsets of this
        # thread's V words in rows 2t and 2t + 1 of a 16-row group (rows + 8
        # share the swizzle).
        voff = cute.make_rmem_tensor(NBLK, Int32)
        if const_expr(TMAP):
            for pr in cutlass.range_constexpr(NBLK // 2):
                vb = dbase + 32 * pr
                vsub = 2 * SUB + (vb // SWZ) * SUB
                u0 = ((vb % SWZ) // 16 + g // 4) * 16
                for e in cutlass.range_constexpr(2):
                    rr = 2 * t + e
                    voff[2 * pr + e] = (
                        vsub + rr * SWZ + xor32(u0, rr * 16) + 4 * (g % 4)
                    )
        for i in cutlass.range(t1 - t0, unroll=1):
            k = t0 + i
            st = i % ST
            par = i % 2
            self.wait(full0 + 8 * st, (i // ST) % 2, EDGE_TILE_LANDED, st, k, layer)
            if const_expr(TRACE):  # noqa: SIM102
                if i + warp + lane == 0:
                    st_s64(rec + 16, gtimer())
            sb = base + off["stage"] + st * (TILE * self.pitch)
            if const_expr(TMAP):
                # The boxes bring every row of the page's tile: zero V past the
                # sequence (P = 0 must never meet a NaN code), before the PV
                # product (after the next consumer barrier).
                rows_left = L - k * TILE
                if rows_left < TILE:
                    for e in cutlass.range_constexpr(TILE * 2 * (SWZ // 16) // CONS):
                        idx = warp * 32 + lane + CONS * e
                        line = idx // (SWZ // 16)
                        if line % TILE >= rows_left:
                            z = Uint32(0)
                            sts_v4(
                                sb + 2 * SUB + line * SWZ + (idx % (SWZ // 16)) * 16,
                                z,
                                z,
                                z,
                                z,
                            )
                    fence_proxy_async_shared()  # before TMA rewrites this stage
            # S^T[token, row] for this warp's 16 tokens
            acc.fill(0.0)
            krow = sb + (16 * warp + g) * RP + 4 * t
            for kk in cutlass.range_constexpr(D // 16):
                if const_expr(TMAP):
                    ka = krow + (kk // 8) * SUB + xor32(Int32((kk % 8) * 16), gx)
                else:
                    ka = krow + 16 * kk
                a0, a2 = e4m3x4_to_f16x2x2(lds_u32(ka))
                a1, a3 = e4m3x4_to_f16x2x2(lds_u32(ka + 8 * RP))
                for j in cutlass.range_constexpr(NB):
                    b0, b1 = lds_v2(q_s + (8 * j + g) * QP + 32 * kk + 8 * t)
                    c0, c1, c2, c3 = mma_f16(
                        a0,
                        a1,
                        a2,
                        a3,
                        b0,
                        b1,
                        acc[j, 0],
                        acc[j, 1],
                        acc[j, 2],
                        acc[j, 3],
                    )
                    acc[j, 0] = c0
                    acc[j, 1] = c1
                    acc[j, 2] = c2
                    acc[j, 3] = c3
            # scale, causal mask, this warp's row maxima
            p0 = k * TILE + 16 * warp + g
            rmax = base + off["rmax"] + par * (W * ROWS * 4)
            for j in cutlass.range_constexpr(NB):
                lim = L - Q + q0 + j
                for z in cutlass.range_constexpr(4):
                    v = acc[j, z] * qmul
                    if p0 + 8 * (z // 2) > lim:
                        v = Float32(NEG_INF)
                    acc[j, z] = v
                for e in cutlass.range_constexpr(2):
                    mx = fmax(acc[j, e], acc[j, e + 2])
                    mx = fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=4))
                    mx = fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=8))
                    mx = fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=16))
                    if g == 0:
                        sts_f32(rmax + (warp * ROWS + 8 * j + 2 * t + e) * 4, mx)
            bar_sync(2, CONS)
            # new maxima, rescale, probabilities -> fp16 P[row][token]
            ps = base + off["p"] + par * (ROWS * PP)
            for j in cutlass.range_constexpr(NB):
                for e in cutlass.range_constexpr(2):
                    rowi = 8 * j + 2 * t + e
                    mt = m[j, e]
                    for ww in cutlass.range_constexpr(W):
                        mt = fmax(mt, lds_f32(rmax + (ww * ROWS + rowi) * 4))
                    alpha = Float32(1.0)
                    if mt > Float32(NEG_INF):
                        alpha = ex2(m[j, e] - mt)
                    m[j, e] = mt
                    pa = Float32(0.0)
                    pb = Float32(0.0)
                    if mt > Float32(NEG_INF):
                        pa = ex2(acc[j, e] - mt)
                        pb = ex2(acc[j, e + 2] - mt)
                    lsum[j, e] = lsum[j, e] * alpha + pa + pb
                    for b in cutlass.range_constexpr(NBLK):
                        o[b, j, e] = o[b, j, e] * alpha
                        o[b, j, e + 2] = o[b, j, e + 2] * alpha
                    sts_f16(ps + rowi * PP + (16 * warp + g) * 2, pa)
                    sts_f16(ps + rowi * PP + (16 * warp + g + 8) * 2, pb)
            bar_sync(2, CONS)
            # O^T[d, row] += V^T[d, token] P^T[token, row] over the tile, this warp's d
            for kk in cutlass.range_constexpr(TILE // 16):
                vrow = sb + (16 * kk + 2 * t) * SROW + D + dbase + 4 * g
                vt = sb + 16 * kk * SWZ
                for pr in cutlass.range_constexpr(NBLK // 2):
                    if const_expr(TMAP):
                        w0 = lds_u32(vt + voff[2 * pr])
                        w1 = lds_u32(vt + voff[2 * pr + 1])
                        w2 = lds_u32(vt + 8 * SWZ + voff[2 * pr])
                        w3 = lds_u32(vt + 8 * SWZ + voff[2 * pr + 1])
                    else:
                        w0 = lds_u32(vrow + 32 * pr)
                        w1 = lds_u32(vrow + SROW + 32 * pr)
                        w2 = lds_u32(vrow + 8 * SROW + 32 * pr)
                        w3 = lds_u32(vrow + 9 * SROW + 32 * pr)
                    x01a, x01b = e4m3x4_to_f16x2x2(prmt(w0, w1, 0x5140))
                    x23a, x23b = e4m3x4_to_f16x2x2(prmt(w0, w1, 0x7362))
                    y01a, y01b = e4m3x4_to_f16x2x2(prmt(w2, w3, 0x5140))
                    y23a, y23b = e4m3x4_to_f16x2x2(prmt(w2, w3, 0x7362))
                    for j in cutlass.range_constexpr(NB):
                        prow = ps + (8 * j + g) * PP + (16 * kk + 2 * t) * 2
                        b0 = lds_u32(prow)
                        b1 = lds_u32(prow + 16)
                        ba = 2 * pr
                        c0, c1, c2, c3 = mma_f16(
                            x01a,
                            x01b,
                            y01a,
                            y01b,
                            b0,
                            b1,
                            o[ba, j, 0],
                            o[ba, j, 1],
                            o[ba, j, 2],
                            o[ba, j, 3],
                        )
                        o[ba, j, 0] = c0
                        o[ba, j, 1] = c1
                        o[ba, j, 2] = c2
                        o[ba, j, 3] = c3
                        bb = 2 * pr + 1
                        c0, c1, c2, c3 = mma_f16(
                            x23a,
                            x23b,
                            y23a,
                            y23b,
                            b0,
                            b1,
                            o[bb, j, 0],
                            o[bb, j, 1],
                            o[bb, j, 2],
                            o[bb, j, 3],
                        )
                        o[bb, j, 0] = c0
                        o[bb, j, 1] = c1
                        o[bb, j, 2] = c2
                        o[bb, j, 3] = c3
            cute.arch.sync_warp()
            if lane == 0:
                mbar_arrive(empty0 + 8 * st)

        cute.arch.griddepcontrol_launch_dependents()

        # ---- this CTA's partial rows: m, l and unnormalized O[row][d] (fp32)
        rsum = base + off["rsum"]
        for j in cutlass.range_constexpr(NB):
            for e in cutlass.range_constexpr(2):
                v = lsum[j, e]
                v = v + cute.arch.shuffle_sync_bfly(v, offset=4)
                v = v + cute.arch.shuffle_sync_bfly(v, offset=8)
                v = v + cute.arch.shuffle_sync_bfly(v, offset=16)
                if g == 0:
                    sts_f32(rsum + (warp * ROWS + 8 * j + 2 * t + e) * 4, v)
                    if warp == 0:
                        sts_f32(base + off["mrow"] + (8 * j + 2 * t + e) * 4, m[j, e])
        bar_sync(2, CONS)  # every warp is past its last stage read
        opart = base + off["stage"]
        for pr in cutlass.range_constexpr(NBLK // 2):
            for j in cutlass.range_constexpr(NB):
                d0 = dbase + 32 * pr + 4 * g
                ra = opart + (8 * j + 2 * t) * OP + d0 * 4
                sts_v4f(
                    ra,
                    o[2 * pr, j, 0],
                    o[2 * pr, j, 2],
                    o[2 * pr + 1, j, 0],
                    o[2 * pr + 1, j, 2],
                )
                sts_v4f(
                    ra + OP,
                    o[2 * pr, j, 1],
                    o[2 * pr, j, 3],
                    o[2 * pr + 1, j, 1],
                    o[2 * pr + 1, j, 3],
                )
        if warp * 32 + lane < ROWS:
            rowi = warp * 32 + lane
            tot = Float32(0.0)
            for ww in cutlass.range_constexpr(W):
                tot = tot + lds_f32(rsum + (ww * ROWS + rowi) * 4)
            sts_f32(base + off["ml"] + rowi * 8, lds_f32(base + off["mrow"] + rowi * 4))
            sts_f32(base + off["ml"] + rowi * 8 + 4, tot)

    # ------------------------------------------------------------ combine
    @cute.jit
    def combine(
        self,
        warp,
        lane,
        s,
        h,
        r,
        q0,
        base,
        qkv,
        out,
        out_scale,
        qkv_stride,
        t_pad,
        v_scale,
    ):
        """Unit u = (row, half): 128 output columns of one (token, head), the
        o_proj quantization group. Rank s of the cluster owns units s, s + S..."""
        Q: cutlass.Constexpr = self.q
        S: cutlass.Constexpr = self.splits
        W: cutlass.Constexpr = self.warps
        U: cutlass.Constexpr = 2 * self.rows
        off = self.off
        opart = base + off["stage"]
        ml = base + off["ml"]
        n_units = (U - s + S - 1) // S
        nk = (n_units + W - 1 - warp) // W  # this warp's units: kk = 0 .. nk - 1
        UMAX: cutlass.Constexpr = (U + S * W - 1) // (S * W)
        HC: cutlass.Constexpr = min(UMAX, 8)  # units whose gates load together
        gw = cute.make_rmem_tensor(2 * HC, Uint32)
        for kc in cutlass.range((nk + HC - 1) // HC, unroll=1):
            # The chunk's gates first (global loads, issued back to back).
            for j in cutlass.range_constexpr(HC):
                kk = kc * HC + j
                if kk < nk:
                    u = s + S * (warp + W * kk)
                    row = u // 2
                    col = (u % 2) * 128 + lane * 4
                    token = r * Q + q0 + row // GQA
                    head = h * GQA + row % GQA
                    gsrc = (
                        qkv
                        + (
                            Int64(token) * Int64(qkv_stride)
                            + Int64(head * 2 * D + D + col)
                        )
                        * 2
                    )
                    gv0, gv1 = ld_v2(gsrc)
                    gw[2 * j] = gv0
                    gw[2 * j + 1] = gv1
            for j in cutlass.range_constexpr(HC):
                kk = kc * HC + j
                if kk < nk:
                    self.combine_unit(
                        lane,
                        s + S * (warp + W * kk),
                        h,
                        r,
                        q0,
                        opart,
                        ml,
                        gw[2 * j],
                        gw[2 * j + 1],
                        out,
                        out_scale,
                        t_pad,
                        v_scale,
                    )

    @cute.jit
    def combine_unit(
        self, lane, u, h, r, q0, opart, ml, gw0, gw1, out, out_scale, t_pad, v_scale
    ):
        Q: cutlass.Constexpr = self.q
        S: cutlass.Constexpr = self.splits
        row = u // 2
        half = u % 2
        col = half * 128 + lane * 4
        token = r * Q + q0 + row // GQA
        head = h * GQA + row % GQA
        # Each rank's (m, l) and partial row, all loads first; then the reductions.
        a = cute.make_rmem_tensor(4, Float32)
        scale_o = Float32(0.0)
        if const_expr(S == 1):
            mv, lv = ldc_v2(mapa(ml + row * 8, 0))
            p0 = ldc_v4(mapa(opart + row * OP + col * 4, 0))
            for e in cutlass.range_constexpr(4):
                a[e] = p0[e]
            if lv > Float32(0.0):
                scale_o = v_scale / lv
        else:
            mv, lv = ldc_v2(mapa(ml + row * 8, lane % S))
            parts = []
            for peer in cutlass.range_constexpr(S):
                parts.append(ldc_v4(mapa(opart + row * OP + col * 4, peer)))
            if lane >= S:
                mv = Float32(NEG_INF)
                lv = Float32(0.0)
            mx = warp_max(mv)
            ev = Float32(0.0)
            if mx > Float32(NEG_INF):
                ev = ex2(mv - mx)
            den = warp_sum(ev * lv)
            a.fill(0.0)
            for peer in cutlass.range_constexpr(S):
                ep = cute.arch.shuffle_sync(ev, peer)
                for e in cutlass.range_constexpr(4):
                    a[e] = a[e] + ep * parts[peer][e]
            if den > Float32(0.0):
                scale_o = v_scale / den
        g0, g1 = unpack_bf16x2(gw0)
        g2, g3 = unpack_bf16x2(gw1)
        gates = (g0, g1, g2, g3)
        y = cute.make_rmem_tensor(4, Float32)
        for e in cutlass.range_constexpr(4):
            sig = Float32(1.0) / (Float32(1.0) + ex2(-gates[e] * LOG2E))
            y[e] = round_bf16(a[e] * scale_o * sig)
        ocol = head * D + col
        if const_expr(self.out_fp8):
            amax = fmax(
                fmax(abs_f32(y[0]), abs_f32(y[1])), fmax(abs_f32(y[2]), abs_f32(y[3]))
            )
            amax = warp_max(amax)
            qs = div_rn(fmax(amax, Float32(1e-10)), Float32(448.0))
            if const_expr(self.ue8m0):
                qs = ue8m0_up(fmax(qs, Float32(1e-10)))
            inv = div_rn(Float32(1.0), qs)
            codes = f32x4_to_e4m3x4(y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv)
            st_u32(out + Int64(token) * (HQ * D) + Int64(ocol), codes)
            if lane == 0:
                grp = head * 2 + half
                st_f32(out_scale + (Int64(grp) * Int64(t_pad) + Int64(token)) * 4, qs)
        else:
            st_v2(
                out + (Int64(token) * (HQ * D) + Int64(ocol)) * 2,
                pack_bf16x2(y[0], y[1]),
                pack_bf16x2(y[2], y[3]),
            )


# --------------------------------------------------------------------------- host

_KERNELS: dict = {}
_LAUNCH: dict = {}  # id(compiled) -> (threads, dynamic shared memory bytes)


def compiled(
    q,
    splits,
    warps=4,
    stages=4,
    out_fp8=True,
    cs_bf16=True,
    pdl=True,
    ue8m0=False,
    groups=1,
    prefetch=False,
    loader="bulk",
    trace_addr=0,
    fault=None,
    fault_inject=False,
):
    key = (
        q,
        splits,
        warps,
        stages,
        out_fp8,
        cs_bf16,
        pdl,
        ue8m0,
        groups,
        prefetch,
        loader,
        trace_addr,
        fault,
        fault_inject,
    )
    hit = _KERNELS.get(key)
    if hit is None:
        hit = compile_kernel(
            FusedAttentionDecode(
                q,
                splits,
                warps,
                stages,
                out_fp8,
                cs_bf16,
                pdl,
                ue8m0,
                groups,
                prefetch,
                loader,
                trace_addr,
                fault,
                fault_inject,
            )
        )
        _KERNELS[key] = hit
    return hit


def compile_kernel(kern: FusedAttentionDecode):
    """Compile `kern` (a FusedAttentionDecode) for the current device."""
    z64, z32, f = Int64(0), Int32(1), Float32(1.0)
    hit = cute.compile(
        kern,
        *([z64] * 12),
        *([z32] * 5),
        z64,
        *([z32] * 6),
        f,
        f,
        f,
        f,
        f,
        z32,
        make_fake_stream(),
    )
    attr = cuda.CUfunction_attribute
    # The launcher drops the shared-memory carveout preference; ask for the
    # largest carveout so CTAs small enough to pair up share an SM.
    _set_function_attribute(
        hit, attr.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100
    )
    if kern.splits > 8:  # clusters of 16 CTAs are past the portable size
        _set_function_attribute(
            hit, attr.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1
        )
    _LAUNCH[id(hit)] = (kern.threads, kern.smem_bytes + 1024)
    return hit


def _kernel(hit):
    """The CUkernel of a compiled kernel (its library holds one)."""
    hit.to(torch.accelerator.current_device_index())
    err, count = cuda.cuLibraryGetKernelCount(hit.library)
    assert err == cuda.CUresult.CUDA_SUCCESS and count == 1, (err, count)
    err, kernels = cuda.cuLibraryEnumerateKernels(count, hit.library)
    assert err == cuda.CUresult.CUDA_SUCCESS, err
    return kernels[0]


def _function(hit):
    """The CUfunction of a compiled kernel on the current device."""
    err, function = cuda.cuKernelGetFunction(_kernel(hit))
    assert err == cuda.CUresult.CUDA_SUCCESS, err
    return function


def _set_function_attribute(hit, attribute, value):
    """On the kernel for the current device and on its function in the current
    context (a launch may name either)."""
    dev = cuda.CUdevice(torch.accelerator.current_device_index())
    (err,) = cuda.cuKernelSetAttribute(attribute, value, _kernel(hit), dev)
    assert err == cuda.CUresult.CUDA_SUCCESS, err
    (err,) = cuda.cuFuncSetAttribute(_function(hit), attribute, value)
    assert err == cuda.CUresult.CUDA_SUCCESS, err


def kernel_resources(hit) -> dict:
    """Registers per thread, local (spill) bytes per thread and CTAs per SM of
    a kernel from `compiled`, at its launch's shared memory size."""
    function = _function(hit)
    attr = cuda.CUfunction_attribute
    res = {}
    for name in ("NUM_REGS", "LOCAL_SIZE_BYTES", "MAX_DYNAMIC_SHARED_SIZE_BYTES"):
        err, value = cuda.cuFuncGetAttribute(
            getattr(attr, f"CU_FUNC_ATTRIBUTE_{name}"), function
        )
        res[name.lower()] = value if err == cuda.CUresult.CUDA_SUCCESS else None
    threads, smem = _LAUNCH[id(hit)]
    err, per_sm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        function, threads, smem
    )
    res["launch_smem"] = smem
    res["ctas_per_sm"] = per_sm if err == cuda.CUresult.CUDA_SUCCESS else None
    return res


_TENSOR_MAPS: dict = {}


def kv_tensor_map(kv_cache: torch.Tensor, tile: int) -> torch.Tensor:
    """The cache as a 4-D tensor map (bytes of one head's K | V, KV head, token
    in page, page), boxes of 128 bytes x `tile` tokens with the 128B swizzle,
    in a 128-byte device buffer the kernel reads it from. Built once per cache
    (by address and geometry), outside CUDA graph capture."""
    base, s_blk, s_tok, s_head, block_size = kv_cache_geometry(kv_cache)
    n_blocks = kv_cache.shape[0]
    key = (
        base,
        s_blk,
        s_tok,
        s_head,
        block_size,
        n_blocks,
        tile,
        kv_cache.device.index,
    )
    hit = _TENSOR_MAPS.get(key)
    if hit is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "the KV tensor map must be built before CUDA graph capture"
            )
        u64, u32 = cuda.cuuint64_t, cuda.cuuint32_t
        err, tmap = cuda.cuTensorMapEncodeTiled(
            cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
            4,
            base,
            [u64(2 * D), u64(HKV), u64(block_size), u64(n_blocks)],
            [u64(s_head), u64(s_tok), u64(s_blk)],
            [u32(SWZ), u32(1), u32(tile), u32(1)],
            [u32(1)] * 4,
            cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
            cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
        assert err == cuda.CUresult.CUDA_SUCCESS, err
        raw = bytearray(ctypes.string_at(int(tmap.getPtr()), 128))
        hit = torch.frombuffer(raw, dtype=torch.uint8).to(kv_cache.device)
        _TENSOR_MAPS[key] = hit
    return hit


def kv_cache_geometry(kv_cache: torch.Tensor):
    """(base pointer, block, token and head strides in bytes, block size) of an
    FP8 cache `[blocks, kv_heads, block_size, 2 * D]` or `[blocks, block_size,
    kv_heads, 2 * D]` (any strides), K at offset 0 of the last dimension and V
    at D."""
    assert kv_cache.element_size() == 1, kv_cache.dtype
    assert kv_cache.ndim == 4 and kv_cache.shape[3] == 2 * D, kv_cache.shape
    st = kv_cache.stride()
    if kv_cache.shape[1] == HKV:
        block_size, s_head, s_tok = kv_cache.shape[2], st[1], st[2]
    else:
        assert kv_cache.shape[2] == HKV, kv_cache.shape
        block_size, s_head, s_tok = kv_cache.shape[1], st[2], st[1]
    s_blk = st[0]
    assert st[3] == 1 and s_tok % 16 == 0 and s_head % 16 == 0 and s_blk % 16 == 0, st
    return kv_cache.data_ptr(), s_blk, s_tok, s_head, block_size


def fused_attention_decode(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    slot_mapping: torch.Tensor,
    out: torch.Tensor,
    out_scale: torch.Tensor | None,
    *,
    q: int,
    splits: int,
    sm_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    eps: float = 1e-6,
    mrope_section=None,
    warps: int = 4,
    stages: int = 4,
    pdl: bool = True,
    ue8m0: bool = False,
    groups: int = 1,
    prefetch: bool = False,
    loader: str = "bulk",
    trace: torch.Tensor | None = None,
    layer: int = -1,
    fault=None,
    fault_inject: bool = False,
):
    """The gated attention layer from the qkv projection to the o_proj input.

    qkv: [T, 9216] bf16, per token 16 x (q 256 | gate 256), k 2 x 256, v 2 x 256;
    T = requests x q, every request verifying q tokens (the last q of its
    sequence). positions: [T] or [3, T] (M-RoPE) int64. cos_sin_cache:
    [max_pos, 64] bf16 or fp32, [cos 32 | sin 32]. q_weight, k_weight: fp32
    [256], the Gemma RMSNorm weights plus one. kv_cache: the layer's FP8 cache
    (logical `[blocks, 2, block_size, 512]`). block_table [requests, >= blocks]
    int32, seq_lens [requests] int32 (this step's tokens included),
    slot_mapping [T] int64 (negative: not written). out: [T, 4096] e4m3 codes
    with fp32 scales `out_scale` [32, T_pad] (the token-contiguous layout the
    block-FP8 GEMM reads, viewed `.t()`), powers of two with `ue8m0`, or bf16
    with `out_scale` None. `splits` CTAs (a cluster) share each (request, KV
    head); `groups` (dividing q) splits its query tokens over that many
    clusters. `prefetch` issues the loads of tiles older than this step's
    tokens before the PDL wait: only for caches no earlier kernel of the same
    step writes (not a drafter layer that reads K/V written this step).
    Without it the kernel reads only weights before the PDL wait.
    `loader` picks how KV tiles reach shared memory ("bulk", "cpasync" or
    "tmap"; "tmap" builds the cache's tensor map on first use, which must
    happen outside CUDA graph capture). `trace` (diagnostic): a contiguous
    int64 CUDA tensor that receives the phase timeline (`TRACE_SLOTS`); the
    kernel is compiled for its address, so reuse one buffer. `fault`: the
    step's `FaultAddresses` (runtime/fault.py); the kernel's waits are then
    bounded and a wait that gives up writes the record, naming `layer`, and
    traps (`fault_inject`, tests only: each wait's release is withheld while
    the inject word is nonzero). Without it the waits are unbounded."""
    T = qkv.shape[0]
    assert T % q == 0 and qkv.shape[1] >= QKV_N and qkv.stride(1) == 1
    assert qkv.dtype == torch.bfloat16 and qkv.stride(0) % 8 == 0
    n_req = T // q
    if n_req == 0:
        return
    base, s_blk, s_tok, s_head, block_size = kv_cache_geometry(kv_cache)
    if positions.ndim == 2:
        pos_sm, pos_st = positions.stride(0), positions.stride(1)
    else:
        pos_sm, pos_st = 0, positions.stride(0)
    assert positions.dtype == torch.int64
    sec_h, sec_w = (
        (0, 0) if mrope_section is None else (mrope_section[1], mrope_section[2])
    )
    if positions.ndim == 1:
        sec_h, sec_w = 0, 0
    assert cos_sin_cache.shape[1] == ROT and cos_sin_cache.is_contiguous()
    assert q_weight.dtype == torch.float32 and k_weight.dtype == torch.float32
    assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
    assert seq_lens.dtype == torch.int32 and slot_mapping.dtype == torch.int64
    out_fp8 = out_scale is not None
    if out_fp8:
        assert out.dtype == torch.float8_e4m3fn and out_scale.dtype == torch.float32
        assert out_scale.shape[0] == HQ * D // 128 and out_scale.stride(1) == 1
        t_pad = out_scale.stride(0)
    else:
        assert out.dtype == torch.bfloat16
        t_pad = 0
    assert out.is_contiguous() and out.shape == (T, HQ * D)
    assert block_size % (16 * warps) == 0, "a KV tile must not straddle a page"
    trace_addr = 0
    if trace is not None:
        assert trace.is_cuda and trace.dtype == torch.int64 and trace.is_contiguous()
        trace_addr = trace.data_ptr()
    kern = compiled(
        q,
        splits,
        warps,
        stages,
        out_fp8,
        cos_sin_cache.dtype == torch.bfloat16,
        pdl,
        out_fp8 and ue8m0,
        groups,
        prefetch,
        loader,
        trace_addr,
        fault,
        fault_inject,
    )
    tmap = kv_tensor_map(kv_cache, 16 * warps).data_ptr() if loader == "tmap" else 0
    kern(
        qkv.data_ptr(),
        positions.data_ptr(),
        cos_sin_cache.data_ptr(),
        q_weight.data_ptr(),
        k_weight.data_ptr(),
        base,
        tmap,
        block_table.data_ptr(),
        seq_lens.data_ptr(),
        slot_mapping.data_ptr(),
        out.data_ptr(),
        0 if out_scale is None else out_scale.data_ptr(),
        qkv.stride(0),
        pos_sm,
        pos_st,
        sec_h,
        sec_w,
        s_blk,
        s_tok,
        s_head,
        block_table.stride(0),
        block_size,
        t_pad,
        n_req,
        sm_scale * k_scale * LOG2E,
        1.0 / k_scale,
        1.0 / v_scale,
        v_scale,
        eps,
        layer,
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
