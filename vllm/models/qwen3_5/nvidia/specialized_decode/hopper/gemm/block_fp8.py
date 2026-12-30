# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-FP8 small-M GEMM for SM90 decode: `out[M, N] = x[M, K] @ w[N, K]^T`.

`w` is FP8 E4M3 with one fp32 scale per 128x128 block (`w_scale[N/128,
K/128]`). `x` is FP8 E4M3 with one fp32 scale per token and 128-wide K group
(the engine's dynamic per-token-group activation quant); `x_scale` is
`[M, K/128]` with the tokens contiguous (stride `(1, M_pad)`, `M_pad` a
multiple of 4), the layout `per_token_group_quant_fp8(...,
column_major_scales=True, tma_aligned_scales=True)` returns.

Decode M is far below the FP8 ridge, so the kernel is a weight stream:

* swap-AB: weight rows are the wgmma M (64 rows per MMA warpgroup), tokens the
  wgmma N (8..256), both operands K-major in shared memory;
* one TMA warp streams 128-K stages of the weight tile, the token tile and the
  token scales through an mbarrier ring (`PipelineTmaAsync`). The weight
  stages of the prologue are issued before the PDL wait: weights never depend
  on the previous kernel;
* each MMA warpgroup accumulates one 128-K block in fp32 and folds it into the
  running sum with `w_scale[block] * x_scale[token, block]`;
* split-K CTAs of one output tile form a cluster. The other CTAs push their
  fp32 partial tile from registers into the split-0 CTA's shared memory
  (`st.async`, completing on its mbarrier) and exit; the split-0 CTA waits
  for the bytes, sums the partials in split order (deterministic) and stores
  the tile. No cluster barrier after the K loop;
* at larger M the token tile is as large as the weight tile, and every row
  tile reads it again through L2. `cluster_r` CTAs of neighbouring row
  tiles form a cluster that loads each token stage once: every CTA fetches
  `1/cluster_r` of it and multicasts it to the others.

Numerics: FP8 products accumulated in fp32 per 128-K block, block scales
applied in fp32, bf16 output. Differs from a dequantized fp32 reference only
in accumulation order and the final bf16 rounding.

The tile-level structure (weight-tile stream, activation source, epilogue) is
what the persistent decode kernels reuse; see `README.md` in this directory.
"""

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

# `if const_expr(...):` around a device-side `if` stays nested (noqa: SIM102):
# the outer test is decided while tracing, the inner one runs on the GPU.

BLOCK = 128  # quantization block: 128x128 weights, 1x128 activations
WG_ROWS = 64  # weight rows per MMA warpgroup (wgmma M)
MMA_K = 32  # K per FP8 wgmma


def sx_stage(block_t: int) -> int:
    """Token scales per ring stage, padded to 128 bytes (TMA destinations in
    shared memory are 128-byte aligned)."""
    return -(-block_t // 32) * 32


# Phase timeline (diagnostic, ``GemmConfig.trace_addr``): one record of
# TRACE_SLOTS u64 per CTA after a TRACE_HEADER-byte header whose first u32 is
# the arrival counter (zero it before a run). Records land in launch order, so
# the CTAs of consecutive launches occupy consecutive ranges.
TRACE_HEADER = 64
TRACE_SLOTS = 9
# slot: 0 entry, 1 weight prologue issued, 2 PDL wait returned, 3 dependents
# launched, 4 first stage full, 5 K loop done, 6 output stored or staged,
# 7 exit, 8 (smid << 32) | linear CTA id


def _asm_op(result, code, constraints, operands, loc, ip):
    return llvm.inline_asm(
        result,
        operands,
        code,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _globaltimer(*, loc=None, ip=None) -> Int64:
    return Int64(_asm_op(T.i64(), "mov.u64 $0, %globaltimer;", "=l", [], loc, ip))


@dsl_user_op
def _smid(*, loc=None, ip=None) -> Int32:
    return Int32(_asm_op(T.i32(), "mov.u32 $0, %smid;", "=r", [], loc, ip))


@dsl_user_op
def _atom_inc_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm_op(
            T.i32(),
            "atom.global.add.u32 $0, [$1], 1;",
            "=r,l",
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_global_u64(addr: Int64, value: Int64, *, loc=None, ip=None):
    _asm_op(
        None,
        "st.global.u64 [$0], $1;",
        "l,l,~{memory}",
        [Int64(addr).ir_value(loc=loc, ip=ip), Int64(value).ir_value(loc=loc, ip=ip)],
        loc,
        ip,
    )


def _trace_begin(base: int, idx_smem, cta):
    """Thread 0 at entry: claim a record, stamp entry and the CTA id."""
    idx = _atom_inc_u32(Int64(base))
    rec = Int64(base + TRACE_HEADER) + Int64(idx) * (TRACE_SLOTS * 8)
    _st_global_u64(rec, _globaltimer())
    meta = (Int64(_smid()) << 32) | Int64(cta)
    _st_global_u64(rec + 8 * 8, meta)
    idx_smem[0] = idx


def _trace_record(base: int, idx_smem) -> Int64:
    return Int64(base + TRACE_HEADER) + Int64(idx_smem[0]) * (TRACE_SLOTS * 8)


def _stamp(rec, slot: int):
    _st_global_u64(rec + slot * 8, _globaltimer())


@dsl_user_op
def _st_async_v4_f32(
    smem_ptr, mbar_ptr, peer_rank: Int32, v0, v1, v2, v3, *, loc=None, ip=None
):
    """Four fp32 into a cluster peer's shared memory, at this CTA's offset of
    `smem_ptr`; the 16 bytes complete on the peer's mbarrier at this CTA's
    offset of `mbar_ptr`. Fire and forget: the values leave from registers."""
    addr = Int32(
        cute.arch.map_dsmem_ptr(smem_ptr, peer_rank, loc=loc, ip=ip).toint(
            loc=loc, ip=ip
        )
    )
    bar = Int32(
        cute.arch.map_dsmem_ptr(mbar_ptr, peer_rank, loc=loc, ip=ip).toint(
            loc=loc, ip=ip
        )
    )
    _asm_op(
        None,
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "
        "[$0], {$1, $2, $3, $4}, [$5];",
        "r,f,f,f,f,r,~{memory}",
        [addr.ir_value(loc=loc, ip=ip)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)]
        + [bar.ir_value(loc=loc, ip=ip)],
        loc,
        ip,
    )


@dsl_user_op
def _mbar_wait_cluster(mbar_ptr, *, loc=None, ip=None):
    """Wait for phase 0 of a local mbarrier whose transactions come from
    cluster peers (acquire at cluster scope, so their `st.async` data is
    visible afterwards)."""
    addr = Int32(mbar_ptr.toint(loc=loc, ip=ip))
    _asm_op(
        None,
        "{\n.reg .pred p;\nLAB_WAIT:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], 0;\n"
        "@!p bra LAB_WAIT;\n}",
        "r,~{memory}",
        [addr.ir_value(loc=loc, ip=ip)],
        loc,
        ip,
    )


def _issue_block(tiled_mma, acc, tCrW, tCrX, w_stage, x_stage, num_kb):
    """The wgmma group of one 128-K block into `acc` (overwritten).

    The kernels set the MMA's accumulate flag once, at entry, and zero `acc`
    here instead of toggling the flag per block: the flag is state on the
    `TiledMma` object, and a value set inside a staged loop of a helper is
    not carried out of that loop by the tracer. `0 + a*b` equals `a*b`
    (up to the sign of an exact zero, which the promotion's `+0` start
    removes)."""
    acc.fill(0.0)
    warpgroup.fence()
    for kb in range(num_kb):
        cute.gemm(
            tiled_mma,
            acc,
            tCrW[(None, None, kb, w_stage)],
            tCrX[(None, None, kb, x_stage)],
            acc,
        )
    warpgroup.commit_group()


def _promote(total, acc, w_scale, sSx, stage, tCcAcc):
    """`total += acc * w_scale * x_scale[token]` for one 128-K block."""
    for i in range(cute.size(acc)):
        total[i] = total[i] + acc[i] * (w_scale * sSx[tCcAcc[i][1], 0, stage])


def _next(state):
    """A copy of a pipeline state, one stage on."""
    state = state.clone()
    state.advance()
    return state


class _XIndex:
    """Activation index of block `kt`: the weight's ring stage, or
    `kt - x_base` in a resident buffer."""

    def __init__(self, x_base):
        self.x_base = x_base

    def __call__(self, state, kt):
        if self.x_base is None:
            return state.index
        return kt - self.x_base


@cute.jit
def mma_k_range(
    tiled_mma: cute.TiledMma,
    mainloop,
    read_state,
    tCrW: cute.Tensor,
    tCrX: cute.Tensor,
    sSx: cute.Tensor,
    mSw: cute.Tensor,
    row_block,
    k_lo,
    k_hi,
    total: cute.Tensor,
    acc0: cute.Tensor,
    acc1: cute.Tensor,
    tCcAcc: cute.Tensor,
    overlap: cutlass.Constexpr,
    x_base=None,
):
    """`total += sum over 128-K blocks [k_lo, k_hi)` of the block's fp32
    product times its scales, consuming one ring stage per block; returns the
    read state past the last block (`k_hi > k_lo`).

    The activation block (and its scales) sits in the ring stage of the weight
    block, or, with `x_base`, at index `k - x_base` of a resident buffer.

    With `overlap` the blocks alternate between two accumulators and block
    `k`'s promotion runs while block `k + 1`'s wgmma group is in flight
    (`wait_group(1)`); each element's promotion order is unchanged, so the
    result is bit-identical to the serial form (`wait_group(0)` per block).
    """
    num_kb = cute.size(tCrW, mode=[2])
    xi = _XIndex(x_base)
    # Pipeline states are rebound (never mutated in place) inside the staged
    # loops below, so the tracer carries them across iterations.
    read_state = read_state.clone()
    if const_expr(not overlap):
        for kt in range(k_lo, k_hi):
            w_scale = mSw[row_block, kt]
            mainloop.consumer_wait(read_state)
            x_idx = xi(read_state, kt)
            _issue_block(tiled_mma, acc0, tCrW, tCrX, read_state.index, x_idx, num_kb)
            warpgroup.wait_group(0)
            _promote(total, acc0, w_scale, sSx, x_idx, tCcAcc)
            mainloop.consumer_release(read_state)
            read_state = _next(read_state)
    else:
        rel_state = read_state.clone()
        s0 = mSw[row_block, k_lo]
        mainloop.consumer_wait(read_state)
        _issue_block(
            tiled_mma, acc0, tCrW, tCrX, read_state.index, xi(read_state, k_lo),
            num_kb,
        )  # fmt: skip
        read_state = _next(read_state)
        kt = k_lo + 1
        while kt + 1 < k_hi:
            s1 = mSw[row_block, kt]
            mainloop.consumer_wait(read_state)
            _issue_block(
                tiled_mma, acc1, tCrW, tCrX, read_state.index, xi(read_state, kt),
                num_kb,
            )  # fmt: skip
            read_state = _next(read_state)
            warpgroup.wait_group(1)
            _promote(total, acc0, s0, sSx, xi(rel_state, kt - 1), tCcAcc)
            mainloop.consumer_release(rel_state)
            rel_state = _next(rel_state)
            s0 = mSw[row_block, kt + 1]
            mainloop.consumer_wait(read_state)
            _issue_block(
                tiled_mma, acc0, tCrW, tCrX, read_state.index,
                xi(read_state, kt + 1), num_kb,
            )  # fmt: skip
            read_state = _next(read_state)
            warpgroup.wait_group(1)
            _promote(total, acc1, s1, sSx, xi(rel_state, kt), tCcAcc)
            mainloop.consumer_release(rel_state)
            rel_state = _next(rel_state)
            kt = kt + 2
        if kt < k_hi:
            s1 = mSw[row_block, kt]
            mainloop.consumer_wait(read_state)
            _issue_block(
                tiled_mma, acc1, tCrW, tCrX, read_state.index, xi(read_state, kt),
                num_kb,
            )  # fmt: skip
            read_state = _next(read_state)
            warpgroup.wait_group(1)
            _promote(total, acc0, s0, sSx, xi(rel_state, kt - 1), tCcAcc)
            mainloop.consumer_release(rel_state)
            rel_state = _next(rel_state)
            warpgroup.wait_group(0)
            _promote(total, acc1, s1, sSx, xi(rel_state, kt), tCcAcc)
            mainloop.consumer_release(rel_state)
        else:
            warpgroup.wait_group(0)
            _promote(total, acc0, s0, sSx, xi(rel_state, kt - 1), tCcAcc)
            mainloop.consumer_release(rel_state)
    return read_state


def mma_k_static(
    tiled_mma,
    mainloop,
    read_state,
    tCrW,
    tCrX,
    sSx,
    mSw,
    row_block,
    k_lo,
    n_blocks: int,
    total,
    accs: list,
    tCcAcc,
    resident: bool = False,
):
    """`mma_k_range` over a static number of blocks with `len(accs)`
    accumulators in flight: block `j`'s wgmma group is issued as soon as its
    stage lands and block `j - W + 1` is promoted under `wait_group(W - 1)`.
    Fully unrolled (traced once per block); bit-identical to the serial form.

    For decode M the wgmma groups are latency-bound (`N` = 8..32 tokens): with
    the weights already resident (prefetched before the PDL wait) the chain of
    `n_blocks` groups after the activations land is the kernel's critical
    path, and `W` groups in flight shorten it about `W`-fold.

    With `resident` the activation block `j` of the slice sits at index
    `j` of a resident buffer (else in the weight's ring stage). Needs
    `W <= stages`: block `j` waits for the stage block `j - stages`
    frees, which is released once block `j - W` is promoted."""
    num_kb = cute.size(tCrW, mode=[2])
    window = len(accs)

    def xi(state, j):
        return j if resident else state.index

    rel_state = read_state.clone()
    scales = []
    for j in range(n_blocks):
        kt = k_lo + j
        scales.append(mSw[row_block, kt])
        mainloop.consumer_wait(read_state)
        _issue_block(
            tiled_mma, accs[j % window], tCrW, tCrX, read_state.index,
            xi(read_state, j), num_kb,
        )  # fmt: skip
        read_state = _next(read_state)
        if j >= window - 1:
            warpgroup.wait_group(window - 1)
            jj = j - window + 1
            _promote(
                total, accs[jj % window], scales[jj], sSx, xi(rel_state, jj),
                tCcAcc,
            )  # fmt: skip
            mainloop.consumer_release(rel_state)
            rel_state = _next(rel_state)
    warpgroup.wait_group(0)
    for jj in range(max(0, n_blocks - window + 1), n_blocks):
        _promote(total, accs[jj % window], scales[jj], sSx, xi(rel_state, jj), tCcAcc)
        mainloop.consumer_release(rel_state)
        rel_state = _next(rel_state)
    return read_state


@dataclass(frozen=True)
class GemmConfig:
    """One compiled variant.

    row_wgs: MMA warpgroups per CTA, 64 weight rows each (they share the token
        tile, so more rows per CTA means less activation traffic per weight
        byte).
    block_t: tokens per CTA (the wgmma N); M > block_t uses several token tiles.
    stages: depth of the 128-K TMA ring.
    split_k: CTAs per output tile along K (a cluster); 1, 2, 4 or 8. The
        split-0 CTA receives the others' fp32 partials in a dedicated shared
        buffer (`red_bytes`) and stores the tile.
    overlap: promote each 128-K block while the next block's wgmma runs (two
        accumulators); bit-identical to the serial form.
    window: if > 0, the K loop is unrolled over the CTA's blocks with
        `window` wgmma groups in flight (`mma_k_static`; overrides
        `overlap`).
    cluster_r: CTAs of neighbouring row tiles (same token tile and K slice)
        that share each token stage by TMA multicast; 1, 2, 4 or 8, with
        `cluster_r * split_k <= 8`. The row-tile count must be a multiple.
    trigger: where the CTA lets the next kernel launch
        (`griddepcontrol.launch_dependents`, one thread suffices):
        "prologue" once the weight prologue is issued, "wait" once the PDL wait
        returns, "end" after the last load is issued.
    trace_addr: diagnostic; if nonzero, the global address of a phase
        timeline buffer (see `TRACE_SLOTS`). 0 in every served variant.
    add_out: the epilogue adds the product into `out` in place, rounded as
        the engine's residual add rounds it: `out = bf16(float(bf16(acc)) +
        float(out))`, once per element (after the split-K reduce). This is
        the residual add of a layer seam folded into the projection that
        produces it; `out` (bf16) is the residual stream.
    """

    row_wgs: int = 1
    block_t: int = 16
    stages: int = 8
    split_k: int = 1
    use_pdl: bool = True
    overlap: bool = True
    window: int = 0
    cluster_r: int = 1
    trigger: str = "end"
    trace_addr: int = 0
    add_out: bool = False

    def red_bytes(self) -> int:
        """The split-0 CTA's receive buffer: every other split's fp32 tile."""
        return (self.split_k - 1) * WG_ROWS * self.row_wgs * self.block_t * 4

    def smem_bytes(self) -> int:
        rows = WG_ROWS * self.row_wgs
        per_stage = rows * BLOCK + self.block_t * BLOCK + sx_stage(self.block_t) * 4
        return per_stage * self.stages + 16 * self.stages + self.red_bytes() + 2048

    def validate(self) -> None:
        assert self.row_wgs in (1, 2, 3, 4), self
        assert self.block_t % 8 == 0 and 8 <= self.block_t <= 256, self
        assert self.split_k in (1, 2, 4, 8), self
        assert self.stages >= 2, self
        # Accumulator registers per thread: window x block_t / 2.
        assert 0 <= self.window <= 8 and self.window * self.block_t <= 256, self
        assert self.window <= self.stages, self  # see mma_k_static
        assert self.trigger in ("prologue", "wait", "end"), self
        assert self.cluster_r in (1, 2, 4, 8), self
        assert self.cluster_r * self.split_k <= 8, self  # portable cluster size
        assert self.smem_bytes() <= 227 * 1024, self


class Sm90BlockFp8Gemm:
    """`out = x @ w^T` with block-FP8 operands; one variant per `GemmConfig`."""

    def __init__(self, config: GemmConfig) -> None:
        config.validate()
        self.config = config
        self.block_r = WG_ROWS * config.row_wgs
        self.block_t = config.block_t
        self.stages = config.stages
        self.split_k = config.split_k
        self.num_mma_threads = 128 * config.row_wgs
        self.producer_warp = 4 * config.row_wgs  # after the aligned MMA warpgroups
        self.threads = self.num_mma_threads + 32

    @cute.jit
    def __call__(
        self,
        mW: cute.Tensor,  # (N, K) fp8, K-major
        mSw: cute.Tensor,  # (N/128, K/128) fp32
        mX: cute.Tensor,  # (M, K) fp8, K-major
        mSx: cute.Tensor,  # (M, K/128) fp32, tokens contiguous
        mOut: cute.Tensor,  # (M, N) bf16 (or fp32), N contiguous
        stream: CUstream,
    ):
        bR, bT, bK, S = self.block_r, self.block_t, BLOCK, self.stages
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            Float8E4M3FN,
            Float8E4M3FN,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.K,
            Float32,
            (self.config.row_wgs, 1, 1),
            (WG_ROWS, bT),
        )
        w_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR, (bR, bT, bK), Float8E4M3FN, S
        )
        x_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR, (bR, bT, bK), Float8E4M3FN, S
        )
        # TMA writes each stage's scales to a 128-byte aligned address.
        sx_layout = cute.make_layout((bT, 1, S), stride=(1, bT, sx_stage(bT)))
        tma_w, mW_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mW,
            cute.slice_(w_layout, (None, None, 0)),
            (bR, bK),
        )
        cr = self.config.cluster_r
        tma_x, mX_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SMulticastOp()
            if cr > 1
            else cpasync.CopyBulkTensorTileG2SOp(),
            mX,
            cute.slice_(x_layout, (None, None, 0)),
            (bT, bK),
            num_multicast=cr,
        )
        tma_sx, mSx_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mSx,
            cute.slice_(sx_layout, (None, None, 0)),
            (bT, 1),
        )

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, S * 2]
            sW: cute.struct.Align[
                cute.struct.MemRange[Float8E4M3FN, cute.cosize(w_layout)], 1024
            ]
            sX: cute.struct.Align[
                cute.struct.MemRange[Float8E4M3FN, cute.cosize(x_layout)], 1024
            ]
            sSx: cute.struct.Align[
                cute.struct.MemRange[Float32, cute.cosize(sx_layout)], 128
            ]
            red_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            sRed: cute.struct.Align[
                cute.struct.MemRange[Float32, max(4, self.config.red_bytes() // 4)], 16
            ]
            trace_idx: cute.struct.MemRange[Int32, 4]

        self.shared_storage = SharedStorage
        self.kernel(
            tma_w,
            mW_tma,
            tma_x,
            mX_tma,
            tma_sx,
            mSx_tma,
            mSw,
            mOut,
            tiled_mma,
            w_layout,
            x_layout,
            sx_layout,
        ).launch(
            # Token tiles of one weight tile launch next to each other, so the
            # weights stream from HBM once and the other token tiles hit L2.
            grid=[
                cute.ceil_div(mX.shape[0], bT),
                cute.ceil_div(mW.shape[0], bR),
                self.split_k,
            ],
            block=[self.threads, 1, 1],
            cluster=[1, cr, self.split_k],
            stream=stream,
            use_pdl=self.config.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tma_w: cute.CopyAtom,
        mW: cute.Tensor,
        tma_x: cute.CopyAtom,
        mX: cute.Tensor,
        tma_sx: cute.CopyAtom,
        mSx: cute.Tensor,
        mSw: cute.Tensor,
        mOut: cute.Tensor,
        tiled_mma: cute.TiledMma,
        w_layout: cute.ComposedLayout,
        x_layout: cute.ComposedLayout,
        sx_layout: cute.Layout,
    ):
        bR, bT, bK, S = self.block_r, self.block_t, BLOCK, self.stages
        tidx, _, _ = cute.arch.thread_idx()
        # Accumulate always; _issue_block zeroes the accumulator per block.
        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
        bid_t, bid_r, bid_s = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        trace = self.config.trace_addr
        if const_expr(trace != 0):
            trace_idx = storage.trace_idx.get_tensor(cute.make_layout(4))
            if tidx == 0:
                gx, gy, _ = cute.arch.grid_dim()
                _trace_begin(trace, trace_idx, bid_t + gx * (bid_r + gy * bid_s))
        tx_bytes = (
            cute.size_in_bytes(Float8E4M3FN, cute.slice_(w_layout, (None, None, 0)))
            + cute.size_in_bytes(Float8E4M3FN, cute.slice_(x_layout, (None, None, 0)))
            + cute.size_in_bytes(Float32, cute.slice_(sx_layout, (None, None, 0)))
        )
        cr = self.config.cluster_r
        # With cluster_r > 1 a stage is free only once the MMA warps of every
        # CTA it is multicast to have released it: each consumer warp signals
        # the empty barrier of every row peer of its K slice (vmnk = (1, 1,
        # cluster_r, split_k): the peers differ in the n mode only, and the
        # m mode has one CTA, so the default multicast modes select them).
        mainloop = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=S,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 4 * self.config.row_wgs * cr
            ),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout(
                (1, 1, cr, self.split_k) if cr > 1 else (1, 1, 1, 1)
            ),
            defer_sync=True,
        )
        self._reduce_init(storage, bid_s, tidx)
        # Peers multicast into this CTA's stages: their barriers must be
        # initialized cluster-wide first.
        pipeline_init_arrive(cluster_shape_mn=(1, cr), is_relaxed=True)
        if const_expr(self.split_k > 1 and cr == 1):
            # The split-0 CTA's receive barrier; waited on before the push.
            cute.arch.cluster_arrive_relaxed()

        sW = storage.sW.get_tensor(w_layout.outer, swizzle=w_layout.inner)
        sX = storage.sX.get_tensor(x_layout.outer, swizzle=x_layout.inner)
        sSx = storage.sSx.get_tensor(sx_layout)
        gW = cute.local_tile(mW, (bR, bK), (bid_r, None))  # (bR, bK, k_tiles)
        gX = cute.local_tile(mX, (bT, bK), (bid_t, None))  # (bT, bK, k_tiles)
        gSx = cute.local_tile(mSx, (bT, 1), (bid_t, None))  # (bT, 1, k_tiles)
        tWsW, tWgW = cpasync.tma_partition(
            tma_w,
            0,
            cute.make_layout(1),
            cute.group_modes(sW, 0, 2),
            cute.group_modes(gW, 0, 2),
        )
        x_mask = None
        x_rank = 0
        if const_expr(cr > 1):
            # The CTA's place among its row peers (cluster rank = row + cr * split).
            x_rank = bid_r % cr
            x_mask = cute.make_layout_image_mask(
                cute.make_layout((1, cr, self.split_k)), (0, x_rank, bid_s), mode=1
            )
        tXsX, tXgX = cpasync.tma_partition(
            tma_x,
            x_rank,
            cute.make_layout(cr),
            cute.group_modes(sX, 0, 2),
            cute.group_modes(gX, 0, 2),
        )
        tSsS, tSgS = cpasync.tma_partition(
            tma_sx,
            0,
            cute.make_layout(1),
            cute.group_modes(sSx, 0, 2),
            cute.group_modes(gSx, 0, 2),
        )
        # Even K-tile ranges; the host keeps split_k <= k_tiles.
        k_tiles = cute.size(gW, mode=[2])
        k_begin = bid_s * k_tiles // self.split_k
        k_end = (bid_s + 1) * k_tiles // self.split_k
        pipeline_init_wait(cluster_shape_mn=(1, cr))
        rec = Int64(0)
        if const_expr(trace != 0):
            cute.arch.barrier()
            rec = _trace_record(trace, trace_idx)
        lead = self.producer_warp * 32  # the TMA warp's first lane

        if warp_idx == self.producer_warp:
            cpasync.prefetch_descriptor(tma_w)
            cpasync.prefetch_descriptor(tma_x)
            cpasync.prefetch_descriptor(tma_sx)
            w_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, S
            )
            n_pre = cutlass.min(k_end - k_begin, S)
            # Weights do not depend on the previous kernel: start the ring
            # before the PDL wait.
            for i in range(n_pre):
                mainloop.producer_acquire(w_state)
                cute.copy(
                    tma_w,
                    tWgW[(None, k_begin + i)],
                    tWsW[(None, w_state.index)],
                    tma_bar_ptr=mainloop.producer_get_barrier(w_state),
                )
                w_state.advance()
            if const_expr(trace != 0):  # noqa: SIM102
                if tidx == lead:
                    _stamp(rec, 1)
            if const_expr(self.config.trigger == "prologue"):
                cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
            if const_expr(trace != 0):  # noqa: SIM102
                if tidx == lead:
                    _stamp(rec, 2)
            if const_expr(self.config.trigger == "wait"):
                cute.arch.griddepcontrol_launch_dependents()
            x_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, S
            )
            for i in range(n_pre):
                bar = mainloop.producer_get_barrier(x_state)
                cute.copy(
                    tma_x,
                    tXgX[(None, k_begin + i)],
                    tXsX[(None, x_state.index)],
                    tma_bar_ptr=bar,
                    mcast_mask=x_mask,
                )
                cute.copy(
                    tma_sx,
                    tSgS[(None, k_begin + i)],
                    tSsS[(None, x_state.index)],
                    tma_bar_ptr=bar,
                )
                x_state.advance()
            for kt in range(k_begin + n_pre, k_end):
                mainloop.producer_acquire(w_state)
                bar = mainloop.producer_get_barrier(w_state)
                cute.copy(
                    tma_w,
                    tWgW[(None, kt)],
                    tWsW[(None, w_state.index)],
                    tma_bar_ptr=bar,
                )
                cute.copy(
                    tma_x,
                    tXgX[(None, kt)],
                    tXsX[(None, w_state.index)],
                    tma_bar_ptr=bar,
                    mcast_mask=x_mask,
                )
                cute.copy(
                    tma_sx,
                    tSgS[(None, kt)],
                    tSsS[(None, w_state.index)],
                    tma_bar_ptr=bar,
                )
                mainloop.producer_commit(w_state)
                w_state.advance()
            if const_expr(self.config.trigger == "end"):
                cute.arch.griddepcontrol_launch_dependents()
            if const_expr(trace != 0):  # noqa: SIM102
                if tidx == lead:
                    _stamp(rec, 3)
            mainloop.producer_tail(w_state)

        if warp_idx < self.producer_warp:
            thr_mma = tiled_mma.get_slice(tidx)
            tCrW = tiled_mma.make_fragment_A(thr_mma.partition_A(sW))
            tCrX = tiled_mma.make_fragment_B(thr_mma.partition_B(sX))
            tCcAcc = thr_mma.partition_C(cute.make_identity_tensor((bR, bT)))
            total = cute.make_rmem_tensor(tCcAcc.shape, Float32)
            total.fill(0.0)
            # One 128-row weight-scale block per MMA warpgroup.
            row_block = (bid_r * bR + (warp_idx // 4) * WG_ROWS) // BLOCK

            read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, S
            )
            if const_expr(trace != 0):
                # (the K loop's own wait on this stage then returns at once)
                mainloop.consumer_wait(read_state)
                if tidx == 0:
                    _stamp(rec, 4)
            read_state = self._mainloop(
                tiled_mma, mainloop, read_state, tCrW, tCrX, sSx, mSw, row_block,
                k_begin, k_end, k_tiles, total, tCcAcc, False,
            )  # fmt: skip
            if const_expr(trace != 0):  # noqa: SIM102
                if tidx == 0:
                    _stamp(rec, 5)

            self._store_or_reduce(
                storage, total, thr_mma, mOut, bid_r, bid_t, bid_s, tidx, rec
            )

        if const_expr(trace != 0):  # noqa: SIM102
            if tidx == 0:
                _stamp(rec, 7)

    def _mainloop(
        self, tiled_mma, mainloop, read_state, tCrW, tCrX, sSx, mSw, row_block,
        k_begin, k_end, k_tiles: int, total, tCcAcc, resident: bool,
    ):  # fmt: skip
        """The CTA's K slice `[k_begin, k_end)` into `total` (traced
        inline). `resident`: the activations of the slice sit in a resident
        buffer from index 0 rather than in the weight ring."""
        if self.config.window > 0:
            # Static block count: every split has k_tiles / split_k blocks.
            assert k_tiles % self.split_k == 0, (k_tiles, self.split_k)
            accs = []
            for _ in range(self.config.window):
                accs.append(cute.make_rmem_tensor(tCcAcc.shape, Float32))
            return mma_k_static(
                tiled_mma, mainloop, read_state, tCrW, tCrX, sSx, mSw, row_block,
                k_begin, k_tiles // self.split_k, total, accs, tCcAcc, resident,
            )  # fmt: skip
        acc0 = cute.make_rmem_tensor(tCcAcc.shape, Float32)
        acc1 = acc0
        if self.config.overlap:
            acc1 = cute.make_rmem_tensor(tCcAcc.shape, Float32)
        return mma_k_range(
            tiled_mma, mainloop, read_state, tCrW, tCrX, sSx, mSw, row_block,
            k_begin, k_end, total, acc0, acc1, tCcAcc, self.config.overlap,
            k_begin if resident else None,
        )  # fmt: skip

    @cute.jit
    def _reduce_init(self, storage, bid_s, tidx):
        """Split-K: the split-0 CTA's receive barrier expects every other
        split's partial tile (one arrival, `red_bytes` of transactions).
        Called before `pipeline_init_arrive`, whose fence publishes it."""
        if const_expr(self.split_k > 1):  # noqa: SIM102
            if bid_s == 0:  # noqa: SIM102
                if tidx == 0:
                    bar = storage.red_mbar.data_ptr()
                    cute.arch.mbarrier_init(bar, 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar, self.config.red_bytes()
                    )

    @cute.jit
    def _store_or_reduce(
        self, storage, total, thr_mma, mOut, bid_r, bid_t, bid_s, tidx, rec
    ):
        """The output tile from the MMA warpgroups' fp32 sums.

        split_k == 1: stored. Split-K: a CTA with split s > 0 pushes its
        partial, in its own fragment order, into slot s - 1 of the split-0
        CTA's receive buffer and is done; the split-0 CTA waits for every
        slot, adds them to its own partial in split order and stores. Slot
        layout: `[slot][i // 4][thread][i % 4]` (16-byte pushes, each
        thread's quads adjacent to its neighbours')."""
        traced = self.config.trace_addr != 0
        if const_expr(self.split_k == 1):
            self._store_tile(storage, total, thr_mma, mOut, bid_r, bid_t)
            if const_expr(traced):  # noqa: SIM102
                if tidx == 0:
                    _stamp(rec, 6)
        else:
            cr = self.config.cluster_r
            if const_expr(cr == 1):
                cute.arch.cluster_wait()  # the receive barrier is initialized
            n_v = cute.size(total) // 4
            t4 = self.num_mma_threads * 4
            red = storage.sRed.data_ptr()
            bar = storage.red_mbar.data_ptr()
            if bid_s == 0:
                _mbar_wait_cluster(bar)
                if const_expr(traced):  # noqa: SIM102
                    if tidx == 0:
                        _stamp(rec, 6)
                sRedT = cute.make_tensor(
                    red + tidx * 4,
                    cute.make_layout(
                        (4, n_v, self.split_k - 1), stride=(1, t4, n_v * t4)
                    ),
                )
                for i in cutlass.range_constexpr(cute.size(total)):
                    acc = Float32(0.0) + total[i]
                    for j in cutlass.range_constexpr(self.split_k - 1):
                        acc = acc + sRedT[i % 4, i // 4, j]
                    total[i] = acc
                self._store_tile(storage, total, thr_mma, mOut, bid_r, bid_t)
            else:
                leader = Int32(0)
                if const_expr(cr > 1):
                    # cluster rank = row peer + cluster_r * split index
                    leader = cute.arch.block_idx_in_cluster() % cr
                base = red + ((bid_s - 1) * n_v) * t4 + tidx * 4
                for q in cutlass.range_constexpr(n_v):
                    _st_async_v4_f32(
                        base + q * t4, bar, leader,
                        total[4 * q], total[4 * q + 1],
                        total[4 * q + 2], total[4 * q + 3],
                    )  # fmt: skip
                if const_expr(traced):  # noqa: SIM102
                    if tidx == 0:
                        _stamp(rec, 6)

    @cute.jit
    def _store_tile(self, storage, total, thr_mma, mOut, bid_r, bid_t):
        """The tile's fp32 sums to `mOut` (bounds-checked). `storage` is
        unused here; the tokens-as-M kernel stages its tile through it."""
        bR, bT = self.block_r, self.block_t
        num_t, num_n = mOut.shape
        # The accumulator holds out^T [N, M]; view the output that way.
        mOutT = cute.make_tensor(
            mOut.iterator,
            cute.make_layout((num_n, num_t), stride=(1, mOut.layout.stride[0])),
        )
        tCgOut = thr_mma.partition_C(cute.local_tile(mOutT, (bR, bT), (bid_r, bid_t)))
        tCcOut = thr_mma.partition_C(
            cute.local_tile(
                cute.make_identity_tensor(mOutT.shape), (bR, bT), (bid_r, bid_t)
            )
        )
        for i in cutlass.range_constexpr(cute.size(total)):
            if cute.elem_less(tCcOut[i], mOutT.shape):
                if const_expr(self.config.add_out):
                    y = Float32(mOut.element_type(total[i]))
                    tCgOut[i] = mOut.element_type(y + Float32(tCgOut[i]))
                else:
                    tCgOut[i] = mOut.element_type(total[i])


# --------------------------------------------------------------------------- host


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


_SCALE_PAD: dict = {}


def padded_scale_view(x_scale):
    """`[M, K/128]` token-contiguous scales as the compact `[M_pad, K/128]`
    view the kernel's TMA reads (`M_pad` = the row stride, a multiple of 4).

    `per_token_group_quant_fp8(..., tma_aligned_scales=True)` allocates only
    up to the last real token of the last group; when M is not a multiple of 4
    the padded view would run past that allocation, so the scales are copied
    into a padded buffer (one small copy kernel). Scales whose row stride is
    not a multiple of 4 (`[K/128, M].t()` at M = 6, say) are copied the same
    way, into a buffer padded to the next multiple of 4."""
    import torch

    m, groups = x_scale.shape
    if x_scale.stride(0) == 1 and groups > 1:
        m_pad = x_scale.stride(1)
    elif x_scale.stride(0) == 1:
        m_pad = max(-(-m // 4) * 4, 4)
    else:
        raise ValueError("x_scale must be token-contiguous (stride (1, M_pad))")
    if m_pad % 4 == 0:
        need = (x_scale.storage_offset() + m_pad * groups) * x_scale.element_size()
        if need <= x_scale.untyped_storage().nbytes():
            return x_scale.as_strided((m_pad, groups), (1, m_pad))
    else:
        # The TMA row stride must be a multiple of 16 bytes.
        m_pad = max(-(-m // 4) * 4, 4)
    key = (m_pad, groups, x_scale.device)
    buf = _SCALE_PAD.get(key)
    if buf is None:
        buf = _SCALE_PAD[key] = torch.zeros(
            groups, m_pad, dtype=torch.float32, device=x_scale.device
        )
    buf[:, :m].copy_(x_scale.T)
    return buf.T


def check_add_out(out, m: int, n: int) -> None:
    """`add_out` reads and writes `out`: it must be the bf16 residual."""
    import torch

    if out is None or out.dtype != torch.bfloat16 or tuple(out.shape) != (m, n):
        raise ValueError("add_out needs out: the [M, N] bf16 residual")


_COMPILED: dict = {}


def compile_gemm(config: GemmConfig, weight, weight_scale, x_q, x_scale_pad, out):
    """One compiled kernel per (config, N, K, device); M is a runtime shape."""
    n, k = weight.shape
    row_tiles = -(-n // (WG_ROWS * config.row_wgs))
    if row_tiles % config.cluster_r:
        raise ValueError(
            f"{row_tiles} row tiles do not split into clusters of {config.cluster_r}"
        )
    key = (config, n, k, out.dtype, weight.device.index)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(
            Sm90BlockFp8Gemm(config),
            _to_cute(weight),
            _to_cute(weight_scale, 4),
            _to_cute(x_q, 16, 0),
            _to_cute(x_scale_pad, 16, 0, 4),
            _to_cute(out, 16, 0),
            _stream(),
        )
    return _COMPILED[key]


def block_fp8_gemm(x_q, x_scale, weight, weight_scale, config: GemmConfig, out=None):
    """`out[M, N] (bf16) = (x_q * x_scale) @ (weight * weight_scale)^T`.

    x_q: [M, K] fp8 e4m3; x_scale: [M, K/128] fp32 token-contiguous (see
    `padded_scale_view`); weight: [N, K] fp8 e4m3; weight_scale:
    [N/128, K/128] fp32. With `config.add_out`, `out` is required (the
    bf16 residual, updated in place)."""
    import torch

    m, k = x_q.shape
    n = weight.shape[0]
    if config.add_out:
        check_add_out(out, m, n)
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_q.device)
    sx = padded_scale_view(x_scale)
    compiled = compile_gemm(config, weight, weight_scale, x_q, sx, out)
    compiled(
        _to_cute(weight),
        _to_cute(weight_scale, 4),
        _to_cute(x_q, 16, 0),
        _to_cute(sx, 16, 0, 4),
        _to_cute(out, 16, 0),
        _stream(),
    )
    return out
