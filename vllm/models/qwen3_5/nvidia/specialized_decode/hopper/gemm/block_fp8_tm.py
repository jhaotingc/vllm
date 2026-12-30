# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tokens-as-M block-FP8 GEMM for SM90 decode at M >= 64:
`out[M, N] = x[M, K] @ w[N, K]^T`, same operands and scales as
`block_fp8.Sm90BlockFp8Gemm`.

The swap-AB kernel puts weight rows on the wgmma M side, which suits small M
(8..32 tokens fill the N side cheaply). From M ~ 64 its K loop is bound by the
MMA warps' issue: every 128-K block's promotion needs one activation scale per
token column (up to 32 per thread), and its large tiles spill. Here the tokens
are the wgmma M side and the weight rows the N side:

* a CTA is one producer warpgroup (one thread issues the TMA ring; registers
  handed to the consumers with `setmaxnreg`) and 1-2 consumer warpgroups of
  64 tokens each;
* `block_n` (weight rows per CTA) is any multiple of 8 up to 200 (128 with
  two wgmma groups in flight: accumulators and sums share the consumers'
  registers), so the tile count can be fitted to the SM count
  (12288 / 96 = 128 CTAs);
* promotion per 128-K block: a thread holds two token rows, so two activation
  scales; the weight scale of each 8-column group comes from a per-tile table
  in shared memory, filled before the PDL wait (a tile may straddle two
  128-row scale blocks);
* the output tile goes through shared memory as bf16 and out in 16-byte
  coalesced stores; split-K uses the swap-AB kernel's cluster push reduce.

Numerics as the swap-AB kernel: fp32 accumulation per 128-K block, folded in
with `acc * (w_scale * x_scale)`.
"""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cuda.bindings.driver import CUstream
from cutlass import Float8E4M3FN, Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from .block_fp8 import (
    BLOCK,
    Sm90BlockFp8Gemm,
    _asm_op,
    _next,
    _stamp,
    _stream,
    _to_cute,
    _trace_begin,
    _trace_record,
    padded_scale_view,
    sx_stage,
)

WG_TOKENS = 64  # tokens per consumer warpgroup (wgmma M)
# setmaxnreg with two consumer warpgroups (384 threads compile to 168
# registers): 128 x 40 + 256 x 232 <= 64K. One consumer warpgroup (256
# threads) already gets the full 255.
PRODUCER_REGS = 40
CONSUMER_REGS = 232


@dataclass(frozen=True)
class TmConfig:
    """One compiled tokens-as-M variant.

    wgs: consumer warpgroups, 64 tokens each (`block_m = 64 * wgs`).
    block_n: weight rows per CTA (the wgmma N): a multiple of 8, 8..200
        (`(window + 1) * block_n <= 400`).
    stages: depth of the 128-K TMA ring.
    split_k: CTAs per output tile along K (a cluster; the swap-AB kernel's
        push reduce); 1, 2, 4 or 8.
    window: 128-K wgmma groups in flight per consumer warpgroup (one
        accumulator each); 1 or 2.
    trigger, trace_addr: as `GemmConfig`.
    """

    wgs: int = 2
    block_n: int = 128
    stages: int = 4
    split_k: int = 1
    window: int = 1
    use_pdl: bool = True
    trigger: str = "end"
    trace_addr: int = 0
    cluster_r: int = 1  # the push reduce's row-peer count; always 1 here

    @property
    def block_m(self) -> int:
        return WG_TOKENS * self.wgs

    def red_bytes(self) -> int:
        return (self.split_k - 1) * self.block_m * self.block_n * 4

    def stage_bytes(self) -> int:
        return (self.block_m + self.block_n) * BLOCK + sx_stage(self.block_m) * 4

    def smem_bytes(self, k: int = 4096) -> int:
        table = (k // BLOCK // self.split_k) * (self.block_n // 8) * 4
        return (
            self.stage_bytes() * self.stages
            + 16 * self.stages
            + table
            + self.red_bytes()
            + 2048
        )

    def validate(self, k: int = 4096) -> None:
        assert self.wgs in (1, 2), self
        assert self.block_n % 8 == 0 and 8 <= self.block_n <= 256, self
        assert self.split_k in (1, 2, 4, 8), self
        assert self.stages >= 2, self
        assert self.window in (1, 2) and self.window <= self.stages, self
        # accumulators + running sums, fp32 per thread: (window + 1) * block_n / 2
        assert (self.window + 1) * self.block_n <= 400, self
        assert self.cluster_r == 1, self
        assert self.trigger in ("prologue", "wait", "end"), self
        # the epilogue stages the bf16 tile (rows padded by 8) in the token ring
        assert self.stages * BLOCK >= 2 * (self.block_n + 8), self
        assert k % BLOCK == 0 and (k // BLOCK) % self.split_k == 0, (self, k)
        assert self.smem_bytes(k) <= 227 * 1024, (self, k)


@dsl_user_op
def _copy16_s2g(s_ptr, g_ptr, *, loc=None, ip=None):
    """16 bytes from shared to global memory (both 16-byte aligned)."""
    s = Int32(s_ptr.toint(loc=loc, ip=ip))
    g = Int64(g_ptr.toint(loc=loc, ip=ip))
    _asm_op(
        None,
        "{\n.reg .b32 %cp<4>;\n"
        "ld.shared.v4.b32 {%cp0, %cp1, %cp2, %cp3}, [$0];\n"
        "st.global.v4.b32 [$1], {%cp0, %cp1, %cp2, %cp3};\n}",
        "r,l,~{memory}",
        [s.ir_value(loc=loc, ip=ip), g.ir_value(loc=loc, ip=ip)],
        loc,
        ip,
    )


def _issue_block_tm(tiled_mma, acc, tCrX, tCrW, stage, num_kb):
    """The wgmma group of one 128-K block into `acc` (overwritten; see
    `block_fp8._issue_block`)."""
    acc.fill(0.0)
    warpgroup.fence()
    for kb in range(num_kb):
        cute.gemm(
            tiled_mma,
            acc,
            tCrX[(None, None, kb, stage)],
            tCrW[(None, None, kb, stage)],
            acc,
        )
    warpgroup.commit_group()


def _promote_tm(total, acc, sSwT, kb, sSx, stage, row0, row1, n_groups):
    """`total += acc * (w_scale * x_scale)` for one 128-K block.

    The SM90 64xN fp32 accumulator fragment is (2 columns, 2 rows, N/8 column
    groups): element `c + 2 r + 4 j` sits at row `row_r` and column
    `8 j + 2 (lane % 4) + c`. A column group never straddles a 128-row
    weight-scale block, so one table entry per group."""
    sx0 = sSx[row0, 0, stage]
    sx1 = sSx[row1, 0, stage]
    for j in range(n_groups):
        sw = sSwT[j, kb]
        s0 = sw * sx0
        s1 = sw * sx1
        for c in range(2):
            i0 = c + 4 * j
            i1 = c + 2 + 4 * j
            total[i0] = total[i0] + acc[i0] * s0
            total[i1] = total[i1] + acc[i1] * s1


def tm_k_static(
    tiled_mma, mainloop, read_state, tCrX, tCrW, sSx, sSwT, n_blocks: int,
    total, accs: list, row0, row1, n_groups: int,
):  # fmt: skip
    """The CTA's `n_blocks` 128-K blocks into `total` with `len(accs)`
    wgmma groups in flight (`block_fp8.mma_k_static`'s schedule)."""
    num_kb = cute.size(tCrX, mode=[2])
    window = len(accs)
    rel_state = read_state.clone()
    for j in range(n_blocks):
        mainloop.consumer_wait(read_state)
        _issue_block_tm(
            tiled_mma, accs[j % window], tCrX, tCrW, read_state.index, num_kb
        )
        read_state = _next(read_state)
        if j >= window - 1:
            warpgroup.wait_group(window - 1)
            jj = j - window + 1
            _promote_tm(
                total, accs[jj % window], sSwT, jj, sSx, rel_state.index,
                row0, row1, n_groups,
            )  # fmt: skip
            mainloop.consumer_release(rel_state)
            rel_state = _next(rel_state)
    warpgroup.wait_group(0)
    for jj in range(max(0, n_blocks - window + 1), n_blocks):
        _promote_tm(
            total, accs[jj % window], sSwT, jj, sSx, rel_state.index,
            row0, row1, n_groups,
        )  # fmt: skip
        mainloop.consumer_release(rel_state)
        rel_state = _next(rel_state)
    return read_state


def _set_regs(count: int, increase: bool):
    name = "setmaxregister_increase" if increase else "setmaxregister_decrease"
    if hasattr(cute.arch, name):
        getattr(cute.arch, name)(count)
    elif increase:
        cute.arch.warpgroup_reg_alloc(count)
    else:
        cute.arch.warpgroup_reg_dealloc(count)


class Sm90BlockFp8GemmTM(Sm90BlockFp8Gemm):
    """`out = x @ w^T` with block-FP8 operands, tokens on the wgmma M side;
    one variant per `TmConfig` and weight shape."""

    config: TmConfig

    def __init__(self, config: TmConfig, k: int) -> None:
        config.validate(k)
        self.config = config
        self.block_m = config.block_m
        self.block_n = config.block_n
        self.stages = config.stages
        self.split_k = config.split_k
        self.num_mma_threads = 128 * config.wgs
        self.producer_warp = 4 * config.wgs  # first warp of the producer warpgroup
        self.threads = self.num_mma_threads + 128

    @cute.jit
    def __call__(
        self,
        mW: cute.Tensor,  # (N, K) fp8, K-major
        mSw: cute.Tensor,  # (N/128, K/128) fp32
        mX: cute.Tensor,  # (M, K) fp8, K-major
        mSx: cute.Tensor,  # (M, K/128) fp32, tokens contiguous
        mOut: cute.Tensor,  # (M, N) bf16, N contiguous
        stream: CUstream,
    ):
        bM, bN, bK, S = self.block_m, self.block_n, BLOCK, self.stages
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            Float8E4M3FN,
            Float8E4M3FN,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.K,
            Float32,
            (self.config.wgs, 1, 1),
            (WG_TOKENS, bN),
        )
        x_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR, (bM, bN, bK), Float8E4M3FN, S
        )
        w_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR, (bM, bN, bK), Float8E4M3FN, S
        )
        sx_layout = cute.make_layout((bM, 1, S), stride=(1, bM, sx_stage(bM)))
        tma_x, mX_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mX,
            cute.slice_(x_layout, (None, None, 0)),
            (bM, bK),
        )
        tma_w, mW_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mW,
            cute.slice_(w_layout, (None, None, 0)),
            (bN, bK),
        )
        tma_sx, mSx_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mSx,
            cute.slice_(sx_layout, (None, None, 0)),
            (bM, 1),
        )
        kpc = mW.shape[1] // bK // self.split_k
        sw_layout = cute.make_layout((bN // 8, kpc), stride=(1, bN // 8))

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, S * 2]
            sX: cute.struct.Align[
                cute.struct.MemRange[Float8E4M3FN, cute.cosize(x_layout)], 1024
            ]
            sW: cute.struct.Align[
                cute.struct.MemRange[Float8E4M3FN, cute.cosize(w_layout)], 1024
            ]
            sSx: cute.struct.Align[
                cute.struct.MemRange[Float32, cute.cosize(sx_layout)], 128
            ]
            sSw: cute.struct.Align[
                cute.struct.MemRange[Float32, cute.cosize(sw_layout)], 16
            ]
            red_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            sRed: cute.struct.Align[
                cute.struct.MemRange[Float32, max(4, self.config.red_bytes() // 4)], 16
            ]
            trace_idx: cute.struct.MemRange[Int32, 4]

        self.shared_storage = SharedStorage
        self.kernel_tm(
            tma_x,
            mX_tma,
            tma_w,
            mW_tma,
            tma_sx,
            mSx_tma,
            mSw,
            mOut,
            tiled_mma,
            x_layout,
            w_layout,
            sx_layout,
            sw_layout,
        ).launch(
            # Token tiles of one weight tile launch next to each other, so the
            # weights stream from HBM once and the other token tiles hit L2.
            grid=[
                cute.ceil_div(mX.shape[0], bM),
                cute.ceil_div(mW.shape[0], bN),
                self.split_k,
            ],
            block=[self.threads, 1, 1],
            cluster=[1, 1, self.split_k],
            stream=stream,
            use_pdl=self.config.use_pdl,
        )

    @cute.kernel
    def kernel_tm(
        self,
        tma_x: cute.CopyAtom,
        mX: cute.Tensor,
        tma_w: cute.CopyAtom,
        mW: cute.Tensor,
        tma_sx: cute.CopyAtom,
        mSx: cute.Tensor,
        mSw: cute.Tensor,
        mOut: cute.Tensor,
        tiled_mma: cute.TiledMma,
        x_layout: cute.ComposedLayout,
        w_layout: cute.ComposedLayout,
        sx_layout: cute.Layout,
        sw_layout: cute.Layout,
    ):
        bM, bN, bK, S = self.block_m, self.block_n, BLOCK, self.stages
        tidx, _, _ = cute.arch.thread_idx()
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
            cute.size_in_bytes(Float8E4M3FN, cute.slice_(x_layout, (None, None, 0)))
            + cute.size_in_bytes(Float8E4M3FN, cute.slice_(w_layout, (None, None, 0)))
            + cute.size_in_bytes(Float32, cute.slice_(sx_layout, (None, None, 0)))
        )
        mainloop = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=S,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 4 * self.config.wgs
            ),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        self._reduce_init(storage, bid_s, tidx)
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
        if const_expr(self.split_k > 1):
            # The split-0 CTA's receive barrier; waited on before the push.
            cute.arch.cluster_arrive_relaxed()

        sX = storage.sX.get_tensor(x_layout.outer, swizzle=x_layout.inner)
        sW = storage.sW.get_tensor(w_layout.outer, swizzle=w_layout.inner)
        sSx = storage.sSx.get_tensor(sx_layout)
        sSwT = storage.sSw.get_tensor(sw_layout)
        gX = cute.local_tile(mX, (bM, bK), (bid_t, None))  # (bM, bK, k_tiles)
        gW = cute.local_tile(mW, (bN, bK), (bid_r, None))  # (bN, bK, k_tiles)
        gSx = cute.local_tile(mSx, (bM, 1), (bid_t, None))  # (bM, 1, k_tiles)
        tXsX, tXgX = cpasync.tma_partition(
            tma_x,
            0,
            cute.make_layout(1),
            cute.group_modes(sX, 0, 2),
            cute.group_modes(gX, 0, 2),
        )
        tWsW, tWgW = cpasync.tma_partition(
            tma_w,
            0,
            cute.make_layout(1),
            cute.group_modes(sW, 0, 2),
            cute.group_modes(gW, 0, 2),
        )
        tSsS, tSgS = cpasync.tma_partition(
            tma_sx,
            0,
            cute.make_layout(1),
            cute.group_modes(sSx, 0, 2),
            cute.group_modes(gSx, 0, 2),
        )
        k_tiles = cute.size(gW, mode=[2])
        kpc = k_tiles // self.split_k
        k_begin = bid_s * kpc
        pipeline_init_wait(cluster_shape_mn=(1, 1))
        rec = Int64(0)
        if const_expr(trace != 0):
            cute.arch.barrier()
            rec = _trace_record(trace, trace_idx)
        lead = self.producer_warp * 32  # the TMA thread

        if warp_idx >= self.producer_warp:
            if const_expr(self.config.wgs > 1):
                _set_regs(PRODUCER_REGS, increase=False)
            if warp_idx == self.producer_warp:
                cpasync.prefetch_descriptor(tma_x)
                cpasync.prefetch_descriptor(tma_w)
                cpasync.prefetch_descriptor(tma_sx)
                w_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, S
                )
                n_pre = min(kpc, S)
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
                    )
                    cute.copy(
                        tma_sx,
                        tSgS[(None, k_begin + i)],
                        tSsS[(None, x_state.index)],
                        tma_bar_ptr=bar,
                    )
                    x_state.advance()
                for kt in range(k_begin + n_pre, k_begin + kpc):
                    mainloop.producer_acquire(w_state)
                    bar = mainloop.producer_get_barrier(w_state)
                    cute.copy(
                        tma_w, tWgW[(None, kt)], tWsW[(None, w_state.index)],
                        tma_bar_ptr=bar,
                    )  # fmt: skip
                    cute.copy(
                        tma_x, tXgX[(None, kt)], tXsX[(None, w_state.index)],
                        tma_bar_ptr=bar,
                    )  # fmt: skip
                    cute.copy(
                        tma_sx, tSgS[(None, kt)], tSsS[(None, w_state.index)],
                        tma_bar_ptr=bar,
                    )  # fmt: skip
                    mainloop.producer_commit(w_state)
                    w_state.advance()
                if const_expr(self.config.trigger == "end"):
                    cute.arch.griddepcontrol_launch_dependents()
                if const_expr(trace != 0):  # noqa: SIM102
                    if tidx == lead:
                        _stamp(rec, 3)
                mainloop.producer_tail(w_state)

        if warp_idx < self.producer_warp:
            if const_expr(self.config.wgs > 1):
                _set_regs(CONSUMER_REGS, increase=True)
            # Weight scale of every 8-column group and K block of the slice
            # (static data: no PDL wait).
            n_groups = bN // 8
            n_sw = cute.size(mSw, mode=[0])
            for it in cutlass.range_constexpr(
                -(-(n_groups * kpc) // self.num_mma_threads)
            ):
                e = it * self.num_mma_threads + tidx
                if e < n_groups * kpc:
                    j = e % n_groups
                    kb = e // n_groups
                    nb = cutlass.min((bid_r * bN + j * 8) // BLOCK, n_sw - 1)
                    sSwT[j, kb] = mSw[nb, k_begin + kb]
            cute.arch.barrier(barrier_id=1, number_of_threads=self.num_mma_threads)

            thr_mma = tiled_mma.get_slice(tidx)
            tCrX = tiled_mma.make_fragment_A(thr_mma.partition_A(sX))
            tCrW = tiled_mma.make_fragment_B(thr_mma.partition_B(sW))
            tCcAcc = thr_mma.partition_C(cute.make_identity_tensor((bM, bN)))
            total = cute.make_rmem_tensor(tCcAcc.shape, Float32)
            total.fill(0.0)
            row0 = tCcAcc[0][0]
            row1 = tCcAcc[2][0]
            accs = []
            for _ in cutlass.range_constexpr(self.config.window):
                accs.append(cute.make_rmem_tensor(tCcAcc.shape, Float32))
            read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, S
            )
            if const_expr(trace != 0):
                mainloop.consumer_wait(read_state)
                if tidx == 0:
                    _stamp(rec, 4)
            read_state = tm_k_static(
                tiled_mma, mainloop, read_state, tCrX, tCrW, sSx, sSwT, kpc,
                total, accs, row0, row1, n_groups,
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

    @cute.jit
    def _store_tile(self, storage, total, thr_mma, mOut, bid_r, bid_t):
        """bf16 tile through the (idle) token ring, then 16-byte stores of
        whole rows; rows past M and column groups past N are skipped."""
        bM, bN = self.block_m, self.block_n
        ld = bN + 8  # padded row: the fragment's bf16x2 writes avoid bank conflicts
        stage_ptr = cute.recast_ptr(storage.sX.data_ptr(), None, mOut.element_type)
        sOut = cute.make_tensor(stage_ptr, cute.make_layout((bM, bN), stride=(ld, 1)))
        tidx, _, _ = cute.arch.thread_idx()
        # every consumer warpgroup's last wgmma has read the ring
        cute.arch.barrier(barrier_id=1, number_of_threads=self.num_mma_threads)
        tCsOut = thr_mma.partition_C(sOut)
        for i in cutlass.range_constexpr(cute.size(total)):
            tCsOut[i] = mOut.element_type(total[i])
        cute.arch.barrier(barrier_id=1, number_of_threads=self.num_mma_threads)
        num_t, num_n = mOut.shape
        row_stride = mOut.layout.stride[0]
        vec_per_row = bN // 8
        n_vec = bM * vec_per_row
        for it in cutlass.range_constexpr(-(-n_vec // self.num_mma_threads)):
            v = it * self.num_mma_threads + tidx
            if v < n_vec:
                r = v // vec_per_row
                c = (v % vec_per_row) * 8
                t = bid_t * bM + r
                n = bid_r * bN + c
                if t < num_t:  # noqa: SIM102
                    if n < num_n:
                        _copy16_s2g(
                            stage_ptr + (r * ld + c),
                            mOut.iterator + (t * row_stride + n),
                        )


# --------------------------------------------------------------------------- host

_COMPILED: dict = {}


def compile_gemm_tm(config: TmConfig, weight, weight_scale, x_q, x_scale_pad, out):
    """One compiled kernel per (config, N, K, device); M is a runtime shape."""
    n, k = weight.shape
    if n % 8:
        raise ValueError(f"N = {n} is not a multiple of 8")
    if out.element_size() != 2:
        raise ValueError(f"output dtype {out.dtype}: the epilogue stores bf16")
    key = (config, n, k, out.dtype, weight.device.index)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(
            Sm90BlockFp8GemmTM(config, k),
            _to_cute(weight),
            _to_cute(weight_scale, 4),
            _to_cute(x_q, 16, 0),
            _to_cute(x_scale_pad, 16, 0, 4),
            _to_cute(out, 16, 0),
            _stream(),
        )
    return _COMPILED[key]


def block_fp8_gemm_tm(x_q, x_scale, weight, weight_scale, config: TmConfig, out=None):
    """`block_fp8.block_fp8_gemm` with tokens on the wgmma M side (M >= 64).

    x_q: [M, K] fp8 e4m3; x_scale: [M, K/128] fp32 token-contiguous (see
    `padded_scale_view`); weight: [N, K] fp8 e4m3, N a multiple of 8;
    weight_scale: [N/128, K/128] fp32. Output bf16 [M, N] with 16-byte
    aligned rows."""
    import torch

    m, k = x_q.shape
    n = weight.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_q.device)
    sx = padded_scale_view(x_scale)
    compiled = compile_gemm_tm(config, weight, weight_scale, x_q, sx, out)
    compiled(
        _to_cute(weight),
        _to_cute(weight_scale, 4),
        _to_cute(x_q, 16, 0),
        _to_cute(sx, 16, 0, 4),
        _to_cute(out, 16, 0),
        _stream(),
    )
    return out
