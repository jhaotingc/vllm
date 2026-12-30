# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent stream-K form of the SM90 block-FP8 decode GEMM.

Same operands, numerics and mainloop as `block_fp8.Sm90BlockFp8Gemm`; what
changes is the schedule:

* the grid is one CTA per SM. The work is the sequence of units
  `(output tile, 128-K block)`, tile-major; with `G = min(grid, U)`
  CTA `c < G` takes units `[c*U//G, (c+1)*U//G)` and the rest idle.
  Every SM streams the same number of weight bytes (+- one 128-K block),
  whatever the shape, and M stays a runtime value (one compiled kernel per
  config and weight shape);
* a CTA keeps one running sum per tile segment. A segment that covers a whole
  tile is stored directly. A partial segment goes to a global fp32 slot (each
  CTA owns two: its first and its last segment), then thread 0 increments the
  tile's arrival counter (acq_rel, after a CTA barrier); the CTA that
  completes the count sums every contributor's partial in contributor order
  (deterministic, peers loaded in groups), stores the tile and puts the
  counter back to zero, so the workspace is ready for the next call or graph
  replay without a memset;
* a CTA runs its last (partial) segment first, then its first, then the whole
  tiles between them: the partial-tile fixups overlap the whole tiles' weight
  stream instead of ending the kernel;
* the TMA warp walks the same unit sequence and streams across tile and
  segment boundaries without a bubble; the weight half of the first ring
  stages goes out before `griddepcontrol.wait`.

The unit walk, the partial/arrival protocol and the producer are the pieces a
persistent decode kernel reuses with several ops in one unit sequence.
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

from .block_fp8 import BLOCK, WG_ROWS, mma_k_range, sx_stage

_SHARED_FLAG_BARRIER = 2  # named barrier id of the MMA warpgroups


def _asm(result, code, constraints, operands, loc, ip):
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
def _atom_add_acq_rel(addr: Int64, value: Int32, *, loc=None, ip=None) -> Int32:
    """`atom.add.acq_rel.gpu` on a global u32; returns the old value."""
    out = _asm(
        T.i32(),
        "atom.add.acq_rel.gpu.global.u32 $0, [$1], $2;",
        "=r,l,r",
        [addr.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        loc,
        ip,
    )
    return Int32(out)


@dsl_user_op
def _st_relaxed_u32(addr: Int64, value: Int32, *, loc=None, ip=None):
    _asm(
        None,
        "st.relaxed.gpu.global.u32 [$0], $1;",
        "l,r",
        [addr.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        loc,
        ip,
    )


@dsl_user_op
def _st_cg_f32(addr: Int64, value: Float32, *, loc=None, ip=None):
    _asm(
        None,
        "st.global.cg.f32 [$0], $1;",
        "l,f",
        [addr.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        loc,
        ip,
    )


@dsl_user_op
def _ld_cg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    out = _asm(
        T.f32(),
        "ld.global.cg.f32 $0, [$1];",
        "=f,l",
        [addr.ir_value(loc=loc, ip=ip)],
        loc,
        ip,
    )
    return Float32(out)


@dataclass(frozen=True)
class PersistentConfig:
    row_wgs: int = 1
    block_t: int = 16
    stages: int = 12
    use_pdl: bool = True
    overlap: bool = True  # as GemmConfig.overlap

    def validate(self) -> None:
        assert self.row_wgs in (1, 2), self
        assert self.block_t % 8 == 0 and 8 <= self.block_t <= 128, self
        rows = WG_ROWS * self.row_wgs
        per_stage = rows * BLOCK + self.block_t * BLOCK + sx_stage(self.block_t) * 4
        assert self.stages >= 2 and per_stage * self.stages + 4096 <= 227 * 1024, self


class Sm90BlockFp8GemmPersistent:
    """`out = x @ w^T` (block FP8), one CTA per SM, stream-K units."""

    def __init__(self, config: PersistentConfig, num_ctas: int) -> None:
        config.validate()
        self.config = config
        self.num_ctas = num_ctas
        self.block_r = WG_ROWS * config.row_wgs
        self.block_t = config.block_t
        self.stages = config.stages
        self.num_mma_threads = 128 * config.row_wgs
        self.producer_warp = 4 * config.row_wgs
        self.threads = self.num_mma_threads + 32
        # values of the fp32 running sum per MMA thread
        self.acc_values = WG_ROWS * self.block_t // 128

    def workspace_shapes(self, n: int, m: int):
        """(partial slots, arrival counters) for up to `m` tokens. The
        counters start at zero and each call leaves them at zero, so calls
        ordered on one stream may share a workspace (each call touches it only
        after `griddepcontrol.wait`). Ops that can run concurrently, such as
        two ops of one persistent kernel, need their own."""
        tiles = -(-n // self.block_r) * -(-m // self.block_t)
        return (
            (2 * self.num_ctas, self.acc_values, self.num_mma_threads),
            (tiles,),
        )

    @cute.jit
    def __call__(
        self,
        mW: cute.Tensor,  # (N, K) fp8
        mSw: cute.Tensor,  # (N/128, K/128) fp32
        mX: cute.Tensor,  # (M, K) fp8
        mSx: cute.Tensor,  # (M_pad, K/128) fp32, tokens contiguous
        mOut: cute.Tensor,  # (M, N) bf16 (or fp32)
        mPart: cute.Tensor,  # (2 * G, acc_values, mma threads) fp32
        mCount: cute.Tensor,  # (>= tiles,) int32, zero at allocation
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
        sx_layout = cute.make_layout((bT, 1, S), stride=(1, bT, sx_stage(bT)))
        tma_w, mW_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mW,
            cute.slice_(w_layout, (None, None, 0)),
            (bR, bK),
        )
        tma_x, mX_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mX,
            cute.slice_(x_layout, (None, None, 0)),
            (bT, bK),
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
            flag: cute.struct.MemRange[Int32, 4]
            sW: cute.struct.Align[
                cute.struct.MemRange[Float8E4M3FN, cute.cosize(w_layout)], 1024
            ]
            sX: cute.struct.Align[
                cute.struct.MemRange[Float8E4M3FN, cute.cosize(x_layout)], 1024
            ]
            sSx: cute.struct.Align[
                cute.struct.MemRange[Float32, cute.cosize(sx_layout)], 128
            ]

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
            mPart,
            mCount,
            tiled_mma,
            w_layout,
            x_layout,
            sx_layout,
        ).launch(
            grid=[self.num_ctas, 1, 1],
            block=[self.threads, 1, 1],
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
        mPart: cute.Tensor,
        mCount: cute.Tensor,
        tiled_mma: cute.TiledMma,
        w_layout: cute.ComposedLayout,
        x_layout: cute.ComposedLayout,
        sx_layout: cute.Layout,
    ):
        bR, bT, bK, S = self.block_r, self.block_t, BLOCK, self.stages
        tidx, _, _ = cute.arch.thread_idx()
        # Accumulate always; _issue_block zeroes the accumulator per block.
        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
        cta, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        tx_bytes = (
            cute.size_in_bytes(Float8E4M3FN, cute.slice_(w_layout, (None, None, 0)))
            + cute.size_in_bytes(Float8E4M3FN, cute.slice_(x_layout, (None, None, 0)))
            + cute.size_in_bytes(Float32, cute.slice_(sx_layout, (None, None, 0)))
        )
        mainloop = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=S,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 4 * self.config.row_wgs
            ),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sW = storage.sW.get_tensor(w_layout.outer, swizzle=w_layout.inner)
        sX = storage.sX.get_tensor(x_layout.outer, swizzle=x_layout.inner)
        sSx = storage.sSx.get_tensor(sx_layout)
        sFlag = storage.flag.get_tensor(cute.make_layout(4))

        num_t, num_n = mOut.shape
        k_tiles = cute.ceil_div(mW.shape[1], bK)
        t_tiles = cute.ceil_div(num_t, bT)
        tiles = cute.ceil_div(num_n, bR) * t_tiles
        units = tiles * k_tiles
        # Active CTAs; each has at least one unit, so every CTA in a tile's
        # contributor range arrives.
        G = cutlass.min(Int32(self.num_ctas), units)
        u_begin = cutlass.min(cta, G) * units // G
        u_end = cutlass.min(cta + 1, G) * units // G
        # Processing order: the CTA's last (partial) tile segment, then its
        # first, then the whole tiles between them. The partial-tile fixups
        # then overlap the whole tiles' weight stream, and a CTA with a whole
        # tile ends on a plain store.
        head_end = cutlass.min(u_end, (u_begin // k_tiles + 1) * k_tiles)
        tail_start = cutlass.max(head_end, (u_end - 1) // k_tiles * k_tiles)
        len_t = u_end - tail_start
        len_th = len_t + head_end - u_begin
        n_units = u_end - u_begin
        pipeline_init_wait(cluster_shape_mn=(1, 1))

        if warp_idx == self.producer_warp:
            cpasync.prefetch_descriptor(tma_w)
            cpasync.prefetch_descriptor(tma_x)
            cpasync.prefetch_descriptor(tma_sx)
            gW = cute.local_tile(mW, (bR, bK), (None, None))  # (bR, bK, r, k)
            gX = cute.local_tile(mX, (bT, bK), (None, None))  # (bT, bK, t, k)
            gSx = cute.local_tile(mSx, (bT, 1), (None, None))  # (bT, 1, t, k)
            tWsW, tWgW = cpasync.tma_partition(
                tma_w, 0, cute.make_layout(1),
                cute.group_modes(sW, 0, 2), cute.group_modes(gW, 0, 2),
            )  # fmt: skip
            tXsX, tXgX = cpasync.tma_partition(
                tma_x, 0, cute.make_layout(1),
                cute.group_modes(sX, 0, 2), cute.group_modes(gX, 0, 2),
            )  # fmt: skip
            tSsS, tSgS = cpasync.tma_partition(
                tma_sx, 0, cute.make_layout(1),
                cute.group_modes(sSx, 0, 2), cute.group_modes(gSx, 0, 2),
            )  # fmt: skip
            w_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, S
            )
            n_pre = cutlass.min(n_units, S)
            # Weights first, before the PDL wait.
            for i in range(n_pre):
                u = self._unit(i, u_begin, head_end, tail_start, len_t, len_th)
                tile = u // k_tiles
                mainloop.producer_acquire(w_state)
                cute.copy(
                    tma_w,
                    tWgW[(None, tile // t_tiles, u - tile * k_tiles)],
                    tWsW[(None, w_state.index)],
                    tma_bar_ptr=mainloop.producer_get_barrier(w_state),
                )
                w_state.advance()
            cute.arch.griddepcontrol_wait()
            x_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, S
            )
            for i in range(n_pre):
                u = self._unit(i, u_begin, head_end, tail_start, len_t, len_th)
                tile = u // k_tiles
                kt = u - tile * k_tiles
                tt = tile % t_tiles
                bar = mainloop.producer_get_barrier(x_state)
                cute.copy(
                    tma_x, tXgX[(None, tt, kt)], tXsX[(None, x_state.index)],
                    tma_bar_ptr=bar,
                )  # fmt: skip
                cute.copy(
                    tma_sx, tSgS[(None, tt, kt)], tSsS[(None, x_state.index)],
                    tma_bar_ptr=bar,
                )  # fmt: skip
                x_state.advance()
            for p in range(n_pre, n_units):
                u = self._unit(p, u_begin, head_end, tail_start, len_t, len_th)
                tile = u // k_tiles
                kt = u - tile * k_tiles
                tt = tile % t_tiles
                mainloop.producer_acquire(w_state)
                bar = mainloop.producer_get_barrier(w_state)
                cute.copy(
                    tma_w, tWgW[(None, tile // t_tiles, kt)],
                    tWsW[(None, w_state.index)], tma_bar_ptr=bar,
                )  # fmt: skip
                cute.copy(
                    tma_x, tXgX[(None, tt, kt)], tXsX[(None, w_state.index)],
                    tma_bar_ptr=bar,
                )  # fmt: skip
                cute.copy(
                    tma_sx, tSgS[(None, tt, kt)], tSsS[(None, w_state.index)],
                    tma_bar_ptr=bar,
                )  # fmt: skip
                mainloop.producer_commit(w_state)
                w_state.advance()
            cute.arch.griddepcontrol_launch_dependents()
            mainloop.producer_tail(w_state)

        if warp_idx < self.producer_warp:
            thr_mma = tiled_mma.get_slice(tidx)
            tCrW = tiled_mma.make_fragment_A(thr_mma.partition_A(sW))
            tCrX = tiled_mma.make_fragment_B(thr_mma.partition_B(sX))
            tCcAcc = thr_mma.partition_C(cute.make_identity_tensor((bR, bT)))
            acc = cute.make_rmem_tensor(tCcAcc.shape, Float32)
            acc1 = acc
            if const_expr(self.config.overlap):
                acc1 = cute.make_rmem_tensor(tCcAcc.shape, Float32)
            total = cute.make_rmem_tensor(tCcAcc.shape, Float32)
            n_vals = cute.size(total)
            # Peers whose partials are loaded together in the fixup.
            group = max(1, min(4, 64 // self.acc_values))
            bufs = [cute.make_rmem_tensor(tCcAcc.shape, Float32) for _ in range(group)]
            wg_row = (warp_idx // 4) * WG_ROWS
            mOutT = cute.make_tensor(
                mOut.iterator,
                cute.make_layout((num_n, num_t), stride=(1, mOut.layout.stride[0])),
            )
            cOutT = cute.make_identity_tensor(mOutT.shape)
            first_tile = u_begin // k_tiles
            read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, S
            )

            p = Int32(0)
            while p < n_units:
                u = self._unit(p, u_begin, head_end, tail_start, len_t, len_th)
                tile = u // k_tiles
                k_lo = u - tile * k_tiles
                # Segments end at the end of the tile or of the region (tail,
                # head, whole tiles) the position is in.
                region_end = n_units
                if p < len_th:
                    region_end = len_th
                if p < len_t:
                    region_end = len_t
                k_hi = cutlass.min(k_tiles, k_lo + region_end - p)
                rt = tile // t_tiles
                tt = tile % t_tiles
                row_block = (rt * bR + wg_row) // BLOCK
                total.fill(0.0)
                read_state = mma_k_range(
                    tiled_mma, mainloop, read_state, tCrW, tCrX, sSx, mSw,
                    row_block, k_lo, k_hi, total, acc, acc1, tCcAcc,
                    self.config.overlap,
                )  # fmt: skip

                tCgOut = thr_mma.partition_C(cute.local_tile(mOutT, (bR, bT), (rt, tt)))
                tCcOut = thr_mma.partition_C(cute.local_tile(cOutT, (bR, bT), (rt, tt)))
                if k_hi - k_lo == k_tiles:  # the whole tile
                    for i in cutlass.range_constexpr(n_vals):
                        if cute.elem_less(tCcOut[i], mOutT.shape):
                            tCgOut[i] = mOut.element_type(total[i])
                else:
                    # Partial: own slot (first or last segment of this CTA).
                    slot = 2 * cta + cutlass.min(tile - first_tile, 1)
                    self._store_partial(mPart, slot, total, tidx)
                    # The barrier orders every thread's partial before thread
                    # 0's release (acq_rel) increment; on the last arrival its
                    # acquire plus the second barrier make the peers' partials
                    # visible to the whole CTA.
                    cute.arch.barrier(
                        barrier_id=_SHARED_FLAG_BARRIER,
                        number_of_threads=self.num_mma_threads,
                    )
                    c_first = ((tile * k_tiles + 1) * G + units - 1) // units - 1
                    c_last = ((tile + 1) * k_tiles * G + units - 1) // units - 1
                    contributors = c_last - c_first + 1
                    if tidx == 0:
                        count_addr = mCount.iterator.toint() + Int64(tile) * 4
                        old = _atom_add_acq_rel(count_addr, Int32(1))
                        last = Int32(0)
                        if old + 1 == contributors:
                            # Every contributor has arrived: nobody else
                            # touches this counter in this call.
                            last = Int32(1)
                            _st_relaxed_u32(count_addr, Int32(0))
                        sFlag[0] = last
                    cute.arch.barrier(
                        barrier_id=_SHARED_FLAG_BARRIER,
                        number_of_threads=self.num_mma_threads,
                    )
                    if sFlag[0] == 1:
                        # Sum every contributor in contributor order; the
                        # loads of up to `group` peers are issued together.
                        for i in cutlass.range_constexpr(n_vals):
                            acc[i] = Float32(0.0)
                        c0 = c_first
                        while c0 <= c_last:
                            for j in cutlass.range_constexpr(group):
                                c = c0 + j
                                if c <= c_last:  # noqa: SIM102
                                    if c != cta:
                                        c_tile = (c * units // G) // k_tiles
                                        peer = 2 * c + cutlass.min(tile - c_tile, 1)
                                        self._load_partial(mPart, peer, bufs[j], tidx)
                            for j in cutlass.range_constexpr(group):
                                c = c0 + j
                                if c <= c_last:
                                    if c == cta:
                                        for i in cutlass.range_constexpr(n_vals):
                                            acc[i] = acc[i] + total[i]
                                    else:
                                        for i in cutlass.range_constexpr(n_vals):
                                            acc[i] = acc[i] + bufs[j][i]
                            c0 = c0 + group
                        for i in cutlass.range_constexpr(n_vals):
                            if cute.elem_less(tCcOut[i], mOutT.shape):
                                tCgOut[i] = mOut.element_type(acc[i])
                p = p + k_hi - k_lo

    @cute.jit
    def _store_partial(self, mPart: cute.Tensor, slot, total: cute.Tensor, tidx):
        base = mPart.iterator.toint() + Int64(slot) * (
            self.acc_values * self.num_mma_threads * 4
        )
        for i in cutlass.range_constexpr(self.acc_values):
            _st_cg_f32(base + Int64(i * self.num_mma_threads + tidx) * 4, total[i])

    @cute.jit
    def _load_partial(self, mPart: cute.Tensor, slot, buf: cute.Tensor, tidx):
        base = mPart.iterator.toint() + Int64(slot) * (
            self.acc_values * self.num_mma_threads * 4
        )
        for i in cutlass.range_constexpr(self.acc_values):
            buf[i] = _ld_cg_f32(base + Int64(i * self.num_mma_threads + tidx) * 4)

    @cute.jit
    def _unit(self, p, u_begin, head_end, tail_start, len_t, len_th):
        """The unit at position `p` of the CTA's processing order."""
        u = head_end + (p - len_th)
        if p < len_th:
            u = u_begin + (p - len_t)
        if p < len_t:
            u = tail_start + p
        return u


# --------------------------------------------------------------------------- host

_COMPILED: dict = {}
_WORKSPACE: dict = {}


def persistent_gemm(x_q, x_scale, weight, weight_scale, config: PersistentConfig,
                    num_ctas: int | None = None, out=None):  # fmt: skip
    """Same contract as `block_fp8.block_fp8_gemm`; one CTA per SM.
    One compiled kernel per (config, grid, N, K); M is a runtime shape."""
    import torch

    from .block_fp8 import _stream, _to_cute, padded_scale_view

    m, k = x_q.shape
    n = weight.shape[0]
    dev = x_q.device
    if num_ctas is None:
        num_ctas = torch.cuda.get_device_properties(dev).multi_processor_count
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    sx = padded_scale_view(x_scale)
    kernel = Sm90BlockFp8GemmPersistent(config, num_ctas)
    part_shape, count_shape = kernel.workspace_shapes(n, m)
    wkey = (config, num_ctas, count_shape, dev.index)
    if wkey not in _WORKSPACE:
        _WORKSPACE[wkey] = (
            torch.empty(part_shape, dtype=torch.float32, device=dev),
            torch.zeros(count_shape, dtype=torch.int32, device=dev),
        )
    part, count = _WORKSPACE[wkey]
    args = (
        _to_cute(weight),
        _to_cute(weight_scale, 4),
        _to_cute(x_q, 16, 0),
        _to_cute(sx, 16, 0, 4),
        _to_cute(out, 16, 0),
        _to_cute(part, 16),
        _to_cute(count, 4, 0),
    )
    ckey = (config, num_ctas, n, k, out.dtype, dev.index)
    if ckey not in _COMPILED:
        _COMPILED[ckey] = cute.compile(kernel, *args, _stream())
    _COMPILED[ckey](*args, _stream())
    return out
