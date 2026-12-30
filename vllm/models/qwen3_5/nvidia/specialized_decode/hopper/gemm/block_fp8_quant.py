# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-FP8 decode GEMM that takes bf16 activations and quantizes them itself.

`out[M, N] = quant(x)[M, K] @ w[N, K]^T` with `x` in bf16 and `quant` the
engine's dynamic per-token, 128-wide group FP8 quantization
(`per_token_group_quant_fp8`): `scale = max(amax, 1e-10) / 448` (rounded
up to a power of two with `ue8m0`), codes `rn_satfinite(x * (1 / scale))`
with IEEE division, so the codes and scales are the ones that kernel writes.

Same mainloop, split-K and epilogue as `block_fp8.Sm90BlockFp8Gemm`; what
changes is the activation source:

* the TMA warp streams only weights; the weight stages of the prologue go out
  before anything waits on the previous kernel;
* after `griddepcontrol.wait` the MMA warpgroups read the CTA's token tile
  of `x` (its K slice under split-K) once, 16 threads per (token, 128-K
  group), quantize it and keep the FP8 codes resident in shared memory in the
  wgmma B layout (128-byte swizzle) with one fp32 scale per (token, group);
* every weight stage then multiplies the resident codes. With `pipe` the
  quantization is not a phase of its own: block `j`'s codes are written
  (and published with one named barrier) just before block `j`'s wgmma
  group is issued, so the quantization of block `j + 1` runs while that
  group is in flight, and the loads of `x` run `lookahead` passes ahead.
  Same codes, scales and promotion order: bit-identical to `pipe=False`.

No separate quantization launch and no FP8 activation round trip through
memory; the price is that every CTA of a token tile quantizes the same tile,
which pays at decode M (a few KB per CTA) and not at prefill M.

With `norm` the input is the residual stream `r` and the kernel applies
the layer's Gemma RMSNorm before quantizing: `x = bf16(r * rstd * (1 + w))`,
`rstd = rsqrt(mean(r^2) + eps)` in fp32. Each CTA reads the full rows of
its tokens once (K is not split), keeps them in registers, and reduces the
squares in a fixed order that does not depend on the variant (see
`row_rstd`): every CTA, and any other kernel that uses the same
order, gets the same `rstd` bit for bit.
"""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cuda.bindings.driver import CUstream
from cutlass import Float8E4M3FN, Float32, Int32, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from .block_fp8 import (
    BLOCK,
    WG_ROWS,
    GemmConfig,
    Sm90BlockFp8Gemm,
    _issue_block,
    _next,
    _promote,
    _stream,
    _to_cute,
    check_add_out,
)

FP8_MAX = 448.0
GROUP_LANES = 16  # threads per (token, 128-K group): 8 bf16 (16 bytes) each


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
def _ld_bf16x8(addr, *, loc=None, ip=None):
    """Eight bf16 at a 16-byte aligned global address, as fp32 (exact)."""
    code = "{ .reg .b32 x<4>; ld.global.cg.v4.b32 {x0,x1,x2,x3}, [$8]; "
    for j in range(4):
        code += f"shl.b32 ${2 * j}, x{j}, 16; and.b32 ${2 * j + 1}, x{j}, 0xffff0000; "
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        code + "}",
        ",".join(["=f"] * 8 + ["l"]),
        [addr.ir_value(loc=loc, ip=ip)],
        loc,
        ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _ld_b32x4(addr, *, loc=None, ip=None):
    """16 bytes at a 16-byte aligned global address, as four b32 words."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        "ld.global.cg.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l",
        [addr.ir_value(loc=loc, ip=ip)],
        loc,
        ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _bf16x2_f32(w: Uint32, *, loc=None, ip=None):
    """The two bf16 of a b32 word as fp32 (exact): the low half (the lower
    address) first."""
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        "shl.b32 $0, $2, 16; and.b32 $1, $2, 0xffff0000;",
        "=f,=f,r",
        [Uint32(w).ir_value(loc=loc, ip=ip)],
        loc,
        ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(2)
    )


@dsl_user_op
def _fma_rn(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    out = _asm(
        T.f32(),
        "fma.rn.f32 $0, $1, $2, $3;",
        "=f,f,f,f",
        [Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c)],
        loc,
        ip,
    )
    return Float32(out)


@dsl_user_op
def _rsqrt(a: Float32, *, loc=None, ip=None) -> Float32:
    out = _asm(
        T.f32(),
        "rsqrt.approx.ftz.f32 $0, $1;",
        "=f,f",
        [Float32(a).ir_value(loc=loc, ip=ip)],
        loc,
        ip,
    )
    return Float32(out)


def lane_sum_squares(words) -> Float32:
    """Sum of squares of one lane's 8 bf16 (four b32 words, address order):
    `s = fma(v_i, v_i, s)` for i = 0..7 from 0. Step 1 of the order above
    `row_rstd`."""
    s = Float32(0.0)
    for w in words:
        lo, hi = _bf16x2_f32(w)
        s = _fma_rn(lo, lo, s)
        s = _fma_rn(hi, hi, s)
    return s


def group_sum(s: Float32) -> Float32:
    """Butterfly sum over the 16 lanes of a 128-wide group (xor 1, 2, 4, 8);
    every lane ends with the same bits. Step 2 of the order above `row_rstd`."""
    for i in range(4):
        s = s + cute.arch.shuffle_sync_bfly(s, offset=1 << i)
    return s


# The fixed order of a row's sum of squares, shared by every kernel that norms
# the residual stream at a layer seam (so they agree on ``rstd`` bit for bit):
#   1. lane_sum_squares: each of the 16 lanes of a 128-column group sums its
#      8 consecutive columns, fma from 0 in column order;
#   2. group_sum: the 16 lane sums, butterfly xor 1, 2, 4, 8;
#   3. the K/128 group sums added in column order from 0.0;
#   4. rstd = rsqrt.approx.ftz(div.rn(sum, K) + eps).
def row_rstd(group_sums, k: int, eps: float) -> Float32:
    """Steps 3 and 4 of the order above, from the row's group sums."""
    acc = Float32(0.0)
    for g in group_sums:
        acc = acc + g
    return _rsqrt(_div_rn(acc, Float32(float(k))) + Float32(eps))


@dsl_user_op
def _div_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    out = _asm(
        T.f32(),
        "div.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        loc,
        ip,
    )
    return Float32(out)


@dsl_user_op
def _e4m3x4(a, b, c, d, *, loc=None, ip=None) -> Uint32:
    """Four fp32 as E4M3 (round to nearest even, saturating), bytes a, b, c, d."""
    out = _asm(
        T.i32(),
        "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1; "
        "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3; mov.b32 $0, {lo, hi}; }",
        "=r,f,f,f,f",
        [Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
        loc,
        ip,
    )
    return Uint32(out)


@dsl_user_op
def _st_shared_v2(addr: Int32, w0: Uint32, w1: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        "st.shared.v2.b32 [$0], {$1, $2};",
        "r,r,r,~{memory}",
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
        ],
        loc,
        ip,
    )


@dsl_user_op
def _fence_proxy_async_shared(*, loc=None, ip=None):
    """Generic-proxy shared-memory writes before async-proxy (wgmma) reads."""
    _asm(None, "fence.proxy.async.shared::cta;", "~{memory}", [], loc, ip)


@dataclass(frozen=True)
class QuantXConfig(GemmConfig):
    """`GemmConfig` for bf16 activations quantized in the kernel.

    ue8m0: power-of-two activation scales (the engine's choice when its
        DeepGEMM path uses UE8M0 scales).
    pipe: quantize block by block inside the K loop (needs `window > 0`).
    lookahead: with `pipe`, quantization passes whose loads are in flight
        ahead of the one being quantized (8 fp32 registers each).
    norm: the input is the residual stream; apply the Gemma RMSNorm
        (`1 + norm_weight`, `eps`) before quantizing. Needs `split_k ==
        1` (every CTA reads the full rows); the tile's rows stay in
        registers (4 per 128-K group and thread).
    """

    ue8m0: bool = False
    pipe: bool = False
    lookahead: int = 8
    norm: bool = False
    eps: float = 1e-6

    def k_per_cta(self, k: int) -> int:
        return k // BLOCK // self.split_k

    def n_pass(self, k: int) -> int:
        """Quantization passes per thread (one 128-K group of 16 lanes each)."""
        return self.block_t * self.k_per_cta(k) * GROUP_LANES // (128 * self.row_wgs)

    def norm_bytes(self, k: int) -> int:
        """Shared memory of the norm: 1 + w (fp32) of the slice, the group
        sums and the tile's rstd."""
        if not self.norm:
            return 0
        kpc = self.k_per_cta(k)
        return kpc * BLOCK * 4 + self.block_t * kpc * 4 + self.block_t * 4 + 64

    def smem_bytes_k(self, k: int) -> int:
        rows = WG_ROWS * self.row_wgs
        kpc = self.k_per_cta(k)
        ring = (rows * BLOCK + 16) * self.stages
        return (
            ring
            + kpc * self.block_t * (BLOCK + 4)
            + self.red_bytes()
            + self.norm_bytes(k)
            + 2048
        )

    def validate_k(self, k: int) -> None:
        assert self.row_wgs in (1, 2), self
        assert self.block_t % 8 == 0 and 8 <= self.block_t <= 64, self
        assert self.split_k in (1, 2, 4, 8), self
        assert self.stages >= 2, self
        assert 0 <= self.window <= 8 and self.window * self.block_t <= 256, self
        assert self.window <= self.stages, self  # see mma_k_static
        assert self.cluster_r == 1 and self.trace_addr == 0, self  # grid kernel only
        assert not self.pipe or (self.window > 0 and 1 <= self.lookahead <= 16), self
        assert k % BLOCK == 0 and (k // BLOCK) % self.split_k == 0, (self, k)
        groups = self.block_t * self.k_per_cta(k)
        assert groups % (128 * self.row_wgs // GROUP_LANES) == 0, (self, k)
        if self.norm:
            assert self.split_k == 1 and self.eps > 0, self
            assert self.n_pass(k) <= 32, (self, k)  # 4 registers per pass
            # the 1 + w fill: 8 columns per thread and step
            assert (k // 8) % (128 * self.row_wgs) == 0, (self, k)
        assert self.smem_bytes_k(k) <= 227 * 1024, (self, k)


class Sm90BlockFp8GemmQuantX(Sm90BlockFp8Gemm):
    """`out = quant(x) @ w^T` with bf16 `x`; one variant per config and K."""

    config: QuantXConfig

    def __init__(self, config: QuantXConfig, k: int) -> None:
        # The ring holds weights only: validated here, not by GemmConfig.
        config.validate_k(k)
        self.config = config
        self.block_r = WG_ROWS * config.row_wgs
        self.block_t = config.block_t
        self.stages = config.stages
        self.split_k = config.split_k
        self.num_mma_threads = 128 * config.row_wgs
        self.producer_warp = 4 * config.row_wgs
        self.threads = self.num_mma_threads + 32
        self.k_per_cta = config.k_per_cta(k)
        n_pass = config.block_t * self.k_per_cta * GROUP_LANES // self.num_mma_threads
        self.unroll = 1
        while self.unroll < 8 and n_pass % (2 * self.unroll) == 0:
            self.unroll *= 2

    @cute.jit
    def __call__(
        self,
        mW: cute.Tensor,  # (N, K) fp8, K-major
        mSw: cute.Tensor,  # (N/128, K/128) fp32
        mX: cute.Tensor,  # (M, K) bf16, K contiguous
        mNormW: cute.Tensor,  # (K,) bf16 norm weight (unused without norm)
        mOut: cute.Tensor,  # (M, N) bf16 (or fp32), N contiguous
        stream: CUstream,
    ):
        bR, bT, bK, S = self.block_r, self.block_t, BLOCK, self.stages
        kpc = self.k_per_cta
        norm = self.config.norm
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
        # Resident activation codes: one "stage" per 128-K block of the slice.
        x_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR, (bR, bT, bK), Float8E4M3FN, kpc
        )
        sx_layout = cute.make_layout((bT, 1, kpc), stride=(1, bT, bT))
        tma_w, mW_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mW,
            cute.slice_(w_layout, (None, None, 0)),
            (bR, bK),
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
                cute.struct.MemRange[Float32, cute.cosize(sx_layout)], 16
            ]
            red_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            sRed: cute.struct.Align[
                cute.struct.MemRange[Float32, max(4, self.config.red_bytes() // 4)], 16
            ]
            # norm: 1 + w of the slice, (token, group) sums, rstd per token
            sW1: cute.struct.Align[
                cute.struct.MemRange[Float32, kpc * bK if norm else 4], 16
            ]
            sPart: cute.struct.Align[
                cute.struct.MemRange[Float32, bT * kpc if norm else 4], 16
            ]
            sRstd: cute.struct.Align[
                cute.struct.MemRange[Float32, bT if norm else 4], 16
            ]

        self.shared_storage = SharedStorage
        self.kernel_quant_x(
            tma_w,
            mW_tma,
            mX,
            mNormW,
            mSw,
            mOut,
            tiled_mma,
            w_layout,
            x_layout,
            sx_layout,
        ).launch(
            grid=[
                cute.ceil_div(mX.shape[0], bT),
                cute.ceil_div(mW.shape[0], bR),
                self.split_k,
            ],
            block=[self.threads, 1, 1],
            cluster=[1, 1, self.split_k],
            stream=stream,
            use_pdl=self.config.use_pdl,
        )

    @cute.kernel
    def kernel_quant_x(
        self,
        tma_w: cute.CopyAtom,
        mW: cute.Tensor,
        mX: cute.Tensor,
        mNormW: cute.Tensor,
        mSw: cute.Tensor,
        mOut: cute.Tensor,
        tiled_mma: cute.TiledMma,
        w_layout: cute.ComposedLayout,
        x_layout: cute.ComposedLayout,
        sx_layout: cute.Layout,
    ):
        bR, bT, bK, S = self.block_r, self.block_t, BLOCK, self.stages
        kpc = self.k_per_cta
        tidx, _, _ = cute.arch.thread_idx()
        # Accumulate always; _issue_block zeroes the accumulator per block.
        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
        bid_t, bid_r, bid_s = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        tx_bytes = cute.size_in_bytes(
            Float8E4M3FN, cute.slice_(w_layout, (None, None, 0))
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
        self._reduce_init(storage, bid_s, tidx)
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
        if const_expr(self.split_k > 1):
            # The split-0 CTA's receive barrier; waited on before the push.
            cute.arch.cluster_arrive_relaxed()

        sW = storage.sW.get_tensor(w_layout.outer, swizzle=w_layout.inner)
        sX = storage.sX.get_tensor(x_layout.outer, swizzle=x_layout.inner)
        sSx = storage.sSx.get_tensor(sx_layout)
        gW = cute.local_tile(mW, (bR, bK), (bid_r, None))  # (bR, bK, k_tiles)
        tWsW, tWgW = cpasync.tma_partition(
            tma_w,
            0,
            cute.make_layout(1),
            cute.group_modes(sW, 0, 2),
            cute.group_modes(gW, 0, 2),
        )
        k_begin = bid_s * kpc
        k_end = k_begin + kpc
        pipeline_init_wait(cluster_shape_mn=(1, 1))

        if warp_idx == self.producer_warp:
            # Weights never depend on the previous kernel: the whole stream
            # is issued without a PDL wait (the ring bounds how far it runs
            # ahead of the MMA warpgroups).
            cpasync.prefetch_descriptor(tma_w)
            w_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, S
            )
            for kt in range(k_begin, k_end):
                mainloop.producer_acquire(w_state)
                cute.copy(
                    tma_w,
                    tWgW[(None, kt)],
                    tWsW[(None, w_state.index)],
                    tma_bar_ptr=mainloop.producer_get_barrier(w_state),
                )
                w_state.advance()
            cute.arch.griddepcontrol_launch_dependents()
            mainloop.producer_tail(w_state)

        if warp_idx < self.producer_warp:
            thr_mma = tiled_mma.get_slice(tidx)
            tCrW = tiled_mma.make_fragment_A(thr_mma.partition_A(sW))
            tCrX = tiled_mma.make_fragment_B(thr_mma.partition_B(sX))
            tCcAcc = thr_mma.partition_C(cute.make_identity_tensor((bR, bT)))
            total = cute.make_rmem_tensor(tCcAcc.shape, Float32)
            total.fill(0.0)
            row_block = (bid_r * bR + (warp_idx // 4) * WG_ROWS) // BLOCK
            if const_expr(self.config.norm):
                # The norm weight is a parameter: read before the PDL wait.
                self._fill_norm_weight(mNormW, storage, k_begin, tidx)

            # The activations are the previous kernel's output.
            cute.arch.griddepcontrol_wait()
            read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, S
            )
            rows = None
            if const_expr(self.config.norm):
                rows = self._norm_rows(mX, storage, bid_t, tidx)
            if const_expr(self.config.pipe):
                read_state = self._mainloop_pipe(
                    tiled_mma, mainloop, read_state, tCrW, tCrX, sSx, mSw,
                    row_block, k_begin, total, tCcAcc, mX, storage, bid_t, tidx,
                    rows,
                )  # fmt: skip
            else:
                if const_expr(self.config.norm):
                    self._quantize_norm(rows, mX, storage, sSx, bid_t, tidx)
                else:
                    self._quantize_tile(mX, storage, sSx, bid_t, k_begin, tidx)
                _fence_proxy_async_shared()
                cute.arch.barrier(barrier_id=1, number_of_threads=self.num_mma_threads)
                read_state = self._mainloop(
                    tiled_mma, mainloop, read_state, tCrW, tCrX, sSx, mSw,
                    row_block, k_begin, k_end, kpc * self.split_k, total, tCcAcc,
                    True,
                )  # fmt: skip
            self._store_or_reduce(
                storage,
                total,
                thr_mma,
                mOut,
                bid_r,
                bid_t,
                bid_s,
                tidx,
                cutlass.Int64(0),
            )

    def _load_group(self, mX, bid_t, k_begin, tl, kl, lane):
        """The 8 bf16 (as fp32) of lane `lane` in group (token `tl` of the
        tile, 128-K block `kl` of the slice); rows past M read the last row
        (their codes are zeroed)."""
        k = mX.shape[1]
        t_ld = cutlass.min(bid_t * self.block_t + tl, mX.shape[0] - 1)
        col = (k_begin + kl) * BLOCK + lane * 8
        return _ld_bf16x8(mX.iterator.toint() + (cutlass.Int64(t_ld) * k + col) * 2)

    def _quant_group(self, v, sSx, x_base, bid_t, num_t, tl, kl, lane):
        """Codes and scale of one (token, 128-K group) from its 16 lanes' values
        `v` (`per_token_group_quant_fp8` numerics)."""
        # Plain Python loops and conditions: this helper is not preprocessed
        # by the DSL (it is called from staged code and from plain loops).
        bT = self.block_t
        amax = Float32(0.0)
        for i in range(8):
            amax = cute.arch.fmax(amax, cute.arch.fmax(v[i], -v[i]))
        for i in range(4):
            amax = cute.arch.fmax(
                amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << i)
            )
        scale = _div_rn(cute.arch.fmax(amax, Float32(1e-10)), Float32(FP8_MAX))
        if self.config.ue8m0:
            scale = _pow2_ceil(scale)
        inv = _div_rn(Float32(1.0), scale)
        # (a select, not a branch)
        inv = Float32(cutlass.select_(bid_t * bT + tl < num_t, inv, Float32(0.0)))
        w0 = _e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv)
        w1 = _e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv)
        # Byte layout of the codes (wgmma B, K-major, 128-byte swizzle): block
        # kl at kl * bT * 128, token row t at t * 128, and the 16-byte chunk c
        # of a row at (c ^ (t % 8)) * 16.
        off = (
            kl * (bT * BLOCK)
            + tl * BLOCK
            + ((lane // 2) ^ (tl % 8)) * 16
            + (lane % 2) * 8
        )
        _st_shared_v2(x_base + off, w0, w1)
        sSx[tl, 0, kl] = scale  # the group's 16 lanes store the same value

    @cute.jit
    def _quantize_tile(self, mX, storage, sSx, bid_t, k_begin, tidx):
        """FP8 codes and scales of tokens `[bid_t * bT, +bT)` x 128-K blocks
        `[k_begin, +kpc)` into the resident buffers. Token rows past M get
        zero codes."""
        bT = self.block_t
        kpc = self.k_per_cta
        num_t = mX.shape[0]
        per_pass = self.num_mma_threads // GROUP_LANES
        n_pass = bT * kpc // per_pass
        lane = tidx % GROUP_LANES
        x_base = storage.sX.data_ptr().toint()
        # Loads of `unroll` passes are issued together (the stores of a pass
        # are memory side effects the loads of the next cannot pass).
        unroll = self.unroll
        for p0 in range(0, n_pass, unroll):
            vals = []
            for u in cutlass.range_constexpr(unroll):
                g = (p0 + u) * per_pass + tidx // GROUP_LANES
                tl = g // kpc
                vals.append(
                    self._load_group(mX, bid_t, k_begin, tl, g - tl * kpc, lane)
                )
            for u in cutlass.range_constexpr(unroll):
                g = (p0 + u) * per_pass + tidx // GROUP_LANES
                tl = g // kpc
                self._quant_group(
                    vals[u], sSx, x_base, bid_t, num_t, tl, g - tl * kpc, lane
                )

    def _group(self, p, tidx):
        """(token, 128-K block) of this thread's quantization pass `p`:
        block-major with `pipe` (as `_mainloop_pipe`), token-major
        otherwise (as `_quantize_tile`)."""
        g = p * (self.num_mma_threads // GROUP_LANES) + tidx // GROUP_LANES
        if self.config.pipe:
            return g % self.block_t, g // self.block_t
        tl = g // self.k_per_cta
        return tl, g - tl * self.k_per_cta

    def _fill_norm_weight(self, mNormW, storage, k_begin, tidx):
        """`1 + w` (fp32, as the engine's norm forms it) of the CTA's K
        slice into shared memory; published by the first named barrier of
        `_norm_rows`."""
        n = self.k_per_cta * BLOCK
        sW1 = storage.sW1.get_tensor(cute.make_layout(n))
        for i in range(n // 8 // self.num_mma_threads):
            c = (i * self.num_mma_threads + tidx) * 8
            v = _ld_bf16x8(
                mNormW.iterator.toint() + (cutlass.Int64(k_begin) * BLOCK + c) * 2
            )
            for j in range(8):
                sW1[c + j] = Float32(1.0) + v[j]

    def _norm_rows(self, mX, storage, bid_t, tidx):
        """Loads the tile's rows (the full K: `split_k == 1`), one 4-word
        tuple per quantization pass, and leaves each token's `rstd` in
        `sRstd` (the order above `row_rstd`). Returns the words."""
        bT, kpc = self.block_t, self.k_per_cta
        n_pass = bT * kpc * GROUP_LANES // self.num_mma_threads
        lane = tidx % GROUP_LANES
        k = mX.shape[1]
        sPart = storage.sPart.get_tensor(cute.make_layout(bT * kpc))
        sRstd = storage.sRstd.get_tensor(cute.make_layout(bT))
        rows = []
        for p in range(n_pass):  # every load in flight before the first use
            tl, kl = self._group(p, tidx)
            t_ld = cutlass.min(bid_t * bT + tl, mX.shape[0] - 1)
            col = kl * BLOCK + lane * 8
            rows.append(
                _ld_b32x4(mX.iterator.toint() + (cutlass.Int64(t_ld) * k + col) * 2)
            )
        for p in range(n_pass):
            tl, kl = self._group(p, tidx)
            # the group's 16 lanes store the same value
            sPart[tl * kpc + kl] = group_sum(lane_sum_squares(rows[p]))
        cute.arch.barrier(barrier_id=1, number_of_threads=self.num_mma_threads)
        t = tidx % bT  # every thread with the same t stores the same value
        sRstd[t] = row_rstd(
            [sPart[t * kpc + g] for g in range(kpc)], kpc * BLOCK, self.config.eps
        )
        cute.arch.barrier(barrier_id=1, number_of_threads=self.num_mma_threads)
        return rows

    def _normed(self, words, storage, tl, kl, lane):
        """One lane's 8 values of group (`tl`, `kl`) normed as the engine's
        Gemma RMSNorm writes them: `bf16((r * rstd) * (1 + w))`."""
        sW1 = storage.sW1.get_tensor(cute.make_layout(self.k_per_cta * BLOCK))
        sRstd = storage.sRstd.get_tensor(cute.make_layout(self.block_t))
        rstd = sRstd[tl]
        base = kl * BLOCK + lane * 8
        out = []
        for i, w in enumerate(words):
            for j, r in enumerate(_bf16x2_f32(w)):
                y = (r * rstd) * sW1[base + 2 * i + j]
                out.append(Float32(cutlass.BFloat16(y)))
        return out

    def _quantize_norm(self, rows, mX, storage, sSx, bid_t, tidx):
        """`_quantize_tile` with the norm, from the rows in registers."""
        lane = tidx % GROUP_LANES
        x_base = storage.sX.data_ptr().toint()
        num_t = mX.shape[0]
        for p, words in enumerate(rows):
            tl, kl = self._group(p, tidx)
            v = self._normed(words, storage, tl, kl, lane)
            self._quant_group(v, sSx, x_base, bid_t, num_t, tl, kl, lane)

    def _mainloop_pipe(
        self, tiled_mma, mainloop, read_state, tCrW, tCrX, sSx, mSw, row_block,
        k_lo, total, tCcAcc, mX, storage, bid_t, tidx, rows=None,
    ):  # fmt: skip
        """`mma_k_static` over the resident codes with the quantization
        folded in: groups go block-major (pass `p` holds groups `g` of
        block `g // bT`, token `g % bT`), block `j`'s passes are
        quantized and published (fence + named barrier) right before its wgmma
        group, and loads run `lookahead` passes ahead. Traced once per block
        and pass (fully unrolled). With `rows` (the norm) the values are
        already in registers and nothing is loaded here."""
        bT = self.block_t
        n_blocks = self.k_per_cta
        num_t = mX.shape[0]
        per_pass = self.num_mma_threads // GROUP_LANES
        n_pass = bT * n_blocks // per_pass
        lane = tidx % GROUP_LANES
        x_base = storage.sX.data_ptr().toint()
        num_kb = cute.size(tCrW, mode=[2])
        window = self.config.window
        accs = []
        for _ in range(window):
            accs.append(cute.make_rmem_tensor(tCcAcc.shape, Float32))

        def group(p):
            g = p * per_pass + tidx // GROUP_LANES
            return g % bT, g // bT  # (token, block)

        loads = {}
        for p in range(min(self.config.lookahead, n_pass) if rows is None else 0):
            tl, kl = group(p)
            loads[p] = self._load_group(mX, bid_t, k_lo, tl, kl, lane)
        next_q = 0
        rel_state = read_state.clone()
        scales = []
        for j in range(n_blocks):
            last = ((j + 1) * bT - 1) // per_pass
            while next_q <= last:
                tl, kl = group(next_q)
                if rows is None:
                    v = loads.pop(next_q)
                else:
                    v = self._normed(rows[next_q], storage, tl, kl, lane)
                self._quant_group(v, sSx, x_base, bid_t, num_t, tl, kl, lane)
                ahead = next_q + self.config.lookahead
                if rows is None and ahead < n_pass:
                    tl, kl = group(ahead)
                    loads[ahead] = self._load_group(mX, bid_t, k_lo, tl, kl, lane)
                next_q += 1
            _fence_proxy_async_shared()
            cute.arch.barrier(barrier_id=1, number_of_threads=self.num_mma_threads)
            scales.append(mSw[row_block, k_lo + j])
            mainloop.consumer_wait(read_state)
            _issue_block(
                tiled_mma, accs[j % window], tCrW, tCrX, read_state.index, j, num_kb
            )
            read_state = _next(read_state)
            if j >= window - 1:
                warpgroup.wait_group(window - 1)
                jj = j - window + 1
                _promote(total, accs[jj % window], scales[jj], sSx, jj, tCcAcc)
                mainloop.consumer_release(rel_state)
                rel_state = _next(rel_state)
        warpgroup.wait_group(0)
        for jj in range(max(0, n_blocks - window + 1), n_blocks):
            _promote(total, accs[jj % window], scales[jj], sSx, jj, tCcAcc)
            mainloop.consumer_release(rel_state)
            rel_state = _next(rel_state)
        return read_state


@dsl_user_op
def _pow2_ceil(x: Float32, *, loc=None, ip=None) -> Float32:
    """The smallest power of two >= x (x a positive normal fp32)."""
    out = _asm(
        T.f32(),
        "{ .reg .b32 b, m, e; .reg .pred p; mov.b32 b, $1; "
        "and.b32 m, b, 0x7fffff; shr.u32 e, b, 23; setp.ne.u32 p, m, 0; "
        "@p add.u32 e, e, 1; shl.b32 b, e, 23; mov.b32 $0, b; }",
        "=f,f",
        [Float32(x).ir_value(loc=loc, ip=ip)],
        loc,
        ip,
    )
    return Float32(out)


# --------------------------------------------------------------------------- host

_COMPILED: dict = {}


def _norm_arg(config: QuantXConfig, x, norm_weight):
    """The kernel's norm-weight operand: the weight with `norm`, else `x`
    (unused; any tensor of a fixed type)."""
    if not config.norm:
        return _to_cute(x, 16, 0)
    k = x.shape[1]
    if norm_weight is None or tuple(norm_weight.shape) != (k,):
        raise ValueError(f"norm needs norm_weight of shape ({k},)")
    if norm_weight.dtype != x.dtype or not norm_weight.is_contiguous():
        raise ValueError("norm_weight must be contiguous and of the input dtype")
    return _to_cute(norm_weight)


def compile_gemm_quant_x(
    config: QuantXConfig, weight, weight_scale, x, out, norm_weight=None
):
    """One compiled kernel per (config, N, K, output dtype, device); M is a
    runtime shape."""
    n, k = weight.shape
    key = (config, n, k, out.dtype, weight.device.index)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(
            Sm90BlockFp8GemmQuantX(config, k),
            _to_cute(weight),
            _to_cute(weight_scale, 4),
            _to_cute(x, 16, 0),
            _norm_arg(config, x, norm_weight),
            _to_cute(out, 16, 0),
            _stream(),
        )
    return _COMPILED[key]


def block_fp8_gemm_quant_x(
    x, weight, weight_scale, config: QuantXConfig, out=None, norm_weight=None
):
    """`out[M, N] = quant(x) @ (weight * weight_scale)^T`.

    x: [M, K] bf16, K contiguous, 16-byte aligned rows; weight: [N, K] fp8
    e4m3; weight_scale: [N/128, K/128] fp32. `quant` is
    `per_token_group_quant_fp8(x, 128, use_ue8m0=config.ue8m0)`.

    With `config.norm`, `x` is the residual stream and `quant` takes
    `gemma_rms_norm(x, norm_weight, config.eps)` (norm_weight: [K], the
    norm's `w`; it scales by `1 + w`). `x` is only read. With
    `config.add_out`, `out` is the residual to add into (in place)."""
    import torch

    m, k = x.shape
    n = weight.shape[0]
    if config.add_out:
        check_add_out(out, m, n)
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    compiled = compile_gemm_quant_x(config, weight, weight_scale, x, out, norm_weight)
    compiled(
        _to_cute(weight),
        _to_cute(weight_scale, 4),
        _to_cute(x, 16, 0),
        _norm_arg(config, x, norm_weight),
        _to_cute(out, 16, 0),
        _stream(),
    )
    return out
