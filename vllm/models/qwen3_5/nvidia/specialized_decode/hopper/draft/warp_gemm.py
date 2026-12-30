# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from FlashInfer (Apache-2.0):
# flashinfer/gemm/kernels/dense_bf16_gemm_warp_splitk.py
"""FlashInfer's warp split-K BF16 decode GEMM with the DFlash drafter layer's
glue fused in: an RMSNorm prologue and a residual-add or SiLU*mul epilogue.

The engine is FlashInfer's: per CTA an `output_tile x token_tile` output tile,
two warps streaming the weight tile ring with cp.async (issued before
`griddepcontrol.wait`: weights are static under PDL), four compute warps
splitting each K tile (mma.sync m16n8k16, FP32), their partials reduced in
shared memory by one warp, which stores. What changes:

- `prologue="rmsnorm"`: the activation rows are the RMSNorm's input. The
  activation loader and compute warps copy the CTA's whole `token_tile x K`
  activation tile into shared memory once (it stays resident; K <= 8192), each
  warp owning whole rows, then normalize their own chunks in place:
  `y = bf16(x * rsqrt(sum(x^2) / K + eps) * w)`, the formula of vLLM's
  `rms_norm` and `fused_add_rms_norm` kernels (FP32, one rounding; the sum
  differs from theirs only in order).
- `epilogue="residual"`: `out` is the residual stream, updated in place:
  `out = bf16(bf16(acc) + out)`, the residual of `fused_add_rms_norm`. The
  epilogue warp loads its residual values into registers before its K loop
  (after its own dependency wait), so no load waits behind a store to `out`.
- `epilogue="silu_mul"`: the weight is `[gate; up]` (`2 * N_out` rows); a CTA
  loads `output_tile / 2` gate rows and the matching up rows, and stores
  `bf16(bf16(silu(bf16(acc_gate))) * bf16(acc_up))`, as vLLM's
  `silu_and_mul` on the BF16 GEMM output (IEEE division, libdevice exp).

Precision: BF16 operands, FP32 accumulation; every rounding the unfused ops
make, made at the same point. Against the unfused chain only summation orders
differ (the GEMM's split, the norm's sum of squares).
"""

from __future__ import annotations

import dataclasses
import functools
import math

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import warp
from cutlass.cute.runtime import from_dlpack, make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

_MMA_SHAPE = (16, 8, 16)
_COMPUTE_WARPS = 4
_A_LOADER_WARPS = 2
_A_LOADER_THREADS = _A_LOADER_WARPS * 32
MAX_M = 32
_MAX_STAGES = 16
_MAX_K_TILES = 64
# The resident activation tile of the RMSNorm prologue: whole rows, 16 B per
# lane per chunk, so K is a multiple of 32 lanes x 8 elements.
_NORM_K_ALIGN = 256
_NORM_MAX_K = 8192
_OUTPUT_TILES = (16, 32)
_TOKEN_TILES = (8, 16, 32)
_K_TILES = (128, 256)
_B_LOADER_WARPS = (1, 2)
_MAILBOX_GROUP_VALUES = 32
_MAILBOX_PADDED_GROUP_VALUES = 34

PROLOGUES = ("none", "rmsnorm")
EPILOGUES = ("store", "residual", "silu_mul")


@dataclasses.dataclass(frozen=True)
class Tactic:
    """FlashInfer's `WarpSplitKTactic` fields."""

    output_tile: int
    token_tile: int
    k_tile: int
    stages: int
    b_loader_warps: int


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _partial_stride(t: Tactic) -> int:
    return (
        t.output_tile * t.token_tile // _MAILBOX_GROUP_VALUES
    ) * _MAILBOX_PADDED_GROUP_VALUES


def smem_bytes(t: Tactic, k: int, prologue: str) -> int:
    b_stages = k // t.k_tile if prologue == "rmsnorm" else t.stages
    cursor = _align_up(t.output_tile * t.k_tile * 2 * t.stages, 1024)
    cursor += t.token_tile * t.k_tile * 2 * b_stages
    cursor = _align_up(cursor, 16)
    cursor += _COMPUTE_WARPS * _partial_stride(t) * 4
    cursor = _align_up(cursor, 8)
    # Full and empty ring barriers, the activation barrier, and 128 B of slack.
    return cursor + (2 * t.stages + 1) * 8 + 128


def validate(t: Tactic, m: int, n: int, k: int, prologue: str, epilogue: str):
    """Raise ValueError unless the kernel serves this tactic and shape.
    `n` is the weight's row count (`2 * N_out` for `silu_mul`)."""
    if prologue not in PROLOGUES or epilogue not in EPILOGUES:
        raise ValueError(f"unsupported fusion {prologue}/{epilogue}")
    if (
        t.output_tile not in _OUTPUT_TILES
        or t.token_tile not in _TOKEN_TILES
        or t.k_tile not in _K_TILES
        or t.b_loader_warps not in _B_LOADER_WARPS
    ):
        raise ValueError(f"unsupported tactic {t}")
    if not 1 <= m <= MAX_M or n <= 0 or n % t.output_tile:
        raise ValueError(f"unsupported shape {(m, n, k)}")
    if epilogue == "silu_mul" and (n // 2) % (t.output_tile // 2):
        raise ValueError(f"gate/up rows {n} do not split into tiles of {t}")
    if k <= 0 or k % t.k_tile or k // t.k_tile > _MAX_K_TILES:
        raise ValueError(f"K={k} with k_tile={t.k_tile}")
    if t.k_tile == 256 and k // t.k_tile == 2:
        raise ValueError("two 256-wide K tiles are not supported")
    if not (min(2, k // t.k_tile) <= t.stages <= min(_MAX_STAGES, k // t.k_tile)):
        raise ValueError(f"invalid stages={t.stages}")
    if prologue == "rmsnorm" and (k % _NORM_K_ALIGN or k > _NORM_MAX_K):
        raise ValueError(f"RMSNorm prologue needs K % 256 == 0, K <= 8192: {k}")
    capacity = torch.cuda.get_device_properties().shared_memory_per_block_optin
    if smem_bytes(t, k, prologue) > capacity:
        raise ValueError(f"{t} needs {smem_bytes(t, k, prologue)} B of shared memory")


# --------------------------------------------------------------------- device
def _partial_offset(feature, token, token_tile: int):
    group_rows = _MAILBOX_GROUP_VALUES // token_tile
    return (
        (feature % group_rows) * token_tile
        + (feature // group_rows) * _MAILBOX_PADDED_GROUP_VALUES
        + token
    )


def _a_fragment_offset(lane, compute_warp, m_iter, phase, k_tile):
    linear = lane % 16 + (lane // 16) * 128 + phase * 256
    row = linear % _MMA_SHAPE[0] + m_iter * _MMA_SHAPE[0]
    col = linear // _MMA_SHAPE[0] + compute_warp * (k_tile // _COMPUTE_WARPS)
    return row * k_tile + (col ^ ((row % 8) * 8))


def _b_pair_offset(lane, compute_warp, n_iter, pair, token_tile, k_tile):
    b_atom = lane % 8 + ((lane % 32) // 8) * (token_tile * 8)
    linear = b_atom + pair * 2 * token_tile * 16 + n_iter * 8
    row = linear % token_tile
    col = linear // token_tile + compute_warp * (k_tile // _COMPUTE_WARPS)
    return row * k_tile + (col ^ ((row % 8) * 8))


def _asm(result_type, operands, code, constraints, side_effects=False):
    return llvm.inline_asm(
        result_type,
        operands,
        code,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _ldmatrix_x4(smem, offset, *, loc=None, ip=None):
    return prims.ldmatrix(
        smem.iterator.raw_ptr() + offset,
        num=4,
        layout=prims.MMALayout.ROW,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _l2_policy_evict_first(*, loc=None, ip=None):
    # A runtime createpolicy: ptxas encodes the hinted LDGSTS incorrectly
    # with the equivalent constant.
    return cutlass.Int64(
        _asm(
            cutlass.Int64.mlir_type,
            [],
            "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
            "=l",
        )
    )


@dsl_user_op
def _cp_async_16_with_policy(dst, src, policy, *, loc=None, ip=None):
    _asm(
        None,
        [
            dst.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            src.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            policy.ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2;",
        "r,l,l",
        side_effects=True,
    )


@dsl_user_op
def _cp_async_wait_all(*, loc=None, ip=None):
    _asm(None, [], "cp.async.wait_all;", "~{memory}", side_effects=True)


@dsl_user_op
def _ld_shared_v4(ptr, *, loc=None, ip=None):
    """Four 32-bit words at the 16 B-aligned shared address `ptr`."""
    i32 = cutlass.Int32.mlir_type
    res = _asm(
        llvm.StructType.get_literal([i32] * 4),
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        side_effects=True,
    )
    return [cutlass.Int32(llvm.extractvalue(i32, res, [i])) for i in range(4)]


@dsl_user_op
def _st_shared_v4(ptr, words, *, loc=None, ip=None):
    _asm(
        None,
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)]
        + [w.ir_value(loc=loc, ip=ip) for w in words],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        side_effects=True,
    )


@dsl_user_op
def _ld_global_nc_v4(ptr, *, loc=None, ip=None):
    """Four 32-bit words at the 16 B-aligned global address `ptr` (read-only)."""
    i32 = cutlass.Int32.mlir_type
    res = _asm(
        llvm.StructType.get_literal([i32] * 4),
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
    )
    return [cutlass.Int32(llvm.extractvalue(i32, res, [i])) for i in range(4)]


@dsl_user_op
def _unpack_bf16x2(word, *, loc=None, ip=None):
    """The two BF16 halves of `word` as FP32 (low, high)."""
    f32 = cutlass.Float32.mlir_type
    res = _asm(
        llvm.StructType.get_literal([f32, f32]),
        [word.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 t; shl.b32 t, $2, 16; mov.b32 $0, t; "
        "and.b32 t, $2, 0xffff0000; mov.b32 $1, t; }",
        "=f,=f,r",
    )
    return (
        cutlass.Float32(llvm.extractvalue(f32, res, [0])),
        cutlass.Float32(llvm.extractvalue(f32, res, [1])),
    )


@dsl_user_op
def _pack_bf16x2(lo, hi, *, loc=None, ip=None):
    """`lo` and `hi` rounded to BF16 (nearest even), packed."""
    return cutlass.Int32(
        _asm(
            cutlass.Int32.mlir_type,
            [hi.ir_value(loc=loc, ip=ip), lo.ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
        )
    )


@dsl_user_op
def _round_bf16(x, *, loc=None, ip=None):
    """`float(bf16(x))`, nearest even."""
    return cutlass.Float32(
        _asm(
            cutlass.Float32.mlir_type,
            [x.ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 $0, h; }",
            "=f,f",
        )
    )


@dsl_user_op
def _rsqrt(x, *, loc=None, ip=None):
    """`rsqrtf` as nvcc emits it without fast math."""
    return cutlass.Float32(
        _asm(
            cutlass.Float32.mlir_type,
            [x.ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.f32 $0, $1;",
            "=f,f",
        )
    )


@dsl_user_op
def _div_rn(a, b, *, loc=None, ip=None):
    """IEEE FP32 division, as nvcc emits `/` without fast math."""
    return cutlass.Float32(
        _asm(
            cutlass.Float32.mlir_type,
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
        )
    )


@dsl_user_op
def _add_rn(a, b, *, loc=None, ip=None):
    """FP32 addition that is never contracted into an FMA."""
    return cutlass.Float32(
        _asm(
            cutlass.Float32.mlir_type,
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
        )
    )


@dsl_user_op
def _mul_rn(a, b, *, loc=None, ip=None):
    """FP32 multiplication that is never contracted into an FMA."""
    return cutlass.Float32(
        _asm(
            cutlass.Float32.mlir_type,
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
        )
    )


@dsl_user_op
def _issue_weight_tile(
    smem,
    weight,
    tidx,
    output_tile_idx,
    k_tile,
    stage,
    policy,
    output_tile,
    k_tile_size,
    with_policy,
    half_rows,
    *,
    loc=None,
    ip=None,
):
    """One A-loader thread's cp.async copies of weight K tile `k_tile`.
    `half_rows` (SiLU*mul): the tile's first half are gate rows, the second
    the up rows `half_rows` further. Plain Python control flow only."""
    copy_count = output_tile * k_tile_size // (8 * _A_LOADER_THREADS)
    for copy_idx in range(copy_count):
        linear = tidx * 8 + copy_idx * _A_LOADER_THREADS * 8
        row = linear // k_tile_size
        col = linear % k_tile_size
        dst_offset = (
            stage * output_tile * k_tile_size
            + row * k_tile_size
            + (col ^ ((row % 8) * 8))
        )
        if half_rows is None:
            global_row = output_tile_idx * output_tile + row
        else:
            half = output_tile // 2
            global_row = output_tile_idx * half + row % half + (row // half) * half_rows
        src_offset = weight.layout((global_row, k_tile * k_tile_size + col))
        if with_policy:
            _cp_async_16_with_policy(
                smem.iterator + dst_offset,
                weight.iterator + src_offset,
                policy,
                loc=loc,
                ip=ip,
            )
        else:
            prims.cp_async_shared_global(
                smem.iterator.raw_ptr() + dst_offset,
                weight.iterator.raw_ptr() + src_offset,
                16,
                "cg",
                loc=loc,
                ip=ip,
            )


def _make_smem_layout(dtype, rows: int, cols: int, stages: int):
    """Sizes the allocation; every access computes its swizzled offset."""
    copy_elems = 128 // dtype.width
    major_size = min(cols, 128 * 8 // dtype.width)
    outer = cute.tile_to_shape(
        cute.make_layout((8, major_size), stride=(major_size, 1)),
        (rows, cols, stages),
        (0, 1, 2),
    )
    return cute.make_composed_layout(
        cute.make_swizzle(
            min(int(math.log2(major_size // copy_elems)), 3),
            4,
            int(math.log2(copy_elems)),
        ),
        0,
        outer,
    )


class DraftWarpGemm:
    def __init__(
        self,
        tactic: Tactic,
        k: int,
        prologue: str,
        epilogue: str,
        eps: float,
        use_pdl: bool = True,
    ) -> None:
        self.output_tile = tactic.output_tile
        self.token_tile = tactic.token_tile
        self.k_tile = tactic.k_tile
        self.stages = tactic.stages
        self.b_loader_warps = tactic.b_loader_warps
        self.k = k
        self.k_tile_count = k // tactic.k_tile
        self.norm = prologue == "rmsnorm"
        self.epilogue = epilogue
        self.eps = eps
        self.use_pdl = use_pdl
        self.compute_warp_base = _A_LOADER_WARPS + self.b_loader_warps
        self.threads = (self.compute_warp_base + _COMPUTE_WARPS) * 32
        # Threads whose arrivals complete a weight stage: the A loaders, plus
        # the B loaders when the activations stream through the same ring.
        self.full_count = (
            _A_LOADER_THREADS if self.norm else self.compute_warp_base * 32
        )
        self.b_stages = self.k_tile_count if self.norm else self.stages
        self.smem_bytes = smem_bytes(tactic, k, prologue)

    @cute.experimental.jit
    def __call__(self, weight, activation, norm_weight, output, stream: _cuda.CUstream):
        sA_layout = _make_smem_layout(
            weight.element_type, self.output_tile, self.k_tile, self.stages
        )
        sB_layout = _make_smem_layout(
            activation.element_type, self.token_tile, self.k_tile, self.b_stages
        )
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(weight.element_type, cutlass.Float32, _MMA_SHAPE),
            cute.make_layout((1, 1, _COMPUTE_WARPS)),
            permutation_mnk=(self.output_tile, self.token_tile, self.k_tile),
        )
        self.kernel(
            weight, activation, norm_weight, output, sA_layout, sB_layout, tiled_mma
        ).launch(
            grid=(
                cute.ceil_div(weight.shape[0], self.output_tile),
                cute.ceil_div(activation.shape[0], self.token_tile),
                1,
            ),
            block=(self.threads, 1, 1),
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        weight: cute.Tensor,  # [N, K]; [gate; up] for silu_mul
        activation: cute.Tensor,  # [M, K]
        norm_weight: cute.Tensor,  # [K]; unread without the RMSNorm prologue
        output: cute.Tensor,  # [M, N] ([M, N / 2] for silu_mul); residual: in/out
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        output_tile_idx, token_tile_idx, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % cute.arch.WARP_SIZE
        reuse_stages = self.k_tile_count > self.stages
        half_rows = None
        if const_expr(self.epilogue == "silu_mul"):
            half_rows = cute.size(weight, mode=[0]) // 2
        m_total = cute.size(activation, mode=[0])

        sA = cute_ext.allocate(
            weight.element_type, cute.AddressSpace.smem, sA_layout, alignment=1024
        )
        sB = cute_ext.allocate(
            activation.element_type, cute.AddressSpace.smem, sB_layout, alignment=1024
        )
        values_per_lane = self.output_tile * self.token_tile // cute.arch.WARP_SIZE
        partial_stride = (
            self.output_tile * self.token_tile // _MAILBOX_GROUP_VALUES
        ) * _MAILBOX_PADDED_GROUP_VALUES
        partials = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout(_COMPUTE_WARPS * partial_stride),
            alignment=16,
        )
        bar_full_arr = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(self.stages),
            alignment=8,
        )
        bar_empty_arr = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(self.stages),
            alignment=8,
        )
        bar_b_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        )
        bar_full = bar_full_arr.iterator
        bar_empty = bar_empty_arr.iterator
        bar_b = bar_b_arr.iterator
        # The epilogue warp's residual values, loaded before any store (one unused
        # register without the residual epilogue).
        res_regs = cute.make_rmem_tensor(
            values_per_lane if self.epilogue == "residual" else 1,
            cutlass.Float32,
        )

        if warp_idx < _A_LOADER_WARPS:
            # Tile 0 needs no mbarrier: issue it before the init handshake.
            _issue_weight_tile(
                sA,
                weight,
                tidx,
                output_tile_idx,
                0,
                0,
                cutlass.Int64(0),
                self.output_tile,
                self.k_tile,
                False,
                half_rows,
            )
        if warp_idx == self.compute_warp_base:
            if lane_idx < self.stages:
                cute.arch.mbarrier_init(bar_full + lane_idx, self.full_count)
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_init(
                        bar_empty + lane_idx, _COMPUTE_WARPS * cute.arch.WARP_SIZE
                    )
            if const_expr(self.norm):  # noqa: SIM102 (a build-time and a run-time test)
                if lane_idx == cute.arch.WARP_SIZE - 1:
                    cute.arch.mbarrier_init(
                        bar_b, (self.b_loader_warps + _COMPUTE_WARPS) * 32
                    )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if warp_idx < _A_LOADER_WARPS:
            weight_policy = _l2_policy_evict_first()
            empty_phase = cutlass.Int32(1)
            prims.cp_async_mbarrier_arrive(bar_full.llvm_ptr, noinc=True)
            for k_tile in cutlass.range(1, self.k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                _issue_weight_tile(
                    sA,
                    weight,
                    tidx,
                    output_tile_idx,
                    k_tile,
                    stage,
                    weight_policy,
                    self.output_tile,
                    self.k_tile,
                    True,
                    half_rows,
                )
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
            _cp_async_wait_all()
        else:
            if const_expr(self.norm):
                # The CTA's activation rows, resident and RMS-normalized by every
                # warp but the weight loaders: the B loaders and the compute
                # warps, `group` of them, warp `g` owning rows `g + i * group`.
                # Each lane owns the 16 B chunks `lane + 32 * c` of a row and
                # reads back only its own chunks, so its `cp.async.wait_all`
                # orders them. Which warp owns a row changes neither the lane
                # map, the summation order nor any rounding.
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                p_group = self.b_loader_warps + _COMPUTE_WARPS
                p_warp = warp_idx - _A_LOADER_WARPS
                p_rows = (self.token_tile + p_group - 1) // p_group
                chunks = self.k // (8 * cute.arch.WARP_SIZE)
                for p_i in cutlass.range_constexpr(p_rows):
                    p_row = p_warp + p_i * p_group
                    p_grow = token_tile_idx * self.token_tile + p_row
                    if p_row < self.token_tile:  # noqa: SIM102 (two run-time tests)
                        if p_grow < m_total:
                            for c in cutlass.range_constexpr(chunks):
                                kcol = (c * cute.arch.WARP_SIZE + lane_idx) * 8
                                prims.cp_async_shared_global(
                                    sB.iterator.raw_ptr() + self._b_offset(p_row, kcol),
                                    activation.iterator.raw_ptr()
                                    + activation.layout((p_grow, kcol)),
                                    16,
                                    "cg",
                                )
                if const_expr(self.use_pdl):
                    # As FlashInfer's B loaders: the dependents may launch once
                    # every CTA has issued its activation reads.
                    cute.arch.griddepcontrol_launch_dependents()
                _cp_async_wait_all()
                for p_i in cutlass.range_constexpr(p_rows):
                    p_row = p_warp + p_i * p_group
                    p_grow = token_tile_idx * self.token_tile + p_row
                    if p_row < self.token_tile:
                        p_sum = cutlass.Float32(0.0)
                        if p_grow < m_total:
                            for c in cutlass.range_constexpr(chunks):
                                kcol = (c * cute.arch.WARP_SIZE + lane_idx) * 8
                                p_words = _ld_shared_v4(
                                    sB.iterator + self._b_offset(p_row, kcol)
                                )
                                for w in cutlass.range_constexpr(4):
                                    lo, hi = _unpack_bf16x2(p_words[w])
                                    p_sum = p_sum + lo * lo
                                    p_sum = p_sum + hi * hi
                        for shift in cutlass.range_constexpr(5):
                            p_sum = p_sum + cute.arch.shuffle_sync_bfly(
                                p_sum, offset=1 << (4 - shift)
                            )
                        p_scale = _rsqrt(
                            _add_rn(
                                _div_rn(p_sum, cutlass.Float32(float(self.k))),
                                cutlass.Float32(self.eps),
                            )
                        )
                        if p_grow < m_total:
                            for c in cutlass.range_constexpr(chunks):
                                kcol = (c * cute.arch.WARP_SIZE + lane_idx) * 8
                                p_ptr = sB.iterator + self._b_offset(p_row, kcol)
                                p_words = _ld_shared_v4(p_ptr)
                                p_g = _ld_global_nc_v4(norm_weight.iterator + kcol)
                                p_normed = []
                                for w in cutlass.range_constexpr(4):
                                    lo, hi = _unpack_bf16x2(p_words[w])
                                    g_lo, g_hi = _unpack_bf16x2(p_g[w])
                                    p_normed.append(
                                        _pack_bf16x2(
                                            _mul_rn(_mul_rn(lo, p_scale), g_lo),
                                            _mul_rn(_mul_rn(hi, p_scale), g_hi),
                                        )
                                    )
                                _st_shared_v4(p_ptr, p_normed)
                # Release: the compute warps read every row once all
                # `group` warps arrive (the compute warps then wait).
                cute.arch.mbarrier_arrive(bar_b)
            else:
                if warp_idx < self.compute_warp_base:
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_wait()
                    # FlashInfer's B loader: one activation K tile per weight stage.
                    b_loader_threads = self.b_loader_warps * 32
                    local_tid = tidx - _A_LOADER_WARPS * 32
                    copy_count = self.token_tile * self.k_tile // (8 * b_loader_threads)
                    empty_phase = cutlass.Int32(1)
                    for k_tile in cutlass.range(self.k_tile_count, unroll=1):
                        stage = k_tile % self.stages
                        if const_expr(reuse_stages):
                            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                        for copy_idx in cutlass.range_constexpr(copy_count):
                            linear = local_tid * 8 + copy_idx * b_loader_threads * 8
                            row = linear // self.k_tile
                            col = linear % self.k_tile
                            global_row = token_tile_idx * self.token_tile + row
                            if global_row < m_total:
                                prims.cp_async_shared_global(
                                    sB.iterator.raw_ptr()
                                    + stage * self.token_tile * self.k_tile
                                    + row * self.k_tile
                                    + (col ^ ((row % 8) * 8)),
                                    activation.iterator.raw_ptr()
                                    + activation.layout(
                                        (global_row, k_tile * self.k_tile + col)
                                    ),
                                    16,
                                    "cg",
                                )
                        prims.cp_async_mbarrier_arrive(
                            (bar_full + stage).llvm_ptr, noinc=True
                        )
                        if stage == self.stages - 1:
                            empty_phase = empty_phase ^ 1
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    _cp_async_wait_all()
            if warp_idx >= self.compute_warp_base:
                mma_tid = tidx - self.compute_warp_base * cute.arch.WARP_SIZE
                compute_warp = warp_idx - self.compute_warp_base
                thr_mma = tiled_mma.get_slice(mma_tid)
                acc = cute.make_rmem_tensor(
                    thr_mma.partition_shape_C((self.output_tile, self.token_tile)),
                    cutlass.Float32,
                )
                acc.fill(0.0)
                if const_expr(self.epilogue == "residual"):  # noqa: SIM102
                    # The epilogue warp (compute warp 0) loads its residual
                    # values now; the K loop hides their latency. Each value
                    # is read and written only by this lane.
                    if compute_warp == 0:
                        if const_expr(self.use_pdl):
                            cute.arch.griddepcontrol_wait()
                        rf_base = token_tile_idx * self.token_tile
                        rf_stride = output.layout.stride[0]
                        rf_out = output_tile_idx * self.output_tile
                        for rf_v in cutlass.range_constexpr(values_per_lane):
                            rf_lin = rf_v * cute.arch.WARP_SIZE + lane_idx
                            rf_feature = rf_lin % self.output_tile
                            rf_token = rf_lin // self.output_tile
                            if rf_base + rf_token < m_total:
                                res_regs[rf_v] = cute.make_tensor(
                                    output.iterator
                                    + (rf_base + rf_token) * rf_stride
                                    + rf_out
                                    + rf_feature,
                                    cute.make_layout(1),
                                )[0].to(cutlass.Float32)
                k_phases = self.k_tile // (_COMPUTE_WARPS * _MMA_SHAPE[2])
                m_iters = self.output_tile // _MMA_SHAPE[0]
                n_iters = self.token_tile // _MMA_SHAPE[1]
                a_offsets = tuple(
                    tuple(
                        _a_fragment_offset(
                            lane_idx, compute_warp, m_iter, phase, self.k_tile
                        )
                        for phase in range(k_phases)
                    )
                    for m_iter in range(m_iters)
                )
                b_offsets = tuple(
                    tuple(
                        _b_pair_offset(
                            lane_idx,
                            compute_warp,
                            n_iter,
                            pair,
                            self.token_tile,
                            self.k_tile,
                        )
                        for pair in range(k_phases // 2)
                    )
                    for n_iter in range(n_iters)
                )
                a_stage_elems = self.output_tile * self.k_tile
                b_stage_elems = self.token_tile * self.k_tile
                if const_expr(self.norm):
                    cute.arch.mbarrier_wait(bar_b, cutlass.Int32(0))
                full_phase = cutlass.Int32(0)
                for k_tile in cutlass.range(self.k_tile_count, unroll_full=True):
                    stage = k_tile % self.stages
                    cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                    a_base = stage * a_stage_elems
                    if const_expr(self.norm):
                        b_base = k_tile * b_stage_elems
                    else:
                        b_base = stage * b_stage_elems
                    a_registers = tuple(
                        tuple(
                            _ldmatrix_x4(sA, a_base + a_offsets[m_iter][phase])
                            for phase in range(k_phases)
                        )
                        for m_iter in range(m_iters)
                    )
                    b_registers = tuple(
                        tuple(
                            _ldmatrix_x4(sB, b_base + b_offsets[n_iter][pair])
                            for pair in range(k_phases // 2)
                        )
                        for n_iter in range(n_iters)
                    )
                    for phase in cutlass.range_constexpr(k_phases):
                        for n_iter in cutlass.range_constexpr(n_iters):
                            packed_b = b_registers[n_iter][phase // 2]
                            b_offset = (phase % 2) * 2
                            for m_iter in cutlass.range_constexpr(m_iters):
                                acc_base = (m_iter * n_iters + n_iter) * 4
                                result = prims.mma_sync(
                                    llvm.StructType.get_literal(
                                        [cutlass.Float32.mlir_type] * 4
                                    ),
                                    shape=_MMA_SHAPE,
                                    layout_a=prims.MMALayout.ROW,
                                    layout_b=prims.MMALayout.COL,
                                    operand_a=[
                                        a_registers[m_iter][phase][i].ir_value()
                                        for i in range(4)
                                    ],
                                    operand_b=[
                                        packed_b[b_offset + i].ir_value()
                                        for i in range(2)
                                    ],
                                    operand_c=[
                                        acc[acc_base + i].ir_value() for i in range(4)
                                    ],
                                    multiplicand_a_ptx_type=prims.MMAType.BF16,
                                    multiplicand_b_ptx_type=prims.MMAType.BF16,
                                )
                                for i in cutlass.range_constexpr(4):
                                    acc[acc_base + i] = cutlass.Float32(
                                        llvm.extractvalue(
                                            cutlass.Float32.mlir_type, result, [i]
                                        )
                                    )
                    if const_expr(reuse_stages):
                        cute.arch.mbarrier_arrive(bar_empty + stage)
                    if stage == self.stages - 1:
                        full_phase = full_phase ^ 1
                for value in cutlass.range_constexpr(values_per_lane):
                    atom = value % 4
                    fragment = value // 4
                    m_iter = fragment // n_iters
                    n_iter = fragment % n_iters
                    feature = lane_idx // 4 + 8 * (atom // 2) + m_iter * _MMA_SHAPE[0]
                    token = 8 * n_iter + 2 * (lane_idx % 4) + atom % 2
                    partials[
                        compute_warp * partial_stride
                        + _partial_offset(feature, token, self.token_tile)
                    ] = acc[value]
                prims.barrier_cta_sync(1, thread_count=_COMPUTE_WARPS * 32)

        if warp_idx == self.compute_warp_base:
            if const_expr(self.use_pdl):
                # Order the stores after the prerequisite grids; they
                # completed before any tile arrived.
                cute.arch.griddepcontrol_wait()
            token_base = token_tile_idx * self.token_tile
            row_stride = output.layout.stride[0]
            if const_expr(self.epilogue == "silu_mul"):
                half = self.output_tile // 2
                out_base = output_tile_idx * half
                for value in cutlass.range_constexpr(values_per_lane // 2):
                    linear = value * cute.arch.WARP_SIZE + lane_idx
                    feature = linear % half
                    token = linear // half
                    gate = cutlass.Float32(0)
                    up = cutlass.Float32(0)
                    for peer in cutlass.range_constexpr(_COMPUTE_WARPS):
                        gate = (
                            gate
                            + partials[
                                peer * partial_stride
                                + _partial_offset(feature, token, self.token_tile)
                            ]
                        )
                        up = (
                            up
                            + partials[
                                peer * partial_stride
                                + _partial_offset(
                                    feature + half, token, self.token_tile
                                )
                            ]
                        )
                    gate = _round_bf16(gate)
                    up = _round_bf16(up)
                    # silu(x) = x / (1 + exp(-x)): IEEE division, libdevice exp.
                    act = _round_bf16(
                        _div_rn(
                            gate,
                            _add_rn(
                                cutlass.Float32(1.0),
                                cute.math.exp(
                                    cutlass.Float32(0.0) - gate, fastmath=False
                                ),
                            ),
                        )
                    )
                    if token_base + token < m_total:
                        cute.make_tensor(
                            output.iterator
                            + (token_base + token) * row_stride
                            + out_base
                            + feature,
                            cute.make_layout(1),
                        )[0] = _mul_rn(act, up).to(output.element_type)
            else:
                out_base = output_tile_idx * self.output_tile
                for value in cutlass.range_constexpr(values_per_lane):
                    linear = value * cute.arch.WARP_SIZE + lane_idx
                    feature = linear % self.output_tile
                    token = linear // self.output_tile
                    total = cutlass.Float32(0)
                    for peer in cutlass.range_constexpr(_COMPUTE_WARPS):
                        total = (
                            total
                            + partials[
                                peer * partial_stride
                                + _partial_offset(feature, token, self.token_tile)
                            ]
                        )
                    if token_base + token < m_total:
                        dst = cute.make_tensor(
                            output.iterator
                            + (token_base + token) * row_stride
                            + out_base
                            + feature,
                            cute.make_layout(1),
                        )
                        if const_expr(self.epilogue == "residual"):
                            residual = res_regs[value]
                            dst[0] = _add_rn(_round_bf16(total), residual).to(
                                output.element_type
                            )
                        else:
                            dst[0] = total.to(output.element_type)

    def _b_offset(self, row, kcol):
        """Element offset of activation (row, kcol) in the resident tile."""
        kt = kcol // self.k_tile
        col = kcol % self.k_tile
        return (
            kt * self.token_tile * self.k_tile
            + row * self.k_tile
            + (col ^ ((row % 8) * 8))
        )


# ----------------------------------------------------------------------- host
def _to_cute(tensor: torch.Tensor, *dynamic_modes: int):
    t = from_dlpack(tensor.detach(), assumed_align=16, use_32bit_stride=True)
    for mode in dynamic_modes:
        t = t.mark_compact_shape_dynamic(
            mode=mode, stride_order=tuple(range(tensor.ndim)), divisibility=1
        )
    return t


@functools.cache
def _compiled(
    k: int, tactic: Tactic, prologue: str, epilogue: str, eps: float, use_pdl: bool
):
    def fake(shape):
        return make_fake_compact_tensor(
            cutlass.BFloat16,
            shape,
            stride_order=tuple(reversed(range(len(shape)))),
            assumed_align=16,
            use_32bit_stride=True,
        )

    def sym():
        return cute.sym_int(divisibility=1)

    return cute_ext.compile(
        DraftWarpGemm(tactic, k, prologue, epilogue, eps, use_pdl),
        fake((sym(), k)),
        fake((sym(), k)),
        fake((sym(),)),
        fake((sym(), sym())),
        make_fake_stream(),
    )


def draft_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    tactic: Tactic,
    prologue: str = "none",
    epilogue: str = "store",
    norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    use_pdl: bool = True,
) -> torch.Tensor:
    """`out = epilogue(prologue(x) @ weight.T)`; see the module docstring.
    Row-major BF16 operands, 16 B aligned; `out` is read too for `residual`."""
    m, k = x.shape
    n = weight.shape[0]
    validate(tactic, m, n, k, prologue, epilogue)
    n_out = n // 2 if epilogue == "silu_mul" else n
    assert out.shape == (m, n_out) and out.dtype == x.dtype == weight.dtype
    if prologue == "rmsnorm":
        assert norm_weight is not None and norm_weight.shape == (k,)
    else:
        norm_weight = x[0]
    compiled = _compiled(k, tactic, prologue, epilogue, float(eps), use_pdl)
    compiled(
        _to_cute(weight, 0),
        _to_cute(x, 0),
        _to_cute(norm_weight, 0),
        _to_cute(out, 0, 1),
        _cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
    )
    return out
