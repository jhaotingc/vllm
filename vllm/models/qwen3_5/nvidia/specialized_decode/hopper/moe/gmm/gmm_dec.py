# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grouped block-FP8 MoE GEMMs for SM90 at decode M (CuTe DSL): swap-AB.

At decode M (16-1024 tokens; a few to a few tens of rows an expert) the routed
call streams the touched experts' weights, and gmm_kernel's 128-row tiles pay a
fixed epilogue a tile on padding rows. Here the weights are the wgmma M operand
(a 128-row tile = one 128x128 scale block, two consumer warpgroups of 64 rows)
and a chunk of one expert's tokens the N operand (``ntok`` = 16, 32 or 64,
``moe_align_block_size``'s block size):

* ``w13``: a unit is (chunk, 128-wide intermediate group g). A 128-K stage is
  the gate tile ``g`` and the up tile ``I/128 + g`` (TMA, 16 KiB each) plus the
  chunk's token rows of ``a1q`` (gathered with cp.async by the producer warp,
  zero-filled for padding). The epilogue does stock's SiLU-mul in registers
  (``_silu_mul2``: the bf16 roundings of gmm_kernel), stores the bf16 products
  transposed into token-major shared rows (``stmatrix.trans``), then each
  (token, group) row gets stock's UE8M0 scale and FP8 quant and 16 B stores
  into A2's sorted rows.
* ``w2``: a unit is (chunk, 256 output rows o): two 128-row weight tiles a
  stage plus the chunk's A2 rows (TMA; sorted rows are contiguous). The
  epilogue stores ``bf16(acc * topk_weight)`` transposed into token rows and
  one 512-byte bulk copy a valid token writes ``C3[sid, o*256:]``.
* ``w2`` with ``GmmConfig.combine`` also writes ``Y = moe_sum(C3)`` (stock's arithmetic: the topk rows in
  slot order, fp32 from 0, one RNE bf16 rounding; bitwise equal). In a unit's epilogue each token thread
  waits for its previous unit's copy to be written, fences the async proxy and counts the row at (token,
  256-column block) with an acq_rel GPU-scope add on a zeroed int32 counter; the token's last row resets the
  counter and flags the token in shared memory. After the barrier each consumer warp sums its flagged tokens'
  rows from L2 (``ld.global.cg``) into ``Y``; the last unit's rows go the same way after the loop. Nothing
  spins: the last writer does the sum, so the order of the CTAs does not matter.
* ``w13`` with ``GmmConfig.split`` (stream-K for the last waves; CUTLASS's data-parallel + stream-K hybrid):
  the units before the last full wave go round-robin as above; the last full wave and the remainder are one
  list of (unit, 128-K block) work, cut into equal contiguous ranges, one a CTA (a range is then at least
  one unit long, so a unit has at most two parts once a full wave exists; below one wave a unit can have up
  to one part per 128-K block). A CTA that holds a whole unit runs
  the epilogue as above. A cut unit's part stores its fp32 totals (both tiles, in fragment order) to its CTA's
  slot (0: the range's first unit, 1: its last), the consumers meet at a barrier, and one thread counts the
  part on the unit's zeroed int32 counter (acq_rel, GPU scope; CUTLASS's semaphore pattern). The part that
  counts last resets the counter, sums the unit's parts from L2 in k order (the first part's values, then
  each later part added in fp32) and runs the epilogue. The sum's order is fixed by the ranges, not by
  which CTA arrives last, so a call is deterministic (the same inputs give the same bits, whatever the CTA
  order). Against the unsplit kernel a cut unit's totals carry one more fp32 rounding per extra part: one
  with two parts (from one full wave up), up to 15 with 16 parts (K 2048 cut per 128-K block, below one
  wave). That is a different fp32 summation order (a near-equivalent change). Nothing
  spins. A gpu-scope release waits for the SM's outstanding bulk copies, so a range's first unit (cut, with
  more units after it) stores its part at once but counts it after the range's last unit, when the CTA has
  no loads in flight.

Promotion per 128-K block is gmm_kernel's ``total += acc * (w_scale *
x_scale)`` (one fused multiply-add after the same product): the weight scale is
one value a tile, the activation scale one a token column. Padding tokens are
computed (wgmma columns are independent) but never stored.

Shape (the megakernel's phase shape): 288 threads,
consumer warps 0-7 (two warpgroups) and producer warp 8, no setmaxnreg (at most
224 registers a thread), named barriers over the 256 consumer threads only.
Standalone kernels here; the same body is meant to become the MoE phase.

PDL (``GmmConfig.pdl``): both kernels launch as programmatic dependents and
every thread triggers its dependents right after its own
``griddepcontrol.wait``, so no kernel triggers before the kernels it reads
have completed. ``w13`` waits before its first load (it reads moe_align's
routing and the activation quant's ``a1q``). ``w2`` reads the routing
(``num_post``, ``expert_ids``) and starts its first unit's weight tiles before
its wait: the routing is moe_align's, complete before ``w13`` (its
predecessor) passed its own wait and triggered. Everything ``w13`` writes
(A2 and its scales) is read after the wait; neither kernel writes global
memory before it.
"""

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

from .gmm_kernel import (
    BLOCK,
    MMA_K,
    _absmax,
    _asm,
    _bar_sync,
    _bf16_hi,
    _bf16_lo,
    _bf16x2,
    _bulk_commit,
    _bulk_s2g,
    _bulk_wait_all,
    _bulk_wait_read,
    _clock,
    _clock64,
    _cp_async_16,
    _cp_async_arrive_noinc,
    _cp_async_wait_all,
    _e4m3x4,
    _fence_proxy_async,
    _ffma_pinned,
    _globaltimer,
    _lds_v4,
    _rcp_pow2,
    _silu_mul2,
    _smid,
    _stg_v4,
    _ue8m0,
    _v,
)

THREADS = 288  # consumer warpgroups 0, 1 (warps 0-7) + producer warp 8
PRODUCER_WARP = 8
WT = 128  # weight rows a tile: one 128x128 block-scale tile, 16 KiB of FP8 a 128-K stage
EPI_BAR = 1  # named barrier of the 256 consumer threads
SMEM_LIMIT = 227 * 1024
NTOKS = (16, 32, 64)


def default_stages(mode: str, ntok: int) -> int:
    """The deepest ring that fits next to the epilogue's staging rows."""
    for s in (6, 5, 4, 3, 2):
        if smem_bytes(mode, ntok, s) <= SMEM_LIMIT:
            return s
    raise ValueError((mode, ntok))


def stg_row_bytes(mode: str) -> int:
    # token-major staging rows: 128 (w13) or 256 (w2) bf16, padded by 16 B so the 8 rows a stmatrix
    # writes fall on different bank groups
    return (2 * WT if mode == "w13" else 4 * WT) + 16


def smem_bytes(mode: str, ntok: int, stages: int) -> int:
    stage = 2 * WT * BLOCK + ntok * BLOCK
    # + the combine's row flags, barriers, alignment
    return stages * stage + ntok * stg_row_bytes(mode) + ntok * 4 + 2 * stages * 8 + 3 * 1024


@dsl_user_op
def _stsm_x4_trans(addr, r0, r1, r2, r3, *, loc=None, ip=None):
    """``stmatrix .x4 .trans``: four 8x8 b16 matrices, each from one mma-C-fragment word a lane (the
    pair at row lane / 4, columns 2 (lane % 4) + {0, 1}), stored transposed: the matrix's column k goes
    to the 16 B row whose address lane 8 m + k gives (m: the matrix)."""
    _asm(None, "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [$0], {$1, $2, $3, $4};", "r,r,r,r,r,~{memory}",
         [_v(addr, Int32, loc, ip)] + [_v(x, Int32, loc, ip) for x in (r0, r1, r2, r3)], loc, ip)


@dsl_user_op
def _stg_v2(addr, w, *, loc=None, ip=None):
    _asm(None, "st.global.v2.b32 [$0], {$1, $2};", "l,r,r,~{memory}",
         [_v(addr, Int64, loc, ip)] + [_v(x, Int32, loc, ip) for x in w], loc, ip)


@dsl_user_op
def _ldg_cg_v4(addr, *, loc=None, ip=None):
    """Four 32-bit words from global memory through L2 only (rows other CTAs wrote during this kernel)."""
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
               "=r,=r,=r,=r,l,~{memory}", [_v(addr, Int64, loc, ip)], loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _stg_v4f(addr, f, *, loc=None, ip=None):
    _asm(None, "st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f,~{memory}",
         [_v(addr, Int64, loc, ip)] + [_v(x, Float32, loc, ip) for x in f], loc, ip)


@dsl_user_op
def _ldg_cg_v4f(addr, *, loc=None, ip=None):
    """Four fp32 from global memory through L2 only (parts other CTAs stored during this kernel)."""
    res = _asm(llvm.StructType.get_literal([T.f32()] * 4), "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
               "=f,=f,=f,=f,l,~{memory}", [_v(addr, Int64, loc, ip)], loc, ip)
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


def _owner(g, kq, kr):
    """The CTA whose stream-K range holds k block ``g``: the first ``kr`` ranges are ``kq + 1`` blocks long,
    the rest ``kq``. (With ``kq`` 0 every block is in the first group; the divisor is kept nonzero.)"""
    thr = kr * (kq + 1)
    return cutlass.select_(g < thr, g // (kq + 1), kr + (g - thr) // cutlass.max(kq, Int32(1)))


@dsl_user_op
def _atom_add_acq_rel(addr, v, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;", "=r,l,r,~{memory}",
                      [_v(addr, Int64, loc, ip), _v(v, Int32, loc, ip)], loc, ip))


@dsl_user_op
def _st_relaxed_gpu(addr, v, *, loc=None, ip=None):
    _asm(None, "st.relaxed.gpu.global.b32 [$0], $1;", "l,r,~{memory}",
         [_v(addr, Int64, loc, ip), _v(v, Int32, loc, ip)], loc, ip)


@dsl_user_op
def _fence_proxy_async_global(*, loc=None, ip=None):
    """Orders this thread's completed bulk (async-proxy) global writes before its later generic accesses."""
    _asm(None, "fence.proxy.async.global;", "~{memory}", [], loc, ip)


@dsl_user_op
def _sts_i32(addr, v, *, loc=None, ip=None):
    _asm(None, "st.shared.b32 [$0], $1;", "r,r,~{memory}", [_v(addr, Int32, loc, ip), _v(v, Int32, loc, ip)],
         loc, ip)


@dsl_user_op
def _lds_i32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), "ld.shared.b32 $0, [$1];", "=r,r,~{memory}", [_v(addr, Int32, loc, ip)], loc, ip))


def _promote_cols(total, acc, sw, sx):
    """``total += acc * (sw * sx[col])``. Element ``c + 2 r + 4 j`` of the m64nN fragment is on the
    thread's column ``8 j + c`` (its scale ``sx[2 j + c]``) and row ``r``. A plain Python helper (as
    gmm_kernel's ``_promote``): ``range`` runs at trace time."""
    n = cute.size(acc)
    assert isinstance(n, int), n
    s = [sw * x for x in sx]
    for i in range(n):
        total[i] = _ffma_pinned(acc[i], s[2 * (i // 4) + i % 2], total[i])


def _issue(tiled_mma, tiled_mma0, acc, tCrW, tCrX, stage):
    """One 128-K block of one weight tile into ``acc``: the first k-step runs on ``tiled_mma0`` (a
    runtime-false accumulate flag, gmm_kernel's "tie"), so ``acc``'s registers stay tied across blocks."""
    for kk in range(BLOCK // MMA_K):
        mma = tiled_mma0 if kk == 0 else tiled_mma
        cute.gemm(mma, acc, tCrW[(None, None, kk, stage)], tCrX[(None, None, kk, stage)], acc)
    warpgroup.commit_group()


class Sm90DecodeFp8Moe:
    """One persistent swap-AB grouped GEMM (``GmmConfig.mode``, ``GmmConfig.ntok``) for fixed weight
    shapes; the token count and the sorted-row count are runtime shapes."""

    def __init__(self, config, num_experts: int, n_per_expert: int, k: int, topk: int):
        config.validate()
        assert config.ntok in NTOKS, config
        self.config = config
        self.mode = config.mode
        self.stages = config.stages
        self.ntok = config.ntok
        self.E = num_experts
        self.N = n_per_expert  # w13: 2 * I; w2: H
        self.K = k
        self.topk = topk
        assert k % BLOCK == 0 and self.N % (2 * WT) == 0
        self.kb = k // BLOCK
        self.rpe = self.N // WT  # weight tiles an expert
        if self.mode == "w13":
            self.nt = self.N // 2 // WT  # intermediate groups
            self.up_off = self.N // 2 // WT
        else:
            self.nt = self.N // (2 * WT)  # 256-row output blocks
            self.up_off = 1
        self.stg_row = stg_row_bytes(self.mode)
        self.tp = 256 // self.ntok  # w13 quant: threads a token row
        self.ept = WT // self.tp  # w13 quant: elements a thread (8, 16 or 32)
        need = smem_bytes(self.mode, self.ntok, self.stages)
        assert need <= SMEM_LIMIT, (config, need)

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,  # w13: a1q (T, K) fp8; w2: a2q (R, K) fp8 in sorted order
        mAs: cute.Tensor,  # w13: (T, K/128) fp32; w2: (R, K/128) fp32
        mB: cute.Tensor,  # (E * N, K) fp8, K-major
        mBs: cute.Tensor,  # (E, N/128, K/128) fp32
        mSorted: cute.Tensor,  # (R,) int32
        mExpert: cute.Tensor,  # (R/ntok,) int32
        mNumPost: cute.Tensor,  # (1,) int32
        mTw: cute.Tensor,  # (T * topk,) fp32 router weights (w2)
        mOut: cute.Tensor,  # w13: a2q (R, N/2) fp8; w2: C3 (T * topk, N) bf16
        mOutS: cute.Tensor,  # w13: (R, N/2/128) fp32
        mTrace: cute.Tensor,  # (nctas, TRACE_SLOTS) int64
        numel: Int32,  # T * topk
        nctas: Int32,
        y_ptr: Int64,  # w2 combine: the (T, N) bf16 output; else unused
        cnt_ptr: Int64,  # w2 combine: (T, N / 256) int32 arrival counters, zero between calls; else unused
        stream: CUstream,
    ):
        S = self.stages
        NTOK = self.ntok
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            Float8E4M3FN, Float8E4M3FN, warpgroup.OperandMajorMode.K, warpgroup.OperandMajorMode.K, Float32,
            (2, 1, 1), (64, NTOK),
        )
        tiled_mma0 = sm90_utils.make_trivial_tiled_mma(
            Float8E4M3FN, Float8E4M3FN, warpgroup.OperandMajorMode.K, warpgroup.OperandMajorMode.K, Float32,
            (2, 1, 1), (64, NTOK),
        )
        # weights are the A operand (M = 128), the tokens the B operand (N = ntok); both K-major
        w_layout = sm90_utils.make_smem_layout_a(utils.LayoutEnum.ROW_MAJOR, (WT, NTOK, BLOCK), Float8E4M3FN, S)
        x_layout = sm90_utils.make_smem_layout_b(utils.LayoutEnum.ROW_MAJOR, (WT, NTOK, BLOCK), Float8E4M3FN, S)
        tma_w, mB_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mB, cute.slice_(w_layout, (None, None, 0)), (WT, BLOCK)
        )
        tma_x, mA_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mA, cute.slice_(x_layout, (None, None, 0)), (NTOK, BLOCK)
        )
        stg_bytes = NTOK * self.stg_row

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, S * 2]
            sW0: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, cute.cosize(w_layout)], 1024]
            sW1: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, cute.cosize(w_layout)], 1024]
            sX: cute.struct.Align[cute.struct.MemRange[Float8E4M3FN, cute.cosize(x_layout)], 1024]
            stg: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, stg_bytes], 128]
            flg: cute.struct.Align[cute.struct.MemRange[Int32, NTOK], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            tma_x, mA_tma, mA, mAs, tma_w, mB_tma, mBs, mSorted, mExpert, mNumPost, mTw, mOut, mOutS, mTrace,
            numel, y_ptr, cnt_ptr, tiled_mma, tiled_mma0, w_layout, x_layout,
        ).launch(grid=[nctas, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=self.config.pdl)

    @cute.kernel
    def kernel(
        self,
        tma_x: cute.CopyAtom,
        mA_tma: cute.Tensor,
        mA: cute.Tensor,
        mAs: cute.Tensor,
        tma_w: cute.CopyAtom,
        mB_tma: cute.Tensor,
        mBs: cute.Tensor,
        mSorted: cute.Tensor,
        mExpert: cute.Tensor,
        mNumPost: cute.Tensor,
        mTw: cute.Tensor,
        mOut: cute.Tensor,
        mOutS: cute.Tensor,
        mTrace: cute.Tensor,
        numel: Int32,
        y_ptr: Int64,
        cnt_ptr: Int64,
        tiled_mma: cute.TiledMma,
        tiled_mma0: cute.TiledMma,
        w_layout: cute.ComposedLayout,
        x_layout: cute.ComposedLayout,
    ):
        S = self.stages
        NTOK = self.ntok
        w13 = const_expr(self.mode == "w13")
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        nctas, _, _ = cute.arch.grid_dim()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        w_bytes = cute.size_in_bytes(Float8E4M3FN, cute.slice_(w_layout, (None, None, 0)))
        x_bytes = cute.size_in_bytes(Float8E4M3FN, cute.slice_(x_layout, (None, None, 0)))
        if const_expr(w13):
            # TMA weights (one elected arrive with the byte count) + one cp.async noinc arrive per producer
            # lane for the gathered token rows
            producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1 + 32)
            tx_bytes = 2 * w_bytes
        else:
            producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            tx_bytes = 2 * w_bytes + x_bytes
        mainloop = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=S,
            producer_group=producer_group,
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sW0 = storage.sW0.get_tensor(w_layout.outer, swizzle=w_layout.inner)
        sW1 = storage.sW1.get_tensor(w_layout.outer, swizzle=w_layout.inner)
        sX = storage.sX.get_tensor(x_layout.outer, swizzle=x_layout.inner)
        gW = cute.local_tile(mB_tma, (WT, BLOCK), (None, None))  # (128, 128, row tiles, k tiles)
        tWsW0, tWgW = cpasync.tma_partition(
            tma_w, 0, cute.make_layout(1), cute.group_modes(sW0, 0, 2), cute.group_modes(gW, 0, 2)
        )
        tWsW1, _ = cpasync.tma_partition(
            tma_w, 0, cute.make_layout(1), cute.group_modes(sW1, 0, 2), cute.group_modes(gW, 0, 2)
        )
        gX = cute.local_tile(mA_tma, (NTOK, BLOCK), (None, None))
        tXsX, tXgX = cpasync.tma_partition(
            tma_x, 0, cute.make_layout(1), cute.group_modes(sX, 0, 2), cute.group_modes(gX, 0, 2)
        )
        pipeline_init_wait(cluster_shape_mn=(1, 1))

        pdl = const_expr(self.config.pdl)
        if const_expr(pdl and w13):
            # w13's first loads (the routing, a1q and its scales) are earlier kernels' outputs
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        # w2 under PDL: read before its wait (moe_align's, complete before w13 passed its wait; module docstring)
        num_units = (mNumPost[0] // NTOK) * self.nt
        rpe = self.rpe
        KB = self.kb
        sk = const_expr(self.config.split and w13)
        dp_end = num_units  # the round-robin loops' end
        if const_expr(sk):
            # the stream-K region: the last full wave and the remainder (module docstring); its k blocks
            # [kb0, kb1) of region units [u_lo, u_hi) are this CTA's (relative to sk_base)
            sk_base = cutlass.max(num_units // nctas - 1, Int32(0)) * nctas
            dp_end = sk_base
            kw = (num_units - sk_base) * KB
            kq = kw // nctas
            kr = kw - kq * nctas
            kb0 = bid * kq + cutlass.min(bid, kr)
            kb1 = kb0 + kq + cutlass.select_(bid < kr, Int32(1), Int32(0))
            u_lo = kb0 // KB
            u_hi = cutlass.select_(kb1 > kb0, (kb1 - 1) // KB + 1, u_lo)

        # ------------------------------------------------------------ producer warp
        # (names differ from the consumers': each branch is its own region)
        if warp_idx == PRODUCER_WARP:
            plane = tidx - PRODUCER_WARP * 32
            pstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, S)
            cpasync.prefetch_descriptor(tma_w)
            if const_expr(not w13):
                cpasync.prefetch_descriptor(tma_x)
            ph_pw = Int32(0)
            if const_expr(w13):
                a_base = Int64(mA.iterator.toint())
                s_base = Int32(storage.sX.data_ptr().toint())
                pchunk = plane % 8  # 16-byte chunk of a 128-byte row
                prsub = plane // 8  # rows prsub + 4 i
                # the 128B swizzle (Swizzle<3,4,3>) of a K-major 8-row atom: rows at 128 B
                s_off = []
                for i in cutlass.range_constexpr(NTOK // 4):
                    prow = prsub + 4 * i
                    s_off.append(prow * BLOCK + ((pchunk ^ (prow % 8)) * 16))
                for pu in range(bid, dp_end, nctas):
                    pc = pu // self.nt
                    pg = pu - pc * self.nt
                    prt0 = mExpert[pc] * rpe + pg
                    prt1 = prt0 + self.up_off
                    goff = []
                    gsz = []
                    for i in cutlass.range_constexpr(NTOK // 4):
                        psid = mSorted[pc * NTOK + prsub + 4 * i]
                        ptok = cutlass.min(psid, numel - 1) // self.topk
                        goff.append(Int64(ptok) * self.K + Int64(pchunk * 16))
                        gsz.append(Int32(cutlass.select_(psid < numel, Int32(16), Int32(0))))
                    for kb in cutlass.range_constexpr(self.kb):
                        if const_expr(self.config.trace):
                            ph_q0 = _clock()
                        mainloop.producer_acquire(pstate)
                        if const_expr(self.config.trace):
                            ph_pw = ph_pw + (_clock() - ph_q0)
                        cute.copy(tma_w, tWgW[(None, prt0, kb)], tWsW0[(None, pstate.index)],
                                  tma_bar_ptr=mainloop.producer_get_barrier(pstate))
                        cute.copy(tma_w, tWgW[(None, prt1, kb)], tWsW1[(None, pstate.index)],
                                  tma_bar_ptr=mainloop.producer_get_barrier(pstate))
                        stage_base = s_base + pstate.index * (NTOK * BLOCK)
                        for i in cutlass.range_constexpr(NTOK // 4):
                            _cp_async_16(stage_base + s_off[i], a_base + goff[i] + kb * BLOCK, gsz[i])
                        _cp_async_arrive_noinc(mainloop.producer_get_barrier(pstate))
                        pstate.advance()
                if const_expr(sk):
                    # the stream-K region: this CTA's k range, unit by unit (the consumers walk the same list)
                    for sj in range(u_lo, u_hi):
                        su = sk_base + sj
                        sc = su // self.nt
                        sg = su - sc * self.nt
                        srt0 = mExpert[sc] * rpe + sg
                        srt1 = srt0 + self.up_off
                        soff = []
                        ssz = []
                        for i in cutlass.range_constexpr(NTOK // 4):
                            ssid = mSorted[sc * NTOK + prsub + 4 * i]
                            stok = cutlass.min(ssid, numel - 1) // self.topk
                            soff.append(Int64(stok) * self.K + Int64(pchunk * 16))
                            ssz.append(Int32(cutlass.select_(ssid < numel, Int32(16), Int32(0))))
                        ska = cutlass.max(kb0 - sj * KB, Int32(0))
                        skz = cutlass.min(kb1 - sj * KB, Int32(KB))
                        for skb in range(ska, skz):
                            if const_expr(self.config.trace):
                                ph_q1 = _clock()
                            mainloop.producer_acquire(pstate)
                            if const_expr(self.config.trace):
                                ph_pw = ph_pw + (_clock() - ph_q1)
                            cute.copy(tma_w, tWgW[(None, srt0, skb)], tWsW0[(None, pstate.index)],
                                      tma_bar_ptr=mainloop.producer_get_barrier(pstate))
                            cute.copy(tma_w, tWgW[(None, srt1, skb)], tWsW1[(None, pstate.index)],
                                      tma_bar_ptr=mainloop.producer_get_barrier(pstate))
                            sstage = s_base + pstate.index * (NTOK * BLOCK)
                            for i in cutlass.range_constexpr(NTOK // 4):
                                _cp_async_16(sstage + s_off[i], a_base + soff[i] + Int64(skb) * BLOCK, ssz[i])
                            _cp_async_arrive_noinc(mainloop.producer_get_barrier(pstate))
                            pstate.advance()
                _cp_async_wait_all()  # no lane exits with copies in flight
                mainloop.producer_tail(pstate)
                if const_expr(self.config.trace):
                    if plane == 0:
                        mTrace[bid, 12] = Int64(ph_pw)
            else:
                # The first unit's weight tiles go out before the PDL wait (they do not depend on w13), its
                # A2 tiles after it, onto the same stages: each acquire expected all three tiles' bytes.
                # (States are made inside this branch: nothing pipeline-related joins across it.)
                P = min(S, self.kb)
                if bid < num_units:
                    fc = bid // self.nt
                    fo = bid - fc * self.nt
                    frt = mExpert[fc] * rpe + 2 * fo
                    fstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, S)
                    for kb in cutlass.range_constexpr(P):
                        mainloop.producer_acquire(fstate)  # a fresh ring: no wait
                        cute.copy(tma_w, tWgW[(None, frt, kb)], tWsW0[(None, fstate.index)],
                                  tma_bar_ptr=mainloop.producer_get_barrier(fstate))
                        cute.copy(tma_w, tWgW[(None, frt + 1, kb)], tWsW1[(None, fstate.index)],
                                  tma_bar_ptr=mainloop.producer_get_barrier(fstate))
                        fstate.advance()
                    if const_expr(pdl):
                        cute.arch.griddepcontrol_wait()
                        cute.arch.griddepcontrol_launch_dependents()
                    xstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, S)
                    for kb in cutlass.range_constexpr(P):
                        cute.copy(tma_x, tXgX[(None, fc, kb)], tXsX[(None, xstate.index)],
                                  tma_bar_ptr=mainloop.producer_get_barrier(xstate))
                        xstate.advance()
                    for kb in cutlass.range_constexpr(self.kb):
                        if const_expr(kb >= P):  # a ring shallower than K / 128: the rest of the first unit
                            mainloop.producer_acquire(fstate)
                            cute.copy(tma_x, tXgX[(None, fc, kb)], tXsX[(None, fstate.index)],
                                      tma_bar_ptr=mainloop.producer_get_barrier(fstate))
                            cute.copy(tma_w, tWgW[(None, frt, kb)], tWsW0[(None, fstate.index)],
                                      tma_bar_ptr=mainloop.producer_get_barrier(fstate))
                            cute.copy(tma_w, tWgW[(None, frt + 1, kb)], tWsW1[(None, fstate.index)],
                                      tma_bar_ptr=mainloop.producer_get_barrier(fstate))
                            fstate.advance()
                    ph_fw = Int32(0)
                    for pu in range(bid + nctas, num_units, nctas):
                        pc = pu // self.nt
                        po = pu - pc * self.nt
                        prt0 = mExpert[pc] * rpe + 2 * po
                        for kb in cutlass.range_constexpr(self.kb):
                            if const_expr(self.config.trace):
                                ph_q0 = _clock()
                            mainloop.producer_acquire(fstate)
                            if const_expr(self.config.trace):
                                ph_fw = ph_fw + (_clock() - ph_q0)
                            cute.copy(tma_x, tXgX[(None, pc, kb)], tXsX[(None, fstate.index)],
                                      tma_bar_ptr=mainloop.producer_get_barrier(fstate))
                            cute.copy(tma_w, tWgW[(None, prt0, kb)], tWsW0[(None, fstate.index)],
                                      tma_bar_ptr=mainloop.producer_get_barrier(fstate))
                            cute.copy(tma_w, tWgW[(None, prt0 + 1, kb)], tWsW1[(None, fstate.index)],
                                      tma_bar_ptr=mainloop.producer_get_barrier(fstate))
                            mainloop.producer_commit(fstate)
                            fstate.advance()
                    mainloop.producer_tail(fstate)
                    if const_expr(self.config.trace):
                        if plane == 0:
                            mTrace[bid, 12] = Int64(ph_fw)
                else:
                    if const_expr(pdl):
                        cute.arch.griddepcontrol_wait()
                        cute.arch.griddepcontrol_launch_dependents()
            if const_expr(self.config.trace):
                if plane == 0:
                    mTrace[bid, 13] = _globaltimer()

        # ------------------------------------------------------------ consumers
        if warp_idx < PRODUCER_WARP:
            if const_expr(pdl and not w13):
                # A2's scales (mAs) are w13's output, the router weights an earlier kernel's
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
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
            lane = tidx % 32
            rbase = (tidx // 32) * 16  # this warp's first weight row of a tile (warpgroup 1: 64 + ...)
            sm_m = lane // 8  # stmatrix: the matrix this lane addresses
            sm_k = lane % 8  # and its row (the matrix's column before the transpose)
            cstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, S)
            stg = Int32(storage.stg.data_ptr().toint())
            out_base = Int64(mOut.iterator.toint())
            n_done = Int32(0)
            # combine: the previous unit's (sorted id of this thread's token column, output block); a thread
            # >= NTOK, or one before its first unit, holds numel (no row)
            cmb = const_expr(self.config.combine)
            flg = Int32(storage.flg.data_ptr().toint())
            warp = tidx // 32
            prev_sid = numel + 0
            prev_o = Int32(0)
            ph_cmb = Int32(0)
            ph_epre = Int32(0)
            ph_spl = Int32(0)  # split: clocks of the parts' stores, arrivals and sums
            n_spl = Int32(0)  # split: cut units' parts this CTA ran
            n_kb = Int32(0)  # split: 128-K blocks this CTA ran in the stream-K region
            pf_w2 = const_expr(self.config.prefetch and not w13)
            # "tie": the first k-step's accumulate flag is a false ptxas cannot fold (numel >= 0); set here,
            # outside the unit loop's regions
            tiled_mma0.set(warpgroup.Field.ACCUMULATE, numel < 0)
            acc0.fill(0.0)
            acc1.fill(0.0)
            ph_wait = Int32(0)
            ph_mma = Int32(0)
            ph_pro = Int32(0)
            ph_epi = Int32(0)
            if const_expr(self.config.trace):
                if tidx == 0:
                    mTrace[bid, 0] = _globaltimer()
                    mTrace[bid, 6] = _clock64()
            for cu in range(bid, dp_end, nctas):
                cc = cu // self.nt
                cg = cu - cc * self.nt
                r0 = cc * NTOK
                ce = mExpert[cc]
                if const_expr(w13):
                    tw0 = cg
                else:
                    tw0 = 2 * cg
                tw1 = tw0 + self.up_off
                # the activation-scale row of each of the thread's token columns (8 j + c)
                xrow = []
                for j in cutlass.range_constexpr(NTOK // 8):
                    for c in cutlass.range_constexpr(2):
                        if const_expr(w13):
                            csid = mSorted[r0 + col0 + 8 * j + c]
                            xrow.append(cutlass.min(csid, numel - 1) // self.topk)
                        else:
                            xrow.append(r0 + col0 + 8 * j + c)
                if const_expr(pf_w2):
                    # the epilogue's router weights and row id, loaded now: their dependent global loads (sorted
                    # id -> weight) run under the mainloop instead of in front of the epilogue
                    etw_p = []
                    for j in cutlass.range_constexpr(NTOK // 8):
                        for c in cutlass.range_constexpr(2):
                            etw_p.append(mTw[cutlass.min(mSorted[r0 + col0 + 8 * j + c], numel - 1)])
                    bsid_p = mSorted[r0 + tidx % NTOK]
                tot0.fill(0.0)
                tot1.fill(0.0)
                for kb in cutlass.range_constexpr(self.kb):
                    # this block's scales, loaded ahead of the full-barrier wait
                    sw0 = mBs[ce, tw0, kb]
                    sw1 = mBs[ce, tw1, kb]
                    sx = []
                    for q in cutlass.range_constexpr(NTOK // 4):
                        sx.append(mAs[xrow[q], kb])
                    if const_expr(self.config.trace):
                        ph_t0 = _clock()
                    mainloop.consumer_wait(cstate)
                    if const_expr(self.config.trace):
                        ph_t1 = _clock()
                        ph_wait = ph_wait + (ph_t1 - ph_t0)
                    if const_expr(w13):
                        _fence_proxy_async()  # the producer's cp.async rows before the wgmma reads
                    if const_expr(self.config.trace and kb == 0):
                        if tidx == 0:
                            if n_done == 0:
                                mTrace[bid, 1] = _globaltimer()
                    warpgroup.fence()
                    _issue(tiled_mma, tiled_mma0, acc0, tCrW0, tCrX, cstate.index)
                    _issue(tiled_mma, tiled_mma0, acc1, tCrW1, tCrX, cstate.index)
                    warpgroup.wait_group(1)
                    if const_expr(self.config.trace):
                        ph_t2 = _clock()
                    _promote_cols(tot0, acc0, sw0, sx)  # under tile 1's MMAs
                    warpgroup.wait_group(0)
                    _promote_cols(tot1, acc1, sw1, sx)
                    if const_expr(self.config.trace):
                        ph_t3 = _clock()
                        ph_mma = ph_mma + (ph_t2 - ph_t1)
                        ph_pro = ph_pro + (ph_t3 - ph_t2)
                    mainloop.consumer_release(cstate)
                    cstate.advance()
                if const_expr(self.config.trace):
                    ph_t4 = _clock()
                if const_expr(w13):
                    # (1) the previous unit's quant reads of the staging rows are done
                    et = tidx // self.tp  # this thread's token row in the quant
                    ep = tidx - et * self.tp
                    esid = mSorted[r0 + et]
                    _bar_sync(EPI_BAR)
                    # (2) SiLU-mul pairs, transposed into token rows of 128 bf16 (the group's intermediate)
                    for q in cutlass.range_constexpr(NTOK // 16):
                        yw = []
                        for m in cutlass.range_constexpr(4):
                            i = 4 * (2 * q + m // 2) + 2 * (m % 2)
                            yw.append(_silu_mul2(tot0[i], tot0[i + 1], tot1[i], tot1[i + 1]))
                        saddr = stg + (8 * (2 * q + sm_m // 2) + sm_k) * self.stg_row + (rbase + 8 * (sm_m % 2)) * 2
                        _stsm_x4_trans(saddr, yw[0], yw[1], yw[2], yw[3])
                    _bar_sync(EPI_BAR)
                    # (3) stock's per-(token, group) UE8M0 scale and FP8 quant; the row's tp threads are
                    # neighbouring lanes, every lane shuffles (stores are predicated, not the shuffles)
                    ebase = stg + et * self.stg_row + ep * (self.ept * 2)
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
                        gaddr = out_base + Int64(r0 + et) * (self.N // 2) + cg * WT + ep * self.ept
                        if const_expr(self.ept == 8):
                            _stg_v2(gaddr, eq)
                        else:
                            for c in cutlass.range_constexpr(self.ept // 16):
                                _stg_v4(gaddr + 16 * c, eq[4 * c:4 * c + 4])
                        if ep == 0:
                            mOutS[r0 + et, cg] = es
                else:
                    # router weights of the thread's token columns
                    if const_expr(pf_w2):
                        etw = etw_p
                    else:
                        etw = []
                        for j in cutlass.range_constexpr(NTOK // 8):
                            for c in cutlass.range_constexpr(2):
                                etw.append(mTw[cutlass.min(mSorted[r0 + col0 + 8 * j + c], numel - 1)])
                    if tidx < NTOK:
                        if const_expr(cmb):
                            # the previous unit's row written, counted, and its token flagged if it was the
                            # token's last row at that output block
                            self._arrive(Int64(cnt_ptr), flg, tidx, prev_sid, prev_o, numel)
                        else:
                            _bulk_wait_read()  # this thread's copy of the previous unit has read its row
                    _bar_sync(EPI_BAR)
                    if const_expr(self.config.trace):
                        ph_epre = ph_epre + (_clock() - ph_t4)
                    if const_expr(cmb):
                        # (the flags are rewritten only after the next barrier below)
                        if const_expr(self.config.trace):
                            ph_c0 = _clock()
                        self._combine(flg, Int64(y_ptr), out_base, prev_o, warp, lane)
                        if const_expr(self.config.trace):
                            ph_cmb = ph_cmb + (_clock() - ph_c0)
                    for h in cutlass.range_constexpr(2):
                        tot = tot0 if const_expr(h == 0) else tot1
                        for q in cutlass.range_constexpr(NTOK // 16):
                            vw = []
                            for m in cutlass.range_constexpr(4):
                                j = 2 * q + m // 2
                                i = 4 * j + 2 * (m % 2)
                                vw.append(_bf16x2(tot[i] * etw[2 * j], tot[i + 1] * etw[2 * j + 1]))
                            saddr = (stg + (8 * (2 * q + sm_m // 2) + sm_k) * self.stg_row
                                     + (h * WT + rbase + 8 * (sm_m % 2)) * 2)
                            _stsm_x4_trans(saddr, vw[0], vw[1], vw[2], vw[3])
                    _fence_proxy_async()  # generic-proxy writes before the bulk copies read them
                    _bar_sync(EPI_BAR)
                    if tidx < NTOK:
                        if const_expr(pf_w2):
                            bsid = bsid_p
                        else:
                            bsid = mSorted[r0 + tidx]
                        if bsid < numel:
                            _bulk_s2g(out_base + (Int64(bsid) * self.N + cg * 2 * WT) * 2, stg + tidx * self.stg_row,
                                      2 * WT * 2)
                        _bulk_commit()
                        if const_expr(cmb):
                            prev_sid = bsid
                    if const_expr(cmb):
                        prev_o = cg
                if const_expr(self.config.trace):
                    ph_epi = ph_epi + (_clock() - ph_t4)
                n_done = n_done + 1
            if const_expr(sk):
                # the stream-K region (module docstring): this CTA's k range, unit by unit
                nvec = cute.size(tot0) // 4  # 16-byte vectors of one tile's totals a thread
                ws_base = Int64(y_ptr)  # (nctas, 2 slots, 2 * nvec vectors, 256 threads) x 16 B
                # A gpu-scope release (the arrival's atom.acq_rel) waits for the SM's outstanding bulk copies
                # (measured: ~5 us with a full ring in flight). The range's first unit, when
                # cut and followed by more units, stores its part at once but counts it after the loop, when this
                # CTA has no loads in flight; a range's last unit counts in the loop (nothing is in flight then).
                zdef = Int32(0)
                for zj in range(u_lo, u_hi):
                    zu = sk_base + zj
                    zc = zu // self.nt
                    zg = zu - zc * self.nt
                    zr0 = zc * NTOK
                    ze = mExpert[zc]
                    zw0 = zg
                    zw1 = zw0 + self.up_off
                    zrow = []
                    for zjj in cutlass.range_constexpr(NTOK // 8):
                        for zcc in cutlass.range_constexpr(2):
                            zsid = mSorted[zr0 + col0 + 8 * zjj + zcc]
                            zrow.append(cutlass.min(zsid, numel - 1) // self.topk)
                    zka = cutlass.max(kb0 - zj * KB, Int32(0))
                    zkz = cutlass.min(kb1 - zj * KB, Int32(KB))
                    tot0.fill(0.0)
                    tot1.fill(0.0)
                    if const_expr(self.config.trace):
                        if tidx == 0:
                            if n_done == 0:
                                mTrace[bid, 1] = _globaltimer()  # (split: the first unit's start)
                    for zkb in range(zka, zkz):
                        zs0 = mBs[ze, zw0, zkb]
                        zs1 = mBs[ze, zw1, zkb]
                        zsx = []
                        for zq in cutlass.range_constexpr(NTOK // 4):
                            zsx.append(mAs[zrow[zq], zkb])
                        if const_expr(self.config.trace):
                            ph_z0 = _clock()
                        mainloop.consumer_wait(cstate)
                        if const_expr(self.config.trace):
                            ph_z1 = _clock()
                            ph_wait = ph_wait + (ph_z1 - ph_z0)
                        _fence_proxy_async()  # the producer's cp.async rows before the wgmma reads
                        warpgroup.fence()
                        _issue(tiled_mma, tiled_mma0, acc0, tCrW0, tCrX, cstate.index)
                        _issue(tiled_mma, tiled_mma0, acc1, tCrW1, tCrX, cstate.index)
                        warpgroup.wait_group(1)
                        if const_expr(self.config.trace):
                            ph_z2 = _clock()
                        _promote_cols(tot0, acc0, zs0, zsx)
                        warpgroup.wait_group(0)
                        _promote_cols(tot1, acc1, zs1, zsx)
                        if const_expr(self.config.trace):
                            ph_z3 = _clock()
                            ph_mma = ph_mma + (ph_z2 - ph_z1)
                            ph_pro = ph_pro + (ph_z3 - ph_z2)
                        mainloop.consumer_release(cstate)
                        cstate.advance()
                    if const_expr(self.config.trace):
                        ph_z4 = _clock()
                        n_kb = n_kb + (zkz - zka)
                    # the CTAs holding this unit's first and last k blocks
                    zob0 = _owner(zj * KB, kq, kr)
                    zob1 = _owner(zj * KB + (KB - 1), kq, kr)
                    zgo = Int32(1)
                    if zob1 > zob0:
                        if const_expr(self.config.trace):
                            ph_z5 = _clock()
                        # this part's totals to its slot (0: the range's first unit, 1: its last)
                        zslot = cutlass.select_(kb0 >= zj * KB, Int32(0), Int32(1))
                        zpb = ws_base + Int64(((bid * 2 + zslot) * (2 * nvec)) * 256 + tidx) * 16
                        for zv in cutlass.range_constexpr(nvec):
                            _stg_v4f(zpb + zv * 4096, [tot0[4 * zv], tot0[4 * zv + 1], tot0[4 * zv + 2],
                                                       tot0[4 * zv + 3]])
                            _stg_v4f(zpb + (nvec + zv) * 4096, [tot1[4 * zv], tot1[4 * zv + 1], tot1[4 * zv + 2],
                                                                tot1[4 * zv + 3]])
                        zdf = cutlass.select_(zj == u_lo, Int32(1), Int32(0)) * cutlass.select_(
                            u_hi - u_lo > 1, Int32(1), Int32(0))
                        if zdf != 0:
                            zdef = Int32(1)  # counted after the loop
                            zgo = Int32(0)
                        else:
                            _bar_sync(EPI_BAR)  # every consumer's stores (and flag reads) before thread 0's
                            if tidx == 0:
                                zcaddr = Int64(cnt_ptr) + Int64(zu) * 4
                                zold = _atom_add_acq_rel(zcaddr, Int32(1))
                                zlv = Int32(0)
                                if zold == zob1 - zob0:
                                    zlv = Int32(1)
                                    _st_relaxed_gpu(zcaddr, Int32(0))  # every part has counted
                                _sts_i32(flg, zlv)
                            _bar_sync(EPI_BAR)
                            zgo = _lds_i32(flg)
                            if zgo != 0:
                                # the last part: the unit's totals = the parts summed in k order, from L2
                                for zob in range(zob0, zob1 + 1):
                                    # its slot: 0 when its range starts at or after this unit's first block
                                    zobs = cutlass.select_(zob * kq + cutlass.min(zob, kr) >= zj * KB, Int32(0),
                                                           Int32(1))
                                    zqb = ws_base + Int64(((zob * 2 + zobs) * (2 * nvec)) * 256 + tidx) * 16
                                    zfirst = zob == zob0
                                    for zv in cutlass.range_constexpr(nvec):
                                        zf0 = _ldg_cg_v4f(zqb + zv * 4096)
                                        zf1 = _ldg_cg_v4f(zqb + (nvec + zv) * 4096)
                                        for ze4 in cutlass.range_constexpr(4):
                                            zi = 4 * zv + ze4
                                            tot0[zi] = cutlass.select_(zfirst, zf0[ze4], tot0[zi] + zf0[ze4])
                                            tot1[zi] = cutlass.select_(zfirst, zf1[ze4], tot1[zi] + zf1[ze4])
                        if const_expr(self.config.trace):
                            ph_spl = ph_spl + (_clock() - ph_z5)
                            n_spl = n_spl + 1
                    if zgo != 0:
                        self._epi13(tot0, tot1, stg, out_base, mOutS, mSorted, zr0, zg, numel, tidx, sm_m, sm_k,
                                    rbase)
                    if const_expr(self.config.trace):
                        ph_epi = ph_epi + (_clock() - ph_z4)
                    n_done = n_done + 1
                if zdef != 0:
                    # the range's first unit's part, counted now (its stores were made at once)
                    if const_expr(self.config.trace):
                        ph_y0 = _clock()
                    yu = sk_base + u_lo
                    yc = yu // self.nt
                    yg = yu - yc * self.nt
                    yob0 = _owner(u_lo * KB, kq, kr)
                    yob1 = _owner(u_lo * KB + (KB - 1), kq, kr)
                    _bar_sync(EPI_BAR)  # the loop's last flag reads before thread 0 rewrites the flag
                    if tidx == 0:
                        ycaddr = Int64(cnt_ptr) + Int64(yu) * 4
                        yold = _atom_add_acq_rel(ycaddr, Int32(1))
                        ylv = Int32(0)
                        if yold == yob1 - yob0:
                            ylv = Int32(1)
                            _st_relaxed_gpu(ycaddr, Int32(0))
                        _sts_i32(flg, ylv)
                    _bar_sync(EPI_BAR)
                    ygo = _lds_i32(flg)
                    if ygo != 0:
                        for yob in range(yob0, yob1 + 1):
                            yobs = cutlass.select_(yob * kq + cutlass.min(yob, kr) >= u_lo * KB, Int32(0), Int32(1))
                            yqb = ws_base + Int64(((yob * 2 + yobs) * (2 * nvec)) * 256 + tidx) * 16
                            yfirst = yob == yob0
                            for yv in cutlass.range_constexpr(nvec):
                                yf0 = _ldg_cg_v4f(yqb + yv * 4096)
                                yf1 = _ldg_cg_v4f(yqb + (nvec + yv) * 4096)
                                for ye4 in cutlass.range_constexpr(4):
                                    yi = 4 * yv + ye4
                                    tot0[yi] = cutlass.select_(yfirst, yf0[ye4], tot0[yi] + yf0[ye4])
                                    tot1[yi] = cutlass.select_(yfirst, yf1[ye4], tot1[yi] + yf1[ye4])
                        self._epi13(tot0, tot1, stg, out_base, mOutS, mSorted, yc * NTOK, yg, numel, tidx, sm_m,
                                    sm_k, rbase)
                    if const_expr(self.config.trace):
                        ph_spl = ph_spl + (_clock() - ph_y0)
            if const_expr(cmb):
                # the last unit's rows (a CTA without units: no rows, no flags)
                if tidx < NTOK:
                    self._arrive(Int64(cnt_ptr), flg, tidx, prev_sid, prev_o, numel)
                _bar_sync(EPI_BAR)
                if const_expr(self.config.trace):
                    ph_c0 = _clock()
                self._combine(flg, Int64(y_ptr), out_base, prev_o, warp, lane)
                if const_expr(self.config.trace):
                    ph_cmb = ph_cmb + (_clock() - ph_c0)
            if const_expr(not w13):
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
                    if const_expr(cmb):
                        mTrace[bid, 15] = Int64(ph_cmb)
                    if const_expr(not w13):
                        mTrace[bid, 16] = Int64(ph_epre)
                    if const_expr(sk):
                        mTrace[bid, 5] = Int64(n_kb)
                        mTrace[bid, 15] = Int64(ph_spl)
                        mTrace[bid, 16] = Int64(n_spl)

    @cute.jit
    def _epi13(self, tot0, tot1, stg, out_base, mOutS, mSorted, r0, cg, numel, tidx, sm_m, sm_k, rbase):
        """The w13 epilogue of the kernel's unit loop (the same steps, kept inline there), for the stream-K
        region's units: SiLU-mul into token rows of shared memory, then each (token, group) row's UE8M0 scale,
        FP8 quant and stores into A2's sorted rows."""
        et = tidx // self.tp
        ep = tidx - et * self.tp
        esid = mSorted[r0 + et]
        _bar_sync(EPI_BAR)  # the previous unit's quant reads of the staging rows are done
        for q in cutlass.range_constexpr(self.ntok // 16):
            yw = []
            for m in cutlass.range_constexpr(4):
                i = 4 * (2 * q + m // 2) + 2 * (m % 2)
                yw.append(_silu_mul2(tot0[i], tot0[i + 1], tot1[i], tot1[i + 1]))
            saddr = stg + (8 * (2 * q + sm_m // 2) + sm_k) * self.stg_row + (rbase + 8 * (sm_m % 2)) * 2
            _stsm_x4_trans(saddr, yw[0], yw[1], yw[2], yw[3])
        _bar_sync(EPI_BAR)
        ebase = stg + et * self.stg_row + ep * (self.ept * 2)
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
            gaddr = out_base + Int64(r0 + et) * (self.N // 2) + cg * WT + ep * self.ept
            if const_expr(self.ept == 8):
                _stg_v2(gaddr, eq)
            else:
                for c in cutlass.range_constexpr(self.ept // 16):
                    _stg_v4(gaddr + 16 * c, eq[4 * c:4 * c + 4])
            if ep == 0:
                mOutS[r0 + et, cg] = es

    @cute.jit
    def _arrive(self, cnt_base, flg, tidx, sid, o, numel):
        """Thread ``tidx`` (< NTOK): once its bulk copy of the previous unit's C3 row ``sid`` (output block
        ``o``) has written global memory, count the row at (token, o) (acq_rel, GPU scope). The token's last
        row (the count reaching topk) resets the counter for the next call and flags the token for this CTA's
        combine; the flag (the token, or -1) goes to shared row ``tidx``."""
        fv = Int32(-1)
        _bulk_wait_all()
        if sid < numel:
            _fence_proxy_async_global()  # the bulk (async-proxy) write before the release below
            tok = sid // self.topk
            caddr = cnt_base + Int64(tok * self.nt + o) * 4
            old = _atom_add_acq_rel(caddr, Int32(1))
            if old == self.topk - 1:
                fv = tok
                _st_relaxed_gpu(caddr, Int32(0))  # nothing else touches it in this call
        _sts_i32(flg + tidx * 4, fv)

    @cute.jit
    def _combine(self, flg, y_base, c3_base, o, warp, lane):
        """Warp ``warp`` takes the flagged tokens of chunk rows warp + 8 i: ``Y[t, o*256:(o+1)*256] = sum_k
        C3[t*topk + k, ...]``, lane l the 8 columns 8 l."""
        for i in cutlass.range_constexpr(self.ntok // 8):
            ft = _lds_i32(flg + (warp + 8 * i) * 4)
            if ft >= 0:
                self._combine_row(ft, y_base, c3_base, o * (2 * WT) + lane * 8)

    @cute.jit
    def _combine_row(self, t, y_base, c3_base, col):
        """Stock ``moe_sum``'s arithmetic: the topk rows in slot order into fp32 from 0, one RNE bf16 rounding.
        ``ld.global.cg``: the rows other CTAs wrote in this kernel, from L2 (the acquire above ordered them)."""
        rb = c3_base + (Int64(t * self.topk) * self.N + Int64(col)) * 2
        ws = []
        for k in cutlass.range_constexpr(self.topk):
            ws.append(_ldg_cg_v4(rb + k * (self.N * 2)))
        acc = []
        for j in cutlass.range_constexpr(8):
            acc.append(Float32(0.0))
        for k in cutlass.range_constexpr(self.topk):
            for j in cutlass.range_constexpr(4):
                acc[2 * j] = acc[2 * j] + _bf16_lo(ws[k][j])
                acc[2 * j + 1] = acc[2 * j + 1] + _bf16_hi(ws[k][j])
        yw = []
        for j in cutlass.range_constexpr(4):
            yw.append(_bf16x2(acc[2 * j], acc[2 * j + 1]))
        _stg_v4(y_base + (Int64(t) * self.N + Int64(col)) * 2, yw)
