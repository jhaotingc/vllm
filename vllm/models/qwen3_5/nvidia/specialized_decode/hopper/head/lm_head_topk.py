# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused lm_head GEMM and exact top-k for SM90 decode.

`keys[M, 32] = top_k(round_bf16(x[M, K] @ w[V, K]^T))` per row, without
writing the `[M, V]` logits. `w` is the bf16 lm_head, read once per row
tile; `x` the bf16 final hidden states.

Two launches, PDL-chained:

1. `Sm90LmHeadTopK` (grid `(G, ceil(M / block_t))`): CTA `g` owns the
   contiguous vocab tiles `[g * NT // G, (g + 1) * NT // G)` of
   `64 * row_wgs` rows each. A TMA warp streams `[tile, 64]` slices of
   `w` and `[block_t, 64]` slices of `x` through an mbarrier ring; the
   MMA warpgroups run swap-AB wgmma (vocab rows are the wgmma M, tokens the N)
   with fp32 accumulation over the whole K. The weight stages of the prologue
   are issued before the PDL wait: the weights never depend on the previous
   kernel. After each vocab tile the accumulator is rounded to bf16 (as the
   stock `F.linear` output is) into shared memory, and each warp folds its
   rows' values into a running top-`k` list held one key per lane.
2. `Sm90TopKMerge` (grid `M`): merges the `G` partial lists of a row
   into the row's exact top-`k`, sorted (bitonic merges of 32-key lists).

The fold of a row's tile into its list, cheapest test first:

- prefilter: one fp32 max per lane and a warp vote; the tile is skipped when
  no value reaches the list's admission threshold;
- per 32 values (one per lane), a ballot of the keys above the threshold;
- a few winners are inserted one at a time; many are sorted (bitonic, across
  the warp) and merged into the list in one step.

The admission threshold of a row is the larger of its list's `k`-th key and
the best `k`-th value any CTA of the row has published (`mThr`, atomic
max). That value is a lower bound on the row's `k`-th value (the publishing
CTA holds `k` values at or above it), so nothing of the top-k is skipped.

A key orders logits as `(bf16 value descending, vocab index ascending)`,
the order of the stock Triton top-k (exactly `k` kept, ties to the lowest
index) and of `greedy_argmax` (ties to the first index). NaN orders as
`-inf`; `-0.0` as `+0.0`.

- In a CTA (32 bits): `ord16(value) << 16 | (0xFFFF - local index)`.
- In the output (64 bits): `ord16(value) << 32 | (0xFFFFFFFF - vocab index)`.

`ord16` maps the bf16 bit pattern to a signed integer with the value's
order. A row's list keeps exact entries in lanes `[0, k)` only (`k <= 32`
per row); later lanes of the output are `EMPTY`.

Per row, up to `MAX_STOP` vocab ids can be excluded (`-1` pads): the
`min_tokens` stop-token mask of the stock sampler, which sets those logits
to `-inf` before top-k.
"""

import dataclasses
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cuda.bindings.driver import CUstream
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from .encode import BASE_OFFSET, CHUNK_BYTES, ESC_OFFSET, MAX_ESC, ROW_BYTES

WG_ROWS = 64  # vocab rows per MMA warpgroup (wgmma M)
BLOCK_K = 64  # K per pipeline stage (one 128-byte swizzle row of bf16)
LIST = 32  # entries per list: one per lane
MAX_STOP = 8  # excluded vocab ids per row
STAGE_PAD = (
    8  # bf16 pad per staged logits row (keeps both access patterns conflict-free)
)
SMEM_BYTES = 227 * 1024
TRACE_SLOTS = 64  # per CTA: a header and up to 63 tiles
THR_STRIDE = 32  # int32 per row of the shared threshold: one 128-byte line each

INT32_MIN = -(2**31)
EMPTY = -(2**63)  # an empty 64-bit key
ORD_NEG_INF = -32641  # ord16 of bf16 -inf (0xFF80)
ORD_NONE = -32768  # below every value: "no threshold yet"


@dataclass(frozen=True)
class HeadConfig:
    """One compiled variant of the fused head.

    block_t: rows (tokens) per CTA, the wgmma N; a multiple of 8, <= 128.
    row_wgs: MMA warpgroups per CTA; a vocab tile is 64 * row_wgs rows.
    num_ctas: vocab partitions per row tile (grid x).
    stages: depth of the TMA ring (0: as many as fit).
    batch_min: winners of one 32-value fold from which they are sorted and
        merged as a batch rather than inserted one by one.
    share_thr: CTAs of a row publish and read the row's best k-th value.
    prefilter: skip a row's tile when no value reaches its threshold.
    acc_fence: pin the accumulator registers on both sides of the wgmma
        chain, so no read or write of them is scheduled across
        `wgmma.fence` / `wgmma.wait_group` (CUTLASS's
        `warpgroup_fence_operand`).
    encoded: the weight is the 12-bit lossless encoding of `encode.py`,
        decoded into the wgmma A registers (A from registers, not shared
        memory); the logits are the same bits as with the bf16 weight.
    dump: also write the bf16 logits (debug and tests only).
    trace: record per-tile clock stamps of row tile 0 (profiling only).
    interleave: the partial lists come from a head whose CTA g owns the
        vocab tiles g, g + G, g + 2 G, ... (the planes head), not a
        contiguous range: the merge maps local index i of partition p to
        vocab id ((i // block_v) G + p) block_v + i % block_v. Merge only;
        this head itself refuses it.
    """

    block_t: int = 8
    row_wgs: int = 2
    num_ctas: int = 132
    stages: int = 0
    use_pdl: bool = True
    batch_min: int = 4
    share_thr: bool = True
    prefilter: bool = True
    acc_fence: bool = True
    encoded: bool = False
    dump: bool = False
    trace: bool = False
    interleave: bool = False

    @property
    def block_v(self) -> int:
        return WG_ROWS * self.row_wgs

    def stage_bytes(self) -> int:
        if self.encoded:
            return self.row_wgs * CHUNK_BYTES + self.block_t * BLOCK_K * 2
        return (self.block_v + self.block_t) * BLOCK_K * 2

    def fixed_bytes(self) -> int:
        staging = self.block_t * (self.block_v + STAGE_PAD) * 2
        return staging + 4096  # barriers, alignment

    def num_stages(self, k_tiles: int) -> int:
        if self.stages:
            return self.stages
        fit = (SMEM_BYTES - self.fixed_bytes()) // self.stage_bytes()
        return max(2, min(16, fit, k_tiles))

    def validate(self, vocab: int, hidden: int) -> None:
        assert self.row_wgs in (1, 2), self
        assert self.block_t % 8 == 0 and 8 <= self.block_t <= 128, self
        assert hidden % BLOCK_K == 0, hidden
        assert self.block_t % (4 * self.row_wgs) == 0, self
        assert 1 <= self.batch_min <= 33, self
        k_tiles = hidden // BLOCK_K
        stages = self.num_stages(k_tiles)
        assert 2 <= stages <= k_tiles, (self, stages)
        assert not self.encoded or k_tiles % 2 == 0, (self, k_tiles)
        assert stages * self.stage_bytes() + self.fixed_bytes() <= SMEM_BYTES, self
        num_tiles = -(-vocab // self.block_v)
        assert not self.encoded or vocab % self.block_v == 0, (self, vocab)
        # Local indices of one CTA fit 16 bits.
        assert -(-num_tiles // self.num_ctas) * self.block_v <= 0xFFFF, self


def num_vocab_tiles(config: HeadConfig, vocab: int) -> int:
    return -(-vocab // config.block_v)


# --------------------------------------------------------------- warp helpers


def _select(cond, a, b):
    return type(a)(cutlass.select_(cond, a, b))


def _imax(a, b):
    return _select(a > b, a, b)


@dsl_user_op
def _pin_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    """A register copy the compiler may not move across other side effects."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


def _asm(result, operands, text, constraints, effects, loc, ip):
    return llvm.inline_asm(
        result,
        operands,
        text,
        constraints,
        has_side_effects=effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _ir(values, loc, ip):
    return [v.ir_value(loc=loc, ip=ip) for v in values]


@dsl_user_op
def _prmt(a: Int32, selector: Int32, *, loc=None, ip=None) -> Int32:
    """`prmt.b32 a, 0, selector`: bytes of `a`, a selector nibble with bit 3
    set replicating the picked byte's top bit."""
    ops = _ir([Int32(a), Int32(0), Int32(selector)], loc, ip)
    text = "prmt.b32 $0, $1, $2, $3;"
    return Int32(_asm(T.i32(), ops, text, "=r,r,r,r", False, loc, ip))


@dsl_user_op
def _lds_u32(address: Int32, *, loc=None, ip=None) -> Int32:
    ops = _ir([Int32(address)], loc, ip)
    return Int32(_asm(T.i32(), ops, "ld.shared.u32 $0, [$1];", "=r,r", True, loc, ip))


@dsl_user_op
def _lds_u8(address: Int32, *, loc=None, ip=None) -> Int32:
    ops = _ir([Int32(address)], loc, ip)
    return Int32(_asm(T.i32(), ops, "ld.shared.u8 $0, [$1];", "=r,r", True, loc, ip))


@dsl_user_op
def _lds_v2(address: Int32, *, loc=None, ip=None):
    """Two 32-bit words at an 8-byte aligned shared address."""
    result = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        _ir([Int32(address)], loc, ip),
        "ld.shared.v2.u32 {$0, $1}, [$2];",
        "=r,=r,r",
        True,
        loc,
        ip,
    )
    return [
        Int32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(2)
    ]


@dsl_user_op
def _bulk_g2s(dst: Int32, src: Int64, bar: Int32, size: Int32, *, loc=None, ip=None):
    """One bulk copy global -> shared that completes `size` bytes on `bar`;
    the source is streamed once, so it is marked evict-first in L2."""
    _asm(
        None,
        _ir([Int32(dst), Int64(src), Int32(bar), Int32(size)], loc, ip),
        "{ .reg .b64 p; createpolicy.fractional.L2::evict_first.b64 p, 1.0; "
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        ".L2::cache_hint [$0], [$1], $3, [$2], p; }",
        "r,l,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@cute.jit
def _fence_acc(acc: cute.Tensor):
    for i in cutlass.range_constexpr(cute.size(acc)):
        acc[i] = _pin_f32(acc[i])


@cute.jit
def _lowest_lane(mask: Uint32) -> Int32:
    return Int32(cute.arch.popc((mask & (Uint32(0) - mask)) - Uint32(1)))


@cute.jit
def _ord16(word: Int32, high: cutlass.Constexpr[int]) -> Int32:
    """ord16 of one bf16 half of a 32-bit shared-memory word."""
    if const_expr(high):  # noqa: SIM108
        s = word >> Int32(16)
    else:
        s = (word << Int32(16)) >> Int32(16)
    o = s ^ ((s >> Int32(15)) & Int32(0x7FFF))
    o = _select(o == Int32(-1), Int32(0), o)  # -0.0 orders as +0.0
    return _select((s & Int32(0x7FFF)) > Int32(0x7F80), Int32(ORD_NEG_INF), o)


@cute.jit
def _ord16_value(o: Int32) -> Float32:
    """The fp32 value of the bf16 whose ord16 is `o` (inverse of `_ord16`)."""
    s = _select(o >= Int32(0), o, o ^ Int32(0x7FFF))
    return (s << Int32(16)).bitcast(Float32)


@cute.jit
def _sort32_desc(c, lane: Int32):
    """Sort 32 keys (one per lane) descending across the warp (bitonic)."""
    for kk in cutlass.range_constexpr(1, 6):
        for jj in cutlass.range_constexpr(kk):
            sh = kk - 1 - jj
            o = cute.arch.shuffle_sync_bfly(c, offset=1 << sh)
            # In a stage of block size 2^kk the odd blocks run ascending; the
            # lower lane of a pair keeps the larger key in a descending block.
            flip = ((lane >> Int32(kk)) ^ (lane >> Int32(sh))) & Int32(1)
            gt = _select(c > o, Int32(0), Int32(1))
            c = _select(flip == gt, c, o)
    return c


@cute.jit
def _merge32_desc(a, b, lane: Int32):
    """Top 32 of two descending 32-key lists, descending (bitonic merge)."""
    br = cute.arch.shuffle_sync(b, Int32(31) - lane)
    c = _imax(a, br)
    for jj in cutlass.range_constexpr(5):
        o = cute.arch.shuffle_sync_bfly(c, offset=16 >> jj)
        upper = (lane >> Int32(4 - jj)) & Int32(1)
        gt = _select(c > o, Int32(0), Int32(1))
        c = _select(upper == gt, c, o)
    return c


@cute.jit
def _fold(
    my: Int32,
    thr: Int32,
    gthr: Int32,
    key: Int32,
    k: Int32,
    stop: Int32,
    has_stop: Int32,
    gbase: Int32,
    lane: Int32,
    batch_min: cutlass.Constexpr[int],
):
    """Fold one key per lane into the warp's descending list `my`.

    `thr`: the admission key (max of the list's k-th key and `gthr`).
    A key whose vocab id is a lane's `stop` is skipped. Returns
    `(my, thr, events)`; events: 0x10000 for a batch, else insertions."""
    mask = Uint32(cute.arch.vote_ballot_sync(key > thr))
    n = Int32(cute.arch.popc(mask))
    ev = Int32(0)
    if n >= Int32(batch_min):
        cand = _select(key > thr, key, Int32(INT32_MIN))
        if has_stop != Int32(0):
            vid = gbase + (Int32(0xFFFF) - (cand & Int32(0xFFFF)))
            hit = Int32(0)
            for s in cutlass.range_constexpr(MAX_STOP):
                sid = cute.arch.shuffle_sync(stop, Int32(s))
                hit = hit | _select(vid == sid, Int32(1), Int32(0))
            cand = _select(hit != Int32(0), Int32(INT32_MIN), cand)
        cand = _sort32_desc(cand, lane)
        my = _merge32_desc(my, cand, lane)
        thr = _imax(cute.arch.shuffle_sync(my, k - Int32(1)), gthr)
        ev = Int32(0x10000)
    else:
        for _ in range(n):
            src = _lowest_lane(mask)
            mask = mask & (mask - Uint32(1))
            ck = cute.arch.shuffle_sync(key, src)
            if ck > thr:
                skip = Int32(0)
                if has_stop != Int32(0):
                    vocab_id = gbase + (Int32(0xFFFF) - (ck & Int32(0xFFFF)))
                    hit = Uint32(cute.arch.vote_ballot_sync(stop == vocab_id))
                    skip = _select(hit != Uint32(0), Int32(1), Int32(0))
                if skip == Int32(0):
                    pos = Int32(
                        cute.arch.popc(Uint32(cute.arch.vote_ballot_sync(my > ck)))
                    )
                    up = cute.arch.shuffle_sync_up(my, offset=1, mask_and_clamp=0)
                    my = _select(lane > pos, up, _select(lane == pos, ck, my))
                    thr = _imax(cute.arch.shuffle_sync(my, k - Int32(1)), gthr)
                    ev = ev + Int32(1)
    return my, thr, ev


# ------------------------------------------------------------ fused head GEMM


class Sm90LmHeadTopK:
    """Per row tile and vocab partition: the top-k list of round_bf16(x @ w^T)."""

    def __init__(self, config: HeadConfig, vocab: int, hidden: int) -> None:
        config.validate(vocab, hidden)
        self.config = config
        self.vocab = vocab
        self.hidden = hidden
        self.block_v = config.block_v
        self.block_t = config.block_t
        self.k_tiles = hidden // BLOCK_K
        self.stages = config.num_stages(self.k_tiles)
        self.num_tiles = num_vocab_tiles(config, vocab)
        self.num_ctas = config.num_ctas
        self.num_mma_threads = 128 * config.row_wgs
        self.num_mma_warps = 4 * config.row_wgs
        self.producer_warp = self.num_mma_warps  # after the aligned MMA warpgroups
        self.threads = self.num_mma_threads + 32
        self.rows_per_warp = self.block_t // self.num_mma_warps
        self.stage_row = self.block_v + STAGE_PAD
        self.num_groups = vocab // WG_ROWS  # 64-row chunks per stage (encoded)
        assert not config.interleave, config  # contiguous slices (the merge's flag)

    @cute.jit
    def __call__(
        self,
        mW: cute.Tensor,  # (V, K) bf16, K-major
        mX: cute.Tensor,  # (M, K) bf16, K-major
        mK: cute.Tensor,  # (M,) int32: k per row, 1..32
        mStop: cute.Tensor,  # (M, MAX_STOP) int32: excluded vocab ids, -1 pads
        mPart: cute.Tensor,  # (M, G, 32) int32: per-CTA lists
        mThr: cute.Tensor,  # (M, THR_STRIDE) int32: [:, 0] best published k-th ord16
        mDump: cute.Tensor,  # (M, V) bf16 when config.dump, else unused
        mTrace: cute.Tensor,  # (G, TRACE_SLOTS, 4) int64 when config.trace
        stream: CUstream,
    ):
        bV, bT, bK, S = self.block_v, self.block_t, BLOCK_K, self.stages
        encoded = self.config.encoded
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.K,
            cutlass.Float32,
            (self.config.row_wgs, 1, 1),
            (WG_ROWS, bT),
            warpgroup.OperandSource.RMEM if encoded else warpgroup.OperandSource.SMEM,
        )
        w_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR, (bV, bT, bK), BFloat16, S
        )
        x_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR, (bV, bT, bK), BFloat16, S
        )
        tma_x, mX_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mX,
            cute.slice_(x_layout, (None, None, 0)),
            (bT, bK),
        )
        # Encoded: mW is the flat chunk bytes, copied with plain bulk copies
        # (tma_w is a placeholder); shared memory holds the chunks.
        tma_w, mW_tma = tma_x, mW
        w_type, w_count = cutlass.Uint8, S * self.config.row_wgs * CHUNK_BYTES
        if const_expr(not encoded):
            tma_w, mW_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                mW,
                cute.slice_(w_layout, (None, None, 0)),
                (bV, bK),
            )
            w_type, w_count = BFloat16, cute.cosize(w_layout)

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, S * 2]
            sW: cute.struct.Align[cute.struct.MemRange[w_type, w_count], 1024]
            sX: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(x_layout)], 1024
            ]
            sStage: cute.struct.Align[
                cute.struct.MemRange[BFloat16, bT * self.stage_row], 128
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            tma_w,
            mW_tma,
            tma_x,
            mX_tma,
            mK,
            mStop,
            mPart,
            mThr,
            mDump,
            mTrace,
            tiled_mma,
            w_layout,
            x_layout,
        ).launch(
            grid=[self.num_ctas, cute.ceil_div(mX.shape[0], bT), 1],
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
        mK: cute.Tensor,
        mStop: cute.Tensor,
        mPart: cute.Tensor,
        mThr: cute.Tensor,
        mDump: cute.Tensor,
        mTrace: cute.Tensor,
        tiled_mma: cute.TiledMma,
        w_layout: cute.ComposedLayout,
        x_layout: cute.ComposedLayout,
    ):
        bV, bT, bK, S = self.block_v, self.block_t, BLOCK_K, self.stages
        KT = self.k_tiles
        G = self.num_ctas
        NT = self.num_tiles
        cfg = self.config
        tidx, _, _ = cute.arch.thread_idx()
        bid_g, bid_t, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        x_bytes = cute.size_in_bytes(BFloat16, cute.slice_(x_layout, (None, None, 0)))
        w_bytes = cfg.row_wgs * CHUNK_BYTES
        if const_expr(not cfg.encoded):
            w_bytes = cute.size_in_bytes(
                BFloat16, cute.slice_(w_layout, (None, None, 0))
            )
        tx_bytes = w_bytes + x_bytes
        mainloop = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=S,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.num_mma_warps
            ),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sX = storage.sX.get_tensor(x_layout.outer, swizzle=x_layout.inner)
        gX = cute.local_tile(mX, (bT, bK), (bid_t, None))  # (bT, bK, KT)
        # Encoded: shared address of the chunk ring, bytes per ring slot.
        sE = Int32(storage.sW.data_ptr().toint())
        slot_bytes = cfg.row_wgs * CHUNK_BYTES
        if const_expr(not cfg.encoded):
            sW = storage.sW.get_tensor(w_layout.outer, swizzle=w_layout.inner)
            gW = cute.local_tile(mW, (bV, bK), (None, None))  # (bV, bK, NT, KT)
            tWsW, tWgW = cpasync.tma_partition(
                tma_w,
                0,
                cute.make_layout(1),
                cute.group_modes(sW, 0, 2),
                cute.group_modes(gW, 0, 2),
            )
        tXsX, tXgX = cpasync.tma_partition(
            tma_x,
            0,
            cute.make_layout(1),
            cute.group_modes(sX, 0, 2),
            cute.group_modes(gX, 0, 2),
        )
        t0 = bid_g * NT // G
        t1 = (bid_g + 1) * NT // G
        total = (t1 - t0) * KT
        pipeline_init_wait(cluster_shape_mn=(1, 1))

        if warp_idx == self.producer_warp:
            if const_expr(not cfg.encoded):
                cpasync.prefetch_descriptor(tma_w)
            cpasync.prefetch_descriptor(tma_x)
            w_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, S
            )
            # The first S stages lie in tile t0 (S <= KT). Weights do not
            # depend on the previous kernel: start the ring before the PDL wait.
            for i in cutlass.range_constexpr(S):
                mainloop.producer_acquire(w_state)
                if const_expr(cfg.encoded):
                    self._load_chunks(
                        mW,
                        sE + w_state.index * slot_bytes,
                        mainloop.producer_get_barrier(w_state),
                        t0,
                        i,
                    )
                else:
                    cute.copy(
                        tma_w,
                        tWgW[(None, t0, i)],
                        tWsW[(None, w_state.index)],
                        tma_bar_ptr=mainloop.producer_get_barrier(w_state),
                    )
                w_state.advance()
            cute.arch.griddepcontrol_wait()
            x_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, S
            )
            for i in cutlass.range_constexpr(S):
                cute.copy(
                    tma_x,
                    tXgX[(None, i)],
                    tXsX[(None, x_state.index)],
                    tma_bar_ptr=mainloop.producer_get_barrier(x_state),
                )
                x_state.advance()
            for s in range(S, total):
                tile = t0 + s // KT
                kt = s % KT
                mainloop.producer_acquire(w_state)
                bar = mainloop.producer_get_barrier(w_state)
                if const_expr(cfg.encoded):
                    self._load_chunks(
                        mW, sE + w_state.index * slot_bytes, bar, tile, kt
                    )
                else:
                    cute.copy(
                        tma_w,
                        tWgW[(None, tile, kt)],
                        tWsW[(None, w_state.index)],
                        tma_bar_ptr=bar,
                    )
                cute.copy(
                    tma_x,
                    tXgX[(None, kt)],
                    tXsX[(None, w_state.index)],
                    tma_bar_ptr=bar,
                )
                mainloop.producer_commit(w_state)
                w_state.advance()
            cute.arch.griddepcontrol_launch_dependents()
            mainloop.producer_tail(w_state)

        if warp_idx < self.producer_warp:
            # Row metadata may come from the previous kernel.
            cute.arch.griddepcontrol_wait()
            # The row count from a plain tensor (mX is the TMA coordinate tensor).
            num_rows = mK.shape[0]
            NW = self.num_mma_warps
            RPW = self.rows_per_warp
            tracing = Int32(0)
            if const_expr(cfg.trace):  # noqa: SIM102
                if bid_t == 0 and warp_idx == 0 and lane == 0:
                    tracing = Int32(1)
                    mTrace[bid_g, 0, 0] = cute.arch.globaltimer()
                    mTrace[bid_g, 0, 1] = cute.arch.clock64()
            lists = cute.make_rmem_tensor((RPW,), Int32)
            thrs = cute.make_rmem_tensor((RPW,), Int32)
            gths = cute.make_rmem_tensor((RPW,), Int32)
            glds = cute.make_rmem_tensor((RPW,), Int32)
            pubs = cute.make_rmem_tensor((RPW,), Int32)
            ks = cute.make_rmem_tensor((RPW,), Int32)
            stops = cute.make_rmem_tensor((RPW,), Int32)
            hss = cute.make_rmem_tensor((RPW,), Int32)
            v_lo = t0 * bV
            v_hi = t1 * bV
            for r in cutlass.range_constexpr(RPW):
                row = bid_t * bT + warp_idx + NW * r
                lists[r] = Int32(INT32_MIN)
                thrs[r] = Int32(INT32_MIN)
                gths[r] = Int32(INT32_MIN)
                glds[r] = Int32(INT32_MIN)
                pubs[r] = Int32(ORD_NONE)
                ks[r] = Int32(1)
                stops[r] = Int32(-1)
                if row < num_rows:
                    ks[r] = mK[row]
                    if lane < MAX_STOP:
                        stops[r] = mStop[row, lane]
                st = stops[r]
                inside = _select((st >= v_lo) & (st < v_hi), Int32(1), Int32(0))
                hss[r] = _select(
                    Uint32(cute.arch.vote_ballot_sync(inside != Int32(0))) != Uint32(0),
                    Int32(1),
                    Int32(0),
                )

            thr_mma = tiled_mma.get_slice(tidx)
            tCrX = tiled_mma.make_fragment_B(thr_mma.partition_B(sX))
            tCcAcc = thr_mma.partition_C(cute.make_identity_tensor((bV, bT)))
            acc = cute.make_rmem_tensor(tCcAcc.shape, cutlass.Float32)
            if const_expr(cfg.encoded):
                # Two register sets of one stage's A fragments: one is decoded
                # while the wgmmas of the other run.
                tAc = thr_mma.partition_A(cute.make_identity_tensor((bV, bK)))
                buf0 = cute.make_rmem_tensor(tAc.shape, BFloat16)
                buf1 = cute.make_rmem_tensor(tAc.shape, BFloat16)
                num_kb = cute.size(tAc, mode=[2])
                # This thread's chunk rows r0 and r0 + 8, and lane group.
                r0 = (tidx % 128) // 32 * 16 + lane // 4
                tq = lane % 4
                my_chunk = sE + (tidx // 128) * CHUNK_BYTES
            else:
                tCrW = tiled_mma.make_fragment_A(thr_mma.partition_A(sW))
                num_kb = cute.size(tCrW, mode=[2])
            # The bf16 logits of one tile, token-major: (vocab, token) view for
            # the MMA fragment, 32-bit (token, word) view for the selection.
            sStage = cute.make_tensor(
                storage.sStage.data_ptr(),
                cute.make_layout((bV, bT), stride=(1, self.stage_row)),
            )
            tCsS = thr_mma.partition_C(sStage)
            sWords = cute.make_tensor(
                cute.recast_ptr(storage.sStage.data_ptr(), None, Int32),
                cute.make_layout(
                    (bT, self.stage_row // 2), stride=(self.stage_row // 2, 1)
                ),
            )
            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
            gbase = t0 * bV

            read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, S
            )
            release_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, S
            )
            for tile in range(t0, t1):
                slot = tile - t0 + 1
                if const_expr(cfg.trace):  # noqa: SIM102
                    if tracing != Int32(0) and slot < TRACE_SLOTS:
                        mTrace[bid_g, slot, 0] = cute.arch.clock64()
                if const_expr(cfg.share_thr):
                    # Read early; the mainloop hides the latency.
                    for r in cutlass.range_constexpr(RPW):
                        row = bid_t * bT + warp_idx + NW * r
                        if row < num_rows:
                            glds[r] = cute.arch.load(
                                mThr.iterator + row * THR_STRIDE,
                                Int32,
                                sem="relaxed",
                                scope="gpu",
                            )
                acc.fill(0.0)
                if const_expr(cfg.acc_fence):
                    _fence_acc(acc)
                if const_expr(cfg.encoded):
                    # Stage 0 into buf0, then pairs (buf1, buf0), then the
                    # last stage into buf1 (KT is even). Stage s + 1 is
                    # decoded while the wgmmas of stage s run.
                    mainloop.consumer_wait(read_state)
                    self._decode(my_chunk + read_state.index * slot_bytes, buf0, r0, tq)
                    warpgroup.fence()
                    for kb in cutlass.range_constexpr(num_kb):
                        cute.gemm(
                            tiled_mma,
                            acc,
                            buf0[(None, None, kb)],
                            tCrX[(None, None, kb, read_state.index)],
                            acc,
                        )
                    warpgroup.commit_group()
                    read_state.advance()
                    for _ in range(KT // 2 - 1):
                        mainloop.consumer_wait(read_state)
                        self._decode(
                            my_chunk + read_state.index * slot_bytes, buf1, r0, tq
                        )
                        warpgroup.fence()
                        for kb in cutlass.range_constexpr(num_kb):
                            cute.gemm(
                                tiled_mma,
                                acc,
                                buf1[(None, None, kb)],
                                tCrX[(None, None, kb, read_state.index)],
                                acc,
                            )
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        mainloop.consumer_release(release_state)
                        release_state.advance()
                        read_state.advance()
                        mainloop.consumer_wait(read_state)
                        self._decode(
                            my_chunk + read_state.index * slot_bytes, buf0, r0, tq
                        )
                        warpgroup.fence()
                        for kb in cutlass.range_constexpr(num_kb):
                            cute.gemm(
                                tiled_mma,
                                acc,
                                buf0[(None, None, kb)],
                                tCrX[(None, None, kb, read_state.index)],
                                acc,
                            )
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        mainloop.consumer_release(release_state)
                        release_state.advance()
                        read_state.advance()
                    mainloop.consumer_wait(read_state)
                    self._decode(my_chunk + read_state.index * slot_bytes, buf1, r0, tq)
                    warpgroup.fence()
                    for kb in cutlass.range_constexpr(num_kb):
                        cute.gemm(
                            tiled_mma,
                            acc,
                            buf1[(None, None, kb)],
                            tCrX[(None, None, kb, read_state.index)],
                            acc,
                        )
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    mainloop.consumer_release(release_state)
                    release_state.advance()
                    read_state.advance()
                else:
                    mainloop.consumer_wait(read_state)
                    warpgroup.fence()
                    for kb in cutlass.range_constexpr(num_kb):
                        cute.gemm(
                            tiled_mma,
                            acc,
                            tCrW[(None, None, kb, read_state.index)],
                            tCrX[(None, None, kb, read_state.index)],
                            acc,
                        )
                    warpgroup.commit_group()
                    read_state.advance()
                    for _ in range(1, KT):
                        mainloop.consumer_wait(read_state)
                        warpgroup.fence()
                        for kb in cutlass.range_constexpr(num_kb):
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tCrW[(None, None, kb, read_state.index)],
                                tCrX[(None, None, kb, read_state.index)],
                                acc,
                            )
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        mainloop.consumer_release(release_state)
                        release_state.advance()
                        read_state.advance()
                warpgroup.wait_group(0)
                if const_expr(cfg.acc_fence):
                    _fence_acc(acc)
                mainloop.consumer_release(release_state)
                release_state.advance()
                if const_expr(cfg.trace):  # noqa: SIM102
                    if tracing != Int32(0) and slot < TRACE_SLOTS:
                        mTrace[bid_g, slot, 1] = cute.arch.clock64()

                # Every warp is done reading the previous tile's logits.
                cute.arch.barrier(barrier_id=1, number_of_threads=self.num_mma_threads)
                for i in cutlass.range_constexpr(cute.size(acc)):
                    tCsS[i] = BFloat16(acc[i])
                if const_expr(cfg.dump):
                    num_v = mDump.shape[1]
                    mDumpT = cute.make_tensor(
                        mDump.iterator,
                        cute.make_layout(
                            (num_v, num_rows), stride=(1, mDump.layout.stride[0])
                        ),
                    )
                    tCgD = thr_mma.partition_C(
                        cute.local_tile(mDumpT, (bV, bT), (tile, bid_t))
                    )
                    tCcD = thr_mma.partition_C(
                        cute.local_tile(
                            cute.make_identity_tensor(mDumpT.shape),
                            (bV, bT),
                            (tile, bid_t),
                        )
                    )
                    for i in cutlass.range_constexpr(cute.size(acc)):
                        if cute.elem_less(tCcD[i], mDumpT.shape):
                            tCgD[i] = BFloat16(acc[i])
                cute.arch.barrier(barrier_id=1, number_of_threads=self.num_mma_threads)

                lbase = (tile - t0) * bV
                events = Int32(0)
                for r in cutlass.range_constexpr(RPW):
                    t = warp_idx + NW * r
                    row = bid_t * bT + t
                    if row < num_rows:
                        my = lists[r]
                        thr = thrs[r]
                        gthr = gths[r]
                        if const_expr(cfg.share_thr):
                            g_o = glds[r]
                            gthr = _imax(
                                gthr,
                                _select(
                                    g_o > Int32(ORD_NONE),
                                    (g_o << Int32(16)) - Int32(1),
                                    Int32(INT32_MIN),
                                ),
                            )
                            thr = _imax(thr, gthr)
                        need = Int32(1)
                        if const_expr(cfg.prefilter):
                            fm = Float32(-float("inf"))
                            for h in cutlass.range_constexpr(bV // 64):
                                w = sWords[t, h * 32 + lane]
                                lo = (w << Int32(16)).bitcast(Float32)
                                hi = (w & Int32(-65536)).bitcast(Float32)
                                fm = cute.arch.fmax(fm, cute.arch.fmax(lo, hi))
                            o_t = thr >> Int32(16)
                            f_t = _ord16_value(o_t)
                            pas = _select(fm >= f_t, Int32(1), Int32(0))
                            hit = Uint32(cute.arch.vote_ballot_sync(pas != Int32(0)))
                            need = _select(hit != Uint32(0), Int32(1), Int32(0))
                            need = _select(o_t <= Int32(ORD_NEG_INF), Int32(1), need)
                        if need != Int32(0):
                            for h in cutlass.range_constexpr(bV // 64):
                                word = sWords[t, h * 32 + lane]
                                for half in cutlass.range_constexpr(2):
                                    col = lbase + h * 64 + 2 * lane + half
                                    # Rows past the vocab (last tile) read the
                                    # TMA's zero fill: order them below everything.
                                    o = _select(
                                        gbase + col < self.vocab,
                                        _ord16(word, half),
                                        Int32(ORD_NONE),
                                    )
                                    key = (o << Int32(16)) | (Int32(0xFFFF) - col)
                                    my, thr, ev = _fold(
                                        my,
                                        thr,
                                        gthr,
                                        key,
                                        ks[r],
                                        stops[r],
                                        hss[r],
                                        gbase,
                                        lane,
                                        cfg.batch_min,
                                    )
                                    events = events + ev
                        lists[r] = my
                        thrs[r] = thr
                        gths[r] = gthr
                        if const_expr(cfg.share_thr):
                            # Publish only an improvement on what the row's
                            # threshold is known to hold: the atomics stay rare.
                            kth = cute.arch.shuffle_sync(my, ks[r] - Int32(1))
                            o_k = kth >> Int32(16)
                            known = _imax(pubs[r], glds[r])
                            if lane == 0 and o_k > known:
                                cute.arch.red(
                                    mThr.iterator + row * THR_STRIDE,
                                    o_k,
                                    op="max",
                                    dtype=Int32,
                                    sem="relaxed",
                                    scope="gpu",
                                )
                            pubs[r] = _imax(known, o_k)
                if const_expr(cfg.trace):  # noqa: SIM102
                    if tracing != Int32(0) and slot < TRACE_SLOTS:
                        mTrace[bid_g, slot, 2] = cute.arch.clock64()
                        mTrace[bid_g, slot, 3] = Int64(events)

            for r in cutlass.range_constexpr(RPW):
                row = bid_t * bT + warp_idx + NW * r
                if row < num_rows:
                    mPart[row, bid_g, lane] = lists[r]
            if const_expr(cfg.trace):  # noqa: SIM102
                if tracing != Int32(0):
                    mTrace[bid_g, 0, 2] = cute.arch.globaltimer()
                    mTrace[bid_g, 0, 3] = cute.arch.clock64()

    @cute.jit
    def _load_chunks(
        self, mW: cute.Tensor, dst: Int32, bar: cute.Pointer, tile: Int32, kt: Int32
    ):
        """The encoded chunks of vocab tile `tile` at K stage `kt`."""
        first = kt * self.num_groups + tile * self.config.row_wgs
        src = Int64(mW.iterator.toint()) + Int64(first) * Int64(CHUNK_BYTES)
        if cute.arch.lane_idx() == 0:  # one copy per stage, not one per lane
            _bulk_g2s(
                dst,
                src,
                Int32(bar.toint()),
                Int32(self.config.row_wgs * CHUNK_BYTES),
            )

    @cute.jit
    def _decode(self, chunk: Int32, buf: cute.Tensor, r0: Int32, tq: Int32):
        """This thread's A fragments of one stage, from its shared chunk.

        Per bf16 pair: `prmt` spreads two sign-and-mantissa bytes into the
        halves (the selector's bit 3 copies the sign over the high byte),
        a mask keeps sign and mantissa, and `base - offset` goes into the
        exponent fields with one multiply-add (no borrow: base >= 15 >=
        offset). Escapes (offsets above 15, stored as 15) are patched from
        the chunk's list."""
        words = cute.recast_tensor(buf, Int32)  # [4 * kb + (k8 * 2 + m8)]
        mask = Int32(0x807F807F - (1 << 32))
        b0 = _lds_u8(chunk + BASE_OFFSET + r0) * Int32(0x00800080)
        b1 = _lds_u8(chunk + BASE_OFFSET + r0 + 8) * Int32(0x00800080)
        rec = chunk + r0 * ROW_BYTES + tq * 24
        for h in cutlass.range_constexpr(2):
            a = rec + h * 8 * ROW_BYTES
            p01 = _lds_v2(a)
            p23 = _lds_v2(a + 8)
            nn = _lds_v2(a + 16)
            ps = [p01[0], p01[1], p23[0], p23[1]]
            base2 = b0 if h == 0 else b1
            for j in cutlass.range_constexpr(4):
                n = nn[j // 2]
                if const_expr(j % 2):
                    n = n >> Int32(8)
                ex_lo = base2 - (n & Int32(0x000F000F)) * Int32(128)
                ex_hi = base2 - (n & Int32(0x00F000F0)) * Int32(8)
                words[4 * j + h] = (_prmt(ps[j], Int32(0x9180)) & mask) | ex_lo
                words[4 * j + 2 + h] = (_prmt(ps[j], Int32(0xB3A2)) & mask) | ex_hi
        if _lds_u32(chunk + ESC_OFFSET) != Int32(-1):
            for i in cutlass.range_constexpr(MAX_ESC):
                ent = _lds_u32(chunk + ESC_OFFSET + 4 * i)
                r = (ent >> Int32(14)) & Int32(63)
                k = (ent >> Int32(8)) & Int32(63)
                kk = k & Int32(15)
                hi = _select(r == r0 + Int32(8), Int32(1), Int32(0))
                mine = (
                    (ent != Int32(-1))
                    & (((kk & Int32(7)) >> Int32(1)) == tq)
                    & ((r == r0) | (hi == Int32(1)))
                )
                if mine:
                    base = (_select(hi == Int32(1), b1, b0) >> Int32(7)) & Int32(255)
                    shift = Int32(7) + Int32(16) * (kk & Int32(1))
                    d = ((ent & Int32(255)) - base + Int32(15)) << shift
                    widx = (k >> Int32(4)) * Int32(4) + hi + Int32(2) * (kk >> Int32(3))
                    for w in cutlass.range_constexpr(16):
                        words[w] = words[w] + _select(widx == Int32(w), d, Int32(0))


# ------------------------------------------------------------------- merge


@cute.jit
def _vocab_id(
    local: Int32,
    p: Int32,
    G: cutlass.Constexpr[int],
    NT: cutlass.Constexpr[int],
    bV: cutlass.Constexpr[int],
    interleave: cutlass.Constexpr[bool],
) -> Int32:
    """Vocab id of local index `local` of partition `p`: contiguous slices
    (tiles [p NT / G, (p + 1) NT / G)) or interleaved (tiles p, p + G, ...)."""
    vid = (p * NT // G) * bV + local
    if const_expr(interleave):
        vid = ((local // bV) * G + p) * bV + local % bV
    return vid


class Sm90TopKMerge:
    """Per row: the exact top-k of its G partial lists, as 64-bit keys.

    Each partition's k-th key bounds the row's k-th key from below, so lists
    whose best key is under the largest such bound are skipped. The rest are
    merged with bitonic merges: per warp, then across warps in a tree."""

    WARPS = 8

    def __init__(self, config: HeadConfig, vocab: int) -> None:
        self.config = config
        self.num_ctas = config.num_ctas
        self.num_tiles = num_vocab_tiles(config, vocab)
        self.block_v = config.block_v

    @cute.jit
    def __call__(
        self,
        mPart: cute.Tensor,  # (M, G, 32) int32
        mK: cute.Tensor,  # (M,) int32
        mKeys: cute.Tensor,  # (M, 32) int64, descending; EMPTY past k
        mTok: cute.Tensor,  # (M,) int64: the row's argmax (lane 0)
        mThr: cute.Tensor,  # (M, THR_STRIDE) int32: [:, 0] reset for the next call
        stream: CUstream,
    ):
        @cute.struct
        class SharedStorage:
            lists: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int64, self.WARPS * LIST], 16
            ]
            bounds: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int64, self.WARPS], 16
            ]

        self.shared_storage = SharedStorage
        self.kernel(mPart, mK, mKeys, mTok, mThr).launch(
            grid=[mK.shape[0], 1, 1],
            block=[32 * self.WARPS, 1, 1],
            stream=stream,
            use_pdl=self.config.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mPart: cute.Tensor,
        mK: cute.Tensor,
        mKeys: cute.Tensor,
        mTok: cute.Tensor,
        mThr: cute.Tensor,
    ):
        G, NT, bV, W = self.num_ctas, self.num_tiles, self.block_v, self.WARPS
        NPW = -(-G // W)
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sLists = storage.lists.get_tensor(cute.make_layout(W * LIST))
        sBounds = storage.bounds.get_tensor(cute.make_layout(W))

        cute.arch.griddepcontrol_wait()
        k = mK[row]
        cand = cute.make_rmem_tensor((NPW,), Int64)
        for j in cutlass.range_constexpr(NPW):
            p = warp + W * j
            key = Int64(EMPTY)
            if p < G and lane < k:
                raw = mPart[row, p, lane]
                if raw != Int32(INT32_MIN):
                    vocab_id = _vocab_id(
                        Int32(0xFFFF) - (raw & Int32(0xFFFF)),
                        p,
                        G,
                        NT,
                        bV,
                        self.config.interleave,
                    )
                    key = (Int64(raw >> Int32(16)) << Int64(32)) | (
                        Int64(0xFFFFFFFF) - Int64(vocab_id)
                    )
            cand[j] = key
        # The largest k-th key over partitions: the row's top-k is at or above it.
        bound = Int64(EMPTY)
        for j in cutlass.range_constexpr(NPW):
            bound = _imax(bound, cute.arch.shuffle_sync(cand[j], k - Int32(1)))
        if lane == 0:
            sBounds[warp] = bound
        cute.arch.sync_threads()
        for w in cutlass.range_constexpr(W):
            bound = _imax(bound, sBounds[w])

        my = Int64(EMPTY)
        for j in cutlass.range_constexpr(NPW):
            c = cand[j]
            if cute.arch.shuffle_sync(c, Int32(0)) >= bound:
                my = _merge32_desc(my, c, lane)
        sLists[warp * LIST + lane] = my
        cute.arch.sync_threads()
        for lvl in cutlass.range_constexpr(3):
            step = W >> (lvl + 1)
            if warp < step:
                other = sLists[(warp + step) * LIST + lane]
                if cute.arch.shuffle_sync(other, Int32(0)) >= bound:
                    my = _merge32_desc(my, other, lane)
                sLists[warp * LIST + lane] = my
            cute.arch.sync_threads()
        if warp == 0:
            mKeys[row, lane] = _select(lane < k, my, Int64(EMPTY))
            if lane == 0:
                mTok[row] = Int64(0xFFFFFFFF) - (my & Int64(0xFFFFFFFF))
                mThr[row, 0] = Int32(INT32_MIN)
        cute.arch.griddepcontrol_launch_dependents()


# -------------------------------------------------------------------- host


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


# Launches go through TVM FFI: the compiled kernels take torch tensors and
# the current stream directly, which keeps the per-call host cost to a few
# microseconds (the DLPack conversion of every argument costs far more). A
# variant that does not compile this way falls back to DLPack arguments and
# records why in `FFI_ERRORS`.
USE_TVM_FFI = True
FFI_ERRORS: dict = {}
_FFI: dict = {}


def use_tvm_ffi() -> bool:
    """Whether launches take the TVM FFI path (`USE_TVM_FFI`, read per call)."""
    return USE_TVM_FFI


def _fake(dtype, shape, align: int):
    """A row-major fake tensor for TVM FFI compilation; `None` as the
    leading extent makes it a runtime extent (the strides stay static)."""
    from cutlass.cute.runtime import make_fake_tensor

    stride = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        stride[i] = stride[i + 1] * shape[i + 1]
    dims = tuple(cute.sym_int() if s is None else s for s in shape)
    return make_fake_tensor(dtype, dims, tuple(stride), assumed_align=align)


def _ffi_compile(key, build):
    """The TVM FFI variant of `key`, compiled once; None when it does not
    compile (the caller then takes the DLPack path)."""
    if key not in _FFI:
        try:
            _FFI[key] = build()
        except Exception as e:  # noqa: BLE001 - recorded, DLPack path used
            FFI_ERRORS[key] = f"{type(e).__name__}: {e}"
            _FFI[key] = None
    return _FFI[key]


def _ffi_head(config: "HeadConfig", vocab: int, hidden: int, w_bytes: int):
    from cutlass.cute.runtime import make_fake_stream

    g = config.num_ctas

    def gemm():
        w = (
            _fake(cutlass.Uint8, (w_bytes,), 16)
            if config.encoded
            else _fake(BFloat16, (vocab, hidden), 16)
        )
        return cute.compile(
            Sm90LmHeadTopK(config, vocab, hidden),
            w,
            _fake(BFloat16, (None, hidden), 16),
            _fake(Int32, (None,), 4),
            _fake(Int32, (None, MAX_STOP), 16),
            _fake(Int32, (None, g, LIST), 16),
            _fake(Int32, (None, THR_STRIDE), 4),
            _fake(BFloat16, (None, vocab) if config.dump else (1, 8), 16),
            _fake(Int64, (g, TRACE_SLOTS, 4) if config.trace else (1, 1, 4), 16),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    def merge():
        return cute.compile(
            Sm90TopKMerge(config, vocab),
            _fake(Int32, (None, g, LIST), 16),
            _fake(Int32, (None,), 4),
            _fake(Int64, (None, LIST), 16),
            _fake(Int64, (None,), 8),
            _fake(Int32, (None, THR_STRIDE), 4),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    key = (config, vocab, hidden, w_bytes)
    return _ffi_compile(("gemm",) + key, gemm), _ffi_compile(("merge",) + key, merge)


def pick_config(num_rows: int, num_sms: int = 132) -> HeadConfig:
    """Rows <= 128: one row tile of the next power of two >= rows (at least
    8, so five compiled variants cover every row count), every SM a vocab
    partition. More rows: 128-row tiles sharing the SMs."""
    if num_rows <= 128:
        block_t = 8
        while block_t < num_rows:
            block_t *= 2
        return HeadConfig(block_t=block_t, num_ctas=num_sms)
    row_tiles = -(-num_rows // 128)
    return HeadConfig(block_t=128, num_ctas=max(4, num_sms // row_tiles))


class HeadWorkspace:
    """Persistent buffers of the fused head for up to `max_rows` rows
    (CUDA-graph safe: the launches only read and write these).

    `thr` holds INT32_MIN between calls; the merge kernel restores it."""

    def __init__(
        self, max_rows: int, num_ctas: int, device, trace: bool = False
    ) -> None:
        import torch

        self.max_rows = max_rows
        self.part = torch.empty(
            (max_rows, num_ctas, LIST), dtype=torch.int32, device=device
        )
        self.thr = torch.full(
            (max_rows, THR_STRIDE), INT32_MIN, dtype=torch.int32, device=device
        )
        self.keys = torch.empty((max_rows, LIST), dtype=torch.int64, device=device)
        self.tok = torch.empty((max_rows,), dtype=torch.int64, device=device)
        shape = (num_ctas, TRACE_SLOTS, 4) if trace else (1, 1, 4)
        self.trace = torch.zeros(shape, dtype=torch.int64, device=device)
        # The unused logits-dump argument of calls without a dump.
        self.no_dump = torch.empty((1, 8), dtype=torch.bfloat16, device=device)
        # The planes head (`planes_head.py`): each CTA's top-32 lower bounds
        # per row (ord16) and the edge counter (grows by the CTA count per
        # call; a CTA still waiting after 100 ms traps).
        self.lbs = torch.empty(
            (max_rows, num_ctas, LIST), dtype=torch.int16, device=device
        )
        self.edge = torch.zeros((1,), dtype=torch.int64, device=device)


_COMPILED: dict = {}


def _compiled(kind: str, config: HeadConfig, vocab: int, hidden: int, args, device):
    key = (kind, config, vocab, hidden, device)
    if key not in _COMPILED:
        if kind == "gemm":
            _COMPILED[key] = cute.compile(Sm90LmHeadTopK(config, vocab, hidden), *args)
        else:
            _COMPILED[key] = cute.compile(Sm90TopKMerge(config, vocab), *args)
    return _COMPILED[key]


def lm_head_topk(
    x,
    weight,
    row_k,
    stop_ids,
    config: HeadConfig | None = None,
    workspace: HeadWorkspace | None = None,
    dump=None,
):
    """Exact per-row top-k of `round_bf16(x @ weight^T)`.

    x: [M, K] bf16; weight: [V, K] bf16, or its `encode.EncodedHead`
    (same result bits, 0.76x the bytes); row_k: [M] int32 in 1..32;
    stop_ids: [M, MAX_STOP] int32 vocab ids excluded per row (-1 pads).
    Returns `(keys [M, 32] int64, argmax [M] int64)`: keys descending, the
    first `row_k[m]` exact, the rest EMPTY; decode with `decode_keys`.
    `dump`: an [M, V] bf16 tensor that receives the logits (config.dump).
    With `config.trace` the workspace's `trace` holds the clock stamps."""
    import torch

    m, hidden = x.shape
    encoded = not isinstance(weight, torch.Tensor)
    vocab = weight.vocab if encoded else weight.shape[0]
    if config is None:
        config = pick_config(
            m, torch.cuda.get_device_properties(x.device).multi_processor_count
        )
    if config.encoded != encoded:
        config = dataclasses.replace(config, encoded=encoded)
    if dump is not None and not config.dump:
        config = dataclasses.replace(config, dump=True)
    if (
        workspace is None
        or workspace.max_rows < m
        or workspace.part.shape[1] != config.num_ctas
        or (config.trace and workspace.trace.shape[0] != config.num_ctas)
    ):
        workspace = HeadWorkspace(m, config.num_ctas, x.device, trace=config.trace)
    part = workspace.part[:m]
    thr = workspace.thr[:m]
    keys = workspace.keys[:m]
    tok = workspace.tok[:m]
    dump_t = dump if dump is not None else workspace.no_dump
    w_flat = weight.chunks.view(-1) if encoded else weight
    if USE_TVM_FFI:
        gemm, merge = _ffi_head(config, vocab, hidden, w_flat.numel())
        if gemm is not None and merge is not None:
            gemm(w_flat, x, row_k, stop_ids, part, thr, dump_t, workspace.trace)
            merge(part, row_k, keys, tok, thr)
            return keys, tok
    dev = x.device.index
    gemm_args = (
        _to_cute(w_flat),
        _to_cute(x, 16, 0),
        _to_cute(row_k, 4, 0),
        _to_cute(stop_ids, 16, 0),
        _to_cute(part, 16, 0),
        _to_cute(thr, 4, 0),
        _to_cute(dump_t, 16, 0),
        _to_cute(workspace.trace),
        _stream(),
    )
    _compiled("gemm", config, vocab, hidden, gemm_args, dev)(*gemm_args)
    merge_args = (
        _to_cute(part, 16, 0),
        _to_cute(row_k, 4, 0),
        _to_cute(keys, 16, 0),
        _to_cute(tok, 8, 0),
        _to_cute(thr, 4, 0),
        _stream(),
    )
    _compiled("merge", config, vocab, hidden, merge_args, dev)(*merge_args)
    return keys, tok


def decode_keys(keys):
    """64-bit keys -> (fp32 logits holding the bf16 values, int64 vocab ids);
    EMPTY keys -> (-inf, -1)."""
    import torch

    empty = keys == EMPTY
    o = (keys >> 32).to(torch.int32)
    bits = torch.where(o >= 0, o, o ^ 0x7FFF)
    values = (bits << 16).view(torch.float32)
    ids = 0xFFFFFFFF - (keys & 0xFFFFFFFF)
    values = torch.where(empty, torch.full_like(values, float("-inf")), values)
    ids = torch.where(empty, torch.full_like(ids, -1), ids)
    return values, ids


def reference_keys(logits, row_k, stop_ids):
    """The keys `lm_head_topk` returns, from given bf16 logits (torch)."""
    import torch

    bits = logits.contiguous().view(torch.int16).to(torch.int32)
    o = bits ^ ((bits >> 15) & 0x7FFF)
    o = torch.where(o == -1, torch.zeros_like(o), o)
    o = torch.where((bits & 0x7FFF) > 0x7F80, torch.full_like(o, ORD_NEG_INF), o)
    vocab = logits.shape[1]
    ids = torch.arange(vocab, device=logits.device, dtype=torch.int64)
    keys = (o.to(torch.int64) << 32) | (0xFFFFFFFF - ids)
    masked = torch.zeros_like(keys, dtype=torch.bool)
    valid = stop_ids >= 0
    masked.scatter_(1, stop_ids.clamp(min=0).long(), valid)
    keys = torch.where(masked, torch.full_like(keys, EMPTY), keys)
    top = torch.topk(keys, LIST, dim=1).values
    lane = torch.arange(LIST, device=logits.device)
    return torch.where(lane[None, :] < row_k[:, None], top, torch.full_like(top, EMPTY))
