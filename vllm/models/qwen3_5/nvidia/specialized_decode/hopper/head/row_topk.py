# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact per-row top-k of bf16 logits for SM90 decode, for many rows.

With many rows the lm_head GEMM is near compute bound, and a fused top-k in
its epilogue costs more than it saves. This path keeps the stock GEMM
(`x @ w^T` with bf16 output, as `F.linear`) and replaces the stock
sampler's fp32 copy, top-k and top-p sorts with one launch that reads the
bf16 logits about once.

`Sm90RowTopK` (grid `M`, 512 threads): CTA `r` owns row `r`.

1. Thread `t` reads the 16-byte vectors `t + 512 j` of the row and keeps
   the bf16 maximum of each group of 8 consecutive `j` (packed `max`).
2. `tau` = the `(k + n_stop)`-th largest of the 512 thread maxima. These
   are distinct elements of the row, at most `n_stop` of them excluded, so
   at least `k` kept values are `>= tau`: the row's top-k lies in the
   groups whose maximum reaches `tau`.
3. Those groups (typically about `k` of the 4096) are read again, and their
   values `>= tau` appended to a shared-memory list of 64-bit keys.
4. Each listed key's rank is the number of larger keys; ranks below `k` are
   stored, sorted.

If more than `CAP` values reach `tau` (heavy ties), an exact slow path
finds the `k`-th value by counting passes and takes its ties in index
order. Rows with `k <= 0` (CUDA-graph padding) are skipped.

Keys and their order are those of `lm_head_topk`: `ord16(value) << 32 |
(0xFFFFFFFF - vocab index)`, descending (value descending, ties to the
lowest index; NaN orders as `-inf`, `-0.0` as `+0.0`).
"""

import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream
from cutlass import Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from .lm_head_topk import (
    EMPTY,
    LIST,
    MAX_STOP,
    ORD_NONE,
    _fake,
    _ffi_compile,
    _imax,
    _merge32_desc,
    _ord16,
    _select,
    _sort32_desc,
    use_tvm_ffi,
)

THREADS = 512
WARPS = THREADS // 32
GROUP = 8  # 16-byte vectors per group of a thread
LOAD_GROUPS = 2  # groups whose loads are in flight together (64 registers)
CAP = 2048  # listed keys per row
ORD_MAX = 32767
BF16X2_NEG_INF = -8323200  # 0xFF80FF80 as int32
MISC = (
    64  # shared int32 words: [0] list count, [1..31] count slots, [32..47] scan totals
)
SCAN = 32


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


@dsl_user_op
def _ld_v4(address: Int64, *, loc=None, ip=None):
    """Four 32-bit words at a 16-byte aligned global address (read-only path)."""
    result = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        False,
        loc,
        ip,
    )
    return [
        Int32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4)
    ]


@dsl_user_op
def _bmax2(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    """Packed bf16x2 maximum (a NaN input yields the other input)."""
    return Int32(
        _asm(
            T.i32(),
            [Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip)],
            "max.bf16x2 $0, $1, $2;",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@cute.jit
def _is_stop(vid: Int32, stops: cute.Tensor) -> Int32:
    hit = Int32(0)
    for s in cutlass.range_constexpr(MAX_STOP):
        hit = hit | _select(vid == stops[s], Int32(1), Int32(0))
    return hit


@cute.jit
def _key(o: Int32, vid: Int32) -> Int64:
    return (Int64(o) << Int64(32)) | (Int64(0xFFFFFFFF) - Int64(vid))


@cute.jit
def _count(
    base: Int64,
    tid: Int32,
    lane: Int32,
    thr: Int32,
    strict: cutlass.Constexpr[int],
    stops: cute.Tensor,
    sMisc: cute.Tensor,
    slot: Int32,
    vpt: cutlass.Constexpr[int],
    nvec: cutlass.Constexpr[int],
) -> Int32:
    """Kept values of the row `> thr` (strict) or `>= thr`, block-wide.
    `sMisc[slot]` must be 0 and is used once."""
    cnt = Int32(0)
    for j in range(vpt):
        v = tid + THREADS * j
        if v < nvec:
            w = _ld_v4(base + Int64(v) * Int64(16))
            for q in cutlass.range_constexpr(4):
                for half in cutlass.range_constexpr(2):
                    o = _ord16(w[q], half)
                    ok = o >= thr
                    if const_expr(strict):
                        ok = o > thr
                    vid = v * Int32(8) + Int32(2 * q + half)
                    cnt = cnt + _select(
                        ok & (_is_stop(vid, stops) == Int32(0)), Int32(1), Int32(0)
                    )
    cnt = cute.arch.warp_redux_sync(cnt, "add")
    if lane == Int32(0):
        cute.arch.atomic_add(sMisc.iterator + slot, cnt, sem="relaxed", scope="cta")
    cute.arch.sync_threads()
    total = sMisc[slot]
    cute.arch.sync_threads()
    return total


# ------------------------------------------------------------------ kernel


class Sm90RowTopK:
    """keys[r, :k] = exact top-k of bf16 logits row r (stop ids excluded)."""

    def __init__(self, vocab: int, use_pdl: bool = True) -> None:
        assert vocab % 8 == 0, vocab
        self.vocab = vocab
        self.nvec = vocab // 8
        self.vpt = -(-self.nvec // THREADS)
        self.groups = -(-self.vpt // GROUP)
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        mL: cute.Tensor,  # (M, V) bf16, contiguous rows
        mK: cute.Tensor,  # (M,) int32: k per row (0: skip)
        mStop: cute.Tensor,  # (M, MAX_STOP) int32
        mKeys: cute.Tensor,  # (M, 32) int64
        mTok: cute.Tensor,  # (M,) int64
        stream: CUstream,
    ):
        @cute.struct
        class SharedStorage:
            buf: cute.struct.Align[cute.struct.MemRange[Int64, CAP], 16]
            lists: cute.struct.Align[cute.struct.MemRange[Int32, WARPS * LIST], 16]
            misc: cute.struct.Align[cute.struct.MemRange[Int32, MISC], 16]

        self.shared_storage = SharedStorage
        self.kernel(mL, mK, mStop, mKeys, mTok).launch(
            grid=[mK.shape[0], 1, 1],
            block=[THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    def _load_group(self, base: Int64, tid: Int32, g: int):
        """The 16-byte vectors `tid + THREADS * j` of group `g` (j in
        `[g * GROUP, (g + 1) * GROUP)`, below `vpt`), as 4 words each. A
        vector past the row is read at the row's last vector and replaced
        by -inf, so the loads stay unconditional. Plain Python, unrolled
        while the kernel is traced."""
        words = []
        for i in range(GROUP):
            j = g * GROUP + i
            if j < self.vpt:
                v = tid + THREADS * j
                if (j + 1) * THREADS <= self.nvec:
                    words.append(_ld_v4(base + Int64(v) * Int64(16)))
                else:
                    inside = v < Int32(self.nvec)
                    vc = _select(inside, v, Int32(self.nvec - 1))
                    w = _ld_v4(base + Int64(vc) * Int64(16))
                    words.append(
                        [_select(inside, wq, Int32(BF16X2_NEG_INF)) for wq in w]
                    )
        return words

    @cute.kernel
    def kernel(
        self,
        mL: cute.Tensor,
        mK: cute.Tensor,
        mStop: cute.Tensor,
        mKeys: cute.Tensor,
        mTok: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sBuf = storage.buf.get_tensor(cute.make_layout(CAP))
        sList = storage.lists.get_tensor(cute.make_layout(WARPS * LIST))
        sMisc = storage.misc.get_tensor(cute.make_layout(MISC))

        if tid < MISC:
            sMisc[tid] = Int32(0)
        cute.arch.griddepcontrol_wait()
        k = mK[row]
        stops = cute.make_rmem_tensor((MAX_STOP,), Int32)
        ns = Int32(0)
        for s in cutlass.range_constexpr(MAX_STOP):
            stops[s] = mStop[row, s]
            ns = ns + _select(stops[s] >= Int32(0), Int32(1), Int32(0))
        base = mL.iterator.toint() + Int64(row) * Int64(self.vocab * 2)
        cute.arch.sync_threads()

        if k > Int32(0):
            # 1. group maxima. The loads of LOAD_GROUPS groups are issued
            # before any of them is reduced, so each thread keeps that many
            # 16-byte loads in flight.
            gmax = cute.make_rmem_tensor((self.groups,), Int32)
            tmax = Int32(ORD_NONE)
            for g0 in cutlass.range_constexpr(0, self.groups, LOAD_GROUPS):
                words = []
                g1 = min(g0 + LOAD_GROUPS, self.groups)
                for g in cutlass.range_constexpr(g0, g1):
                    words.append(self._load_group(base, tid, g))
                for gi in cutlass.range_constexpr(len(words)):
                    acc = Int32(BF16X2_NEG_INF)
                    for wi in cutlass.range_constexpr(len(words[gi])):
                        w = words[gi][wi]
                        pair = _bmax2(_bmax2(w[0], w[1]), _bmax2(w[2], w[3]))
                        acc = _bmax2(acc, pair)
                    m = _bmax2(acc, acc >> Int32(16))
                    o = _ord16(m, 0)
                    gmax[g0 + gi] = o
                    tmax = _imax(tmax, o)

            # 2. tau: the (k + ns)-th largest thread maximum
            s32 = _sort32_desc(tmax, lane)
            sList[warp * LIST + lane] = s32
            cute.arch.sync_threads()
            for lvl in cutlass.range_constexpr(4):
                step = (WARPS // 2) >> lvl
                if warp < step:
                    other = sList[(warp + step) * LIST + lane]
                    s32 = _merge32_desc(s32, other, lane)
                    sList[warp * LIST + lane] = s32
                cute.arch.sync_threads()
            need = k + ns
            tau = Int32(ORD_NONE)
            if need <= Int32(LIST):
                tau = sList[need - 1]

            # 3. list the values >= tau of the groups that reach it
            for g in cutlass.range_constexpr(self.groups):
                if gmax[g] >= tau:
                    # Own names: `words` (step 1) holds LOAD_GROUPS groups,
                    # and a name bound before a dynamic branch must keep its
                    # type through it.
                    vecs = self._load_group(base, tid, g)
                    for i in cutlass.range_constexpr(len(vecs)):
                        wv = vecs[i]
                        j = g * GROUP + i
                        v = tid + THREADS * j
                        for q in cutlass.range_constexpr(4):
                            for half in cutlass.range_constexpr(2):
                                o = _ord16(wv[q], half)
                                ok = o >= tau
                                if const_expr((j + 1) * THREADS > self.nvec):
                                    ok = ok & (v < Int32(self.nvec))  # past the row
                                if ok:
                                    vid = v * Int32(8) + Int32(2 * q + half)
                                    if _is_stop(vid, stops) == Int32(0):
                                        slot = cute.arch.atomic_add(
                                            sMisc.iterator,
                                            Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                        if slot < Int32(CAP):
                                            sBuf[slot] = _key(o, vid)
            cute.arch.sync_threads()
            count = sMisc[0]
            cute.arch.sync_threads()

            if count > Int32(CAP):
                # Exact slow path. vstar: the k-th largest kept value.
                c_gt = _count(
                    base, tid, lane, tau, 1, stops, sMisc, Int32(1), self.vpt, self.nvec
                )
                lo = tau
                if c_gt >= k:
                    lo = tau + Int32(1)
                    hi = Int32(ORD_MAX)
                    for it in cutlass.range_constexpr(16):
                        mid = (lo + hi + Int32(1)) >> Int32(1)
                        if lo < hi:
                            c = _count(
                                base,
                                tid,
                                lane,
                                mid,
                                0,
                                stops,
                                sMisc,
                                Int32(2 + it),
                                self.vpt,
                                self.nvec,
                            )
                            if c >= k:
                                lo = mid
                            else:
                                hi = mid - Int32(1)
                vstar = lo
                if tid == Int32(0):
                    sMisc[0] = Int32(0)
                cute.arch.sync_threads()
                # Every kept value > vstar (fewer than k).
                for j in range(self.vpt):
                    v = tid + THREADS * j
                    if v < self.nvec:
                        w = _ld_v4(base + Int64(v) * Int64(16))
                        for q in cutlass.range_constexpr(4):
                            for half in cutlass.range_constexpr(2):
                                o = _ord16(w[q], half)
                                vid = v * Int32(8) + Int32(2 * q + half)
                                if o > vstar:  # noqa: SIM102
                                    if _is_stop(vid, stops) == Int32(0):
                                        slot = cute.arch.atomic_add(
                                            sMisc.iterator,
                                            Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                        sBuf[slot] = _key(o, vid)
                cute.arch.sync_threads()
                taken = sMisc[0]
                need_t = k - taken
                # The lowest-index ties at vstar, in index order.
                done = Int32(0)
                for j in range(self.vpt):
                    if done < need_t:
                        v = tid + THREADS * j
                        tmask = Int32(0)
                        if v < self.nvec:
                            w = _ld_v4(base + Int64(v) * Int64(16))
                            for q in cutlass.range_constexpr(4):
                                for half in cutlass.range_constexpr(2):
                                    o = _ord16(w[q], half)
                                    vid = v * Int32(8) + Int32(2 * q + half)
                                    tie = (o == vstar) & (
                                        _is_stop(vid, stops) == Int32(0)
                                    )
                                    tmask = tmask | _select(
                                        tie, Int32(1 << (2 * q + half)), Int32(0)
                                    )
                        cnt = Int32(cute.arch.popc(Uint32(tmask)))
                        x = cnt
                        for d in cutlass.range_constexpr(5):
                            y = cute.arch.shuffle_sync_up(
                                x, offset=1 << d, mask_and_clamp=0
                            )
                            x = x + _select(lane >= Int32(1 << d), y, Int32(0))
                        if lane == Int32(31):
                            sMisc[SCAN + warp] = x
                        cute.arch.sync_threads()
                        woff = Int32(0)
                        tot = Int32(0)
                        for ww in cutlass.range_constexpr(WARPS):
                            t_w = sMisc[SCAN + ww]
                            woff = woff + _select(Int32(ww) < warp, t_w, Int32(0))
                            tot = tot + t_w
                        cute.arch.sync_threads()
                        rank = done + woff + x - cnt
                        for e in cutlass.range_constexpr(8):
                            if (tmask >> Int32(e)) & Int32(1) != Int32(0):
                                if rank < need_t:
                                    sBuf[taken + rank] = _key(
                                        vstar, v * Int32(8) + Int32(e)
                                    )
                                rank = rank + Int32(1)
                        done = done + tot
                cute.arch.sync_threads()
                if tid == Int32(0):
                    sMisc[0] = k
                cute.arch.sync_threads()
                count = k
                cute.arch.sync_threads()

            # 4. rank sort of the listed keys
            for i in range(tid, count, THREADS):
                ki = sBuf[i]
                rank = Int32(0)
                for jj in range(count):
                    rank = rank + _select(sBuf[jj] > ki, Int32(1), Int32(0))
                if rank < k:
                    mKeys[row, rank] = ki
                    if rank == Int32(0):
                        mTok[row] = Int64(0xFFFFFFFF) - (ki & Int64(0xFFFFFFFF))
            filled = _select(count < k, count, k)
            if tid < Int32(LIST) and tid >= filled:
                mKeys[row, tid] = Int64(EMPTY)
        else:
            if tid < Int32(LIST):
                mKeys[row, tid] = Int64(EMPTY)
            if tid == Int32(0):
                mTok[row] = Int64(0)
        cute.arch.griddepcontrol_launch_dependents()


# -------------------------------------------------------------------- host


def _stream():
    import cuda.bindings.driver as cuda
    import torch

    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _to_cute(tensor, align: int = 16, dynamic_mode: int | None = None):
    from vllm.models.common.ops.moe_tail_fusion.primitives import to_cute

    t = to_cute(tensor, align)
    if dynamic_mode is not None:
        t = t.mark_compact_shape_dynamic(
            mode=dynamic_mode, stride_order=tensor.dim_order()
        )
    return t


_COMPILED: dict = {}


def _ffi_row_topk(vocab: int, use_pdl: bool):
    """`Sm90RowTopK` compiled for TVM FFI launches (see `lm_head_topk`)."""
    from cutlass.cute.runtime import make_fake_stream

    return cute.compile(
        Sm90RowTopK(vocab, use_pdl),
        _fake(cutlass.BFloat16, (None, vocab), 16),
        _fake(Int32, (None,), 4),
        _fake(Int32, (None, MAX_STOP), 16),
        _fake(Int64, (None, LIST), 16),
        _fake(Int64, (None,), 8),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def row_topk(logits, row_k, stop_ids, keys=None, tok=None, use_pdl: bool = True):
    """Exact per-row top-k keys of bf16 `logits` [M, V] (contiguous).

    row_k: [M] int32 in 0..32 (0: padded row, skipped); stop_ids: [M, MAX_STOP]
    int32 (-1 pads). Returns `(keys [M, 32] int64, argmax [M] int64)` in the
    format of `lm_head_topk`."""
    import torch

    m, vocab = logits.shape
    assert logits.dtype == torch.bfloat16 and logits.is_contiguous()
    if keys is None:
        keys = torch.empty((m, LIST), dtype=torch.int64, device=logits.device)
    if tok is None:
        tok = torch.empty((m,), dtype=torch.int64, device=logits.device)
    if use_tvm_ffi():
        compiled = _ffi_compile(
            ("row_topk", vocab, use_pdl), lambda: _ffi_row_topk(vocab, use_pdl)
        )
        if compiled is not None:
            compiled(logits, row_k, stop_ids, keys, tok)
            return keys, tok
    args = (
        _to_cute(logits, 16, 0),
        _to_cute(row_k, 4, 0),
        _to_cute(stop_ids, 16, 0),
        _to_cute(keys, 16, 0),
        _to_cute(tok, 8, 0),
        _stream(),
    )
    key = (vocab, use_pdl, logits.device.index)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(Sm90RowTopK(vocab, use_pdl), *args)
    _COMPILED[key](*args)
    return keys, tok
