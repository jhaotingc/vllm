# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DFlash draft's context K/V store for every draft layer in one launch,
with a slot mapping per layer.

The stock `ContextKVWriter` (`vllm/models/common/ops/draft_context_kv.py`)
needs one slot mapping shared by every draft layer. This drafter's
sliding-window layers and its full-attention layer sit in different KV cache
groups, so the stock model falls back to the unfused chain (a K/V permute, K
RMSNorm, RoPE and one cache insert per layer: 10 launches per draft step).
This is the stock kernel with the slot row picked per layer; the math, the
rounding points (BF16 after the norm and after RoPE, then the FP8 scale) and
the cache addressing are the stock kernel's.
"""

import torch

from vllm.models.common.ops.draft_context_kv import _FP8_DTYPES
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d


@triton.jit(do_not_specialize=["ROWS", "NUM_SLOTS"])
def _context_kv_per_layer_kernel(
    KV,
    WEIGHT,
    POSITIONS,
    ROPE,
    CACHE_PTRS,
    CACHE,
    SCALE_PTRS,
    SLOTS,
    SLOT_OFFSETS,
    ROWS,
    NUM_SLOTS,
    LAYERS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    EPS: tl.constexpr,
    FP8: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
    layer_head = tl.program_id(1)
    layer = layer_head // HEADS
    head = layer_head % HEADS
    col = tl.arange(0, BLOCK)
    # This layer's slot mapping: a row of the speculator's per-group buffer.
    slots = SLOTS + tl.load(SLOT_OFFSETS + layer)
    slot = tl.load(slots + row, (row < ROWS) & (row < NUM_SLOTS), -1).to(tl.int64)
    mask = (row[:, None] < ROWS) & (slot[:, None] >= 0) & (col[None, :] < DIM)
    offsets = (
        row[:, None] * (LAYERS * 2 * HEADS * DIM)
        + (layer * 2 * HEADS + head) * DIM
        + col[None, :]
    )
    key = tl.load(KV + offsets, mask, 0).to(tl.float32)
    if BLOCK == 128:
        squares = (key * key).reshape((4, 4, 32))
        total = tl.sum(tl.sum(squares, 2), 1)
    else:
        total = tl.sum(key * key, 1)
    weight = tl.load(WEIGHT + layer * DIM + col, col < DIM, 0).to(tl.float32)
    key = key * tl.rsqrt(total / DIM + EPS)[:, None] * weight[None, :]
    key = key.to(KV.dtype.element_ty).to(tl.float32)
    half: tl.constexpr = DIM // 2
    partner = (col + half) % DIM
    second = col >= half
    rope_col = col % half
    other = tl.gather(key, tl.broadcast_to(partner[None, :], (4, BLOCK)), 1)
    position = tl.load(POSITIONS + row, (row < ROWS) & (slot >= 0), 0).to(tl.int64)
    cosine = tl.load(ROPE + position[:, None] * DIM + rope_col[None, :], mask, 0)
    sine = tl.load(ROPE + position[:, None] * DIM + half + rope_col[None, :], mask, 0)
    key = tl.where(
        second[None, :],
        tl.fma(other, sine, key * cosine),
        tl.fma(key, cosine, -other * sine),
    )
    cache = tl.load(CACHE_PTRS + layer).to(tl.pointer_type(CACHE.dtype.element_ty))
    address = (
        slot[:, None] // PAGE * BLOCK_STRIDE
        + slot[:, None] % PAGE * TOKEN_STRIDE
        + head * HEAD_STRIDE
        + col[None, :]
    )
    value = tl.load(KV + offsets + HEADS * DIM, mask, 0).to(tl.float32)
    if FP8:
        # Preserve BF16 rounding after RoPE.
        key = key.to(KV.dtype.element_ty).to(tl.float32)
        k_scale = tl.load(SCALE_PTRS + layer * 2).to(tl.pointer_type(tl.float32))
        v_scale = tl.load(SCALE_PTRS + layer * 2 + 1).to(tl.pointer_type(tl.float32))
        key = tl.minimum(tl.maximum(key / tl.load(k_scale), -FP8_MAX), FP8_MAX)
        value = tl.minimum(tl.maximum(value / tl.load(v_scale), -FP8_MAX), FP8_MAX)
    tl.store(cache + address, key, mask)
    tl.store(cache + address + DIM, value, mask)


class PerLayerContextKVWriter:
    """The stock `ContextKVWriter`'s store with one slot mapping per layer.

    The slot mappings are rows of one buffer (the speculator's per-group
    context slot mappings); their offsets from the first, the cache pointers
    and the FP8 scale pointers are copied to the device once and again only
    when an address moves, which never happens under graph capture (as the
    stock writer)."""

    def __init__(self) -> None:
        self._key: tuple[int, ...] = ()
        # (cache pointers, FP8 scale pointers, slot-mapping offsets) on device.
        self._tables: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor] | None
        self._tables = None

    @staticmethod
    def supports(attns: list) -> list[str]:
        """Every reason the writer cannot store into these `Attention` layers'
        caches (checked once the caches are bound)."""
        reasons = []
        a0 = attns[0]
        for i, a in enumerate(attns):
            name = a.attn_backend.get_name()
            if name not in ("FLASH_ATTN", "FLASHINFER"):
                reasons.append(f"draft layer {i}: the {name} attention backend")
            if a.impl.dcp_world_size != 1:
                reasons.append(f"draft layer {i}: decode context parallelism")
            if a.kv_sharing_target_layer_name is not None:
                reasons.append(f"draft layer {i}: a shared KV cache")
            if a.kv_cache_dtype != a0.kv_cache_dtype:
                reasons.append(f"draft layer {i}: a different KV cache dtype")
        return reasons

    def __call__(
        self,
        attns: list,
        kv: torch.Tensor,
        weight: torch.Tensor,
        positions: torch.Tensor,
        rope: torch.Tensor,
        slot_mappings: list[torch.Tensor],
        eps: float,
    ) -> None:
        """`kv` `[N, L, 2, nkv, hd]` of the `attns`, `weight` `[L, hd]`, `rope`
        the full-rotary cos/sin cache in `kv`'s dtype, `slot_mappings` one per
        layer (views of one int64 buffer, each with `N` or more entries)."""
        rows, layers, _, heads, dim = kv.shape
        caches = [attn.kv_cache for attn in attns]
        cache, fp8 = caches[0], _FP8_DTYPES.get(attns[0].kv_cache_dtype)
        assert len(slot_mappings) == layers == len(attns)
        assert kv.is_contiguous() and kv.dtype == rope.dtype == torch.bfloat16
        assert rope.shape[-1] == dim
        assert cache.ndim == 4 and cache.shape[1] == heads
        assert cache.shape[3] == 2 * dim and (fp8 or cache.dtype == kv.dtype)
        assert all(
            c.shape == cache.shape and c.stride() == cache.stride() for c in caches
        )
        base = slot_mappings[0]
        num_slots = base.numel()
        assert all(
            s.dtype == base.dtype == torch.int64
            and s.stride(0) == 1
            and s.numel() == num_slots
            for s in slot_mappings
        )
        offsets = tuple((s.data_ptr() - base.data_ptr()) // 8 for s in slot_mappings)
        scales = [s for a in attns for s in (a._k_scale, a._v_scale)] if fp8 else []
        key = tuple(t.data_ptr() for t in caches + scales) + offsets
        if key != self._key:
            # A captured graph would replay the H2D copy from a transient buffer.
            assert not torch.cuda.is_current_stream_capturing()
            ptrs = async_tensor_h2d(
                [t.data_ptr() for t in caches + scales], kv.device, torch.int64
            )
            offs = async_tensor_h2d(list(offsets), kv.device, torch.int64)
            scale_ptrs = ptrs[len(caches) :] if fp8 else None
            self._tables = (ptrs[: len(caches)], scale_ptrs, offs)
            self._key = key
        assert self._tables is not None
        cache_ptrs, scale_ptrs, slot_offsets = self._tables
        target = cache.view(fp8) if fp8 else cache
        if rows:
            _context_kv_per_layer_kernel[(triton.cdiv(rows, 4), layers * heads)](
                kv,
                weight,
                positions,
                rope,
                cache_ptrs,
                target,
                scale_ptrs,
                base,
                slot_offsets,
                rows,
                num_slots,
                layers,
                heads,
                dim,
                target.stride(0),
                target.stride(1),
                target.stride(2),
                target.shape[2],
                eps,
                fp8 is not None,
                torch.finfo(target.dtype).max if fp8 else 0.0,
                triton.next_power_of_2(dim),
                num_warps=4,
                enable_fp_fusion=False,
            )
