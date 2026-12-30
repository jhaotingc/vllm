# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gated full-attention mixer with one fused kernel between the
projections: input norm + quant and `qkv_proj` as `PdlAttention` runs them,
then `fused.py` (q/k norm, RoPE, FP8 KV insert, attention, split-KV combine,
output gate and o_proj's FP8 quantization) in one launch, then `o_proj`."""

from collections.abc import Sequence
from functools import cache

import torch

from vllm.logger import init_logger

from ...runtime.fault import fault_addresses
from ..pdl import PdlAttention, _norm_quant, _quantized
from . import fused

logger = init_logger(__name__)

MAX_Q = 8


# The o_proj input's scales follow the stock dense block-FP8 linear: below 32
# rows it hands bf16 to FlashInfer's swapAB GEMM, which quantizes with fp32
# scales; from 32 rows it quantizes with `per_token_group_quant_fp8` (UE8M0
# scales when DeepGEMM uses them) for DeepGEMM.
UE8M0_MIN_TOKENS = 32


def launch_config(
    requests: int, q: int, device_index: int | None = None
) -> tuple[int, int]:
    """(splits, row groups) for a graph width: split the KV of each
    (request, KV head) over up to 8 CTAs (one cluster), then split its query
    tokens over row groups, while the grid stays within one wave of SMs. The
    graph fixes both per width, whatever the context lengths at replay."""
    if device_index is None:
        device_index = torch.accelerator.current_device_index()
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    ctas = fused.HKV * requests
    s = 1
    while s < 8 and ctas * s * 2 <= sms:
        s *= 2
    g = 1
    while q % (2 * g) == 0 and ctas * s * g * 2 <= sms:
        g *= 2
    return s, g


def launches(q: int, tokens: Sequence[int]) -> list[tuple[int, int, int]]:
    """(tokens, requests, q) of every kernel launch the stage makes over the
    graph widths `tokens`: `q` tokens per request at the decode's q (when it
    is at most `MAX_Q`; past it the stage runs `PdlAttention`), and one."""
    qs = {q, 1} if q <= MAX_Q else {1}
    return [
        (m, m // r, r) for r in sorted(qs) for m in sorted(set(tokens)) if m % r == 0
    ]


@cache
def _resident_clusters(device_index: int, ctas: int) -> int:
    """Clusters of `ctas` CTAs the device runs at once, counted at one CTA an
    SM (conservative for smaller CTAs). 0 when no GPC has `ctas` SMs, as on a
    small MIG slice."""
    import cutlass.utils

    with torch.accelerator.device_index(device_index):
        return cutlass.utils.HardwareInfo(device_index).get_max_active_clusters(ctas)


def cluster_unfit(
    q: int, splits: int, groups: int, stages: int, loader: str, device_index: int
) -> str | None:
    """Why the kernel's cluster cannot launch on the device, or None. The
    `splits` CTAs of one (request, KV head, row group) form one thread-block
    cluster, which the hardware places inside one GPC."""
    if splits == 1 or _resident_clusters(device_index, splits) > 0:
        return None
    kern = fused.FusedAttentionDecode(
        q, splits, stages=stages, groups=groups, loader=loader
    )
    return (
        f"a cluster of {splits} CTAs x {(kern.smem_bytes + 1024) // 1024} KB "
        "of shared memory does not fit this device"
    )


def _widths(tokens: list[int]) -> str:
    if len(tokens) == 1:
        return str(tokens[0])
    return f"{tokens[0]}..{tokens[-1]} ({len(tokens)} widths)"


def _device_index(layer) -> int:
    weight = getattr(layer.self_attn.qkv_proj, "weight", None)
    index = weight.device.index if isinstance(weight, torch.Tensor) else None
    return torch.accelerator.current_device_index() if index is None else index


class FusedAttention(PdlAttention):
    """`PdlAttention` with the stock q/k norm + RoPE, KV insert, query quant,
    attention, combine, gate and o_proj quant replaced by one kernel.

    Numerics, each step at least as precise as the stock chain's:
    - the KV insert writes the same bytes as `fused_qk_rmsnorm_rope_gate` +
      `reshape_and_cache_flash`;
    - the query, after norm and RoPE, is fp16 (stock: E4M3, q_scale 1.0);
    - K and V are the cache's E4M3 codes, upcast exactly to fp16;
    - QK^T and PV accumulate in fp32; the softmax runs in fp32 (base-2
      exponent, running max and sum per split), and the probabilities are
      rounded to fp16 for PV (stock: P x 256 rounded to E4M3);
    - the split combine and the sigmoid gate run in fp32, with one bf16
      rounding of the gated output; o_proj's FP8 input and its 1x128 scales
      equal `per_token_group_quant_fp8` of that bf16 tensor, with fp32 scales
      below `UE8M0_MIN_TOKENS` rows and the linear's format from there, as
      the stock linear's activation scales.
    The kernel test declares the same steps (`declare_layer`)."""

    # Every KV tile is loaded after the PDL wait unless a subclass opts in:
    # forgetting the flag costs time, never correctness.
    prefetch_old_kv = False
    # How KV tiles reach shared memory (`fused.fused_attention_decode`), and
    # how many tiles are in flight per CTA. Two stages keep a CTA small enough
    # for two to share an SM, which hides each one's per-tile compute; at q4
    # this was the fastest at every batch measured (1 to 128 requests).
    loader = "tmap"
    stages = 2

    @classmethod
    def unsupported(cls, layer):
        reasons = super().unsupported(layer)
        attn = layer.self_attn
        inner = attn.attn
        rope = attn.rotary_emb
        backend = inner.attn_backend.get_name()
        if backend != "FLASH_ATTN":
            reasons.append(
                f"the {backend} attention backend (needs the FLASH_ATTN cache)"
            )
        if not str(inner.kv_cache_dtype).startswith("fp8"):
            reasons.append(f"a {inner.kv_cache_dtype} KV cache (the kernel reads FP8)")
        geometry = (attn.num_heads, attn.num_kv_heads, attn.head_dim)
        if geometry != (fused.HQ, fused.HKV, fused.D):
            reasons.append(f"(heads, kv heads, head_dim) {geometry}, not (16, 2, 256)")
        if getattr(rope, "rotary_dim", None) != fused.ROT:
            reasons.append(f"rotary_dim {getattr(rope, 'rotary_dim', None)}, not 64")
        if not getattr(rope, "is_neox_style", True):
            reasons.append("GPT-J style RoPE (the kernel rotates NeoX halves)")
        section = getattr(rope, "mrope_section", None)
        if section and not getattr(rope, "mrope_interleaved", False):
            reasons.append("non-interleaved M-RoPE sections")
        if getattr(inner, "sliding_window", None):
            reasons.append("sliding-window attention")
        return reasons

    @classmethod
    def launch_reasons(cls, layer, tokens: Sequence[int], q: int) -> list[str]:
        """The launches over the graph widths `tokens` whose cluster of split
        CTAs cannot launch on the layer's device (e.g. a MIG slice whose GPCs
        are smaller than the cluster), grouped per reason, or []."""
        device = _device_index(layer)
        failing: dict[str, list[int]] = {}
        for m, requests, r in launches(q, tokens):
            splits, groups = launch_config(requests, r, device)
            reason = cluster_unfit(r, splits, groups, cls.stages, cls.loader, device)
            if reason:
                failing.setdefault(f"q={r}: {reason}", []).append(m)
        return [
            f"fused attention at {_widths(ms)} tokens, {reason}"
            for reason, ms in failing.items()
        ]

    def __init__(self, decode, layer, tokens):
        super().__init__(decode, layer, tokens)
        # A drafter layer (`decode.draft`) never prefetches: its later passes
        # read K/V its earlier passes wrote in the same step.
        self.prefetch = self.prefetch_old_kv and not getattr(decode, "draft", False)
        # The record a wait that gives up writes (runtime/fault.py): taken at
        # the first launch (warmup), so building the stage allocates nothing.
        self.layer_idx = getattr(layer, "layer_idx", -1)
        self._fault = None
        self._weights()

    def _weights(self):
        attn = self.layer.self_attn
        # Gemma RMSNorm: x * (1 + w); the kernel takes the fp32 sum.
        self.qw1 = attn.q_norm.weight.float() + 1.0
        self.kw1 = attn.k_norm.weight.float() + 1.0

    def process_weights_after_loading(self):
        super().process_weights_after_loading()
        self._weights()

    def prepare_kv(self):
        """Every launch over this stage's graph widths whose cluster cannot
        launch on the layer's device (`launch_reasons`), for the decode's
        grouped refusal before anything is compiled or captured."""
        return super().prepare_kv() + self.launch_reasons(
            self.layer, self.tokens, self.decode.q
        )

    def _launch(self, qkv, positions, kv_cache, md, slot_mapping, q, out, scales):
        if self._fault is None:
            self._fault = fault_addresses(self.decode.shared, "attention core")
        attn = self.layer.self_attn
        inner = attn.attn
        rope = attn.rotary_emb
        section = getattr(rope, "mrope_section", None)
        if positions.ndim == 2 and not section:
            positions = positions[0]
        splits, groups = launch_config(qkv.shape[0] // q, q)
        fused.fused_attention_decode(
            qkv,
            positions,
            rope.cos_sin_cache,
            self.qw1,
            self.kw1,
            kv_cache,
            md.block_table,
            md.seq_lens,
            slot_mapping,
            out,
            scales,
            q=q,
            splits=splits,
            groups=groups,
            prefetch=self.prefetch,
            loader=self.loader,
            stages=self.stages,
            sm_scale=inner.impl.scale,
            k_scale=inner._k_scale_float,
            v_scale=inner._v_scale_float,
            eps=attn.q_norm.variance_epsilon,
            mrope_section=section if positions.ndim == 2 else None,
            ue8m0=self.o_proj.ue8m0 and qkv.shape[0] >= UE8M0_MIN_TOKENS,
            layer=self.layer_idx,
            fault=self._fault,
        )

    @staticmethod
    def _outputs(tokens, device):
        codes = torch.empty(
            (tokens, fused.HQ * fused.D), dtype=torch.float8_e4m3fn, device=device
        )
        t_pad = max(-(-tokens // 4) * 4, 4)
        scales = torch.empty(
            (fused.HQ * fused.D // 128, t_pad), dtype=torch.float32, device=device
        )
        return codes, scales

    def warmup(self):
        # `prepare_kv` names these first; this stops a caller that skipped it
        # before a launch fails with a less specific CUDA error.
        reasons = self.launch_reasons(self.layer, self.tokens, self.decode.q)
        if reasons:
            raise ValueError("; ".join(reasons))
        super().warmup()
        attn = self.layer.self_attn
        device = self.qkv.weight.device
        cache = attn.attn.kv_cache
        if isinstance(cache, (list, tuple)):
            cache = cache[0] if cache else None
        if not (
            isinstance(cache, torch.Tensor) and cache.ndim == 4 and cache.numel() > 0
        ):
            cache = None  # not allocated yet: compile against a stand-in page
        block_size = 1408
        if cache is not None:
            _, s_blk, s_tok, s_head, block_size = fused.kv_cache_geometry(cache)
            logger.info_once(
                "Fused attention reads an FP8 KV cache of shape %s: block size %d, "
                "byte strides %d (block), %d (token), %d (head)",
                tuple(cache.shape),
                block_size,
                s_blk,
                s_tok,
                s_head,
            )
            if self.loader == "tmap":
                # the cache's tensor map: built here, outside graph capture
                fused.kv_tensor_map(
                    cache, 16 * 4
                )  # tiles of the launcher's default 4 consumer warps
        # One empty request row per graph width: compiles each (q, splits)
        # variant; seq_len 0 reads and writes nothing.
        stand_in = torch.zeros(
            (1, fused.HKV, block_size, 2 * fused.D), dtype=torch.uint8, device=device
        )
        for m, n, q in launches(self.decode.q, self.tokens):
            md = _StandIn(
                torch.zeros((n, 1), dtype=torch.int32, device=device),
                torch.zeros((n,), dtype=torch.int32, device=device),
            )
            qkv = torch.zeros((m, self.qkv.n), dtype=torch.bfloat16, device=device)
            slots = torch.full((m,), -1, dtype=torch.int64, device=device)
            codes, scales = self._outputs(m, device)
            # M-RoPE [3, m] positions (the target model) and 1-D positions
            # (a drafter layer) share one compiled variant; run both.
            positions = torch.zeros((3, m), dtype=torch.int64, device=device)
            for pos in (positions, positions[0]):
                self._launch(qkv, pos, stand_in, md, slots, q, codes, scales)
        torch.accelerator.synchronize(device)

    def __call__(self, x, residual, step):
        from vllm.model_executor.layers.attention.attention import get_attention_context

        if step.q > MAX_Q:
            return super().__call__(x, residual, step)
        qa, _, residual = _norm_quant(self.layer.input_layernorm, x, residual, self.qkv)
        qkv = self.qkv(qa)
        inner = self.layer.self_attn.attn
        md, _, kv_cache, slot_mapping = get_attention_context(inner.layer_name)
        tokens = qkv.shape[0]
        assert md.seq_lens.shape[0] >= step.requests, (md.seq_lens.shape, step.requests)
        codes, scales = self._outputs(tokens, qkv.device)
        self._launch(
            qkv, step.positions, kv_cache, md, slot_mapping, step.q, codes, scales
        )
        like = torch.empty((tokens, fused.HQ * fused.D), dtype=qkv.dtype, device="meta")
        return self.o_proj(_quantized(codes, scales.t()[:tokens], like)), residual


class _StandIn:
    def __init__(self, block_table, seq_lens):
        self.block_table, self.seq_lens = block_table, seq_lens


class FusedTargetAttention(FusedAttention):
    """`FusedAttention` for the target model's decoder layers (the `layers`
    body), with the KV tiles of earlier steps loaded before the PDL wait."""

    # Safe here: in a planned pure-decode step nothing but this layer's own
    # kernel writes this layer's cache, and the kernel writes only this step's
    # tokens, which it orders before their loads. The KV of earlier tokens
    # was written by earlier steps (earlier graph launches, fully ordered).
    # Not for drafter layers: the MTP layer's later passes read K/V its
    # earlier passes wrote in the same step; `__init__` turns it off when the
    # stage is built for a drafter's decode.
    prefetch_old_kv = True
