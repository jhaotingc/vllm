# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode's DFlash drafter (`decode_backend=latency_specialized`).

The DFlash drafter of Qwen3.6-35B-A3B is the stock `DFlashQwen3ForCausalLM`:
six dense BF16 Qwen3 layers (five sliding-window and causal, the last full and
non-causal) run in one FULL CUDA graph per draft step: the context pass over
the previous step's verify rows (the `fc` projection of the target's hidden
states, then every layer's K/V into its cache), the query pass over `k + 1`
rows per request, then the draft lm_head.

What changes against the stock drafter, by variant (the specialized decode's
`policy["dflash"]` entry):

- glue: per layer, the q/k RMSNorm, RoPE and K/V cache insert run as
  the stock fused op (`dflash_qknorm_rope_kv_insert`) on the FLASH_ATTN cache as
  well; the stock model takes it on FlashInfer only, and both backends store the
  same `[blocks, heads, block_size, 2 * head_dim]` cache through the same view.
  The context K/V of every layer (K RMSNorm, RoPE, cache insert) is stored in
  one launch (`context_kv.PerLayerContextKVWriter`) with a slot mapping per
  layer; the stock one-launch writer needs a single shared mapping, and this
  drafter's sliding-window and full layers are in different KV cache groups.
  The query and cache bytes are bit-exact against the stock chain with the
  drafter's BF16 RoPE table (a table in another dtype is refused). The context
  store writes the bytes of the stock one-launch writer run once per KV cache
  group; against the stock chain, V is exact and a few in ten million K bytes
  differ, by up to a few FP8 codes (the chain's K RMSNorm sums in another order).
- gemm (summation order only): the BF16 linears and the fused context K/V
  projection run on FlashInfer's warp split-K at the decode row counts
  (`linears.TACTICS`), cuBLAS otherwise.

- layer (summation order only; opt-in until measured in the server): fused
  and, at up to 8 query rows (`layer.MAX_ROWS`), each layer's RMSNorms,
  residual adds and SiLU*mul inside its GEMMs (`layer.FusedQueryPass`): six
  kernels per layer, not nine. Above 8 rows the query pass is fused's. In a
  six-layer chain microbenchmark it beats fused at 6 and 8 rows, not above.

`"fused"` (the default) is glue and gemm, `"glue"` and `"gemm"` one each,
`"layer"` all three, `"stock"` the stock drafter class.

`register` makes vLLM build `SpecializedDFlashQwen3ForCausalLM` for the
`DFlashDraftModel` architecture in this process; `qwen3_dflash.py` is
unchanged. The specialized decode parses the variant once, with the rest of its
config (`specialized_decode_config`, which refuses an unknown one at startup
through `check_variant`), and calls `register` with it when a DFlash drafter is
configured, before the speculator loads the drafter. It also passes the setup
whose measured defaults chose the variant, if any, so this drafter's own
refusals name them as the specialized decode's do. Nothing here reads
`additional_config`.
"""

import torch

from vllm.compilation.decorators import ignore_torch_compile
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.model_executor.models.qwen3_dflash import (
    DFlashQwen3Attention,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)

from ..runtime import measured_note
from . import linears
from .context_kv import PerLayerContextKVWriter
from .layer import FusedQueryPass

logger = init_logger(__name__)

# The DFlash draft checkpoint's architecture (`ModelRegistry`).
DRAFT_ARCH = "DFlashDraftModel"
VARIANTS = ("stock", "glue", "gemm", "fused", "layer")


def register(variant: str = "fused", measured: str = "") -> None:
    """Serve the DFlash draft with `SpecializedDFlashQwen3ForCausalLM` of
    `variant` in this process (`ModelRegistry.register_model`, vLLM's
    model-class extension point), unless `variant` is `"stock"`. `measured`
    names the setup whose measured defaults chose `variant` (empty when a
    policy was given); the drafter's refusals name it. A draft class resolved
    earlier in this process (cached by `get_model_architecture`) is dropped so
    the load resolves again."""
    from vllm.model_executor.model_loader import utils as loader_utils
    from vllm.model_executor.models.registry import ModelRegistry

    reason = check_variant(variant)
    if reason is not None:
        raise ValueError(reason)
    if variant == "stock":
        return
    SpecializedDFlashQwen3Model.variant = variant
    SpecializedDFlashQwen3Model.measured = measured
    ModelRegistry.register_model(DRAFT_ARCH, SpecializedDFlashQwen3ForCausalLM)
    cached = loader_utils._MODEL_ARCH_BY_HASH
    for key, (cls, _) in list(cached.items()):
        if cls is DFlashQwen3ForCausalLM:
            del cached[key]


def check_variant(value: object) -> str | None:
    """Why `value` is not a DFlash drafter variant, or None if it is."""
    if value not in VARIANTS:
        return f"DFlash drafter variant {value!r}: expected one of {VARIANTS}"
    return None


def _fusable(attn: DFlashQwen3Attention) -> list[str]:
    """Every reason the stock fused q/k norm + RoPE + KV insert op cannot
    implement this layer's stock ops (`can_fuse_qknorm_rope_kv_insert` with
    the FLASH_ATTN cache admitted)."""
    inner, rope = attn.attn, attn.rotary_emb
    reasons = []
    backend = inner.attn_backend.get_name()
    if backend not in ("FLASH_ATTN", "FLASHINFER"):
        reasons.append(f"the {backend} attention backend")
    if inner.kv_sharing_target_layer_name is not None:
        reasons.append("a shared KV cache")
    if inner.impl.dcp_world_size != 1:
        reasons.append("decode context parallelism")
    if inner.kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3"):
        reasons.append(f"a {inner.kv_cache_dtype} KV cache")
    if attn.v_scale is not None:
        reasons.append("a value scale")
    if not all(type(n) is RMSNorm and n.has_weight for n in (attn.q_norm, attn.k_norm)):
        reasons.append("q/k norms other than a weighted RMSNorm")
    if not (
        isinstance(rope, RotaryEmbedding)
        and type(rope).forward_cuda is RotaryEmbedding.forward_cuda
        and rope.is_neox_style
        and rope.rotary_dim % 8 == 0
    ):
        reasons.append("RoPE other than the plain NeoX rotary embedding")
    elif rope.cos_sin_cache.dtype != attn.qkv_proj.weight.dtype:
        # The stock chain rotates with the table converted to the activations'
        # dtype (`_match_cos_sin_cache_dtype`); the fused op takes it as stored.
        reasons.append(f"a {rope.cos_sin_cache.dtype} RoPE table")
    if attn.head_dim not in (64, 128, 192, 256):
        reasons.append(f"head_dim {attn.head_dim}")
    return reasons


@ignore_torch_compile
class SpecializedDFlashQwen3Model(DFlashQwen3Model):
    """`DFlashQwen3Model` with the changes of its variant (module docstring).
    Runs eagerly inside the drafter's FULL CUDA graph, as the stock drafter's
    kernels are vLLM custom ops, not compiler-generated ones."""

    # Set by `register` before the drafter loads.
    variant: str = "fused"
    measured: str = ""
    _per_layer_writer: PerLayerContextKVWriter | None = None
    _kv_plan: dict[int, linears.Tactic] | None = None
    _query_pass: FusedQueryPass | None = None

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        name = self.variant
        self._glue = name in ("glue", "fused", "layer")
        self._gemm = name in ("gemm", "fused", "layer")
        self._layer = name == "layer"

    def _build_fused_kv_buffers(self) -> None:
        super()._build_fused_kv_buffers()
        if self._gemm:
            n = linears.install(self)
            kv = self._fused_kv_weight
            self._kv_plan = None if kv is None else linears.plan_for(*kv.shape)
            if kv is not None:
                linears.warm_up(kv, self._kv_plan)
            logger.info_once(
                "Specialized DFlash drafter: %d linears%s on the warp split-K GEMM",
                n,
                " and the context K/V projection" if self._kv_plan else "",
            )
        if not self._glue:
            return
        attns = [layer.self_attn for layer in self.layers]
        reasons = [f"layer {i}: {r}" for i, a in enumerate(attns) for r in _fusable(a)]
        if any(a.rotary_emb.rotary_dim != self._head_dim for a in attns):
            reasons.append("partial rotary (the context store rotates every dim)")
        reasons += PerLayerContextKVWriter.supports([a.attn for a in attns])
        if reasons:
            raise ValueError(
                f"The specialized DFlash drafter ({self.variant!r}) cannot fuse "
                "the q/k and context K/V glue of this drafter:\n  - "
                + "\n  - ".join(reasons)
                + measured_note(self.measured)
            )
        for attn in attns:
            attn.fuse_qknorm_rope_kv_insert = True
        self._per_layer_writer = PerLayerContextKVWriter()
        # The context store rotates in the activations' dtype, as the stock
        # chain, which converts the table on every call.
        self._rope_bf16 = self._rope_cos_sin_cache.to(torch.bfloat16)
        logger.info_once(
            "Specialized DFlash drafter: fused q/k norm + RoPE + KV insert in %d "
            "layers, one-launch context K/V store",
            len(attns),
        )
        if self._layer:
            built = FusedQueryPass.build(self)
            if isinstance(built, list):
                raise ValueError(
                    "The specialized DFlash drafter ('layer') cannot fuse the "
                    "layer glue into its GEMMs:\n  - "
                    + "\n  - ".join(built)
                    + measured_note(self.measured)
                )
            self._query_pass = built
            logger.info_once(
                "Specialized DFlash drafter: norms, residual adds and SiLU*mul "
                "fused into the layer GEMMs at up to %d query rows; above %d "
                "the query pass runs the 'fused' variant's kernels",
                built.max_rows,
                built.max_rows,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        fused = self._query_pass
        rows = input_ids.shape[0] if input_embeds is None else input_embeds.shape[0]
        if fused is not None and fused.serves(rows):
            return fused(input_ids, positions, input_embeds)
        return super().forward(input_ids, positions, input_embeds)

    def _project_context_kv_token_major(
        self,
        context_states: torch.Tensor,
        num_ctx: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> torch.Tensor:
        if self._kv_plan is not None and self._fused_kv_bias is None:
            normed = self._normalize_context_states(context_states)
            all_kv = linears.run(normed, self._fused_kv_weight, self._kv_plan)
            if all_kv is not None:
                return all_kv.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)
        return super()._project_context_kv_token_major(
            context_states, num_ctx, num_layers, num_kv_heads, head_dim
        )

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        writer = self._per_layer_writer
        per_layer = isinstance(context_slot_mapping, (list, tuple))
        if (
            writer is None
            or not per_layer
            or any(s is None for s in context_slot_mapping)
            or context_states.dtype != torch.bfloat16
        ):
            # One shared mapping (the stock writer, when it is built), a dummy
            # run or a dtype the store does not take: the stock chain.
            return super().precompute_and_store_context_kv(
                context_states, context_positions, context_slot_mapping
            )
        num_ctx = context_states.shape[0]
        all_kv = self._project_context_kv_token_major(
            context_states,
            num_ctx,
            self._num_attn_layers,
            self._num_kv_heads,
            self._head_dim,
        )
        writer(
            self._attn_layers,
            all_kv,
            self._k_norm_weights,
            context_positions,
            self._rope_bf16,
            list(context_slot_mapping),
            self._rms_norm_eps,
        )


class SpecializedDFlashQwen3ForCausalLM(DFlashQwen3ForCausalLM):
    """The stock DFlash drafter with the changes listed above, built in place
    of `DFlashQwen3ForCausalLM` (`register`). Same weights and names."""

    model_cls = SpecializedDFlashQwen3Model
