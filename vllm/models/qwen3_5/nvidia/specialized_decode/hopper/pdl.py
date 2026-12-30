# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The per-op comparison arm: each op of a decoder layer as its own kernel,
chained with programmatic dependent launch (PDL) where the kernel supports it.

The persistent kernels of this decode are measured against this arm: the best
one-kernel-per-op path, every boundary a PDL edge, each kernel's weights
streamed before its `griddepcontrol.wait`. It grows op by op as per-op kernels
land; ops without a PDL-capable kernel yet run the stock kernel (a full
dependency in the graph).

Stages, by policy name (`runtime/registry.py`):

- `pdl` (GDN, attention): the input norm (residual add, Gemma RMSNorm) fused
  with the block-FP8 quantization of the in-projection's input
  (`gemma_add_rms_norm_quant`, Triton, PDL); the block-FP8 projections on the
  SM90 decode GEMM (`hopper/gemm`, PDL, weights issued before the wait),
  reading the weights and scales the engine holds; the attention output gate
  fused with the o_proj quantization (`hopper/attention`). The token mixers
  in between run as the stock module runs them. Each projection runs on the
  decode GEMM up to the token count where it measured faster than the stock
  linear with its own input quantization (`_GRID_MAX_TOKENS`); above it, the
  projection and its input quantization run as the stock layer runs them.
- `pdl_cute` (GDN): plus the persistent verify core of `hopper/gdn` (conv
  update, gates, ReplaySSM verify, gated norm) in place of the stock core.
- `pdl_glue` (attention): plus one front kernel (q/k norm, RoPE, FP8 query,
  FP8 KV insert) in place of the stock three.

The MoE block runs the stock kernels.

Activation scales follow the engine's own linear at the same token count
(`BlockFp8Linear.scale_ue8m0`): UE8M0 (power-of-two) from 32 rows when the
engine runs DeepGEMM E8M0, fp32 (`amax / 448`) below 32 rows and otherwise.
"""

import torch

from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    _BA_PROJ_OVERLAP_MAX_TOKENS,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
)
from vllm.utils.multi_stream_utils import execute_in_parallel
from vllm.utils.torch_utils import _encode_layer_name

from ....common.fused_gdn_gated_norm import fused_gdn_gated_rms_norm
from ...ops.fused_norm_quant import gemma_add_rms_norm_quant
from ..runtime.stages import Stage

# The grid kernel's best measured variant per (N, K) and token count on H200
# (cold L2, CUDA graph): (largest token count, row_wgs, block_t, stages,
# split_k). Shapes not listed take the GEMM package's default dispatch.
_MEASURED: dict[tuple[int, int], tuple[tuple[int, int, int, int, int], ...]] = {
    # GDN in_proj_qkvz
    (12288, 2048): (
        (8, 1, 8, 10, 1),
        (16, 1, 16, 9, 1),
        (32, 1, 32, 8, 1),
        (64, 1, 64, 6, 1),
        (256, 1, 128, 3, 1),
        (1024, 2, 128, 3, 1),
    ),
    # attention qkv_proj (q + gate, k, v)
    (9216, 2048): (
        (8, 1, 8, 10, 1),
        (16, 1, 16, 9, 1),
        (32, 1, 32, 8, 1),
        (64, 2, 64, 4, 1),
        (1024, 1, 128, 3, 1),
    ),
    # GDN out_proj, attention o_proj
    (2048, 4096): (
        (8, 1, 8, 8, 4),
        (16, 1, 16, 9, 2),
        (32, 1, 32, 8, 2),
        (64, 1, 64, 6, 2),
        (256, 1, 128, 8, 2),
        (512, 1, 128, 3, 1),
        (1024, 2, 128, 3, 1),
    ),
}


def _measured_dispatch(tokens: int, n: int, k: int, sms: int):
    from .gemm import GemmConfig
    from .gemm.linear import default_config

    table = _MEASURED.get((n, k))
    if table is None:
        return default_config(tokens, n, k, sms)
    _, row_wgs, block_t, stages, split_k = next(
        (row for row in table if tokens <= row[0]), table[-1]
    )
    return "grid", GemmConfig(
        row_wgs=row_wgs, block_t=block_t, stages=stages, split_k=split_k
    )


# The largest token count at which the grid kernel measured faster than the
# stock linear with its own input quantization, per (N, K) on H200 (CUDA
# graph). Above it, the `pdl` stages run the projection as the stock layer
# does. Shapes not listed run on the grid kernel at every token count.
_GRID_MAX_TOKENS: dict[tuple[int, int], int] = {
    (12288, 2048): 64,  # GDN in_proj_qkvz
    (9216, 2048): 64,  # attention qkv_proj
    (2048, 4096): 256,  # GDN out_proj, attention o_proj
}


def _on_grid(linear, tokens: int) -> bool:
    """Whether the `pdl` stages run `linear` (a `BlockFp8Linear`) on the
    grid kernel at `tokens` rows."""
    cap = _GRID_MAX_TOKENS.get((linear.n, linear.k))
    return cap is None or tokens <= cap


def _grid_widths(linear, tokens) -> tuple[int, ...]:
    """The token counts of `tokens` at which the `pdl` stages run `linear`
    on the grid kernel."""
    return tuple(m for m in tokens if _on_grid(linear, m))


def _stock(linear):
    """The engine's `linear` as the stock layer calls it: on a bf16 input (it
    quantizes) or on the `QuantizedActivation` the stock norm made for it."""
    return lambda x: linear(x)[0]


def _linear_unsupported(linear, name: str) -> list[str]:
    from .gemm.linear import BlockFp8Linear

    return [f"{name}: {reason}" for reason in BlockFp8Linear.unsupported(linear)]


def _dispatch_unsupported(layer, widths, name: str) -> list[str]:
    """Every grid config the stage would launch for `layer` at `widths` that
    is not valid or cannot launch on this device."""
    from .gemm.linear import BlockFp8Linear

    if not widths:
        return []
    reasons = BlockFp8Linear.unsupported(
        layer, tokens=widths, dispatch=_measured_dispatch
    )
    return [f"{name}: {reason}" for reason in reasons]


def _linear(linear):
    from .gemm.linear import BlockFp8Linear

    return BlockFp8Linear(linear, dispatch=_measured_dispatch)


def _quantized(codes, scales, like: torch.Tensor) -> QuantizedActivation:
    return QuantizedActivation(
        data=codes,
        scale=scales,
        orig_dtype=like.dtype,
        orig_shape=like.shape,
        quant_key=kFp8Dynamic128Sym,
    )


def _norm_quant(norm, x, residual, linear, write_y=False):
    """Residual add + Gemma RMSNorm + per-token-group (128) FP8 quantization
    for `linear` (a `BlockFp8Linear`, whose scale format it follows), as
    `forward_fused` returns it: (quantized activation, normed bf16 or None,
    residual)."""
    eps = norm.variance_epsilon
    codes, scales, y = gemma_add_rms_norm_quant(
        x,
        residual,
        norm.weight,
        eps,
        None,
        kFp8Dynamic128Sym,
        write_y,
        use_ue8m0=linear.scale_ue8m0(x.shape[0]),
    )
    return _quantized(codes, scales, x), y, x if residual is None else residual


def _warm_norm_quant(norm, linear, tokens, write_y: bool) -> None:
    for m in tokens:
        x = torch.zeros((m, linear.k), dtype=torch.bfloat16, device=norm.weight.device)
        _norm_quant(norm, x, torch.zeros_like(x), linear, write_y)


class PdlGdn(Stage):
    """The GDN mixer with its input norm, quantization and projections as PDL
    kernels, and the stock ReplaySSM core and gated norm between them."""

    # No CTA waits on another outside its cluster: the decode GEMM splits K
    # inside one thread-block cluster (per-tile grid) or sums partial tiles in
    # the last CTA to arrive (persistent stream-K); the norm and quantization
    # kernels are Triton grids, and the core is the stock one.
    needs_all_sms = False

    @classmethod
    def unsupported(cls, layer):
        attn = layer.linear_attn
        reasons = _linear_unsupported(attn.in_proj_qkvz, "in_proj_qkvz")
        reasons += _linear_unsupported(attn.out_proj, "out_proj")
        if attn.gqa_interleaved_layout:
            reasons.append("the interleaved (Qwen3-Next) GDN projection layout")
        if attn.tp_size != 1:
            reasons.append("tensor-parallel GDN")
        if getattr(attn, "enable_fused_gdn_spec_decode", False):
            reasons.append("the packed fused GDN spec-decode core")
        if attn._fused_gdn_gated_rms_norm is None:
            reasons.append("a GDN without the fused gated RMSNorm")
        return reasons

    def __init__(self, decode, layer, tokens):
        super().__init__(decode, layer, tokens)
        attn = layer.linear_attn
        self.qkvz = _linear(attn.in_proj_qkvz)
        self.out_proj = _linear(attn.out_proj)
        self.qkv_size = attn.key_dim * 2 + attn.value_dim
        self.z_size = attn.value_dim

    def _quant_out(self, x):
        codes, scales = per_token_group_quant_fp8(
            x,
            128,
            column_major_scales=True,
            tma_aligned_scales=True,
            use_ue8m0=self.out_proj.scale_ue8m0(x.shape[0]),
        )
        return _quantized(codes, scales, x)

    def _grid_tokens(self, linear) -> tuple[int, ...]:
        """The token counts at which `__call__` runs `linear` on the grid
        kernel: up to its cap for this class's `__call__`, every count for a
        subclass with its own `__call__` unless it overrides this."""
        if type(self).__call__ is not PdlGdn.__call__:
            return self.tokens
        return _grid_widths(linear, self.tokens)

    def prepare_kv(self):
        attn = self.layer.linear_attn
        reasons = _dispatch_unsupported(
            attn.in_proj_qkvz, self._grid_tokens(self.qkvz), "in_proj_qkvz"
        )
        return reasons + _dispatch_unsupported(
            attn.out_proj, self._grid_tokens(self.out_proj), "out_proj"
        )

    def warmup(self):
        layer = self.layer
        attn = layer.linear_attn
        qkvz_widths = self._grid_tokens(self.qkvz)
        out_widths = self._grid_tokens(self.out_proj)
        _warm_norm_quant(layer.input_layernorm, self.qkvz, qkvz_widths, True)
        self.qkvz.prepare(qkvz_widths)
        self.out_proj.prepare(out_widths)
        device = attn.norm.weight.device
        for m in out_widths:
            x = torch.zeros((m, attn.value_dim), dtype=torch.bfloat16, device=device)
            self._quant_out(x)

    def __call__(self, x, residual, step):
        layer = self.layer
        attn = layer.linear_attn
        tokens = x.shape[0]
        if _on_grid(self.qkvz, tokens):
            qa, y, residual = _norm_quant(
                layer.input_layernorm, x, residual, self.qkvz, write_y=True
            )
            qkvz = self.qkvz
        else:
            qa, y, residual = layer.input_layernorm.forward_fused(
                x, residual, attn.in_proj_qkvz, write_y=True
            )
            qa = y if qa is None else qa
            qkvz = _stock(attn.in_proj_qkvz)
        # in_proj_ba (bf16) stays on the stock linear, overlapped on the aux
        # stream as the stock layer does.
        if attn._ba_stream is None or tokens > _BA_PROJ_OVERLAP_MAX_TOKENS:
            mixed_qkvz = qkvz(qa)
            ba = attn.in_proj_ba(y)[0]
        else:
            start, done = attn._ba_events
            mixed_qkvz, (ba,) = execute_in_parallel(
                lambda: qkvz(qa),
                [lambda: attn.in_proj_ba(y)[0]],
                start,
                [done],
                [attn._ba_stream],
                enable=True,
            )
        out = self._mix(mixed_qkvz, ba, step)
        if _on_grid(self.out_proj, tokens):
            return self.out_proj(self._quant_out(out)), residual
        return attn.out_proj(out)[0], residual

    def _mix(self, mixed_qkvz, ba, step):
        """The token mixer between the projections: conv update, gates,
        ReplaySSM core and gated norm; returns the bf16 `[tokens, value_dim]`
        input of `out_proj`."""
        attn = self.layer.linear_attn
        tokens = mixed_qkvz.shape[0]
        mixed_qkv, z = mixed_qkvz.split([self.qkv_size, self.z_size], dim=-1)
        b, a = attn.split_ba(ba)
        core = torch.empty(
            (tokens, attn.num_v_heads, attn.head_v_dim),
            dtype=mixed_qkvz.dtype,
            device=mixed_qkvz.device,
        )
        torch.ops.vllm.qwen_gdn_attention_core(
            mixed_qkv, b, a, core, layer_name=_encode_layer_name(attn.prefix)
        )
        out = core.view(tokens, -1)
        fused_gdn_gated_rms_norm(
            x=out,
            z=z,
            weight=attn.norm.weight,
            out=out,
            eps=attn.norm.eps,
            num_v_heads=attn.num_v_heads,
            head_v_dim=attn.head_v_dim,
            norm_before_gate=attn.norm.norm_before_gate,
            activation=attn.norm.activation,
        )
        return out


class PdlCuteGdn(PdlGdn):
    """`PdlGdn` with the persistent verify core of `hopper/gdn` (conv update,
    gates, ReplaySSM verify and gated norm in one PDL launch) in place of the
    stock core and gated norm."""

    # The verify core's vsplit form, which `verify_form` picks for 1-2 requests
    # of 8 tokens, has each even item wait on its odd partner's pair flag
    # (`gdn/verify_cute`): every CTA of its grid must be resident at once.
    needs_all_sms = True

    @classmethod
    def unsupported(cls, layer):
        from .gdn.stage import CuteGdn

        reasons = super().unsupported(layer)
        return reasons + [r for r in CuteGdn.unsupported(layer) if r not in reasons]

    def __init__(self, decode, layer, tokens):
        from .gdn.stage import CuteGdn

        super().__init__(decode, layer, tokens)
        # The core's fp32 parameter copies and cache checks.
        self.core = CuteGdn(decode, layer, tokens)

    def process_weights_after_loading(self):
        self.core.process_weights_after_loading()

    def prepare_kv(self):
        return super().prepare_kv() + self.core.prepare_kv()

    def warmup(self):
        super().warmup()
        self.core.warmup()

    def _mix(self, mixed_qkvz, ba, step):
        from .gdn.verify_cute import HV, V, gdn_verify_cute

        attn = self.layer.linear_attn
        core = self.core
        md = step.metadata[attn.prefix]
        n = md.num_spec_decodes
        cache = attn.kv_cache
        out = torch.empty(
            (mixed_qkvz.shape[0], HV * V),
            dtype=torch.bfloat16,
            device=mixed_qkvz.device,
        )
        gdn_verify_cute(
            mixed_qkvz,
            ba,
            core.conv_w,
            cache[0],
            md.num_accepted_tokens,
            core.a_log,
            core.dt_bias,
            core.norm_w,
            cache[1],
            cache[2],
            cache[3],
            cache[4],
            cache[5],
            md.spec_state_indices_tensor[:n, 0],
            md.spec_query_start_loc[: n + 1],
            out,
            max_query_len=step.q,
            logical_window=attn.replayssm_buffer_len,
            scale=attn.head_k_dim**-0.5,
            norm_eps=attn.norm.eps,
        )
        return out


class PdlAttention(Stage):
    """The gated full attention with its input norm, quantization and
    projections as PDL kernels, the output gate fused with the o_proj
    quantization (`hopper/attention`, PDL, the gate read in place), and the
    stock q/k norm + RoPE, KV insert and attention between."""

    # As `PdlGdn`: the decode GEMM and Triton kernels around the stock ones.
    needs_all_sms = False

    @classmethod
    def unsupported(cls, layer):
        attn = layer.self_attn
        reasons = _linear_unsupported(attn.qkv_proj, "qkv_proj")
        reasons += _linear_unsupported(attn.o_proj, "o_proj")
        if not getattr(attn, "attn_output_gate", False):
            reasons.append("attention without the output gate")
        if not getattr(attn, "use_fused_qk_norm_rope_gate", False):
            reasons.append("attention without the fused q/k norm + RoPE + gate")
        if attn.head_dim % 128 or attn.head_dim & (attn.head_dim - 1):
            reasons.append(f"head_dim {attn.head_dim} (not a power of two >= 128)")
        return reasons

    def __init__(self, decode, layer, tokens):
        super().__init__(decode, layer, tokens)
        attn = layer.self_attn
        self.qkv = _linear(attn.qkv_proj)
        self.o_proj = _linear(attn.o_proj)

    def _grid_tokens(self, linear) -> tuple[int, ...]:
        """As `PdlGdn._grid_tokens`, for this class's `__call__`."""
        if type(self).__call__ is not PdlAttention.__call__:
            return self.tokens
        return _grid_widths(linear, self.tokens)

    def prepare_kv(self):
        attn = self.layer.self_attn
        reasons = _dispatch_unsupported(
            attn.qkv_proj, self._grid_tokens(self.qkv), "qkv_proj"
        )
        return reasons + _dispatch_unsupported(
            attn.o_proj, self._grid_tokens(self.o_proj), "o_proj"
        )

    def warmup(self):
        attn = self.layer.self_attn
        qkv_widths = self._grid_tokens(self.qkv)
        o_widths = self._grid_tokens(self.o_proj)
        _warm_norm_quant(self.layer.input_layernorm, self.qkv, qkv_widths, False)
        self.qkv.prepare(qkv_widths)
        self.o_proj.prepare(o_widths)
        device = self.qkv.weight.device
        for m in o_widths:
            qkv = torch.zeros((m, self.qkv.n), dtype=torch.bfloat16, device=device)
            out = torch.zeros(
                (m, attn.num_heads * attn.head_dim), dtype=torch.bfloat16, device=device
            )
            self._gate(out, qkv)

    def _attend(self, qkv, step):
        """q/k norm, RoPE, KV insert and attention of the `qkv_proj` output;
        returns the bf16 `[tokens, heads * head_dim]` attention output."""
        attn = self.layer.self_attn
        q, k, v, _ = attn._project_qkv_gate(qkv, step.positions)
        return attn.attn(q, k, v)

    def _gate(self, out, qkv):
        from .attention import gate_quant

        attn = self.layer.self_attn
        codes, scales = gate_quant(
            out,
            qkv,
            num_q_heads=attn.num_heads,
            head_dim=attn.head_dim,
            use_ue8m0=self.o_proj.scale_ue8m0(out.shape[0]),
        )
        return _quantized(codes, scales, out)

    def _stock_gate(self, out, qkv):
        """The stock module's output gate for o_proj: `out * sigmoid(gate)`,
        quantized as the stock module quantizes it. The gate is copied out of
        `qkv` first (the stock q/k norm kernel writes it out instead)."""
        attn = self.layer.self_attn
        tokens = out.shape[0]
        gate = qkv[:, : 2 * attn.q_size].view(tokens, attn.num_heads, 2, -1)
        gate = gate[:, :, 1].reshape(tokens, attn.q_size)
        if not attn.use_fused_output_gate:
            return out * torch.sigmoid(gate)
        key = get_input_quant_key(attn.o_proj)
        if key != kFp8Dynamic128Sym:
            return fused_sigmoid_gate_mul(out, gate)[0]
        data, scale = fused_sigmoid_gate_mul(out, gate, None, key)
        return QuantizedActivation(
            data=data,
            scale=scale,
            orig_dtype=out.dtype,
            orig_shape=out.shape,
            quant_key=key,
        )

    def __call__(self, x, residual, step):
        layer = self.layer
        attn = layer.self_attn
        tokens = x.shape[0]
        if _on_grid(self.qkv, tokens):
            qa, _, residual = _norm_quant(layer.input_layernorm, x, residual, self.qkv)
            qkv = self.qkv(qa)
        else:
            qa, y, residual = layer.input_layernorm.forward_fused(
                x, residual, attn.qkv_proj
            )
            qkv = attn.qkv_proj(y if qa is None else qa)[0]
        out = self._attend(qkv, step)
        if _on_grid(self.o_proj, tokens):
            return self.o_proj(self._gate(out, qkv)), residual
        return attn.o_proj(self._stock_gate(out, qkv))[0], residual


class PdlGlueAttention(PdlAttention):
    """`PdlAttention` with one front kernel of `hopper/attention` (q/k norm,
    RoPE, FP8 query, FP8 KV insert; PDL) in place of the stock three, and the
    backend's attention kernel called on the FP8 query."""

    # The front kernel is a Triton grid of (token, head) programs.
    needs_all_sms = False

    @classmethod
    def unsupported(cls, layer):
        inner = layer.self_attn.attn
        reasons = super().unsupported(layer)
        backend = inner.attn_backend.get_name()
        if backend != "FLASH_ATTN":
            reasons.append(
                f"the {backend} attention backend (the front needs FLASH_ATTN)"
            )
        if not str(inner.kv_cache_dtype).startswith("fp8"):
            reasons.append(f"a {inner.kv_cache_dtype} KV cache (the front writes FP8)")
        if inner.query_quant is None:
            reasons.append("an attention kernel that does not take an FP8 query")
        return reasons

    def _front(self, qkv, positions, key_cache, value_cache, slot_mapping):
        from .attention import attention_front

        attn = self.layer.self_attn
        inner = attn.attn
        rope = attn.rotary_emb
        mrope_section = getattr(rope, "mrope_section", None)
        if positions.ndim == 2 and not mrope_section:
            positions = positions[0]
        return attention_front(
            qkv,
            attn.q_norm.weight,
            attn.k_norm.weight,
            rope.cos_sin_cache,
            positions,
            key_cache,
            value_cache,
            slot_mapping,
            inner._q_scale,
            inner._k_scale,
            inner._v_scale,
            eps=attn.q_norm.variance_epsilon,
            num_q_heads=attn.num_heads,
            num_kv_heads=attn.num_kv_heads,
            head_dim=attn.head_dim,
            rotary_dim=rope.rotary_dim,
            mrope_section=mrope_section if positions.ndim == 2 else None,
        )

    @staticmethod
    def _cache_views(kv_cache, head_dim):
        """FLASH_ATTN `[blocks, kv heads, block_size, 2 * head_dim]` -> FP8
        K and V views `[blocks, block_size, kv heads, head_dim]`."""
        from vllm.platforms import current_platform

        fp8 = current_platform.fp8_dtype()
        k, v = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
        return k.view(fp8), v.view(fp8)

    def warmup(self):
        super().warmup()
        attn = self.layer.self_attn
        device = self.qkv.weight.device
        # A two-block stand-in with the cache's per-block layout, so the front
        # compiles for the stride pattern it is captured with; no slot is
        # written.
        cache = attn.attn.kv_cache
        block_size = (
            cache.shape[2] if torch.is_tensor(cache) and cache.ndim == 4 else 16
        )
        stand_in = torch.zeros(
            (2, attn.num_kv_heads, block_size, 2 * attn.head_dim),
            dtype=torch.uint8,
            device=device,
        )
        key_cache, value_cache = self._cache_views(stand_in, attn.head_dim)
        # M-RoPE models' target layers get [3, tokens] positions; an MTP
        # drafter's layer gets [tokens] (text positions).
        mrope = getattr(attn.rotary_emb, "mrope_section", None)
        for m in self.tokens:
            qkv = torch.zeros((m, self.qkv.n), dtype=torch.bfloat16, device=device)
            positions = torch.zeros((3, 4096), dtype=torch.int64, device=device)
            slots = torch.full((m,), -1, dtype=torch.int64, device=device)
            variants = [positions[0, :m]] + ([positions[:, :m]] if mrope else [])
            for pos in variants:
                self._front(qkv, pos, key_cache, value_cache, slots)

    def _attend(self, qkv, step):
        from vllm.model_executor.layers.attention.attention import (
            get_attention_context,
            unified_attention_with_output,
        )

        attn = self.layer.self_attn
        inner = attn.attn
        nq, nkv, hd = attn.num_heads, attn.num_kv_heads, attn.head_dim
        _, _, kv_cache, slot_mapping = get_attention_context(inner.layer_name)
        key_cache, value_cache = self._cache_views(kv_cache, hd)
        q8 = self._front(qkv, step.positions, key_cache, value_cache, slot_mapping)
        tokens = qkv.shape[0]
        out = torch.empty((tokens, nq, hd), dtype=qkv.dtype, device=qkv.device)
        # The new K/V rows are in the cache already; on this path the backend
        # reads the cache only (k and v are views it does not read).
        kv = qkv[:, 2 * nq * hd :]
        unified_attention_with_output(
            q8,
            kv[:, : nkv * hd].view(tokens, nkv, hd),
            kv[:, nkv * hd : 2 * nkv * hd].view(tokens, nkv, hd),
            out,
            inner.layer_name,
        )
        return out.view(tokens, nq * hd)
