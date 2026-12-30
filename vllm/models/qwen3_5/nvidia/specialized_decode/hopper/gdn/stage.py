# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GDN mixer stage with the fused verify core.

Same as the stock mixer (input norm + block-FP8 quant, `in_proj_qkvz`,
`in_proj_ba`, `out_proj`), but the core of a verify step, i.e. conv update,
gates, ReplaySSM verify and gated RMSNorm, is one `gdn_verify_cute` launch in
place of `causal_conv1d_update` + `gdn_replayssm_verify` +
`fused_gdn_gated_rms_norm`. It reads and writes the same caches, so the
runner's ReplaySSM postprocess, materialize and prefix caching are unchanged.
"""

import torch

from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn_mod

from ...runtime.stages import Stage
from .verify_cute import (
    CONV_DIM,
    HV,
    H,
    K,
    V,
    _compiled,
    gdn_verify_cute,
    prepare_state_map,
    verify_form,
)

# The core's compile-time limits.
_MAX_QUERY = 8
_MAX_WINDOW = 16


def _core_unsupported(layer) -> list[str]:
    attn = layer.linear_attn
    checks = [
        (attn.tp_size != 1, "tensor parallelism"),
        (attn.gqa_interleaved_layout, "the interleaved (Qwen3-Next) qkvz layout"),
        (
            (attn.num_k_heads, attn.num_v_heads, attn.head_k_dim, attn.head_v_dim)
            != (H, HV, K, V),
            "GDN heads other than 16 key / 32 value heads of dim 128",
        ),
        (attn.conv_kernel_size != 4, "a conv width other than 4"),
        (attn.activation != "silu", "a conv activation other than SiLU"),
        (attn.conv1d.bias is not None, "a conv bias"),
        (not attn.norm.norm_before_gate, "the gated norm applied after the gate"),
        (not attn.use_replayssm, "GDN without ReplaySSM"),
    ]
    return [why for bad, why in checks if bad]


def _cache_reasons(stage) -> list[str]:
    """The bound caches' layout and the core's limits on the verify shape."""
    attn = stage.layer.linear_attn
    cache = attn.kv_cache
    if not isinstance(cache, (tuple, list)) or len(cache) != 6:
        return []  # the runtime's cache check names this
    reasons = []
    conv, state = cache[0], cache[1]
    if (
        conv.dtype != torch.bfloat16
        or conv.stride(-1) != 1
        or conv.shape[-1] != CONV_DIM
    ):
        reasons.append("a GDN conv state other than bf16 [slots, rows, 8192]")
    if state.dtype != torch.float16 or state.stride()[1:] != (V * K, K, 1):
        reasons.append("a GDN checkpoint other than fp16 [slots, 32, 128, 128]")
    q, window, rows = stage.decode.q, attn.replayssm_buffer_len, cache[2].shape[2]
    if not (1 <= q <= _MAX_QUERY and window <= _MAX_WINDOW and window + q <= rows):
        reasons.append(
            f"a verify of {q} tokens with a ReplaySSM window of {window} in "
            f"{rows} ring rows (the GDN core takes up to {_MAX_QUERY} tokens "
            f"and a window of up to {_MAX_WINDOW})"
        )
    if not reasons:
        prepare_state_map(state)  # the TMA map must exist before graph capture
    return reasons


def _run_core(core, mixed_qkvz, ba, step, out, **fused):
    attn = core.layer.linear_attn
    md = step.metadata[attn.prefix]
    n = md.num_spec_decodes
    cache = attn.kv_cache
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
        **fused,
    )


class CuteGdn(Stage):
    """GDN mixer whose verify core is the persistent CuTe DSL kernel."""

    def __init__(self, decode, layer, tokens):
        super().__init__(decode, layer, tokens)
        self.process_weights_after_loading()

    @classmethod
    def unsupported(cls, layer):
        return _core_unsupported(layer)

    def process_weights_after_loading(self):
        attn = self.layer.linear_attn
        self.conv_w = attn.conv1d.weight.detach().view(CONV_DIM, 4).contiguous()
        self.a_log = attn.A_log.detach().float().contiguous()
        self.dt_bias = attn.dt_bias.detach().float().contiguous()
        self.norm_w = attn.norm.weight.detach().float().contiguous()

    def prepare_kv(self):
        return _cache_reasons(self)

    def warmup(self):
        # Compile the core for this decode's query length, in the form each
        # token count runs, before any capture.
        attn = self.layer.linear_attn
        rows, q = attn.kv_cache[2].shape[2], self.decode.q
        forms = {verify_form(m // q, q) for m in self.tokens}
        for two_cta, vsplit in forms:
            _compiled(
                q, rows, attn.replayssm_buffer_len, two_cta=two_cta, vsplit=vsplit
            )
        if any(vsplit for _, vsplit in forms):
            # vsplit's TMA map and pair flags, before any capture
            prepare_state_map(attn.kv_cache[1], vsplit=True)

    def _mix(self, x, residual):
        """The input norm and the two input projections:
        `(mixed_qkvz, ba, residual)`."""
        layer = self.layer
        attn = layer.linear_attn
        qkvz_input, hidden, residual = layer.input_layernorm.forward_fused(
            x, residual, attn.in_proj_qkvz, write_y=True
        )
        qkvz_in = hidden if qkvz_input is None else qkvz_input
        tokens = hidden.size(0)
        if attn._ba_stream is None:
            mixed_qkvz, _ = attn.in_proj_qkvz(qkvz_in)
            ba, _ = attn.in_proj_ba(hidden)
        else:
            start, done = attn._ba_events
            mixed_qkvz, (ba,) = gdn_mod.execute_in_parallel(
                lambda: attn.in_proj_qkvz(qkvz_in)[0],
                [lambda: attn.in_proj_ba(hidden)[0]],
                start,
                [done],
                [attn._ba_stream],
                enable=tokens <= gdn_mod._BA_PROJ_OVERLAP_MAX_TOKENS
                and torch.cuda.is_current_stream_capturing(),
            )
        return mixed_qkvz, ba, residual

    def __call__(self, x, residual, step):
        mixed_qkvz, ba, residual = self._mix(x, residual)
        out = torch.empty(
            mixed_qkvz.size(0), HV * V, device=x.device, dtype=torch.bfloat16
        )
        _run_core(self, mixed_qkvz, ba, step, out)
        output, _ = self.layer.linear_attn.out_proj(out)
        return output, residual
