# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The PDL GDN mixer with the layer's neighbours folded into the verify core.

`PdlFusedGdn` is the PDL mixer of `hopper/pdl.py` (`PdlCuteGdn`) whose core
also writes `out_proj`'s FP8 input (codes and scales exactly as
`per_token_group_quant_fp8` gives them), and computes `in_proj_ba` itself from
the normed rows up to `BA_IN_MAX_TOKENS` tokens.
"""

import torch

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn_mod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
)
from vllm.utils.deep_gemm import get_tma_aligned_size
from vllm.utils.multi_stream_utils import execute_in_parallel

from ..pdl import PdlCuteGdn, _norm_quant
from .stage import _run_core
from .verify_cute import HIDDEN, HV, V, _compiled, verify_form


def _ba_unsupported(layer) -> list[str]:
    ba = layer.linear_attn.in_proj_ba
    w = ba.weight
    if (
        not isinstance(getattr(ba, "quant_method", None), UnquantizedLinearMethod)
        or w.dtype != torch.bfloat16
        or tuple(w.shape) != (2 * HV, HIDDEN)
        or getattr(ba, "bias", None) is not None
    ):
        return ["an in_proj_ba other than an unquantized bf16 64 x 2048 linear"]
    return []


class PdlFusedGdn(PdlCuteGdn):
    """`PdlCuteGdn` whose core writes `out_proj`'s FP8 input itself and, up to
    `BA_IN_MAX_TOKENS` tokens, computes `in_proj_ba` from the normed rows."""

    # Above this, in_proj_ba inside the core costs more than the stock linear
    # on the aux stream (bf16 weight re-read per work item).
    BA_IN_MAX_TOKENS = 64

    @classmethod
    def unsupported(cls, layer):
        reasons = super().unsupported(layer)
        return reasons + [r for r in _ba_unsupported(layer) if r not in reasons]

    def __init__(self, decode, layer, tokens):
        super().__init__(decode, layer, tokens)
        self.w_ba = layer.linear_attn.in_proj_ba.weight.detach()

    def _qout(self, tokens: int) -> int:
        # out_proj's activation scale format at this M (fp32 below 32 rows)
        return 2 if self.out_proj.scale_ue8m0(tokens) else 1

    def warmup(self):
        super().warmup()
        attn = self.layer.linear_attn
        rows, window = attn.kv_cache[2].shape[2], attn.replayssm_buffer_len
        q = self.decode.q
        builds = {
            (m <= self.BA_IN_MAX_TOKENS, self._qout(m), *verify_form(m // q, q))
            for m in self.tokens
        }
        for ba_in, qout, two_cta, vsplit in builds:
            _compiled(
                q, rows, window, False, ba_in, qout, two_cta=two_cta, vsplit=vsplit
            )

    def __call__(self, x, residual, step):
        layer = self.layer
        attn = layer.linear_attn
        tokens = x.shape[0]
        qa, y, residual = _norm_quant(
            layer.input_layernorm, x, residual, self.qkvz, write_y=True
        )
        ba = None
        if tokens <= self.BA_IN_MAX_TOKENS:
            mixed_qkvz = self.qkvz(qa)
        elif attn._ba_stream is None or tokens > gdn_mod._BA_PROJ_OVERLAP_MAX_TOKENS:
            mixed_qkvz = self.qkvz(qa)
            ba = attn.in_proj_ba(y)[0]
        else:
            start, done = attn._ba_events
            mixed_qkvz, (ba,) = execute_in_parallel(
                lambda: self.qkvz(qa),
                [lambda: attn.in_proj_ba(y)[0]],
                start,
                [done],
                [attn._ba_stream],
                enable=True,
            )
        codes = torch.empty(
            (tokens, HV * V), dtype=torch.float8_e4m3fn, device=x.device
        )
        scales = torch.empty_strided(
            (tokens, HV),
            (1, get_tma_aligned_size(tokens, 4)),
            dtype=torch.float32,
            device=x.device,
        )
        fused = dict(out_q=codes, out_scale=scales, ue8m0=self._qout(tokens) == 2)
        if ba is None:
            fused.update(hidden=y, w_ba=self.w_ba)
        _run_core(self.core, mixed_qkvz, ba, step, None, **fused)
        qa_out = QuantizedActivation(
            data=codes,
            scale=scales,
            orig_dtype=x.dtype,
            orig_shape=codes.shape,
            quant_key=kFp8Dynamic128Sym,
        )
        return self.out_proj(qa_out), residual
