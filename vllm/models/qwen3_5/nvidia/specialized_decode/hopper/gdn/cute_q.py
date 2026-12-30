# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GDN mixer whose verify core writes `out_proj`'s FP8 input.

The stock block-FP8 `out_proj` (`FlashInferFp8DeepGemmDynamicBlockLinearKernel`)
runs DeepGEMM from 32 tokens on: it quantizes the core's bf16 output with
`per_token_group_quant_fp8` (128-channel groups, column-major scales, UE8M0
when DeepGEMM uses it) and then calls `fp8_gemm_nt`. `CuteQoutGdn` has the core
write those codes and scales itself, from the same bf16-rounded output, and
calls the same `fp8_gemm_nt`: one launch and the bf16 round trip fewer, and the
same output bit for bit. Below 32 tokens the stock linear takes a bf16 input
and the stage is `CuteGdn`.
"""

import torch

from vllm import envs
from vllm.model_executor.kernels.linear.fp8.flashinfer import (
    FlashInferFp8DeepGemmDynamicBlockLinearKernel,
)
from vllm.utils.deep_gemm import fp8_gemm_nt, get_tma_aligned_size

from .stage import CuteGdn, _run_core
from .verify_cute import HV, V, _compiled, verify_form

# Where the stock dynamic kernel switches from FlashInfer's bf16-input GEMM to
# per-token-group quantization + DeepGEMM.
_DEEPGEMM_MIN_TOKENS = 32


def _out_proj_reasons(layer) -> list[str]:
    out_proj = layer.linear_attn.out_proj
    linear = getattr(getattr(out_proj, "quant_method", None), "fp8_linear", None)
    if not isinstance(linear, FlashInferFp8DeepGemmDynamicBlockLinearKernel):
        return ["an out_proj other than the block-FP8 FlashInfer/DeepGEMM linear"]
    if (
        linear.weight_group_shape.col != V
        or getattr(out_proj, "bias", None) is not None
    ):
        return ["an out_proj with a bias or weight blocks other than 128 wide"]
    return []


class CuteQoutGdn(CuteGdn):
    """`CuteGdn` whose core quantizes `out_proj`'s input where the stock linear
    would (from 32 tokens on), feeding DeepGEMM directly."""

    @classmethod
    def unsupported(cls, layer):
        return super().unsupported(layer) + _out_proj_reasons(layer)

    def __init__(self, decode, layer, tokens):
        super().__init__(decode, layer, tokens)
        out_proj = layer.linear_attn.out_proj
        self.deep_gemm = out_proj.quant_method.fp8_linear.fallback
        self.ue8m0 = self.deep_gemm.use_deep_gemm_e8m0
        self.min_tokens = 1 if envs.VLLM_BATCH_INVARIANT else _DEEPGEMM_MIN_TOKENS

    def warmup(self):
        super().warmup()
        attn = self.layer.linear_attn
        rows, q = attn.kv_cache[2].shape[2], self.decode.q
        qout = 2 if self.ue8m0 else 1
        window = attn.replayssm_buffer_len
        forms = {verify_form(m // q, q) for m in self.tokens if m >= self.min_tokens}
        for two_cta, vsplit in forms:
            _compiled(
                q, rows, window, False, False, qout, two_cta=two_cta, vsplit=vsplit
            )

    def __call__(self, x, residual, step):
        tokens = x.size(0)
        if tokens < self.min_tokens:
            return super().__call__(x, residual, step)
        mixed_qkvz, ba, residual = self._mix(x, residual)
        codes = torch.empty(
            (tokens, HV * V), dtype=torch.float8_e4m3fn, device=x.device
        )
        scales = torch.empty_strided(
            (tokens, HV),
            (1, get_tma_aligned_size(tokens, 4)),
            dtype=torch.float32,
            device=x.device,
        )
        _run_core(
            self,
            mixed_qkvz,
            ba,
            step,
            None,
            out_q=codes,
            out_scale=scales,
            ue8m0=self.ue8m0,
        )
        out_proj = self.layer.linear_attn.out_proj
        weight, weight_scale = self.deep_gemm.get_deep_gemm_warmup_weights(out_proj)
        output = torch.empty(
            (tokens, weight.shape[0]), dtype=torch.bfloat16, device=x.device
        )
        fp8_gemm_nt(
            (codes, scales),
            (weight, weight_scale),
            output,
            is_deep_gemm_e8m0_used=self.ue8m0,
        )
        return output, residual
