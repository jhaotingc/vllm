# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM90 dynamic FlashInfer/DeepGEMM block-FP8 linear fed by a producer
that follows its GroupScaleRule (FP8 from 32 rows on, where DeepGEMM runs; the
unquantized activation below, for FlashInfer) gives the same output, bit for
bit, as when it is handed the bf16 activation, on both sides of its 32-row
switch; producers that do not follow the rule are not offered FP8 input."""

import pytest
import torch

from tests.kernels.quant_utils import group_scale_rule_quant
from tests.utils import TestFP8Layer
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear.fp8.flashinfer import (
    _FLASHINFER_MAX_M,
    FlashInferFp8DeepGemmDynamicBlockLinearKernel,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    expose_input_quant_key,
    get_input_group_scale_rule,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_supported
from vllm.utils.flashinfer import has_flashinfer_fp8_blockscale_gemm

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_device_capability(90)
        and is_deep_gemm_supported()
        and has_flashinfer_fp8_blockscale_gemm()
    ),
    reason="SM90 with DeepGEMM and FlashInfer's block-scale FP8 GEMM",
)


def _layer(n: int, k: int) -> TestFP8Layer:
    # The DeepGEMM branch's kernel needs a model config to be selectable.
    vllm_config = VllmConfig(model_config=ModelConfig(dtype=torch.bfloat16))
    with set_current_vllm_config(vllm_config):
        layer = TestFP8Layer(
            weight_shape=(n, k),
            activation_quant_key=kFp8Dynamic128Sym,
            weight_quant_key=kFp8Static128BlockSym,
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            device=torch.device("cuda"),
            force_kernel=FlashInferFp8DeepGemmDynamicBlockLinearKernel,
        )
    # A forced kernel that cannot be implemented falls back silently.
    assert isinstance(layer.kernel, FlashInferFp8DeepGemmDynamicBlockLinearKernel)
    return layer


def test_fp8_input_only_for_rule_aware_producers():
    layer = _layer(2048, 2048)
    expose_input_quant_key(layer, layer.kernel)
    rule = get_input_group_scale_rule(layer)
    assert rule == layer.kernel.input_group_scale_rule()
    assert rule is not None
    # Generic producers (e.g. fused SiluAndMul + quant) quantize at every
    # token count and write no unquantized output for FlashInfer's small-M
    # branch, so they keep handing the layer bf16.
    assert get_input_quant_key(layer) is None
    assert get_input_quant_key(layer, group_scale_rule_aware=True) == (
        kFp8Dynamic128Sym
    )


# Qwen3.6-35B-A3B's linears whose producers follow the rule (N, K): out_proj and
# o_proj (GDN gated norm, attention output gate) and in_proj_qkvz and qkv_proj
# (the input norm), plus a square shape.
SHAPES = [(2048, 2048), (2048, 4096), (12288, 2048), (9216, 2048)]
# Decode widths (4-32 rows per 1-8 requests with MTP3 or DFlash, up to 512) on
# both sides of the 32-row switch, odd and prefill-sized counts.
NUM_TOKENS = [1, 2, 4, 8, 17, 28, 31, 32, 33, 64, 128, 300, 512]


def _rule_input(x: torch.Tensor, rule) -> QuantizedActivation:
    """What a producer following `rule` hands the linear for bf16 `x`."""
    q, s, unquantized = group_scale_rule_quant(x, rule)
    return QuantizedActivation(
        data=q,
        scale=s,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kFp8Dynamic128Sym,
        unquantized=unquantized,
    )


@pytest.mark.parametrize("m", NUM_TOKENS)
@pytest.mark.parametrize("n, k", SHAPES)
@torch.inference_mode()
def test_fp8_input_matches_bf16_input(m, n, k):
    layer = _layer(n, k)
    kernel = layer.kernel
    assert kernel.input_quant_key() == kFp8Dynamic128Sym
    rule = kernel.input_group_scale_rule()
    # The rule's row limit is the kernel's own FlashInfer/DeepGEMM switch.
    assert rule is not None and rule.min_rows in (0, _FLASHINFER_MAX_M + 1)

    g = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn((m, k), generator=g, device="cuda").to(torch.bfloat16)
    ref = layer(x)
    assert torch.equal(layer(_rule_input(x, rule)), ref)


@pytest.mark.parametrize("m", [4, 8, 28, 32, 64, 512])
@pytest.mark.parametrize("n, k", [(2048, 4096), (12288, 2048)])
@torch.inference_mode()
def test_fp8_input_matches_bf16_input_in_cuda_graph(m, n, k):
    """As decode steps run it: both inputs captured in CUDA graphs and
    replayed, against the eager bf16-input output."""
    layer = _layer(n, k)
    rule = layer.kernel.input_group_scale_rule()
    g = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn((m, k), generator=g, device="cuda").to(torch.bfloat16)
    ref = layer(x)
    qa = _rule_input(x, rule)
    assert torch.equal(layer(qa), ref)  # eager, and warms both routes up

    graphs, outs = [], []
    for inp in (x, qa):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs.append(layer(inp))
        graphs.append(graph)
    for graph in graphs:
        graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(outs[0], ref)
    assert torch.equal(outs[1], ref)
