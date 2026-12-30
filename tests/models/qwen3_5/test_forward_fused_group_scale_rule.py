# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`Qwen3_5RMSNorm.forward_fused` feeding the SM90 dynamic FlashInfer/DeepGEMM
block-FP8 linear through the linear's GroupScaleRule (FP8 from 32 tokens on;
below, the normed bf16 activation, which the linear quantizes itself), at
Qwen3.5's input-projection and shared-expert shapes and at decode and prefill
token counts.

- Bit for bit, the linear's output equals the linear run on the same norm
  kernel's bf16 output, eagerly and replayed from a CUDA graph: past the norm,
  the fusion changes no numerics.
- Against the unfused chain (FlashInfer's Gemma norm, then the linear on
  bf16), the residual is bitwise and only rows whose normed values differ by
  reduction order differ, each output within a bound derived from the
  formats the two runs store, `_difference_bound`.
"""

import pytest
import torch

from tests.models.qwen3_5.nvidia.specialized_decode.numerics import (
    SM90_FP8_BLOCK_ROUNDOFF,
)
from tests.utils import TestFP8Layer
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    expose_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_supported
from vllm.utils.flashinfer import (
    has_flashinfer,
    has_flashinfer_fp8_blockscale_gemm,
)

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_device_capability(90)
        and is_deep_gemm_supported()
        and has_flashinfer()
        and has_flashinfer_fp8_blockscale_gemm()
    ),
    reason="SM90 with DeepGEMM and FlashInfer's norm and block-scale FP8 GEMM",
)

HIDDEN = 2048
EPS = 1e-6
# Output widths at Qwen3.6-35B-A3B's TP1: the GDN layers' in_proj_qkvz (whose
# in_proj_ba also reads the normed activation, so write_y), the attention
# layers' qkv_proj, and the MoE's shared-expert gate_up_proj (whose router,
# gate and routed experts read the normed activation).
PROJS = {
    "in_proj_qkvz": (12288, True),
    "qkv_proj": (9216, False),
    "shared_expert.gate_up_proj": (1024, True),
}
# Decode widths (4-32 rows per 1-8 requests with MTP3 or DFlash, up to 512)
# on both sides of the 32-row switch, and a prefill-sized step.
NUM_TOKENS = [1, 4, 8, 28, 31, 32, 33, 64, 512, 2216]

# The activation's quantization group, and the K block the GEMM promotes at.
GROUP = 128
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
# E4M3 keeps 3 mantissa bits, so rounding to nearest moves a normal value by
# at most 2^-4 of itself; below the smallest normal (2^-6) the spacing is 2^-9.
E4M3_HALF_SPACING = 2.0**-4
E4M3_SUBNORMAL_HALF_SPACING = 2.0**-10
F32_ROUNDOFF = 2.0**-24
# Hopper's FP8 MMA sums a K block below fp32 precision, and both kernels
# promote to fp32 every GROUP of K, so each run's error in one block is
# declared as SM90_FP8_BLOCK_ROUNDOFF (numerics.py's SM90 measurement, the
# bound's one empirical number) times that block's sum of |a w|.


def _linear(n: int) -> TestFP8Layer:
    from vllm.model_executor.kernels.linear.fp8.flashinfer import (
        FlashInferFp8DeepGemmDynamicBlockLinearKernel,
    )

    # The DeepGEMM branch's kernel needs a model config to be selectable.
    vllm_config = VllmConfig(model_config=ModelConfig(dtype=torch.bfloat16))
    with set_current_vllm_config(vllm_config):
        layer = TestFP8Layer(
            weight_shape=(n, HIDDEN),
            activation_quant_key=kFp8Dynamic128Sym,
            weight_quant_key=kFp8Static128BlockSym,
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            device=torch.device("cuda"),
            force_kernel=FlashInferFp8DeepGemmDynamicBlockLinearKernel,
        )
    # A forced kernel that cannot be implemented falls back silently.
    assert isinstance(layer.kernel, FlashInferFp8DeepGemmDynamicBlockLinearKernel)
    # As after weight loading: the norm reads the key and rule off the layer.
    expose_input_quant_key(layer, layer.kernel)
    return layer


def _norm():
    from vllm.models.qwen3_5.nvidia.model import Qwen3_5RMSNorm

    norm = Qwen3_5RMSNorm(HIDDEN, eps=EPS).cuda()
    g = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.rand(HIDDEN, generator=g, device="cuda") * 3.5 - 1.0
    norm.weight.data = weight.to(torch.bfloat16)
    return norm


def _inputs(num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    x = torch.randn(num_tokens, HIDDEN, generator=g, device="cuda").bfloat16()
    residual = torch.randn(num_tokens, HIDDEN, generator=g, device="cuda") * 4
    residual = residual.bfloat16()
    residual[:, 7] *= 50  # outlier channel: one group with a large scale
    return x, residual


def _weight_magnitude(layer: TestFP8Layer) -> torch.Tensor:
    """|W| [N, K] in float64 as the linear dequantizes it, read back through
    the linear itself, so that it does not depend on how the kernel lays out
    its weight scales.

    A one-hot row quantizes exactly (amax 1: code 256 at scale 2^-8 under
    UE8M0, else 448 at 1/448), so each output is one product, exact in the
    MMA, then rounded a few times in fp32 and once to bf16: dividing by
    those roundings' worst shrink gives an upper bound."""
    eye = torch.eye(HIDDEN, dtype=torch.bfloat16, device="cuda")
    w = layer(eye).double().abs().t()
    return w / ((1 - 2.0**-8) * (1 - 4 * F32_ROUNDOFF))


def _bf16_half_ulp(x: torch.Tensor) -> torch.Tensor:
    """Half a bf16 ulp at |x|: the most one round to nearest moved whatever
    value rounded to x (7 mantissa bits; denormal spacing below 2^-126).

    frexp gives the exponent exactly (|x| = m * 2^e, m in [0.5, 1)), where
    floor(log2(|x|)) can land one binade low when |x| is a power of two."""
    _, exponent = torch.frexp(x.double().abs().clamp(min=2.0**-126))
    return torch.exp2((exponent - 9).double())


def _difference_bound(
    y: torch.Tensor,
    chain_y: torch.Tensor,
    out: torch.Tensor,
    chain: torch.Tensor,
    w_abs: torch.Tensor,
    ue8m0: bool,
) -> torch.Tensor:
    """Elementwise bound on |out - chain|: one linear run on two bf16 inputs
    that differ by norm rounding, derived from the formats each run stores.

    - Quantization: each run scales a group by its amax, by at least
      amax / 448 and at most twice that (UE8M0 rounds the scale up). Where an
      input moved, or its group's scale did, the two dequantized activations
      differ by at most the input's own change plus each run's rounding onto
      E4M3. Elsewhere they are bit-identical. A scale moves with the amax,
      and under `ue8m0` only when amax / 448 crosses a power of two.
    - The GEMM: that difference times |W|; each run's MMA error on the K
      blocks whose activations moved (the other blocks' partial sums are
      bit-identical); three fp32 roundings per block for the scale product,
      the scaling and the accumulation; and each run's bf16 output rounding.
    """
    y1, y2 = y.double(), chain_y.double()
    mag = torch.maximum(y1.abs(), y2.abs()).unflatten(-1, (-1, GROUP))
    amax1 = y1.abs().unflatten(-1, (-1, GROUP)).amax(-1, keepdim=True)
    amax2 = y2.abs().unflatten(-1, (-1, GROUP)).amax(-1, keepdim=True)
    scale_max = 2 * torch.maximum(amax1, amax2) / FP8_MAX
    half_step = torch.maximum(
        mag * E4M3_HALF_SPACING, scale_max * E4M3_SUBNORMAL_HALF_SPACING
    )
    if ue8m0:
        exponent1 = torch.ceil(torch.log2(amax1 / FP8_MAX))
        scale_moved = exponent1 != torch.ceil(torch.log2(amax2 / FP8_MAX))
    else:
        scale_moved = amax1 != amax2
    moved = (y1 != y2).unflatten(-1, (-1, GROUP)) | scale_moved
    change = (y1 - y2).abs().unflatten(-1, (-1, GROUP))
    delta = torch.where(moved, change + 2 * half_step, 0.0).flatten(-2)
    a_abs = mag + half_step
    moved_blocks = torch.where(moved.any(-1, keepdim=True), a_abs, 0.0)

    propagated = delta @ w_abs.t()
    mma = 2 * SM90_FP8_BLOCK_ROUNDOFF * (moved_blocks.flatten(-2) @ w_abs.t())
    blocks = y.shape[-1] // GROUP
    fp32 = 2 * 3 * blocks * F32_ROUNDOFF * (a_abs.flatten(-2) @ w_abs.t())
    rounding = _bf16_half_ulp(out) + _bf16_half_ulp(chain)
    return propagated + mma + fp32 + rounding


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("proj", list(PROJS))
@pytest.mark.parametrize("graph", [False, True])
@torch.inference_mode()
def test_forward_fused_matches_linear_on_own_norm(
    num_tokens: int, proj: str, graph: bool
):
    from vllm.models.qwen3_5.nvidia.ops.fused_norm_quant import (
        gemma_add_rms_norm_quant,
    )

    n, write_y = PROJS[proj]
    layer, norm = _linear(n), _norm()
    rule = layer.kernel.input_group_scale_rule()
    assert rule is not None
    x, residual = _inputs(num_tokens)

    # The reference: the same norm kernel's bf16 output, into the linear.
    ref_res = residual.clone()
    _, _, ref_y = gemma_add_rms_norm_quant(
        x, ref_res, norm.weight, EPS, None, kFp8Dynamic128Sym, True
    )
    ref = layer(ref_y)

    def fused(res: torch.Tensor):
        qa, y, res = norm.forward_fused(x, res, layer, write_y=write_y)
        return qa, y, res, layer(qa)

    qa, y, res, out = fused(residual.clone())
    assert isinstance(qa, QuantizedActivation)
    assert torch.equal(res, ref_res)
    if write_y:
        assert torch.equal(y.view(torch.int16), ref_y.view(torch.int16))
    else:
        assert y is None
    if num_tokens < rule.min_rows:
        unquantized = qa.unquantized
        assert unquantized is not None and unquantized.shape == ref_y.shape
        assert torch.equal(unquantized.view(torch.int16), ref_y.view(torch.int16))
    assert torch.equal(out, ref)

    if graph:
        # The eager call above compiled and warmed every kernel for this M.
        static_res = residual.clone()
        cuda_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cuda_graph):
            _, _, _, graph_out = fused(static_res)
        static_res.copy_(residual)  # the norm updates it in place
        cuda_graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(static_res, ref_res)
        assert torch.equal(graph_out, ref)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("proj", list(PROJS))
@torch.inference_mode()
def test_forward_fused_vs_unfused_chain(num_tokens: int, proj: str):
    n, _ = PROJS[proj]
    layer, norm = _linear(n), _norm()
    rule = layer.kernel.input_group_scale_rule()
    assert rule is not None
    x, residual = _inputs(num_tokens)

    # The unfused chain: FlashInfer's Gemma norm (it updates x in place too),
    # then the linear on bf16.
    chain_y, chain_res = norm(x.clone(), residual.clone())
    chain = layer(chain_y)

    qa, y, res = norm.forward_fused(x, residual.clone(), layer, write_y=True)
    out = layer(qa)

    assert torch.equal(res, chain_res)
    # Reduction order only: few normed values differ, by rounding.
    assert (y != chain_y).float().mean().item() <= 1e-4
    torch.testing.assert_close(y, chain_y, rtol=2**-7, atol=0)
    # A row's output depends only on that row's input.
    same_rows = (y == chain_y).all(dim=-1)
    assert torch.equal(out[same_rows], chain[same_rows])
    if not same_rows.all():
        rows = ~same_rows
        # From the rule's row count on, both runs quantize with the rule's
        # scales; below it, the linear quantizes inside its bf16 kernel.
        ue8m0 = rule.ue8m0 and num_tokens >= rule.min_rows
        w_abs = _weight_magnitude(layer)
        bound = _difference_bound(
            y[rows], chain_y[rows], out[rows], chain[rows], w_abs, ue8m0
        )
        diff = (out[rows].double() - chain[rows].double()).abs()
        tightness = (diff / bound).max().item()
        print(
            f"{proj} M={num_tokens}: {int(rows.sum())} rows, "
            f"max diff/bound {tightness:.3f}"
        )
        assert (diff <= bound).all(), f"max |out - chain| / bound {tightness}"
        # The bound bites: it is below the answer it bounds.
        assert (bound.norm(dim=-1) < chain[rows].double().norm(dim=-1)).all()
