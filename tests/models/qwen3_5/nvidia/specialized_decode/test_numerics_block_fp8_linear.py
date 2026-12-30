# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The T2 contract applied to vLLM's own block-FP8 GEMM at this model's
projection shapes: a worked example for the specialized kernels' tests, and
the check that `numerics.block_fp8_linear` bounds what SM90 FP8 WGMMA does.

A kernel test copies this shape: a `Qwen35Spec` subclass with `build`,
`declare` and `run`, and a `DecodeNumerics` subclass whose `spec` fixture
returns it."""

from dataclasses import dataclass

import pytest
import torch

from tests.models.common.specialized_decode.numerics import DecodeNumerics
from tests.models.qwen3_5.nvidia.specialized_decode.numerics import (
    BLOCK,
    E4M3_MAX,
    Qwen35Spec,
    block_fp8_linear,
    quantize_tokens,
)
from vllm.platforms import current_platform

if not current_platform.is_cuda() or not current_platform.is_device_capability_family(
    90
):
    pytest.skip("SM90 block-FP8 WGMMA", allow_module_level=True)


def _block_weights(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n, k, device="cuda", generator=generator) * 0.02
    amax = w.view(n // BLOCK, BLOCK, k // BLOCK, BLOCK).abs().amax(dim=(1, 3))
    scales = (amax / E4M3_MAX).clamp(min=1e-12).float()
    full = scales.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return (w / full).to(torch.float8_e4m3fn), scales


@dataclass
class StockLinear(Qwen35Spec):
    """`w8a8_triton_block_scaled_mm` (vLLM's Triton block-FP8 GEMM)."""

    n: int = 12288  # GDN in_proj_qkvz
    k: int = 2048

    def __post_init__(self):
        self.weights = _block_weights(self.n, self.k, seed=self.n + self.k)

    def build(self, width: int, seed: int):
        generator = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.randn(width, self.k, device="cuda", generator=generator)
        return (*quantize_tokens(x.bfloat16()), *self.weights)

    def declare(self, inputs):
        return block_fp8_linear(*inputs)

    def run(self, inputs):
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            w8a8_triton_block_scaled_mm,
        )

        x_codes, x_scales, w_codes, w_scales = inputs
        return w8a8_triton_block_scaled_mm(
            x_codes,
            w_codes,
            x_scales,
            w_scales,
            [BLOCK, BLOCK],
            output_dtype=torch.bfloat16,
        )


# (N, K): GDN in_proj_qkvz, GDN out_proj and attention o_proj, attention qkv
# (with the output gate), shared-expert gate_up and down.
SHAPES = [(12288, 2048), (2048, 4096), (9216, 2048), (1024, 2048), (2048, 512)]


class TestStockBlockFp8Linear(DecodeNumerics):
    package = "vllm/models/qwen3_5/nvidia/specialized_decode"

    @pytest.fixture(params=SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
    def spec(self, request):
        n, k = request.param
        return StockLinear(n=n, k=k)
