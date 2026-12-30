# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The references' FP8 activation quantization against vLLM's own.

`numerics.quantize_tokens` builds the block-FP8 GEMM tests' inputs, and
`numerics._quantize` is the reference of every kernel that quantizes its own
intermediates. Both claim stock's codes and scales bit for bit on an exact
input. This holds them to `per_token_group_quant_fp8` (the CUDA kernel the
engine runs) with float32 and UE8M0 scales, on its register path (bf16) and
its shared-memory path (float32).

Inputs are drawn on the CPU, so they do not depend on the GPU."""

import pytest
import torch

from tests.models.common.specialized_decode import bounds as B
from tests.models.common.specialized_decode import reference as R
from tests.models.qwen3_5.nvidia.specialized_decode.numerics import (
    BLOCK,
    _quantize,
    _scale,
    quantize_tokens,
)
from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("vLLM's CUDA per-token-group quantizer", allow_module_level=True)

ROWS = 256
COLS = 2048  # the hidden size


def _inputs(dtype: torch.dtype, seed: int) -> torch.Tensor:
    """`[ROWS, COLS]` activations whose groups sit in binades 2^-24 to 2^23,
    plus the groups the quantizer floors: a zero row (a padded token), a row
    whose maxima fall below `eps`, and one whose UE8M0 scale falls below
    the UE8M0 floor."""
    generator = torch.Generator().manual_seed(seed)
    groups = COLS // BLOCK
    x = torch.randn(ROWS, groups, BLOCK, generator=generator)
    binade = torch.randint(-24, 24, (ROWS, groups, 1), generator=generator)
    x = (x * torch.exp2(binade.float())).view(ROWS, COLS)
    x[0] = 0.0
    x[1] *= 2.0**-40 / x[1].abs().max()  # maxima below eps = 1e-10
    x[2] *= 2.0**-30 / x[2].abs().max()  # amax / 448 below the 1e-10 floor
    return x.to(dtype)


def _stock(x: torch.Tensor, ue8m0: bool) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    codes, scales = per_token_group_quant_fp8(x.to("cuda"), BLOCK, use_ue8m0=ue8m0)
    return codes.cpu(), scales.cpu()


def _mismatches(a: torch.Tensor, b: torch.Tensor) -> int:
    """Elements whose bits differ (a signed zero counts)."""
    view = torch.uint8 if a.dtype == torch.float8_e4m3fn else torch.int32
    return int((a.view(view) != b.view(view)).sum())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_quantize_tokens_is_stock_bit_for_bit(dtype: torch.dtype):
    x = _inputs(dtype, seed=0)
    codes, scales = quantize_tokens(x)
    stock_codes, stock_scales = _stock(x, ue8m0=False)
    assert _mismatches(scales, stock_scales) == 0
    assert _mismatches(codes, stock_codes) == 0


@pytest.mark.parametrize("ue8m0", [False, True], ids=["fp32", "ue8m0"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_quantize_of_an_exact_input_is_stock_bit_for_bit(
    dtype: torch.dtype, ue8m0: bool
):
    x = _inputs(dtype, seed=1)
    stock_codes, stock_scales = _stock(x, ue8m0)
    grouped = x.double().view(ROWS, COLS // BLOCK, BLOCK)
    scales = _scale(grouped.abs().amax(-1), ue8m0).float()
    assert _mismatches(scales, stock_scales) == 0
    quantized = _quantize(B.Bounded.exact(x), ue8m0)
    full = stock_scales.double().repeat_interleave(BLOCK, -1)
    assert torch.equal(quantized.value, stock_codes.double() * full)


def test_the_check_can_tell_a_divide_from_stock():
    """`rne(x / scale)`, the formula these references used before, differs
    from stock wherever `x / scale` is a midpoint of E4M3 rounding: stock's
    float32 reciprocal moves it off the midpoint, to either side. If the bf16
    draw above held no such element, its bit-for-bit check could not tell
    the two formulas apart."""
    x = _inputs(torch.bfloat16, seed=0)
    stock_codes, stock_scales = _stock(x, ue8m0=False)
    grouped = x.double().view(ROWS, COLS // BLOCK, BLOCK)
    divided = R.to_e4m3_rne(grouped / stock_scales.double().unsqueeze(-1), False)
    divided = divided.view(ROWS, COLS).to(torch.float8_e4m3fn)
    assert _mismatches(divided, stock_codes) > 0
