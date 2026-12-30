# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`BlockFp8Linear` keeps the engine's activation precision at every M, and
the SM90 block-FP8 GEMM takes activation scales of any row stride.

- Scale format: the engine's dense block-FP8 linear quantizes activations
  with fp32 scales below 32 rows (FlashInfer's swap-AB GEMM) and with UE8M0
  scales from 32 rows (DeepGEMM), when it uses UE8M0 at all.
  `BlockFp8Linear.scale_ue8m0(M)` states that rule, and `quantize` must give
  exactly `per_token_group_quant_fp8` in that format.
- Row stride: a fused norm + quant kernel writes `[K/128, M].t()` scales,
  whose row stride is M. At widths that are not a multiple of 4 (6 under a
  five-token draft) the GEMM copies them into a padded buffer; its output
  must equal the output from the same scales in the TMA-aligned layout, eager
  and inside a CUDA graph.
- Startup refusal: a dispatched config whose thread-block cluster cannot
  launch on the device (no GPC with enough SMs, e.g. a small MIG slice) is
  named by `unsupported(layer, tokens)` and by `check`, not left to fail at
  the first launch. Cases that need such a cluster skip with that reason.
- fp32 scales only: a caller that quantizes with fp32 scales at every M sets
  `fp32_scales_only`, and the layer refuses by name while the engine uses
  UE8M0 activation scales; without the option it does not.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda() or not current_platform.is_device_capability_family(
    90
):
    pytest.skip("SM90 block-FP8 WGMMA", allow_module_level=True)

from vllm.model_executor.layers.quantization.utils.fp8_utils import (  # noqa: E402
    per_token_group_quant_fp8,
)
from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gemm import (  # noqa: E402
    GemmConfig,
    block_fp8_gemm,
)
from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gemm import (  # noqa: E402
    linear as linear_mod,
)
from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gemm.linear import (  # noqa: E402
    MAX_TOKENS,
    UE8M0_MIN_TOKENS,
    BlockFp8Linear,
    cluster_unfit,
)

BLOCK = 128
E4M3_MAX = 448.0


def _randn(*shape: int, seed: int) -> torch.Tensor:
    """Normal draws made on the CPU, so every GPU tests the same values: the
    CUDA generator's draws for a seed change with the device's SM count."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator).to("cuda")


def _layer(n: int, k: int, seed: int = 0) -> SimpleNamespace:
    w = _randn(n, k, seed=seed) * 0.02
    amax = w.view(n // BLOCK, BLOCK, k // BLOCK, BLOCK).abs().amax(dim=(1, 3))
    scales = (amax / E4M3_MAX).clamp(min=1e-12).float()
    full = scales.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return SimpleNamespace(
        weight=(w / full).to(torch.float8_e4m3fn),
        weight_scale_inv=scales,
        weight_block_size=[BLOCK, BLOCK],
        bias=None,
    )


def _skip_unless_launchable(kind: str, config, k: int) -> None:
    reason = cluster_unfit(kind, config, k, torch.accelerator.current_device_index())
    if reason:
        pytest.skip(reason)


def _activations(tokens: int, k: int, seed: int) -> torch.Tensor:
    x = _randn(tokens, k, seed=seed)
    return x.to(torch.bfloat16)


@pytest.mark.parametrize("engine_ue8m0", [False, True])
@pytest.mark.parametrize("tokens", [1, 4, 6, 8, 16, 31, 32, 33, 64])
def test_scale_format_follows_engine_per_m(tokens: int, engine_ue8m0: bool):
    linear = BlockFp8Linear(_layer(256, 512))
    linear.ue8m0 = engine_ue8m0
    expected = engine_ue8m0 and tokens >= UE8M0_MIN_TOKENS
    assert linear.scale_ue8m0(tokens) == expected

    x = _activations(tokens, linear.k, seed=tokens)
    codes, scales = linear.quantize(x)
    ref_codes, ref_scales = per_token_group_quant_fp8(
        x,
        BLOCK,
        column_major_scales=True,
        tma_aligned_scales=True,
        use_ue8m0=expected,
    )
    assert torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(scales, ref_scales)


def _row_stride_m(scales: torch.Tensor) -> torch.Tensor:
    """The same `[M, K/128]` scales as `[K/128, M].t()`: row stride M."""
    out = scales.T.contiguous().T
    assert out.stride() == (1, scales.shape[0])
    return out


@pytest.mark.parametrize("tokens", [1, 2, 3, 5, 6, 7, 9, 10, 12, 13])
def test_scales_of_any_row_stride(tokens: int):
    n, k = 512, 1024
    layer = _layer(n, k, seed=1)
    config = GemmConfig(row_wgs=1, block_t=16, stages=4, split_k=2)
    _skip_unless_launchable("grid", config, k)

    def operands(seed: int):
        x = _activations(tokens, k, seed)
        codes, aligned = per_token_group_quant_fp8(
            x,
            BLOCK,
            column_major_scales=True,
            tma_aligned_scales=True,
            use_ue8m0=False,
        )
        return codes, aligned, _row_stride_m(aligned)

    def gemm(codes, scales, out=None):
        return block_fp8_gemm(
            codes, scales, layer.weight, layer.weight_scale_inv, config, out=out
        )

    codes, aligned, strided = operands(seed=10 + tokens)
    ref = gemm(codes, aligned)
    assert torch.equal(gemm(codes, strided), ref)

    # Inside a CUDA graph, the copy into the padded buffer is part of the
    # graph: new scales written in place must reach the kernel on replay.
    out = torch.empty_like(ref)
    gemm(codes, strided, out)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gemm(codes, strided, out)
    new_codes, new_aligned, new_strided = operands(seed=100 + tokens)
    codes.copy_(new_codes)
    strided.copy_(new_strided)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out, gemm(new_codes, new_aligned))


def test_unlaunchable_cluster_is_refused_by_name(monkeypatch):
    """With no room for a cluster (as on a small MIG slice), a split-K config
    is named at startup, by `unsupported(layer, tokens)` and by `check`; a
    config without a cluster is not."""
    layer = _layer(2048, 4096)

    def dispatch(tokens, n, k, sms):
        if tokens <= 8:
            return "grid", GemmConfig(row_wgs=1, block_t=8, stages=4, split_k=2)
        return "grid", GemmConfig(row_wgs=1, block_t=16, stages=4, split_k=1)

    monkeypatch.setattr(linear_mod, "_resident_clusters", lambda device, ctas: 0)
    reasons = BlockFp8Linear.unsupported(layer, tokens=[1, 4, 8, 16], dispatch=dispatch)
    assert len(reasons) == 1, reasons
    assert "at 1..8 (3 widths) tokens" in reasons[0], reasons
    assert "a cluster of 2 CTAs" in reasons[0], reasons
    linear = BlockFp8Linear(layer, dispatch=dispatch)
    with pytest.raises(ValueError, match="does not fit this device"):
        linear.check(4)
    linear.check(16)


def test_default_dispatch_launches_here():
    """On the device under test, every width the default dispatch serves
    has a valid config whose cluster fits; on a device where some cannot,
    this names them and skips."""
    layer = _layer(2048, 4096)
    reasons = BlockFp8Linear.unsupported(layer, tokens=range(1, MAX_TOKENS + 1))
    unfit = [r for r in reasons if "does not fit this device" in r]
    if unfit:
        pytest.skip("; ".join(unfit))
    assert reasons == []


@pytest.mark.parametrize("engine_ue8m0", [False, True])
@pytest.mark.parametrize("fp32_scales_only", [False, True])
def test_fp32_scales_only_refuses_under_ue8m0(
    monkeypatch, engine_ue8m0: bool, fp32_scales_only: bool
):
    """`fp32_scales_only` refuses (by name, at construction too) exactly when
    the engine uses UE8M0 activation scales; without it nothing changes."""
    import vllm.utils.deep_gemm as deep_gemm

    monkeypatch.setattr(deep_gemm, "is_deep_gemm_e8m0_used", lambda: engine_ue8m0)
    layer = _layer(256, 512)
    expected = (
        "the engine uses UE8M0 activation scales (VLLM_USE_DEEP_GEMM_E8M0); "
        "this path takes fp32 scales only"
    )
    reasons = BlockFp8Linear.unsupported(layer, fp32_scales_only=fp32_scales_only)
    named = [r for r in reasons if "UE8M0" in r]
    if engine_ue8m0 and fp32_scales_only:
        assert named == [expected], reasons
        with pytest.raises(ValueError, match="takes fp32 scales only"):
            BlockFp8Linear(layer, fp32_scales_only=True)
    else:
        assert named == [], reasons
        linear = BlockFp8Linear(layer, fp32_scales_only=fp32_scales_only)
        assert linear.scale_ue8m0(64) == engine_ue8m0
