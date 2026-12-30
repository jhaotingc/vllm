# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TritonOrDeepGemmExperts on Hopper with narrow experts (width <= 512).

Such MoEs run Triton below SM90_NARROW_EXPERTS_MIN_M tokens per call and DeepGEMM
from there, with the checkpoint's fp32 block scales (no UE8M0 re-quantization).
"""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    SM90_NARROW_EXPERTS_MIN_M,
    DeepGemmExperts,
    _use_deep_gemm_for_shape,
)
from vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import (
    TritonOrDeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    calc_diff,
    is_deep_gemm_e8m0_used,
    is_deep_gemm_supported,
    per_block_cast_to_fp8,
)

BLOCK = [128, 128]

pytestmark = pytest.mark.skipif(
    not (is_deep_gemm_supported() and current_platform.is_device_capability(90)),
    reason="Requires DeepGEMM on SM90",
)


def _weights(e: int, n: int, k: int):
    """Block-FP8 expert weights with fp32 scales that are not powers of two."""
    w1_bf16 = torch.randn(e, 2 * n, k, device="cuda", dtype=torch.bfloat16) / 10
    w2_bf16 = torch.randn(e, k, n, device="cuda", dtype=torch.bfloat16) / 10
    w1 = torch.empty_like(w1_bf16, dtype=torch.float8_e4m3fn)
    w2 = torch.empty_like(w2_bf16, dtype=torch.float8_e4m3fn)
    w1_s = torch.empty(e, math.ceil(2 * n / 128), math.ceil(k / 128), device="cuda")
    w2_s = torch.empty(e, math.ceil(k / 128), math.ceil(n / 128), device="cuda")
    for i in range(e):
        w1[i], w1_s[i] = per_block_cast_to_fp8(
            w1_bf16[i], block_size=BLOCK, use_ue8m0=False
        )
        w2[i], w2_s[i] = per_block_cast_to_fp8(
            w2_bf16[i], block_size=BLOCK, use_ue8m0=False
        )
    return w1, w2, w1_s, w2_s


def _is_pow2(t: torch.Tensor) -> bool:
    m, _ = torch.frexp(t)
    return bool((m == 0.5).all())


def test_dispatch_by_tokens():
    m = SM90_NARROW_EXPERTS_MIN_M
    assert not _use_deep_gemm_for_shape(m - 128, 512, 2048)
    assert _use_deep_gemm_for_shape(m, 512, 2048)
    assert _use_deep_gemm_for_shape(16384, 512, 2048)
    assert _use_deep_gemm_for_shape(256, 1024, 2048)
    assert not TritonOrDeepGemmExperts._deep_gemm_for_all_shapes(512)
    assert TritonOrDeepGemmExperts._deep_gemm_for_all_shapes(1024) == (
        is_deep_gemm_e8m0_used()
    )


@pytest.mark.parametrize("n", [512, 1024])
def test_narrow_experts_keep_checkpoint_scales(n):
    torch.manual_seed(0)
    w1, w2, w1_s, w2_s = _weights(4, n, 512)
    assert not _is_pow2(w1_s) and not _is_pow2(w2_s)
    ref = [t.clone() for t in (w1, w2, w1_s, w2_s)]
    layer = SimpleNamespace(weight_block_size=BLOCK)
    out = TritonOrDeepGemmExperts.prepare_fp8_weights(
        layer, w1, w2, w1_s, w2_s, None, None
    )
    if n <= 512:
        assert torch.equal(out[0].view(torch.uint8), ref[0].view(torch.uint8))
        assert torch.equal(out[1].view(torch.uint8), ref[1].view(torch.uint8))
        assert torch.equal(out[2], ref[2]) and torch.equal(out[3], ref[3])
    elif is_deep_gemm_e8m0_used():
        # Wider experts keep the DeepGEMM-only path and its UE8M0 weights.
        assert _is_pow2(out[2]) and _is_pow2(out[3])


@pytest.mark.parametrize(
    "m",
    [
        512,
        SM90_NARROW_EXPERTS_MIN_M - 512,
        SM90_NARROW_EXPERTS_MIN_M,
        SM90_NARROW_EXPERTS_MIN_M + 512,
    ],
)
def test_narrow_experts_match_triton(m, monkeypatch, workspace_init):
    torch.manual_seed(0)
    e, n, k, topk = 32, 512, 2048, 8
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16).clamp_(-1, 1)
    w1, w2, w1_s, w2_s = TritonOrDeepGemmExperts.prepare_fp8_weights(
        SimpleNamespace(weight_block_size=BLOCK), *_weights(e, n, k), None, None
    )
    logits = torch.randn(m, e, device="cuda", dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(logits, k=topk, dim=-1)
    topk_weights = torch.softmax(topk_weights, dim=-1)
    quant_config = fp8_w8a8_moe_quant_config(
        w1_scale=w1_s, w2_scale=w2_s, block_shape=BLOCK
    )
    moe_config = make_dummy_moe_config()
    kernel = mk.FusedMoEKernel(
        prepare_finalize=maybe_make_prepare_finalize(
            moe=moe_config,
            quant_config=quant_config,
            allow_new_interface=True,
            use_monolithic=False,
        ),
        fused_experts=TritonOrDeepGemmExperts(
            moe_config=moe_config, quant_config=quant_config
        ),
    )
    import vllm.model_executor.layers.fused_moe.deep_gemm_utils as dg

    scatter = MagicMock(wraps=dg.ep_scatter)
    monkeypatch.setattr(dg, "ep_scatter", scatter)
    calls = {"deep_gemm": 0, "triton": 0}
    for name, cls in (("deep_gemm", DeepGemmExperts), ("triton", TritonExperts)):
        orig = cls.apply

        def spy(*args, _orig=orig, _name=name, **kwargs):
            calls[_name] += 1
            return _orig(*args, **kwargs)

        monkeypatch.setattr(cls, "apply", spy)

    out = kernel.apply(
        hidden_states=x,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        global_num_experts=e,
        activation=MoEActivation.SILU,
        apply_router_weight_on_input=False,
        expert_map=None,
    )
    if m >= SM90_NARROW_EXPERTS_MIN_M:
        assert calls == {"deep_gemm": 1, "triton": 0}
        # The permute writes fp32 scales in DeepGEMM's layout (no transpose);
        # with E8M0 it also quantizes the input, which prepare deferred.
        kwargs = scatter.call_args.kwargs
        assert kwargs["fp32_mn_major_scales"] and not kwargs["pack_fp32_ue8m0"]
        assert (kwargs["recv_x_scale"] is None) == is_deep_gemm_e8m0_used()
    else:
        assert calls == {"deep_gemm": 0, "triton": 1}

    ref = fused_experts(
        hidden_states=x,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        quant_config=quant_config,
    )
    assert calc_diff(out, ref) < 1e-3
