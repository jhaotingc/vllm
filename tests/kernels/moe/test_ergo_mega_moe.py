# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo on DeepGEMM MegaMoE: the ReLU² MXFP8 experts, their loading, norm
scales, fused BF16 shared expert, and the token-sharded residual with its
attention collectives fused into the projections. Mocked collectives run on
the current platform. Kernel numerics live in `test_deep_gemm_mega_moe.py`."""

import sys
import threading
from types import SimpleNamespace
from typing import Any

import pytest
import ray
import torch
from torch import nn

from tests.utils import init_test_distributed_environment, multi_process_parallel
from vllm.config.quantization import QuantizationConfigArgs
from vllm.distributed.eplb.rebalance_execute import copy_rows
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    override_forward_context,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_BF16,
    MEGA_MOE_MXFP4,
    MEGA_MOE_MXFP8,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
    check_deep_gemm_mega_moe_kernel_options,
)
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.online.mxfp8 import (
    Mxfp8OnlineMoEMethod,
)
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.models.common.ops import sequence_parallel as common_sp
from vllm.models.common.ops.sequence_parallel import (
    opaque_sp_all_gather,
    opaque_sp_reduce_scatter,
    opaque_sp_shard,
    sp_shard,
)
from vllm.models.ergo.nvidia.model import ErgoForCausalLM, ErgoModel
from vllm.models.ergo.nvidia.moe import (
    ErgoMegaMoEExperts,
    ErgoMoE,
    _check_mega_moe_quantization,
    load_mxfp8_expert_slab,
)
from vllm.models.ergo.nvidia.ops import sequence_parallel as fusion
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv

HIDDEN, INTER = 256, 128
# Where the model would run: custom ops dispatch on the platform's device and
# the MXFP8 quantizer picks its kernel by device.
DEVICE = torch.device("cuda" if current_platform.is_cuda_alike() else "cpu")
MODULE = "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe"


def residual_norm_reference(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch reference of `residual_norm`."""
    branch = branch.float()
    if shared is not None:
        assert shared_scale is not None
        s = shared.float()
        s = s / torch.sqrt(s.square().mean(-1, keepdim=True) + eps) * shared_scale
        branch = (branch + s.to(torch.bfloat16).float()).to(torch.bfloat16).float()
    branch = torch.nn.functional.rms_norm(branch, post_weight.shape, post_weight, eps)
    residual = branch_coef * branch + residual_coef * residual
    next_input = torch.nn.functional.rms_norm(
        residual, next_weight.shape, next_weight, eps
    )
    return residual, next_input.to(torch.bfloat16)


@pytest.fixture(autouse=True)
def skip_mega_moe_support_check(monkeypatch):
    monkeypatch.setattr(f"{MODULE}.check_deep_gemm_mega_moe_supported", lambda *a: None)
    monkeypatch.setattr(
        f"{MODULE}.check_deep_gemm_mega_moe_kernel_options", lambda *a: None
    )


def _relu2_experts(
    num_experts: int = 2,
    num_local_experts: int = 2,
    experts_start_idx: int = 0,
    num_logical_experts: int | None = None,
    **kwargs,
) -> DeepGemmMegaMoEExperts:
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    kwargs.setdefault("weight_format", MEGA_MOE_MXFP8)
    kwargs.setdefault("post_expert_norm_eps", 1e-12)
    kwargs.setdefault("activation", MegaMoEActivation("relu2"))
    # Ergo's subclass when it fuses a shared expert.
    fuses_shared = "shared_intermediate_size" in kwargs
    cls = ErgoMegaMoEExperts if fuses_shared else DeepGemmMegaMoEExperts
    return cls(
        vllm_config,
        num_experts=num_experts,
        num_local_experts=num_local_experts,
        experts_start_idx=experts_start_idx,
        num_logical_experts=num_logical_experts,
        top_k=2,
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        **kwargs,
    )


SHARED_INTER = 2 * INTER


def _fake_deep_gemm(launches: list | None = None, buffers: list | None = None):
    """The `fp8_fp4_mega_moe` API with BF16 shared experts; records calls."""

    def get_symm_buffer_for_mega_moe(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        num_shared_experts=0,
        mma_type="fp8xfp4",
        activation="swiglu",
        shared_dtype=None,
        with_post_expert_norm=False,
    ):
        if buffers is not None:
            buffers.append(
                (
                    num_shared_experts,
                    mma_type,
                    activation,
                    shared_dtype,
                    with_post_expert_norm,
                )
            )
        return SimpleNamespace(
            x=torch.empty(4, HIDDEN),
            x_sf=torch.empty(4, 2),
            topk_idx=torch.empty(4, 2),
            topk_weights=torch.empty(4, 2),
        )

    def fp8_fp4_mega_moe(
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights=None,
        shared_l2_weights=None,
        x_bf16=None,
        **kwargs,
    ):
        if launches is not None:
            launches.append(
                dict(
                    kwargs,
                    l1_weights=l1_weights,
                    shared_l1_weights=shared_l1_weights,
                    shared_l2_weights=shared_l2_weights,
                    x_bf16=x_bf16,
                )
            )

    return SimpleNamespace(
        FP8_FP4_MEGA_MOE_ACTIVATIONS=("relu2",),
        get_symm_buffer_for_mega_moe=get_symm_buffer_for_mega_moe,
        fp8_fp4_mega_moe=fp8_fp4_mega_moe,
        get_block_m_for_mega_moe=lambda *args: 8,
    )


def _shared_experts(monkeypatch, **kwargs) -> DeepGemmMegaMoEExperts:
    """ReLU² experts that fuse a BF16 shared expert of two routed slices."""
    monkeypatch.setattr(
        "vllm.utils.deep_gemm._import_deep_gemm", lambda: _fake_deep_gemm()
    )
    kwargs.setdefault("shared_intermediate_size", SHARED_INTER)
    return _relu2_experts(**kwargs)


def _utccp(packed: torch.Tensor) -> torch.Tensor:
    """DeepGEMM's UTCCP order of packed `[..., MN, K / 128]` int32 scales."""
    *outer, mn, k = packed.shape
    return packed.reshape(*outer, -1, 4, 32, k).transpose(-3, -2).reshape(packed.shape)


def _kernel_scale(sf: torch.Tensor) -> torch.Tensor:
    """`[..., N, K / 32]` UE8M0 scales in the MegaMoE kernel layout."""
    return _utccp(sf.view(torch.uint8).contiguous().view(torch.int32))


def test_relu2_activation_is_non_gated():
    act = MegaMoEActivation("relu2")
    assert not act.is_gated and MegaMoEActivation().is_gated
    assert act.kernel_kwargs() == {"activation_clamp": None, "activation": "relu2"}
    with pytest.raises(ValueError, match="ReLU² takes no clamp"):
        MegaMoEActivation("relu2", clamp=1.0)
    # MXFP4 experts (fp8xfp4) take ReLU² too, with intermediate-size L1 rows.
    mxfp4 = _relu2_experts(weight_format=MEGA_MOE_MXFP4)
    assert mxfp4.w13_weight.shape[:2] == (2, INTER)


def test_relu2_l1_has_intermediate_rows_and_eplb_moves_the_norm_scale():
    experts = _relu2_experts()
    assert experts.w13_weight.shape == (2, INTER, HIDDEN)
    assert experts.w13_weight_scale.shape == (2, INTER, HIDDEN // 128)
    assert experts.w2_weight.shape == (2, HIDDEN, INTER)
    assert experts.w2_weight_scale.shape == (2, HIDDEN, INTER // 128)
    scale = experts.post_expert_norm_scale
    assert scale.shape == (2, HIDDEN) and scale.dtype == torch.float32
    # EPLB moves every routed parameter, the norm scale included.
    eplb = experts.get_expert_weights()
    assert len(eplb) == 5 and all(t.shape[0] == 2 for t in eplb)
    assert any(t.data_ptr() == scale.data_ptr() for t in eplb)
    assert experts.l1_weights[0].data_ptr() == experts.w13_weight.data_ptr()


def test_relu2_loader_writes_l1_without_gate_up_interleave():
    """A non-gated `w1` shard lands as is, its scales in the UTCCP order of
    `w2`; there is no `w3`."""
    experts = _relu2_experts()
    g = torch.Generator().manual_seed(0)
    w1 = torch.randint(0, 256, (INTER, HIDDEN), dtype=torch.uint8, generator=g)
    sf = torch.randint(118, 130, (INTER, HIDDEN // 32), dtype=torch.uint8, generator=g)
    for suffix, tensor in (("weight", w1), ("weight_scale", sf)):
        param = getattr(experts, f"w13_{suffix}")
        assert experts.weight_loader(
            param,
            tensor,
            f"w13_{suffix}",
            shard_id="w1",
            expert_id=1,
            return_success=True,
        )
    assert torch.equal(experts.w13_weight[1].view(torch.uint8), w1)
    assert torch.equal(experts.w13_weight_scale[1], _kernel_scale(sf))
    assert torch.count_nonzero(experts.w13_weight[0].view(torch.uint8)) == 0
    with pytest.raises(ValueError, match="w3"):
        experts.weight_loader(
            experts.w13_weight, w1, "w13_weight", shard_id="w3", expert_id=0
        )


def test_norm_scale_loader_fills_every_replica_of_the_local_slots():
    """Rank 1 of 2 holds physical experts 3, 4, 5 of 4 logical + 2 redundant,
    i.e. logical 3, 0, 1."""
    experts = _relu2_experts(
        num_experts=6, num_local_experts=3, experts_start_idx=3, num_logical_experts=4
    )
    checkpoint = torch.randn(4, HIDDEN)
    param = experts.post_expert_norm_scale
    param.weight_loader(param, checkpoint)
    assert torch.equal(param.data, checkpoint[[3, 0, 1]])
    with pytest.raises(ValueError, match="post-expert norm scale shape"):
        param.weight_loader(param, checkpoint[:3])


def test_ergo_prequant_mxfp8_experts_load_untransposed_into_local_slots():
    """Pre-quantized MXFP8 `[E, out, in]` experts (`Amazon-FMR/Ergo-mxfp8`)
    land untransposed in this rank's slots; the others are skipped."""
    experts = _relu2_experts(
        num_experts=4, num_local_experts=2, experts_start_idx=2, num_logical_experts=4
    )
    model = _ergo_stub(experts, prequant=True)
    g = torch.Generator().manual_seed(0)
    checkpoint = {
        "up_proj": torch.randn(4, INTER, HIDDEN, generator=g),
        "up_proj_scale": torch.randint(118, 136, (4, INTER, HIDDEN // 32)),
        "down_proj": torch.randn(4, HIDDEN, INTER, generator=g),
        "down_proj_scale": torch.randint(118, 136, (4, HIDDEN, INTER // 32)),
    }
    checkpoint = {
        name: t.to(torch.float8_e4m3fn) if "scale" not in name else t.to(torch.uint8)
        for name, t in checkpoint.items()
    }

    loaded = model.load_weights(
        [(f"layers.1.feed_forward.{name}", t) for name, t in checkpoint.items()]
    )

    params = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    assert loaded == {f"model.layers.1.feed_forward.experts.{p}" for p in params}
    for param, name in (("w13_weight", "up_proj"), ("w2_weight", "down_proj")):
        weight = getattr(experts, param).view(torch.uint8)
        assert torch.equal(weight, checkpoint[name][2:].view(torch.uint8)), param


def test_ergo_slab_load_is_bit_identical_to_online_mxfp8():
    """MegaMoE quantizes each expert with the online MXFP8 MoE method's own
    quantization, so the codes and scales equal today's FusedMoE path."""
    num_logical = 4
    # Physical experts 2..5 of 4 logical + 2 redundant: logical 2, 3, 0, 1.
    with DEVICE:
        experts = _relu2_experts(
            num_experts=6,
            num_local_experts=4,
            experts_start_idx=2,
            num_logical_experts=4,
        )
    g = torch.Generator().manual_seed(0)
    # Checkpoint slabs are [num, in, out].
    up = (torch.randn(num_logical, HIDDEN, INTER, generator=g) / 16).bfloat16()
    down = (torch.randn(num_logical, INTER, HIDDEN, generator=g) / 8).bfloat16()
    up, down = up.to(DEVICE), down.to(DEVICE)
    up[1, :, 5] = 0  # an all-zero block
    # Two slabs of two experts each, as the released checkpoint splits them.
    for first in (0, 2):
        experts_slice = slice(first, first + 2)
        assert load_mxfp8_expert_slab(
            experts, "w13_weight", first, up[experts_slice]
        ) == (
            "w13_weight",
            "w13_weight_scale",
        )
        load_mxfp8_expert_slab(experts, "w2_weight", first, down[experts_slice])

    logical = [2, 3, 0, 1]
    for name, slab in (("w13", up), ("w2", down)):
        # What Mxfp8OnlineMoEMethod quantizes: the [E, N, K] FusedMoE weight.
        values, scales = Mxfp8OnlineMoEMethod._quantize_mxfp8_moe_weight(
            None, slab.transpose(1, 2).contiguous()
        )
        weight = getattr(experts, f"{name}_weight")
        scale = getattr(experts, f"{name}_weight_scale")
        assert torch.equal(weight.view(torch.uint8), values[logical].view(torch.uint8))
        assert torch.equal(scale, _kernel_scale(scales[logical]))


@pytest.mark.parametrize(
    ("supports_relu2", "buffer_takes_norm", "kernel_takes_norm", "missing"),
    [
        (True, True, True, None),
        (False, True, True, "the relu2 activation"),
        (False, False, True, "the relu2 activation and the post-expert norm"),
        (True, False, True, "the post-expert norm"),
        (True, True, False, "the post-expert norm"),
    ],
)
def test_relu2_and_post_expert_norm_need_a_deep_gemm_that_takes_them(
    monkeypatch, supports_relu2, buffer_takes_norm, kernel_takes_norm, missing
):
    """A DeepGEMM build without ReLU² or the post-expert norm fails at layer
    construction, naming the build to install."""

    def fp8_fp4_mega_moe(y, post_expert_norm_scales=None, post_expert_norm_eps=None):
        pass

    def old_kernel(y):
        pass

    def buffer(group, with_post_expert_norm=False):
        pass

    def old_buffer(group):
        pass

    fake = SimpleNamespace(
        FP8_FP4_MEGA_MOE_ACTIVATIONS=("relu2",) if supports_relu2 else ("swiglu",),
        get_symm_buffer_for_mega_moe=buffer if buffer_takes_norm else old_buffer,
        fp8_fp4_mega_moe=fp8_fp4_mega_moe if kernel_takes_norm else old_kernel,
    )
    monkeypatch.setattr("vllm.utils.deep_gemm._import_deep_gemm", lambda: fake)
    monkeypatch.setattr(
        f"{MODULE}.check_deep_gemm_mega_moe_kernel_options",
        check_deep_gemm_mega_moe_kernel_options,
    )
    if missing is None:
        _relu2_experts()
        return
    with pytest.raises(RuntimeError, match=f"need {missing}.*DEEPGEMM_SRC_DIR"):
        _relu2_experts()


def test_post_expert_norm_needs_the_fp8_fp4_kernel():
    with pytest.raises(NotImplementedError, match="post-expert norm"):
        _relu2_experts(weight_format=MEGA_MOE_BF16, activation=MegaMoEActivation())


def test_bf16_shared_expert_is_unsharded_non_gated_and_owns_a_norm_row(
    monkeypatch,
):
    """The fused shared expert is whole on every rank: L1 `[Is, H]` and L2
    `[H, Is]` BF16 without scales; the kernel's norm table gains its row."""
    experts = _shared_experts(monkeypatch)
    assert experts.num_shared_experts == SHARED_INTER // INTER
    assert experts.shared_l1_weight.shape == (SHARED_INTER, HIDDEN)
    assert experts.shared_l2_weight.shape == (HIDDEN, SHARED_INTER)
    assert experts.shared_l1_weight.dtype == torch.bfloat16
    assert not hasattr(experts, "shared_l1_weight_scale")
    assert experts.post_expert_norm_scale.shape == (2, HIDDEN)
    assert experts.shared_post_expert_norm_scale.shape == (HIDDEN,)
    # EPLB moves neither the shared weights nor the shared norm row.
    eplb = experts.get_expert_weights()
    assert len(eplb) == 5 and all(t.shape[0] == 2 for t in eplb)


def _old_kernel(y, shared_l1_weights=None, shared_l2_weights=None):
    """`fp8_fp4_mega_moe` from before BF16 shared experts."""


@pytest.mark.parametrize(
    ("shared_size", "api", "match"),
    [(INTER + 64, True, "multiple"), (SHARED_INTER, False, "deepgemm.cmake")],
    ids=["size", "old_api"],
)
def test_ergo_shared_expert_that_cannot_fuse_raises(
    monkeypatch, shared_size, api, match
):
    """Ergo has no shared MLP to fall back on when the kernel cannot fuse."""
    fake = _fake_deep_gemm()
    if not api:
        fake.fp8_fp4_mega_moe = _old_kernel
    monkeypatch.setattr("vllm.utils.deep_gemm._import_deep_gemm", lambda: fake)
    with pytest.raises(NotImplementedError, match=match):
        _relu2_experts(shared_intermediate_size=shared_size)


def _ergo_stub(
    experts: DeepGemmMegaMoEExperts, prequant: bool = False
) -> ErgoForCausalLM:
    """An `ErgoForCausalLM` whose `model.layers.1.feed_forward` is an `ErgoMoE`
    holding only `experts`, for Ergo's loader."""
    feed_forward = ErgoMoE.__new__(ErgoMoE)
    nn.Module.__init__(feed_forward)
    feed_forward.experts = experts
    feed_forward.is_prequant_experts = prequant
    layer = nn.Module()
    layer.feed_forward = feed_forward
    model = ErgoForCausalLM.__new__(ErgoForCausalLM)
    nn.Module.__init__(model)
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Module(), layer])
    return model


def test_ergo_loads_the_shared_expert_transposed_into_the_fused_layer(monkeypatch):
    """Checkpoint `shared_up_proj` `[H, Is]` and `shared_down_proj` `[Is, H]`
    are `[in, out]`; MegaMoE takes them as L1 `[Is, H]` and L2 `[H, Is]`,
    rounded to BF16. The routed norm scales fill the kernel table's expert
    rows and the shared norm scale its last row."""
    experts = _shared_experts(monkeypatch)
    model = _ergo_stub(experts)
    g = torch.Generator().manual_seed(0)
    up = torch.randn(HIDDEN, SHARED_INTER, generator=g)
    down = torch.randn(SHARED_INTER, HIDDEN, generator=g)
    scale = torch.randn(HIDDEN, generator=g)
    routed_scale = torch.randn(2, HIDDEN, generator=g)
    prefix = "layers.1.feed_forward."

    loaded = model.load_weights(
        [
            (prefix + "shared_up_proj", up),
            (prefix + "shared_down_proj", down),
            (prefix + "shared_expert_output_norm.scale", scale),
            (prefix + "expert_output_norm.scale", routed_scale),
        ]
    )

    params = (
        "shared_l1_weight",
        "shared_l2_weight",
        "shared_post_expert_norm_scale",
        "post_expert_norm_scale",
    )
    assert loaded == {f"model.{prefix}experts.{p}" for p in params}
    assert torch.equal(experts.shared_l1_weight, up.t().bfloat16())
    assert torch.equal(experts.shared_l2_weight, down.t().bfloat16())
    table = experts._post_expert_norm_kwargs()["post_expert_norm_scales"]
    assert torch.equal(table[:2], routed_scale)
    assert torch.equal(table[2], scale)


def test_eplb_moves_routed_rows_and_keeps_the_shared_expert(monkeypatch):
    """EPLB's row copy over `get_expert_weights()` swaps the two local experts:
    every routed tensor, the routed norm rows of the kernel's table included,
    moves, while the shared norm row and shared weights stay."""
    with DEVICE:
        experts = _shared_experts(monkeypatch)
    g = torch.Generator(DEVICE).manual_seed(0)
    for _, param in experts.named_parameters():
        if param.dtype == torch.float8_e4m3fn:
            # Finite E4M3 bytes; 0x7f is NaN.
            data = param.data.view(torch.uint8)
            data.copy_(torch.randint_like(data, 0x7F, generator=g))
        elif param.dtype == torch.int32:
            param.data.copy_(torch.randint_like(param, 1 << 30, generator=g))
        else:
            param.data.copy_(torch.randn(param.shape, generator=g, device=DEVICE))
    eplb = experts.get_expert_weights()
    before = {n: p.detach().clone() for n, p in experts.named_parameters()}
    buffers = [t.clone() for t in eplb]

    copy_rows(eplb, [0, 1], buffers, [1, 0])

    for name, param in experts.named_parameters():
        if name.startswith("shared_"):
            assert torch.equal(param, before[name]), name
            continue
        assert torch.equal(param[0], before[name][1]), name
        assert torch.equal(param[1], before[name][0]), name
    table = experts._post_expert_norm_kwargs()["post_expert_norm_scales"]
    assert torch.equal(table[:2], experts.post_expert_norm_scale)
    assert torch.equal(table[2], before["shared_post_expert_norm_scale"])


def test_layerwise_reload_rewrites_the_shared_norm_row(monkeypatch):
    """A layerwise reload replays only weight-loader calls into fresh zeroed
    tensors, then copies them into the live ones: the shared norm row must
    come through the loader, or the reload zeroes the shared output."""
    with DEVICE:
        experts = _shared_experts(monkeypatch)
    table = experts._post_expert_norm_kwargs()["post_expert_norm_scales"]

    def load(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        routed, shared = torch.randn(2, HIDDEN, generator=g), torch.randn(HIDDEN)
        for param, weight in (
            (experts.post_expert_norm_scale, routed),
            (experts.shared_post_expert_norm_scale, shared),
        ):
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
        return routed, shared

    load(0)
    record_metadata_for_reloading(experts)
    initialize_layerwise_reload(experts)
    routed, shared = load(1)
    finalize_layerwise_reload(experts, model_config=None)

    reloaded = experts._post_expert_norm_kwargs()["post_expert_norm_scales"]
    assert reloaded.data_ptr() == table.data_ptr()
    assert torch.equal(table[:2].cpu(), routed)
    assert torch.equal(table[2].cpu(), shared)


@pytest.mark.parametrize("shared", [False, True])
def test_relu2_norm_and_shared_expert_reach_the_kernel(monkeypatch, shared):
    """The launch takes ReLU² and the per-expert norm; a fused BF16 shared
    expert adds its unscaled weights, the BF16 input as `x_bf16` and a
    symmetric buffer laid out for it."""
    launches: list = []
    buffers: list = []
    monkeypatch.setattr(
        "vllm.utils.deep_gemm._import_deep_gemm",
        lambda: _fake_deep_gemm(launches, buffers),
    )
    monkeypatch.setattr(f"{MODULE}.prepare_megamoe_inputs", lambda *a, **k: None)
    monkeypatch.setattr(
        f"{MODULE}.get_ep_group", lambda: SimpleNamespace(device_group=object())
    )
    monkeypatch.setattr(DeepGemmMegaMoEExperts, "_symm_buffers", {})
    kwargs = {"shared_intermediate_size": SHARED_INTER} if shared else {}
    experts = _relu2_experts(post_expert_norm_eps=1e-5, **kwargs)
    monkeypatch.setattr(experts, "_synchronize_first_launch", lambda: None)
    hidden_states = torch.randn(3, HIDDEN).bfloat16()

    experts(hidden_states, torch.ones(3, 2), torch.zeros(3, 2, dtype=torch.int32))

    (kwargs,) = launches
    assert kwargs["l1_weights"][0] is experts.w13_weight
    assert kwargs["activation"] == "relu2"
    scales = kwargs["post_expert_norm_scales"]
    assert scales.shape == (2 + shared, HIDDEN)
    assert scales.data_ptr() == experts.post_expert_norm_scale.data_ptr()
    assert kwargs["post_expert_norm_eps"] == 1e-5
    if not shared:
        assert kwargs["shared_l1_weights"] is None
        return
    assert buffers == [(2, "fp8xfp8", "relu2", torch.bfloat16, True)]
    assert kwargs["shared_l1_weights"] is experts.shared_l1_weight
    assert kwargs["shared_l2_weights"] is experts.shared_l2_weight
    assert kwargs["x_bf16"] is hidden_states


@pytest.mark.parametrize("moe", ["mxfp8", "fp8_per_channel_static", None])
def test_mega_moe_requires_online_mxfp8_experts(moe):
    prefix = "model.layers.1.feed_forward.experts"
    quant_config = (
        None
        if moe is None
        else OnlineQuantizationConfig(QuantizationConfigArgs(moe=moe))
    )
    vllm_config = SimpleNamespace(quant_config=quant_config)
    if moe != "mxfp8":
        with pytest.raises(NotImplementedError, match="mxfp8"):
            _check_mega_moe_quantization(vllm_config, prefix)
        return
    _check_mega_moe_quantization(vllm_config, prefix)
    assert quant_config is not None and prefix in quant_config.quantized_layers


COMMON_SP_MODULE = "vllm.models.common.ops.sequence_parallel"
# Fewer tokens than ranks, odd counts and a multiple of the TP size.
SP_CASES = [(tp, n) for tp in (2, 4) for n in (1, 3, 8, 13)]


class _ThreadTPGroup:
    """A TP group of one thread per rank. Its all-reduce and reduce-scatter
    both sum in rank order with fp32 accumulation."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size)
        self._slots: list[torch.Tensor | None] = [None] * world_size
        self._local = threading.local()

    @property
    def rank(self) -> int:
        return self._local.rank

    @rank.setter
    def rank(self, rank: int) -> None:
        self._local.rank = rank

    def _exchange(self, x: torch.Tensor) -> list[torch.Tensor]:
        self._slots[self.rank] = x
        self._barrier.wait()
        parts = [p for p in self._slots if p is not None]
        self._barrier.wait()
        return parts

    def _sum(self, x: torch.Tensor) -> torch.Tensor:
        total = torch.zeros_like(x, dtype=torch.float32)
        for part in self._exchange(x):
            total += part.float()
        return total.to(x.dtype)

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        return self._sum(x)

    def all_gather(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        return torch.cat(self._exchange(x), dim)

    def reduce_scatter(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        assert dim == 0 and x.shape[0] % self.world_size == 0
        return self._sum(x).chunk(self.world_size)[self.rank]

    def run(self, fn) -> list:
        """`fn(rank)` on every rank at once."""
        results: list = [None] * self.world_size
        errors: list[BaseException] = []

        def target(rank: int) -> None:
            self.rank = rank
            try:
                results[rank] = fn(rank)
            except BaseException as e:
                errors.append(e)
                self._barrier.abort()

        threads = [
            threading.Thread(target=target, args=(r,)) for r in range(self.world_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        return results


@pytest.fixture
def thread_tp(monkeypatch):
    """Points the sequence-parallel helpers at a `_ThreadTPGroup`."""

    def make(world_size: int) -> _ThreadTPGroup:
        group = _ThreadTPGroup(world_size)
        common: dict[str, Any] = {
            "get_tensor_model_parallel_world_size": lambda: world_size,
            "get_tensor_model_parallel_rank": lambda: group.rank,
        }
        patches_by_module: dict[str, dict[str, Any]] = {
            # The collectives behind the SP ops; no custom all-reduce.
            COMMON_SP_MODULE: common
            | {
                "get_tp_group": lambda: SimpleNamespace(device_communicator=None),
                "tensor_model_parallel_all_gather": group.all_gather,
                "tensor_model_parallel_reduce_scatter": group.reduce_scatter,
            },
        }
        for module, patches in patches_by_module.items():
            for name, value in patches.items():
                monkeypatch.setattr(f"{module}.{name}", value)
        return group

    return make


@pytest.mark.parametrize(("tp_size", "num_tokens"), SP_CASES)
def test_norm_on_the_shard_matches_all_reduce_then_norm(thread_tp, tp_size, num_tokens):
    """Reduce-scatter, `residual_norm` on the shard and all-gather equal
    all-reduce then `residual_norm` bit for bit (same summation order)."""
    group = thread_tp(tp_size)
    hidden = 32
    with DEVICE:
        partials = torch.randn(tp_size, num_tokens, hidden).to(torch.bfloat16)
        shared_partials = torch.randn(tp_size, num_tokens, hidden).to(torch.bfloat16)
        residual = torch.randn(num_tokens, hidden)
        post, branch_coef, residual_coef, next_weight, shared_scale = (
            torch.rand(hidden) + 0.5 for _ in range(5)
        )

    def boundary(branch, shared, residual):
        return residual_norm_reference(
            branch,
            residual,
            post,
            branch_coef,
            residual_coef,
            next_weight,
            1e-6,
            shared=shared,
            shared_scale=shared_scale,
        )

    def rank_fn(rank: int):
        branch = opaque_sp_reduce_scatter(partials[rank])
        shared = opaque_sp_reduce_scatter(shared_partials[rank])
        new_residual, next_input = boundary(branch, shared, opaque_sp_shard(residual))
        sharded = (
            opaque_sp_all_gather(new_residual)[:num_tokens],
            opaque_sp_all_gather(next_input)[:num_tokens],
        )
        replicated = boundary(
            group.all_reduce(partials[rank]),
            group.all_reduce(shared_partials[rank]),
            residual,
        )
        return sharded, replicated

    for sharded, replicated in group.run(rank_fn):
        for s, r in zip(sharded, replicated):
            assert s.shape == r.shape
            assert torch.equal(s, r)


@pytest.mark.parametrize(("tp_size", "num_tokens"), [(2, 3), (4, 5), (4, 2)])
@pytest.mark.parametrize("context_mask", ["longer_buffer", "none"])
def test_every_mega_moe_layer_reads_one_shard_padding_mask(
    monkeypatch, tp_size, num_tokens, context_mask
):
    """Every MegaMoE layer of a forward reads the TP rank's padding-mask shard
    from the model's static buffer; rows padding the batch to the TP size are
    masked, whether the context's mask is a longer buffer or None."""
    prepared: list[torch.Tensor] = []
    monkeypatch.setattr(
        f"{MODULE}.prepare_megamoe_inputs",
        lambda *a, is_padding, **k: prepared.append(is_padding),
    )
    monkeypatch.setattr(
        f"{MODULE}.get_ep_group", lambda: SimpleNamespace(device_group=object())
    )
    monkeypatch.setattr(DeepGemmMegaMoEExperts, "_symm_buffers", {})
    experts = _shared_experts(monkeypatch)
    monkeypatch.setattr(experts, "_synchronize_first_launch", lambda: None)
    monkeypatch.setattr(
        f"{COMMON_SP_MODULE}.get_tensor_model_parallel_world_size", lambda: tp_size
    )

    # The last real row is padding; the stale rows after it are not marked.
    buffer = torch.zeros(4 * num_tokens, dtype=torch.bool)
    buffer[num_tokens - 1] = True
    is_padding = buffer if context_mask == "longer_buffer" else None
    chunk = cdiv(num_tokens, tp_size)
    expected = torch.ones(chunk * tp_size, dtype=torch.bool)
    expected[:num_tokens] = buffer[:num_tokens] if is_padding is not None else False
    model = SimpleNamespace(moe_padding_shard=torch.empty(chunk, dtype=torch.bool))
    for rank in range(tp_size):
        monkeypatch.setattr(
            f"{COMMON_SP_MODULE}.get_tensor_model_parallel_rank",
            lambda rank=rank: rank,
        )
        prepared.clear()
        context = SimpleNamespace(is_padding=is_padding)
        with override_forward_context(context):
            with ErgoModel.shard_moe_padding_mask(model, num_tokens):
                for _ in range(3):
                    experts(
                        torch.randn(chunk, HIDDEN).bfloat16(),
                        torch.ones(chunk, 2),
                        torch.zeros(chunk, 2, dtype=torch.int32),
                    )
            assert get_forward_context().is_padding is is_padding
        assert len(prepared) == 3
        for mask in prepared:
            assert mask.data_ptr() == model.moe_padding_shard.data_ptr()
            assert torch.equal(mask, expected[rank * chunk : (rank + 1) * chunk])


@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_shard_bookkeeping_has_no_token_count_branch(monkeypatch, backend):
    """Compiled once at 8 tokens with vLLM's guards dropped, row padding and
    sharding stay right at token counts that need padding or fall below the
    TP size."""
    monkeypatch.setattr(
        f"{COMMON_SP_MODULE}.get_tensor_model_parallel_world_size", lambda: 4
    )
    monkeypatch.setattr(f"{COMMON_SP_MODULE}.get_tensor_model_parallel_rank", lambda: 3)
    compiled = torch.compile(
        opaque_sp_shard,
        backend=backend,
        options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
    )
    x = torch.randn(8, 4, device=DEVICE)
    torch._dynamo.mark_dynamic(x, 0)
    compiled(x)
    for n in (1, 2, 3, 5, 13):
        x = torch.randn(n, 4, device=DEVICE)
        assert torch.equal(compiled(x), sp_shard(x))


FUSION_MODULE = "vllm.models.ergo.nvidia.ops.sequence_parallel"
GEMM_RS_MODULE = "vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar"
AG_ROWS_ENV = "VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS"
RS_ROWS_ENV = "VLLM_ERGO_SP_FUSED_REDUCE_SCATTER_MIN_ROWS"


def _pad_rows(x: torch.Tensor, tp_size: int) -> torch.Tensor:
    pad = (0, 0) * (x.ndim - 1) + (0, (-x.shape[0]) % tp_size)
    return torch.nn.functional.pad(x, pad)


class _StubLinear:
    """What the fused ops use of a bound layer."""

    def __init__(self, prefix: str, weight: torch.Tensor) -> None:
        self.prefix = prefix
        self.weight = weight
        self.output_size = weight.shape[0]

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return torch.nn.functional.linear(x, self.weight), None


@pytest.mark.parametrize("tp_size", [2, 4])
def test_projections_fuse_only_within_their_row_bounds(monkeypatch, thread_tp, tp_size):
    """The all-gather fuses into `wqkv` from 2048 gathered rows (shard rows x
    TP size) up to the reserved maximum, and `wo` into the reduce-scatter
    from 1024 tokens up to the GEMM-RS kernel's max M; other batches, decode
    and verify among them, take the plain collective and GEMM."""
    group = thread_tp(tp_size)
    monkeypatch.setattr(
        f"{FUSION_MODULE}.get_tensor_model_parallel_world_size", lambda: tp_size
    )
    fused = [{"ag": 0, "rs": 0} for _ in range(tp_size)]

    def count(kind: str) -> None:
        fused[group.rank][kind] += 1

    def all_gather_matmul(x, weight, return_gathered=True):
        assert not return_gathered
        count("ag")
        return group.all_gather(x, 0) @ weight.t()

    def gemm_rs_apply(x, layer):
        count("rs")
        return group.reduce_scatter(_pad_rows(layer(x)[0], tp_size), 0)

    monkeypatch.setattr(common_sp, "sp_all_gather_matmul", all_gather_matmul)
    gemm_rs = SimpleNamespace(apply=gemm_rs_apply, max_M=8192)
    monkeypatch.setitem(
        sys.modules, GEMM_RS_MODULE, SimpleNamespace(get_gemm_rs_ar=lambda: gemm_rs)
    )
    wqkv = _StubLinear("wqkv", torch.randn(8, 16, dtype=torch.bfloat16, device=DEVICE))
    wo = _StubLinear("wo", torch.randn(16, 8, dtype=torch.bfloat16, device=DEVICE))
    context = ForwardContext(
        no_compile_layers={"wqkv": wqkv, "wo": wo}, attn_metadata={}, slot_mapping={}
    )
    # (tokens, all-gather fused, reduce-scatter fused)
    cases = [
        (3, False, False),
        (1023, False, False),
        (1024, False, True),
        (2048 - tp_size, False, True),
        (2047, True, True),
        (8192, True, True),
        (8193, False, False),
    ]

    def rank_fn(rank: int) -> list[tuple[bool, bool]]:
        ran = []
        for num_tokens, _, _ in cases:
            before = dict(fused[rank])
            shard = torch.randn(
                cdiv(num_tokens, tp_size), 16, dtype=torch.bfloat16, device=DEVICE
            )
            qkv = fusion.sp_all_gather_linear(shard, wqkv, num_tokens, (2048, 8192))
            assert qkv.shape == (num_tokens, 8)
            attn = torch.randn(num_tokens, 8, dtype=torch.bfloat16, device=DEVICE)
            out = fusion.sp_linear_reduce_scatter(attn, wo, 1024)
            assert out.shape == (cdiv(num_tokens, tp_size), 16)
            ran.append(
                (fused[rank]["ag"] > before["ag"], fused[rank]["rs"] > before["rs"])
            )
        return ran

    want = [(ag, rs) for _, ag, rs in cases]
    with override_forward_context(context):
        assert group.run(rank_fn) == [want] * tp_size


def test_projection_uses_weights_from_the_active_engine(monkeypatch, dist_init):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.linear import ReplicatedLinear

    # Only the one-rank identity collective is stubbed.
    monkeypatch.setattr(common_sp, "sp_all_gather", lambda x: x)
    monkeypatch.setattr(fusion, "get_tensor_model_parallel_world_size", lambda: 1)
    contexts = []
    for value in (1, 2):
        config = VllmConfig()
        with set_current_vllm_config(config), torch.device(DEVICE):
            layer = ReplicatedLinear(4, 2, bias=False, prefix="same.wqkv")
        layer.weight.data.fill_(value)
        layer.quant_method.process_weights_after_loading(layer)
        fusion._register_projection(config, layer)
        contexts.append(
            (
                layer,
                ForwardContext(
                    no_compile_layers=config.compilation_config.static_forward_context,
                    attn_metadata={},
                    slot_mapping={},
                ),
            )
        )

    # Both engines have a projection with the same prefix.
    for value, (layer, context) in enumerate(contexts, 1):
        x = torch.ones(1, 4, device=DEVICE, dtype=layer.weight.dtype)
        with override_forward_context(context):
            actual = fusion.sp_all_gather_linear(x, layer, 1, (2, 8))
        torch.testing.assert_close(actual, torch.full_like(actual, 4 * value))


def _fusion_config(
    max_tokens: int = 8192, ubatching: bool = False, tp_size: int = 4
) -> SimpleNamespace:
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_tokens),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(
            use_ubatching=ubatching, tensor_parallel_size=tp_size
        ),
    )


_AG_ON = {AG_ROWS_ENV: "2048"}
_BOTH_ON = _AG_ON | {"VLLM_ENABLE_GEMM_RS": "1"}


@pytest.mark.parametrize(
    ("env", "max_tokens", "ubatching", "gemm_rs_ready", "ag_rows", "rs_min_rows"),
    [
        ({}, 8192, False, True, None, None),
        (_AG_ON, 8192, False, True, (2048, 8192), None),
        (_BOTH_ON, 8190, False, True, (2048, 8192), 1024),
        (_BOTH_ON | {RS_ROWS_ENV: "4096"}, 8192, False, True, (2048, 8192), 4096),
        (_BOTH_ON, 8192, False, False, (2048, 8192), None),
        (_BOTH_ON, 2000, False, True, None, 1024),
        (_BOTH_ON, 1000, False, True, None, None),
        (_BOTH_ON | {"VLLM_BATCH_INVARIANT": "1"}, 8192, False, True, None, None),
        (_AG_ON, 8192, True, True, None, None),
        (
            _AG_ON | {"TORCH_SYMM_MEM_ENABLE_NATIVE_ASYNC_TP": "1"},
            8192,
            False,
            True,
            None,
            None,
        ),
    ],
)
def test_projection_fusion_is_opt_in(
    monkeypatch, env, max_tokens, ubatching, gemm_rs_ready, ag_rows, rs_min_rows
):
    """The all-gather fuses into `wqkv` only from a positive
    `VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS` the batch limit reaches, and not
    under ubatching or torch's native async-TP path (another GEMM for
    2049-4096 rows); `wo` fuses into the reduce-scatter only with
    `VLLM_ENABLE_GEMM_RS`, a batch limit that reaches its threshold and a
    kernel workspace that initializes. Neither under batch invariance. At TP4
    the all-gather workspace is one 32 MiB shard of the 8192-token batch, as
    much as the multimem gather of 2048 rows."""
    tp_size = 4
    for module in (FUSION_MODULE, COMMON_SP_MODULE):
        monkeypatch.setattr(
            f"{module}.get_tensor_model_parallel_world_size", lambda: tp_size
        )
    monkeypatch.setattr(
        f"{FUSION_MODULE}.current_platform", SimpleNamespace(is_cuda=lambda: True)
    )
    monkeypatch.setattr(common_sp, "_has_fused_all_gather_matmul", lambda: True)
    monkeypatch.setattr(
        common_sp,
        "get_tp_group",
        lambda: SimpleNamespace(device_group=SimpleNamespace(group_name="tp")),
    )
    reserved: list[int] = []
    symm_mem = "torch.distributed._symmetric_memory"
    monkeypatch.setattr(f"{symm_mem}.enable_symm_mem_for_group", lambda name: None)
    monkeypatch.setattr(
        f"{symm_mem}.get_symm_mem_workspace",
        lambda name, min_size: reserved.append(min_size),
    )
    gemm_rs_inits: list[tuple[int, bool]] = []

    def maybe_init_gemm_rs_ar(vllm_config, *, N, all_reduce):
        gemm_rs_inits.append((N, all_reduce))
        return gemm_rs_ready

    monkeypatch.setitem(
        sys.modules,
        GEMM_RS_MODULE,
        SimpleNamespace(maybe_init_gemm_rs_ar=maybe_init_gemm_rs_ar),
    )
    for name in (
        AG_ROWS_ENV,
        RS_ROWS_ENV,
        "VLLM_ENABLE_GEMM_RS",
        "VLLM_BATCH_INVARIANT",
        "TORCH_SYMM_MEM_ENABLE_NATIVE_ASYNC_TP",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    options = fusion.init_projection_fusion(_fusion_config(max_tokens, ubatching), 8192)
    assert options == fusion.ProjectionFusion(ag_rows, rs_min_rows)
    assert reserved == ([] if ag_rows is None else [32 << 20])
    asked = (
        "VLLM_ENABLE_GEMM_RS" in env
        and "VLLM_BATCH_INVARIANT" not in env
        and max_tokens >= 1024
    )
    assert gemm_rs_inits == ([(8192, False)] if asked else [])


@pytest.mark.parametrize(
    ("env", "match"),
    [({AG_ROWS_ENV: "-1"}, "row count or 0"), ({RS_ROWS_ENV: "0"}, "positive")],
)
def test_projection_fusion_rejects_bad_thresholds(monkeypatch, env, match):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=match):
        fusion.init_projection_fusion(_fusion_config(), 8192)


# Ergo-sized projections across the TP group: hidden 8192, `wqkv` output
# 10240 and `wo` input 8192, split over the ranks.
_HIDDEN, _QKV_OUT, _WO_IN = 8192, 10240, 8192
_MAX_TOKENS = 8192


def _count_calls(m, owner, name: str) -> list[int]:
    calls = [0]
    original = getattr(owner, name)

    def counted(*args, **kwargs):
        calls[0] += 1
        return original(*args, **kwargs)

    m.setattr(owner, name, counted)
    return calls


def _init_fusion_rank(m, tp_size, rank, port):
    """A TP rank with both fusions set up at the recipe thresholds (2048
    gathered rows, 1024 tokens) for 8192-token batches, Ergo-sized `wqkv` and
    `wo` bound to them, and counters of the fused calls."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import get_tp_group
    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import GemmRsAr
    from vllm.model_executor.layers.linear import ReplicatedLinear, RowParallelLinear

    m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(tp_size, 1, rank, port)
    # The plain reduce-scatter sums on the NVSwitch (multimem) at every size
    # under test, as the kernel does; it otherwise takes the Lamport kernel's
    # FP32 sum up to 16 MiB and NCCL above 64 MiB.
    ca_comm = getattr(get_tp_group().device_communicator, "ca_comm", None)
    assert ca_comm is not None and ca_comm.mnnvl_multimem_rs_supported
    assert not ca_comm.mnnvl_multimem_rs_initialized
    m.setattr(ca_comm, "max_mnnvl_reduce_scatter_size", 0)
    m.setattr(
        ca_comm, "max_mnnvl_multimem_reduce_scatter_size", _MAX_TOKENS * _HIDDEN * 2
    )
    m.setenv(AG_ROWS_ENV, "2048")
    m.setenv("VLLM_ENABLE_GEMM_RS", "1")
    m.delenv(RS_ROWS_ENV, raising=False)
    options = fusion.init_projection_fusion(
        _fusion_config(_MAX_TOKENS, tp_size=tp_size), _HIDDEN
    )
    assert options == fusion.ProjectionFusion((2048, _MAX_TOKENS), 1024)
    vllm_config = VllmConfig()
    with set_current_vllm_config(vllm_config), torch.device(device):
        wqkv = ReplicatedLinear(
            _HIDDEN,
            _QKV_OUT // tp_size,
            bias=False,
            params_dtype=torch.bfloat16,
            prefix="wqkv",
        )
        wo = RowParallelLinear(
            _WO_IN,
            _HIDDEN,
            bias=False,
            reduce_results=False,
            params_dtype=torch.bfloat16,
            prefix="wo",
        )
    for layer in (wqkv, wo):
        layer.quant_method.process_weights_after_loading(layer)
    assert fusion.bind_all_gather_linear(vllm_config, wqkv)
    assert fusion.bind_linear_reduce_scatter(vllm_config, wo)
    calls = SimpleNamespace(
        ag=_count_calls(m, common_sp, "sp_all_gather_matmul"),
        rs=_count_calls(m, GemmRsAr, "apply"),
    )
    context = ForwardContext(
        no_compile_layers=vllm_config.compilation_config.static_forward_context,
        attn_metadata={},
        slot_mapping={},
    )
    return device, wqkv, wo, calls, context


def _projection_data(device, tp_size, num_tokens, seed):
    """Identical on every rank: the gathered `wqkv` input, the `wqkv` shard,
    and each rank's `wo` input and weight shard."""
    generator = torch.Generator(device=device).manual_seed(seed)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, device=device, generator=generator) * scale

    rows = cdiv(num_tokens, tp_size)
    return SimpleNamespace(
        rows=rows,
        num_tokens=num_tokens,
        qkv_input=randn(rows * tp_size, _HIDDEN).bfloat16(),
        wqkv=randn(_QKV_OUT // tp_size, _HIDDEN, scale=0.02).bfloat16(),
        attn=randn(tp_size, num_tokens, _WO_IN // tp_size).bfloat16(),
        wo=randn(tp_size, _HIDDEN, _WO_IN // tp_size, scale=0.02).bfloat16(),
    )


def _err(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    diff = got.double() - ref
    return (diff.norm() / ref.norm()).item(), diff.abs().max().item()


def _assert_no_further_from_fp64(got, plain, ref) -> None:
    """`got` is no further from fp64 than the plain path beyond 10% in
    relative L2 and 50% in max error."""
    (g_l2, g_max), (p_l2, p_max) = _err(got, ref), _err(plain, ref)
    assert g_l2 <= 1.1 * p_l2 and g_max <= 1.5 * p_max, (g_l2, p_l2, g_max, p_max)


def _check_all_gather_linear(rank, data, fused, wqkv, calls, bitwise):
    """All-gather + `wqkv` equals the all-gather's first `num_tokens` rows
    then the layer's GEMM (the unfused model's computation) bit for bit, or
    without `bitwise` is no further from fp64; the fused op runs exactly
    from the threshold on."""
    wqkv.weight.data.copy_(data.wqkv)
    shard = data.qkv_input[rank * data.rows : (rank + 1) * data.rows]
    before = calls.ag[0]
    got = fusion.sp_all_gather_linear(shard, wqkv, data.num_tokens, (2048, _MAX_TOKENS))
    assert calls.ag[0] - before == int(fused)
    gathered = common_sp.sp_all_gather(shard)[: data.num_tokens]
    want, _ = wqkv(gathered)
    if bitwise:
        assert torch.equal(got, want), (
            f"num_tokens {data.num_tokens}: max |diff| "
            f"{(got.float() - want.float()).abs().max().item():.3g}"
        )
    else:
        ref = gathered.double() @ data.wqkv.double().t()
        _assert_no_further_from_fp64(got, want, ref)


def _wo_reference(data, rank, tp_size) -> torch.Tensor:
    """This rank's shard of the fp64 sum of every rank's `wo` partial."""
    shard = slice(rank * data.rows, (rank + 1) * data.rows)
    attn = _pad_rows(data.attn.transpose(0, 1), tp_size)[shard].transpose(0, 1)
    return sum(attn[r].double() @ data.wo[r].double().t() for r in range(tp_size))


def _check_linear_reduce_scatter(rank, tp_size, data, fused, wo, calls):
    """`wo` + reduce-scatter: the kernel runs exactly from the threshold on;
    fused, it is no further from fp64 than the GEMM then the multimem
    reduce-scatter, and the last rank's padding rows are zero as there."""
    wo.weight.data.copy_(data.wo[rank])
    x = data.attn[rank]
    before = calls.rs[0]
    got = fusion.sp_linear_reduce_scatter(x, wo, 1024)
    assert calls.rs[0] - before == int(fused)
    plain = common_sp.sp_reduce_scatter(wo(x)[0])
    assert got.shape == plain.shape == (data.rows, _HIDDEN)
    if not fused:
        assert torch.equal(got, plain)
        return
    num_real = min(max(data.num_tokens - rank * data.rows, 0), data.rows)
    assert not got[num_real:].any()
    ref = _wo_reference(data, rank, tp_size)
    _assert_no_further_from_fp64(got[:num_real], plain[:num_real], ref[:num_real])


def _all_gather_cases(tp_size: int) -> list[tuple[int, bool]]:
    """(tokens, fused), counted in gathered rows, so a token count that pads
    up to the threshold fuses; up to 2048 rows torch gathers with multimem,
    above it pipelines per-shard GEMMs. At TP4 every multiple of 16 from 2048
    to 8192 (the sizes serving runs prefill at) plus odd counts, whose
    padding rows stay out of the GEMM."""
    cases = [(3, False), (1027, False), (2048 - tp_size, False)]
    odd = [2047, 2049, 3001, 4099, 6143, 8191]
    if tp_size == 4:
        sizes = sorted({*range(2048, 8193, 16), *odd})
    else:
        sizes = sorted({2048, 4096, 8192, *odd})
    return cases + [(n, True) for n in sizes]


_REDUCE_SCATTER_CASES = [
    (3, False),
    (1023, False),
    (1024, True),
    (1027, True),
    (4099, True),
    (8192, True),
]


def _check_graph_replays(rank, tp_size, device, wqkv, wo, calls, num_tokens):
    """Both fused ops captured in one CUDA graph and replayed on new inputs,
    with eager fused calls between replays: `wqkv` equals eager bit for bit,
    `wo` stays as close to fp64 as the eager plain path."""
    static = _projection_data(device, tp_size, num_tokens, 0)
    wqkv.weight.data.copy_(static.wqkv)
    wo.weight.data.copy_(static.wo[rank])
    shard = slice(rank * static.rows, (rank + 1) * static.rows)

    def block(data):
        return (
            fusion.sp_all_gather_linear(
                data.qkv_input[shard], wqkv, num_tokens, (2048, _MAX_TOKENS)
            ),
            fusion.sp_linear_reduce_scatter(data.attn[rank], wo, 1024),
        )

    start = calls.ag[0], calls.rs[0]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        block(static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = block(static)

    for replay in range(1, 6):
        fresh = _projection_data(device, tp_size, num_tokens, replay)
        static.qkv_input.copy_(fresh.qkv_input)
        static.attn.copy_(fresh.attn)
        graph.replay()
        qkv, out = (o.clone() for o in outputs)
        fresh.wo = static.wo
        eager_qkv, _ = block(fresh)
        assert torch.equal(qkv, eager_qkv), replay
        plain = common_sp.sp_reduce_scatter(wo(fresh.attn[rank])[0])
        _assert_no_further_from_fp64(out, plain, _wo_reference(fresh, rank, tp_size))
    # Warm-up, capture, and one eager call per replay.
    assert (calls.ag[0] - start[0], calls.rs[0] - start[1]) == (7, 7)


@ray.remote(num_gpus=1, max_calls=1)
def _run_fused_projections(monkeypatch, tp_size, pp_size, rank, port):
    with monkeypatch.context() as m:
        device, wqkv, wo, calls, context = _init_fusion_rank(m, tp_size, rank, port)
        with override_forward_context(context):
            for step in range(2):
                for num_tokens, fused in _all_gather_cases(tp_size):
                    data = _projection_data(
                        device, tp_size, num_tokens, step + num_tokens
                    )
                    # At TP8 (shard N 1280) cuBLAS picks per-shard GEMMs whose
                    # rows differ from the full-M GEMM's at some sizes (4096).
                    _check_all_gather_linear(
                        rank, data, fused, wqkv, calls, bitwise=tp_size != 8
                    )
                for num_tokens, fused in _REDUCE_SCATTER_CASES:
                    data = _projection_data(
                        device, tp_size, num_tokens, step + num_tokens
                    )
                    _check_linear_reduce_scatter(rank, tp_size, data, fused, wo, calls)
            # The multimem gather and the per-shard pipeline.
            for num_tokens in (2048, 8192):
                _check_graph_replays(rank, tp_size, device, wqkv, wo, calls, num_tokens)


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="symmetric-memory fused ops and GEMM-RS need SM100",
)
@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_fused_projections_match_the_plain_path(monkeypatch, tp_size):
    """At Ergo's shapes on fresh data each call: the all-gather fused into
    `wqkv` (multimem gather + one GEMM up to 2048 rows, per-shard GEMMs
    above) equals the all-gather then the GEMM bit for bit at TP2/TP4 and is
    no further from fp64 at TP8; `wo` fused into the reduce-scatter (BF16
    partials, multimem FP32 sum, one rounding) is no further from fp64 than
    the GEMM then the multimem reduce-scatter. Each fuses exactly from its
    threshold, and both capture into CUDA graphs with the workspaces
    allocated at setup."""
    if torch.accelerator.device_count() < tp_size:
        pytest.skip(f"Need {tp_size} GPUs.")
    multi_process_parallel(monkeypatch, tp_size, 1, _run_fused_projections)
