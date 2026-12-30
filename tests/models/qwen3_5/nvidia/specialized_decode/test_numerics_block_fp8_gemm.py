# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The T2 contract for the specialized decode's SM90 block-FP8 GEMMs
(`hopper/gemm`): the per-tile grid kernel and the persistent stream-K kernel,
at this model's dense projection shapes and the MTP3 decode widths.

Both kernels promote each 128-wide K block to float32 exactly as
`numerics.block_fp8_linear` declares. What they add is the split-K /
stream-K reduction: a tile's partial sums are added in a fixed order, at most
`K / 128 - 1` more float32 additions, declared below.

The CUDA-graph test replays each kernel twice against its eager result: the
persistent kernel's arrival counters must come back to zero after every call.

Two variants inherit the grid kernel's contract through bit-identity:
- the bf16-input kernel (`block_fp8_gemm_quant_x`) quantizes the activations
  itself and must equal the engine's `per_token_group_quant_fp8` followed by
  the grid kernel with the same tiling, with float32 and with UE8M0
  (power-of-two) activation scales;
- the static K loop (`GemmConfig.window`) keeps each element's promotion
  order, so it must equal the serial loop.

A case whose split-K cluster cannot launch on the device under test (no GPC
with enough SMs, e.g. a small MIG slice) skips with that reason.
"""

from dataclasses import dataclass

import pytest
import torch

from tests.models.common.specialized_decode import bounds as B
from tests.models.common.specialized_decode.numerics import DecodeNumerics
from tests.models.qwen3_5.nvidia.specialized_decode.numerics import (
    BF16_ROUNDOFF,
    BLOCK,
    E4M3_MAX,
    Qwen35Spec,
    block_fp8_linear,
    dequant_block_fp8,
    quantize_tokens,
)
from vllm.platforms import current_platform

if not current_platform.is_cuda() or not current_platform.is_device_capability_family(
    90
):
    pytest.skip("SM90 block-FP8 WGMMA", allow_module_level=True)

from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gemm import (  # noqa: E402
    GemmConfig,
    PersistentConfig,
    QuantXConfig,
    block_fp8_gemm,
    block_fp8_gemm_quant_x,
    persistent_gemm,
)
from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gemm.linear import (  # noqa: E402
    cluster_unfit,
)

# (N, K): GDN in_proj_qkvz, GDN out_proj and attention o_proj, attention qkv
# (with the output gate), shared-expert gate_up and down.
SHAPES = [(12288, 2048), (2048, 4096), (9216, 2048), (1024, 2048), (2048, 512)]


def _randn(*shape: int, seed: int) -> torch.Tensor:
    """Normal draws made on the CPU, so every GPU tests the same values: the
    CUDA generator's draws for a seed change with the device's SM count."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator).to("cuda")


def _block_weights(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    w = _randn(n, k, seed=seed) * 0.02
    amax = w.view(n // BLOCK, BLOCK, k // BLOCK, BLOCK).abs().amax(dim=(1, 3))
    scales = (amax / E4M3_MAX).clamp(min=1e-12).float()
    full = scales.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return (w / full).to(torch.float8_e4m3fn), scales


def _token_major(x_scales: torch.Tensor) -> torch.Tensor:
    """`[M, K/128]` scales in the layout the kernels read: tokens contiguous,
    the row stride padded to a multiple of 4 (what
    `per_token_group_quant_fp8(..., column_major_scales=True,
    tma_aligned_scales=True)` produces)."""
    m, groups = x_scales.shape
    m_pad = max(4, -(-m // 4) * 4)
    buf = torch.zeros(groups, m_pad, dtype=torch.float32, device=x_scales.device)
    buf[:, :m] = x_scales.T
    return buf.T[:m]


def _block_t(width: int) -> int:
    return min(128, max(8, 1 << (width - 1).bit_length()))


def _config(kind: str, width: int, k: int):
    bt = _block_t(width)
    rows = 2 if bt >= 64 else 1
    if kind == "persistent":
        return PersistentConfig(row_wgs=rows, block_t=bt, stages=6)
    split = min(4, k // BLOCK) if bt <= 16 else 1
    return GemmConfig(row_wgs=rows, block_t=bt, stages=4, split_k=split)


def _skip_unless_launchable(kind: str, config, k: int) -> None:
    reason = cluster_unfit(kind, config, k, torch.accelerator.current_device_index())
    if reason:
        pytest.skip(reason)


def _run(kind: str, inputs, out=None):
    x_codes, x_scales, w_codes, w_scales = inputs
    config = _config(kind, x_codes.shape[0], x_codes.shape[1])
    _skip_unless_launchable(kind, config, x_codes.shape[1])
    gemm = persistent_gemm if kind == "persistent" else block_fp8_gemm
    return gemm(x_codes, _token_major(x_scales), w_codes, w_scales, config, out=out)


@dataclass
class DecodeGemm(Qwen35Spec):
    n: int = 12288
    k: int = 2048
    kind: str = "grid"

    def __post_init__(self):
        self.weights = _block_weights(self.n, self.k, seed=self.n + self.k)

    def build(self, width: int, seed: int):
        x = _randn(width, self.k, seed=seed)
        # a few outlier channels, as hidden states have
        x[:, :: self.k // 8] *= 20.0
        return (*quantize_tokens(x.bfloat16()), *self.weights)

    def declare(self, inputs):
        x_codes, x_scales, w_codes, w_scales = inputs
        declared = block_fp8_linear(
            x_codes, x_scales, w_codes, w_scales, out_dtype=None
        )
        x = dequant_block_fp8(x_codes, x_scales, (1, BLOCK))
        w = dequant_block_fp8(w_codes, w_scales, (BLOCK, BLOCK))
        magnitude = x.abs() @ w.abs().T
        reduction = (self.k // BLOCK - 1) * B.F32_ROUNDOFF * magnitude
        declared = B.Bounded(declared.value, declared.error + reduction)
        return B.rounded(declared, relative=BF16_ROUNDOFF)

    def run(self, inputs):
        return _run(self.kind, inputs)


class TestBlockFp8Gemm(DecodeNumerics):
    @pytest.fixture(params=SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
    def spec(self, request):
        n, k = request.param
        return DecodeGemm(n=n, k=k, kind="grid")


class TestBlockFp8GemmPersistent(DecodeNumerics):
    @pytest.fixture(params=SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
    def spec(self, request):
        n, k = request.param
        return DecodeGemm(n=n, k=k, kind="persistent")


@pytest.mark.parametrize("kind", ["grid", "persistent"])
@pytest.mark.parametrize("width", [1, 12, 33, 200])
def test_cuda_graph_replay_matches_eager(kind: str, width: int):
    spec = DecodeGemm(n=2048, k=4096, kind=kind)
    inputs = spec.build(width, seed=width)
    eager = spec.run(inputs)
    out = torch.empty_like(eager)
    _run(kind, inputs, out=out)  # compiles and sizes the workspace outside capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(kind, inputs, out=out)
    for _ in range(2):
        out.zero_()
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(out, eager)


def _engine_quant(x: torch.Tensor, ue8m0: bool = False):
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    # use_ue8m0 explicit: its default follows whether DeepGEMM's E8M0 path is
    # in use on this machine.
    return per_token_group_quant_fp8(
        x,
        BLOCK,
        column_major_scales=True,
        tma_aligned_scales=True,
        use_ue8m0=ue8m0,
    )


def _activations(width: int, k: int, seed: int) -> torch.Tensor:
    x = _randn(width, k, seed=seed)
    x[:, :: k // 8] *= 20.0
    if width > 1:
        x[1] = 0.0  # an all-zero token: the scale takes the eps floor
    return x.bfloat16()


@pytest.mark.parametrize("ue8m0", [False, True])
@pytest.mark.parametrize("n,k", SHAPES, ids=lambda v: str(v))
@pytest.mark.parametrize("width", [1, 4, 12, 33, 64])
def test_quant_x_equals_engine_quant_then_gemm(n: int, k: int, width: int, ue8m0: bool):
    w_codes, w_scales = _block_weights(n, k, seed=n + k)
    x = _activations(width, k, seed=width)
    bt = min(64, _block_t(width))
    # split-K where the tile is small; else the least split whose resident
    # activation codes fit in shared memory
    qcfg = None
    for split in (2, 1, 4, 8) if bt <= 16 else (1, 2, 4, 8):
        qcfg = QuantXConfig(row_wgs=1, block_t=bt, stages=4, split_k=split, ue8m0=ue8m0)
        try:
            qcfg.validate_k(k)
            break
        except AssertionError:
            qcfg = None
    assert qcfg is not None
    gcfg = GemmConfig(row_wgs=1, block_t=bt, stages=4, split_k=qcfg.split_k)
    _skip_unless_launchable("qx", qcfg, k)
    _skip_unless_launchable("grid", gcfg, k)
    x_codes, x_scales = _engine_quant(x, ue8m0)
    expected = block_fp8_gemm(x_codes, x_scales, w_codes, w_scales, gcfg)
    got = block_fp8_gemm_quant_x(x, w_codes, w_scales, qcfg)
    assert torch.equal(got, expected)


@pytest.mark.parametrize("window", [2, 4, 8])
@pytest.mark.parametrize("width", [1, 12, 33])
@pytest.mark.parametrize("n,k", [(2048, 4096), (2048, 512)], ids=lambda v: str(v))
def test_static_k_loop_equals_serial(n: int, k: int, width: int, window: int):
    w_codes, w_scales = _block_weights(n, k, seed=n + k)
    x_codes, x_scales = _engine_quant(_activations(width, k, seed=width))
    bt = _block_t(width)
    if window * bt > 256:
        pytest.skip("accumulators exceed the register budget")
    split = 2 if k // BLOCK >= 8 else 1
    serial = GemmConfig(block_t=bt, stages=8, split_k=split, overlap=False)
    _skip_unless_launchable("grid", serial, k)
    expected = block_fp8_gemm(x_codes, x_scales, w_codes, w_scales, serial)
    for cfg in (
        GemmConfig(block_t=bt, stages=8, split_k=split, window=window),
        GemmConfig(block_t=bt, stages=8, split_k=split, overlap=True),
    ):
        got = block_fp8_gemm(x_codes, x_scales, w_codes, w_scales, cfg)
        assert torch.equal(got, expected), cfg
