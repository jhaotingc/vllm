# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The T2 contract (`DecodeNumerics`) for the specialized DFlash drafter's
GEMMs.

The drafter's specialized paths claim BF16 operands, FP32 accumulation and the
stock ops' BF16 roundings at the stock points, so that against the stock
drafter only summation orders differ. This file declares that arithmetic once
per op and holds the specialized kernel and the stock path to the same
declaration:

- `linears.run` (FlashInfer's warp split-K; the `gemm` and `fused` variants)
  and cuBLAS, at the drafter's five weight shapes;
- `hopper/draft/warp_gemm.py` (the `layer` variant: an RMSNorm prologue, a
  residual-add or SiLU*mul epilogue) and the stock chain it replaces
  (`rms_norm`, cuBLAS, `fused_add_rms_norm` or `silu_and_mul`).

Each BF16 store is emulated, not bounded: the reference holds the rounded
value, and the bound is how far the rounding of anything inside the
pre-rounding bound can land from it. Where that interval holds no rounding
boundary the bound is zero, so the output must be the reference's BF16 value
exactly.

The FP32 accumulation is declared at the shared default depth (`K + 1`), which
holds for any summation order: the warp split-K's, cuBLAS's and the fused
kernel's orders differ, and that is all that may differ. Neither kernel pads:
each row count runs as itself, so every row count up to the largest one the
tactic table holds is a width, and each is checked.

The two transcendentals, with their documented accuracy:

- `rsqrt.approx.f32`: maximum relative error 2^-22.9 (PTX ISA, "rsqrt"). The
  fused prologue issues it, and vLLM's `rms_norm` and `fused_add_rms_norm`
  reach it through `rsqrtf` (2 ulp; CUDA C++ Programming Guide, "Mathematical
  Functions", single-precision table). The shared `rms_norm` bound charges
  2^-23 for the reciprocal square root; `RSQRT_RELATIVE` is charged on top.
- `expf`: maximum error 2 ulp (the same table). The fused SiLU*mul epilogue
  calls it, as does vLLM's `silu_and_mul`; `csrc/activation_kernels.cu` is
  built without `--use_fast_math`, so it is `expf`, not `__expf`.
"""

from dataclasses import dataclass

import pytest
import torch

from tests.models.common.specialized_decode import bounds as B
from tests.models.common.specialized_decode import reference as R
from tests.models.common.specialized_decode.numerics import (
    DecodeNumerics,
    sweep_widths,
)
from tests.models.qwen3_5.nvidia.specialized_decode.numerics import Qwen35Spec
from vllm.platforms import current_platform

if not current_platform.is_cuda() or not current_platform.is_device_capability(90):
    pytest.skip("SM90 tables and kernels", allow_module_level=True)

EPS = 1e-6
RSQRT_RELATIVE = 2.0**-22
EXPF_RELATIVE = 2.0**-22  # 2 ulp of a float32
SILU_CURVATURE = 0.5  # max |silu''(g)| over every g, reached at g = 0

# The drafter's BF16 weight shapes (N, K): fc, the fused context K/V and
# gate_up, qkv, o_proj, down.
LINEAR_SHAPES = [(2048, 16384), (12288, 2048), (6144, 2048), (2048, 4096), (2048, 6144)]

# (prologue, epilogue, weight rows N, K) of the drafter layer's four fused GEMMs.
FUSED = {
    "qkv": ("rmsnorm", "store", 6144, 2048),
    "o_proj": ("none", "residual", 2048, 4096),
    "gate_up": ("rmsnorm", "silu_mul", 12288, 2048),
    "down": ("none", "residual", 2048, 6144),
}

PACKAGE = "vllm/models/qwen3_5/nvidia/specialized_decode"


# ------------------------------------------------------------- declarations
def stored_bf16(x: B.Bounded) -> B.Bounded:
    """`x` stored to BF16 (round to nearest even), emulated. RNE is monotone,
    so anything within `x.error` of `x.value` rounds to a value between the
    roundings of the interval's two ends."""
    value = R.bf16_rne(x.value)
    low = R.bf16_rne(x.value - x.error)
    high = R.bf16_rne(x.value + x.error)
    return B.Bounded(value, torch.maximum(value - low, high - value))


def _columns(x: B.Bounded, cols: slice) -> B.Bounded:
    return B.Bounded(x.value[:, cols].contiguous(), x.error[:, cols].contiguous())


def declare_rms_norm(x: torch.Tensor, gamma: torch.Tensor) -> B.Bounded:
    """`bf16(x * rsqrt(sum(x^2) / K + eps) * gamma)`: vLLM's `rms_norm` and the
    fused prologue alike, two FP32 multiplies and one BF16 store."""
    normed = B.rounded(B.rms_norm(B.Bounded.exact(x), EPS), relative=RSQRT_RELATIVE)
    normed = B.mul(normed, B.Bounded.exact(gamma.expand_as(x)))
    return stored_bf16(normed)


def residual_sum(acc: B.Bounded, residual: torch.Tensor) -> B.Bounded:
    """`bf16(acc) + residual` in FP32, before its store: the GEMM's BF16 output
    added to the residual stream, as `fused_add_rms_norm` updates it."""
    return B.add(stored_bf16(acc), B.Bounded.exact(residual))


def silu_product(acc: B.Bounded) -> B.Bounded:
    """`bf16(silu(bf16(gate))) * bf16(up)` in FP32, before its store, with
    `silu(g) = g / (1 + expf(-g))`: vLLM's `silu_and_mul` on the GEMM's BF16
    output. `expf`'s 2 ulp go through `d silu / d e = -g sigmoid(g)^2`; the
    add and the IEEE divide round once each.

    Each BF16 store can leave its operand a full ulp from the reference, so
    both propagations keep their second-order terms: silu's Taylor remainder,
    `SILU_CURVATURE / 2 * e^2`, and the product's `d act * d up`, which
    `B.mul`'s first-order form leaves out. Dropping them only narrows the
    bound, and near a rounding midpoint that can exclude a correct output."""
    half = acc.value.shape[-1] // 2
    gate = stored_bf16(_columns(acc, slice(0, half)))
    up = stored_bf16(_columns(acc, slice(half, None)))
    g = gate.value
    e = torch.exp(-g)
    sig = 1 / (1 + e)
    value = g * sig
    derivative = sig * (1 + g * (1 - sig))
    generated = (g * e * sig * sig).abs() * EXPF_RELATIVE + (
        2 * B.F32_ROUNDOFF * value.abs()
    )
    remainder = SILU_CURVATURE / 2 * gate.error**2
    act = stored_bf16(
        B.Bounded(value, derivative.abs() * gate.error + remainder + generated)
    )
    product = B.mul(act, up)
    return B.Bounded(product.value, product.error + act.error * up.error)


BF16_MANTISSA, BF16_EMIN = 7, -126


def midpoint_toward(out: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """The BF16 rounding boundary between `out` (a BF16 value, as float64) and
    its neighbour toward `v`. At a power of two the spacing below `|out|` is
    half the spacing above it, so the side matters. The exponent comes from
    `frexp`: `floor(log2(2^k))` can land one low (float64 on CUDA at k = 3, 6
    and 12)."""
    mag = out.abs()
    e = (torch.frexp(mag.clamp(min=2.0**BF16_EMIN)).exponent - 1).double()
    up = torch.exp2(e - BF16_MANTISSA)  # the spacing above |out|
    down = torch.where((mag == torch.exp2(e)) & (e > BF16_EMIN), up / 2, up)
    s = torch.sign(v - out)
    away = (out == 0) | (s == torch.sign(out))
    return out + s * torch.where(away, up, down) / 2


# -------------------------------------------------------------------- specs
def _operand(shape: tuple[int, int], seed: int, scale: float = 1.0) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(*shape, generator=generator, device="cuda")
    return (x * scale).bfloat16()


def _max_rows(n: int, k: int) -> int:
    """The most rows `linears.TACTICS` holds a tactic for at this shape."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.drafter import linears

    return max(linears.TACTICS[(n, k)])


class _Spec(Qwen35Spec):
    """Every row count up to the table's largest is a width (no padding).
    Subclasses give the GEMM shape `n` x `k` (fields or set in
    `__post_init__`) and `before_store`."""

    n: int
    k: int

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(range(1, self.max_width + 1))

    @property
    def max_width(self) -> int:
        return _max_rows(self.n, self.k)

    def supports(self, width: int) -> bool:
        return 1 <= width <= self.max_width

    def before_store(self, inputs) -> B.Bounded:
        raise NotImplementedError

    def declare(self, inputs) -> B.Bounded:
        return stored_bf16(self.before_store(inputs))


@dataclass
class StockLinear(_Spec):
    """cuBLAS (`torch.mm`), the stock drafter's linear, over the warp
    split-K's row counts."""

    n: int = 6144
    k: int = 2048

    def __post_init__(self):
        self.weight = _operand((self.n, self.k), self.n + self.k, self.k**-0.5)

    def build(self, width: int, seed: int):
        return _operand((width, self.k), seed)

    def before_store(self, inputs) -> B.Bounded:
        return B.dot(B.Bounded.exact(inputs), B.Bounded.exact(self.weight))

    def run(self, x):
        return torch.mm(x, self.weight.t())


@dataclass
class DraftLinear(StockLinear):
    """`linears.run`: FlashInfer's warp split-K at the row counts its plan
    holds. Past them it returns None and the caller runs cuBLAS: the refusal
    `supports` reads from the same plan."""

    def __post_init__(self):
        from vllm.models.qwen3_5.nvidia.specialized_decode.drafter import linears

        super().__post_init__()
        self.plan = linears.plan_for(self.n, self.k)
        if self.plan is None:
            pytest.skip("FlashInfer's warp split-K is not available")

    def supports(self, width: int) -> bool:
        return self.plan is not None and width in self.plan

    def run(self, x):
        from vllm.models.qwen3_5.nvidia.specialized_decode.drafter import linears

        out = linears.run(x, self.weight, self.plan)
        assert out is not None, f"linears.run refused {x.shape[0]} rows"
        return out


@dataclass
class StockLayerChain(_Spec):
    """The stock drafter layer's ops around one GEMM: `rms_norm`, cuBLAS, then
    `fused_add_rms_norm`'s residual update or `silu_and_mul`."""

    op: str = "qkv"

    def __post_init__(self):
        self.prologue, self.epilogue, self.n, self.k = FUSED[self.op]
        seed = self.n + self.k + 1
        self.weight = _operand((self.n, self.k), seed, self.k**-0.5)
        self.gamma = (1 + 0.1 * _operand((1, self.k), seed + 1).float()[0]).bfloat16()
        self.out_cols = self.n // 2 if self.epilogue == "silu_mul" else self.n

    def build(self, width: int, seed: int):
        return (
            _operand((width, self.k), seed),
            _operand((width, self.out_cols), seed + 7919),
        )

    def before_store(self, inputs) -> B.Bounded:
        x, residual = inputs
        if self.prologue == "rmsnorm":
            a = declare_rms_norm(x, self.gamma)
        else:
            a = B.Bounded.exact(x)
        acc = B.dot(a, B.Bounded.exact(self.weight))
        if self.epilogue == "residual":
            return residual_sum(acc, residual)
        if self.epilogue == "silu_mul":
            return silu_product(acc)
        return acc

    def run(self, inputs):
        from vllm import _custom_ops as ops

        x, residual = inputs
        if self.prologue == "rmsnorm":
            normed = torch.empty_like(x)
            ops.rms_norm(normed, x, self.gamma, EPS)
            x = normed
        y = torch.mm(x, self.weight.t())
        if self.epilogue == "residual":
            out = residual.clone()
            ops.fused_add_rms_norm(y, out, torch.ones_like(out[0]), EPS)
            return out
        if self.epilogue == "silu_mul":
            out = torch.empty(x.shape[0], self.out_cols, dtype=x.dtype, device="cuda")
            torch.ops._C.silu_and_mul(out, y)
            return out
        return y


@dataclass
class DraftLayerGemm(StockLayerChain):
    """`warp_gemm.draft_gemm` with the op's prologue and epilogue, at the
    tactic `linears.TACTICS` holds for the row count."""

    def run(self, inputs):
        from vllm.models.qwen3_5.nvidia.specialized_decode.drafter import linears
        from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.draft import (
            warp_gemm,
        )

        x, residual = inputs
        rows = x.shape[0]
        table = linears.TACTICS[(self.n, self.k)]
        tactic = warp_gemm.Tactic(*table[min(s for s in table if s >= rows)])
        if self.epilogue == "residual":
            out = residual.clone()
        else:
            out = torch.empty(rows, self.out_cols, dtype=x.dtype, device="cuda")
        return warp_gemm.draft_gemm(
            x,
            self.weight,
            out,
            tactic,
            self.prologue,
            self.epilogue,
            self.gamma if self.prologue == "rmsnorm" else None,
            EPS,
        )


# -------------------------------------------------------------------- suites
class _DrafterNumerics(DecodeNumerics):
    package = PACKAGE

    def test_how_much_of_the_declared_depth_is_used(self, spec):
        """Reported, not tuned: where the output is not the BF16 rounding of
        the declared value, the kernel's FP32 value crossed a rounding
        boundary, so its error was at least the distance to that boundary.
        The largest such distance over the pre-store bound is a lower bound on
        how much of the `K + 1` declaration the kernel used."""
        rows = []
        for width in sweep_widths(spec.widths, spec.max_width):
            inputs = spec.build(width, seed=width)
            before = spec.before_store(inputs)
            out = spec.run(inputs).double()
            moved = out != R.bf16_rne(before.value)
            # The kernel's FP32 value rounded to `out`, so it was on out's side
            # of the boundary toward the declared value: at least this far off.
            crossed = (midpoint_toward(out, before.value) - before.value).abs()
            used = crossed[moved] / before.error[moved].clamp(min=R.FLT_MIN)
            worst = used.max().item() if moved.any() else 0.0
            rows.append((width, int(moved.sum()), out.numel(), worst))
            assert worst <= 1.0, (
                f"width {width}: an FP32 value past the declared bound ({worst:.3f})"
            )
        print("\nwidth   moved / elements   used >=")
        for width, moved, total, worst in rows:
            print(f"{width:5d}  {moved:6d} / {total:8d}   {worst:.3e}")


def _shape_id(shape: tuple[int, int]) -> str:
    return f"{shape[0]}x{shape[1]}"


class TestDraftLinear(_DrafterNumerics):
    @pytest.fixture(params=LINEAR_SHAPES, ids=_shape_id)
    def spec(self, request):
        return DraftLinear(n=request.param[0], k=request.param[1])


class TestStockLinear(_DrafterNumerics):
    """The declaration bounds the stock drafter's cuBLAS GEMMs too, so the
    drafter's warp split-K differs from them by no more than an order of
    summation."""

    @pytest.fixture(params=LINEAR_SHAPES, ids=_shape_id)
    def spec(self, request):
        return StockLinear(n=request.param[0], k=request.param[1])


class TestDraftLayerGemm(_DrafterNumerics):
    @pytest.fixture(params=list(FUSED))
    def spec(self, request):
        return DraftLayerGemm(op=request.param)


class TestStockLayerChain(_DrafterNumerics):
    """The same declaration bounds the stock chain the fused GEMMs replace:
    their roundings sit where the stock ops' do."""

    @pytest.fixture(params=list(FUSED))
    def spec(self, request):
        return StockLayerChain(op=request.param)


@pytest.mark.parametrize("k", [3, 6, 12])
def test_midpoint_toward_at_powers_of_two(k):
    """CPU tensors only. At an output of exactly 2^k the boundary below it is
    half the spacing below (2^(k-8)) away, the one above half the spacing
    above (2^(k-7)). The old `floor(log2)` half-spacing-above form put the
    lower boundary twice too far down, so it under-counted the "below" cases."""
    f64 = torch.float64
    out = torch.full((4,), 2.0**k, dtype=f64)
    above, below = 2.0 ** (k - 7), 2.0 ** (k - 8)
    # just past each boundary (so the value rounds elsewhere), then just inside
    steps = [0.75 * above, -0.75 * below, 0.25 * above, -0.25 * below]
    v = out + torch.tensor(steps, dtype=f64)
    expected = out + torch.tensor([above, -below, above, -below], dtype=f64) / 2
    moved = v.bfloat16().double() != out
    assert torch.equal(moved, torch.tensor([True, True, False, False]))
    mid = midpoint_toward(out, v)
    assert torch.equal(mid, expected)
    crossed = (mid - v).abs()[:2]
    assert torch.equal(crossed, torch.tensor([above, below], dtype=f64) / 4)
    assert torch.equal(midpoint_toward(-out, -v), -expected)


def _silu_mul_bf16(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """The SiLU*mul epilogue on FP32 sums, rounded where the fused GEMM and
    `silu_and_mul` round it: `bf16(bf16(silu(bf16(g))) * bf16(u))`, with silu
    in FP32 as `g / (1 + exp(-g))`."""
    g = gate.float().bfloat16().float()
    act = (g / (1 + torch.exp(-g))).bfloat16().float()
    return (act * up.float().bfloat16().float()).bfloat16().double()


def _fp32_within(
    x: torch.Tensor, center: torch.Tensor, error: torch.Tensor
) -> torch.Tensor:
    """`x` converted to FP32, stepped back one FP32 ulp toward `center` where
    the conversion left `center +- error`: an FP32 sum the declaration admits."""
    y = x.float()
    outside = (y.double() - center).abs() > error
    toward = torch.where(y.double() > center, -torch.inf, torch.inf).float()
    return torch.where(outside, torch.nextafter(y, toward), y)


def test_silu_product_holds_a_gate_rounded_across_a_midpoint():
    """CPU tensors only. An element seen on the fused gate_up at 16 rows: the
    gate's FP32 sum lies within its declared error of a BF16 midpoint, so it
    may round to either neighbour. On the far one, silu lands past the act's
    own midpoint by silu's curvature alone (8.7e-6), and a first-order bound
    declared the act exact and missed the output by one ulp."""
    f64 = torch.float64
    acc = B.Bounded(
        torch.tensor([[-1.0586215511430055, 1.469242772378493]], dtype=f64),
        torch.tensor([[0.00691180057604758, 0.00823902329138029]], dtype=f64),
    )
    declared = stored_bf16(silu_product(acc))
    # an FP32 gate on the far side of the midpoint -1.05859375, within its error
    out = _silu_mul_bf16(
        torch.tensor([-1.0585], dtype=f64), torch.tensor([1.4692428], dtype=f64)
    )
    assert out.item() == -0.3984375
    assert declared.value.item() == -0.40234375
    assert (out - declared.value).abs().item() <= declared.error.item()


def test_silu_product_bounds_every_input_inside_its_error():
    """CPU tensors only. Gates across silu's range (its minimum near -1.28
    included) and ups, each with a pre-store error of up to two BF16 ulps.
    FP32 sums drawn inside those errors, the ends included, go through the
    emulated epilogue and must land inside the declared stored bound."""
    f64 = torch.float64
    generator = torch.Generator().manual_seed(0)
    n = 1 << 16

    def draw(*shape):
        return torch.rand(*shape, generator=generator, dtype=f64)

    gate = draw(n) * 16 - 8
    up = torch.randn(n, generator=generator, dtype=f64) * 2

    def error_of(x):  # 2^-10 to 2^-6 relative: up to two BF16 ulps
        return (1 + 15 * draw(n)) * 2.0**-10 * x.abs().clamp(min=2.0**-4)

    gate_error, up_error = error_of(gate), error_of(up)
    acc = B.Bounded(
        torch.stack([gate, up], -1), torch.stack([gate_error, up_error], -1)
    )
    declared = stored_bf16(silu_product(acc))
    # each FP32 sum at one end of its error, or inside it
    for side in ((-1, -1), (-1, 1), (1, -1), (1, 1), None):
        if side is None:
            t_gate, t_up = draw(n) * 2 - 1, draw(n) * 2 - 1
        else:
            t_gate, t_up = side
        g = _fp32_within(gate + t_gate * gate_error, gate, gate_error)
        u = _fp32_within(up + t_up * up_error, up, up_error)
        out = _silu_mul_bf16(g, u)
        miss = (out - declared.value[:, 0]).abs() - declared.error[:, 0]
        assert (miss <= 0).all(), (
            f"{int((miss > 0).sum())} outputs past the bound at {side}, "
            f"first at gate {gate[miss > 0][0].item()!r}"
        )
