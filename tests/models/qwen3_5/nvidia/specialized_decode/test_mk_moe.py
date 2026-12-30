# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MoE block kernel (`hopper/moe/mk1.py`) behind the `mk` MoE stage.

One launch runs a decoder layer's MoE block for one request of 8 tokens (q = 8):
the residual add and Gemma RMSNorm, the router GEMM and top-8, the shared
expert's gate, the activation's FP8 quantization with float32 scales, the routed
and shared experts' block-FP8 projections and their weighted sum. On random
weights laid out as vLLM loads the checkpoint:

- the residual it stores is `x + residual` rounded to bf16, and its normed rows
  lie within the shared front declaration (`part_checks.declare_front`);
- its activation codes and scales are `per_token_group_quant_fp8`'s with float32
  scales, bit for bit;
- its output lies within the declaration below (T2), which walks the kernel's
  arithmetic from its own normed rows. The routing is held to the declared
  scores, and each slot's float32 intermediate to its declared SiLU-mul;
- `PartChecks`: CUDA-graph replay, a used workspace, the serialized build and a
  second launch give the same bits, and a withheld release traps. A launch here
  is two consecutive layers, as a step runs them: the kernel hands its
  intermediate rows over in a buffer with two halves that consecutive launches
  alternate, so one launch alone is not a unit that can replay;
- one token's inputs, finite or not, change no other token's outputs;
- the stage registers as `mk`, refuses by name what the kernel cannot serve,
  and its workspace's `reset()` restores the alternation after an odd count of
  launches.
"""

import functools
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch

from tests.models.common.specialized_decode import bounds as B
from tests.models.common.specialized_decode import reference as R
from tests.models.common.specialized_decode.numerics import DecodeNumerics, Routing
from tests.models.qwen3_5.nvidia.specialized_decode.numerics import (
    BF16_ROUNDOFF,
    BLOCK,
    E4M3_MAX,
    SM90_FP8_BLOCK_ROUNDOFF,
    _quantize,
    dequant_block_fp8,
)
from tests.models.qwen3_5.nvidia.specialized_decode.part_checks import (
    PartChecks,
    PartSpec,
    assert_same_bits,
    assert_stock_quant,
    bits,
    declare_front,
    layer_sum,
)
from vllm.platforms import current_platform

if not current_platform.is_cuda() or not current_platform.is_device_capability_family(
    90
):
    pytest.skip("SM90 MoE block kernel", allow_module_level=True)

HIDDEN = 2048
INTER = 512
EXPERTS = 256
TOPK = 8
SLOTS = TOPK + 1  # a token's slots: its 8 experts, then the shared expert
Q = 8  # tokens a request (DFlash, 7 drafts)
EPS = 1e-6
U = B.F32_ROUNDOFF
# The router and shared-gate logits are float32 dots of bf16 rows. The router
# CTA's thread sums 16 products in column order, then the warp butterfly (5),
# then the expert's 4 warps in order (3); the shared gate's lane sums 8, then
# the butterfly, then 8 warps in order (7). Two roundings a product covers
# both, with a spare.
ROUTER_DEPTH = 2 * 16 + 5 + 3 + 1
# The kernel's exp is `expf` (2 ulp).
EXP_RELATIVE = 4 * U

_gpu = pytest.mark.skipif(
    torch.cuda.get_device_properties(0).multi_processor_count < 132,
    reason="SM90 kernel with a 132-CTA grid",
)


# ------------------------------------------------------------------ inputs
@dataclass
class _Weights:
    router: torch.Tensor  # [E, H] bf16
    shared_gate: torch.Tensor  # [1, H] bf16
    w13: torch.Tensor  # [E, 2I, H] e4m3
    w13_s: torch.Tensor  # [E, 2I / 128, H / 128] float32, bf16 values
    w2: torch.Tensor  # [E, H, I] e4m3
    w2_s: torch.Tensor  # [E, H / 128, I / 128]
    sh_w13: torch.Tensor  # [2I, H]
    sh_w13_s: torch.Tensor
    sh_w2: torch.Tensor  # [H, I]
    sh_w2_s: torch.Tensor
    norm: torch.Tensor  # [H] bf16, Gemma's w (the gain is 1 + w)


def _block_fp8(*shape: int, generator: torch.Generator, std: float = 0.02):
    """Random weights quantized as the checkpoint is: E4M3 codes with a bf16
    scale per 128x128 block near the block's amax / 448, loaded as float32 (the
    engine's parameter)."""
    *lead, n, k = shape
    w = torch.randn(*shape, device="cuda", generator=generator) * std
    blocks = (
        w.view(*lead, n // BLOCK, BLOCK, k // BLOCK, BLOCK).abs().amax(dim=(-3, -1))
    )
    scales = (blocks / E4M3_MAX).clamp(min=1e-12).bfloat16().float()
    full = scales.repeat_interleave(BLOCK, -2).repeat_interleave(BLOCK, -1)
    return (w / full).to(torch.float8_e4m3fn), scales


@functools.cache
def _weights(seed: int) -> _Weights:
    g = torch.Generator(device="cuda").manual_seed(seed)
    w13, w13_s, w2, w2_s = [], [], [], []
    for _ in range(EXPERTS // 32):  # in slices, to keep the float32 draw small
        c, s = _block_fp8(32, 2 * INTER, HIDDEN, generator=g)
        w13.append(c)
        w13_s.append(s)
        c, s = _block_fp8(32, HIDDEN, INTER, generator=g)
        w2.append(c)
        w2_s.append(s)
    sh_w13, sh_w13_s = _block_fp8(2 * INTER, HIDDEN, generator=g)
    sh_w2, sh_w2_s = _block_fp8(HIDDEN, INTER, generator=g)
    router = torch.randn(EXPERTS, HIDDEN, device="cuda", generator=g) * HIDDEN**-0.5
    shared_gate = torch.randn(1, HIDDEN, device="cuda", generator=g) * HIDDEN**-0.5
    norm = torch.randn(HIDDEN, device="cuda", generator=g) * 0.1
    return _Weights(
        router=router.bfloat16(),
        shared_gate=shared_gate.bfloat16(),
        w13=torch.cat(w13),
        w13_s=torch.cat(w13_s),
        w2=torch.cat(w2),
        w2_s=torch.cat(w2_s),
        sh_w13=sh_w13,
        sh_w13_s=sh_w13_s,
        sh_w2=sh_w2,
        sh_w2_s=sh_w2_s,
        norm=norm.bfloat16(),
    )


def _kernel_block(w: _Weights) -> SimpleNamespace:
    """The weights in the form `mk1.MoEMk1` reads (as the stage passes them)."""
    return SimpleNamespace(
        router_w=w.router,
        keep=(w.shared_gate, w.sh_w13, w.sh_w13_s, w.sh_w2, w.sh_w2_s),
        w13=w.w13,
        w13_s=w.w13_s,
        w2=w.w2,
        w2_s=w.w2_s,
    )


@dataclass
class _Inputs:
    """Two consecutive layers' MoE inputs: the mixer outputs `x0` and `x1` and
    the residual, which each launch updates in place."""

    x0: torch.Tensor  # [T, H] bf16
    x1: torch.Tensor
    residual: torch.Tensor


@dataclass
class _Workspace:
    """`mk1.Mk1Workspace` plus the kernels bound to it, by build."""

    mk: object
    kernels: dict = field(default_factory=dict)


@dataclass
class _Own:
    """What one launch on a fresh workspace leaves: the output, the residual,
    and the kernel's own normed rows, codes and scales, routing and float32
    intermediate rows (slot t * 9 + k)."""

    out: torch.Tensor
    residual: torch.Tensor
    hn: torch.Tensor
    xq: torch.Tensor
    xs: torch.Tensor
    ids: torch.Tensor
    h: torch.Tensor


# --------------------------------------------------------- declared pieces
def _rows(b: B.Bounded, index) -> B.Bounded:
    return B.Bounded(b.value[index], b.error[index])


def _stored_bf16(x: B.Bounded) -> B.Bounded:
    """A float32 result stored to bf16, emulated: the kernel's bf16 value is the
    reference's `bf16_rne(value)` unless `value +- error` rounds elsewhere."""
    stored = R.bf16_rne(x.value)
    low = R.bf16_rne(x.value - x.error)
    high = R.bf16_rne(x.value + x.error)
    return B.Bounded(stored, torch.maximum(high - stored, stored - low))


def _exp(x: B.Bounded) -> B.Bounded:
    value = torch.exp(x.value)
    return B.elementwise(x, value, value, relative=EXP_RELATIVE, absolute=R.FLT_MIN)


def _sigmoid(x: B.Bounded) -> B.Bounded:
    """`1 / (1 + exp(-x))` in float32: the exp, the add and the divide."""
    s = torch.sigmoid(x.value)
    return B.elementwise(x, s, s * (1 - s), relative=10 * U, absolute=R.FLT_MIN)


def _silu(x: B.Bounded) -> B.Bounded:
    """`x / (1 + exp(-x))` in float32 (IEEE exp and division)."""
    s = torch.sigmoid(x.value)
    value = x.value * s
    derivative = s * (1 + x.value * (1 - s))
    return B.elementwise(x, value, derivative, relative=10 * U, absolute=1e-35)


def _fp8_linear(x: B.Bounded, w: torch.Tensor) -> B.Bounded:
    """`x w^T` for x FP8-representable (dequantized) and w a dequantized
    block-FP8 weight: the FP8 MMA accumulation per 128-K block, then each
    block's term `acc * sx * sw` added to a float32 sum in K order (three
    roundings a block), plus x's own error through |w|."""
    value = x.value @ w.t()
    magnitude = x.value.abs() @ w.abs().t()
    propagated = x.error @ w.abs().t()
    blocks = -(-x.value.shape[-1] // BLOCK)
    generated = (SM90_FP8_BLOCK_ROUNDOFF + 3 * blocks * U) * magnitude
    return B.Bounded(value, propagated + generated)


def _gate_up(x: B.Bounded, w13, w13_s) -> B.Bounded:
    """SiLU(gate) * up in float32 for x already quantized."""
    gate_up = _fp8_linear(x, dequant_block_fp8(w13, w13_s, (BLOCK, BLOCK)))
    gate = B.Bounded(gate_up.value[:, :INTER], gate_up.error[:, :INTER])
    up = B.Bounded(gate_up.value[:, INTER:], gate_up.error[:, INTER:])
    return B.mul(_silu(gate), up)


class _LowestIdFirst(Routing):
    """Routing whose exact ties are decided: the kernel takes the lower expert
    id at equal scores, as vLLM's topk_softmax does. Only a score whose
    declared bound reaches across another's can go either way."""

    __slots__ = ()

    def _beats(self, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        """Whether expert i can rank above expert j, per row."""
        upper = (self.scores.value + self.scores.error).gather(-1, i.flatten(1))
        lower = (self.scores.value - self.scores.error).gather(-1, j.flatten(1))
        upper = upper.view(i.shape)
        lower = lower.view(j.shape)
        return (upper > lower) | ((upper == lower) & (i < j))

    def _order(self) -> torch.Tensor:
        return torch.sort(-self.scores.value, dim=-1, stable=True).indices

    def reference_choice(self) -> torch.Tensor:
        return self._order()[:, : self.topk].sort(dim=-1).values

    def undetermined(self) -> torch.Tensor:
        order = self._order()
        chosen, rest = order[:, : self.topk], order[:, self.topk :]
        return self._beats(rest[:, None, :], chosen[:, :, None]).flatten(1).any(-1)

    def admissible(self) -> torch.Tensor:
        picked = torch.zeros_like(self.scores.value, dtype=torch.bool)
        picked.scatter_(-1, self.chosen, True)
        ids = torch.arange(EXPERTS, device=self.chosen.device).expand_as(picked)
        rest = ids[~picked].view(picked.shape[0], EXPERTS - self.topk)
        return self._beats(self.chosen[:, :, None], rest[:, None, :]).flatten(1).all(-1)


# -------------------------------------------------------------------- spec
@dataclass
class MkMoeBlock(PartSpec):
    """The MoE block kernel, held to its declaration (output `out0`, the first
    of the two layers a launch runs, on a fresh workspace) and to `PartChecks`.

    It serves one request of 8 tokens (`mk1.MAX_T`)."""

    q: int = Q
    max_requests: int = 1
    output: str = "out0"
    # Exact ties go to the lower id; a row is undetermined only where a logit's
    # bound straddles a bf16 rounding boundary within a step of a score across
    # the top-8 boundary: 0.37% of rows at q = 8. A launch checks 8 rows, so
    # the cap allows two such rows.
    max_undetermined: float = 0.25
    stuck_launch: str = (
        "tests.models.qwen3_5.nvidia.specialized_decode.test_mk_moe:_stuck_launch"
    )
    # Rows whose float32 intermediate was within its bound in the last
    # declaration, and all rows.
    admitted: list = field(default_factory=lambda: [0, 0])

    def __post_init__(self):
        from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.moe import mk1

        self.mk = mk1
        self.w = _weights(seed=self.q)
        self.block = _kernel_block(self.w)

    # PartSpec
    def workspace(self) -> _Workspace:
        return _Workspace(self.mk.Mk1Workspace(torch.device("cuda")))

    def _kernel(self, workspace: _Workspace, serialize: bool = False):
        if serialize not in workspace.kernels:
            config = self.mk.Mk1Config(serialize=serialize, use_pdl=not serialize)
            workspace.kernels[serialize] = self.mk.MoEMk1(
                self.block, self.w.norm, EPS, workspace.mk, config
            )
        return workspace.kernels[serialize]

    def launch(
        self,
        inputs: _Inputs,
        workspace: _Workspace,
        *,
        serialize: bool = False,
        exact: bool = False,
    ) -> dict[str, torch.Tensor]:
        kernel = self._kernel(workspace, serialize)
        out0 = torch.empty_like(inputs.x0)
        out1 = torch.empty_like(inputs.x1)
        kernel(inputs.x0, inputs.residual, out0, 0)
        kernel(inputs.x1, inputs.residual, out1, 1)
        return {"out0": out0, "out1": out1, "residual": inputs.residual}

    def perturb(self, inputs: _Inputs, request: int, *, nonfinite: bool) -> None:
        rows = slice(request * self.q, (request + 1) * self.q)
        _perturb_rows(inputs, rows, nonfinite)

    def pad(self, inputs: _Inputs, requests: int) -> _Inputs:
        extra = requests * self.q - inputs.x0.shape[0]

        def grow(t: torch.Tensor) -> torch.Tensor:
            return torch.cat([t, t.new_zeros(extra, HIDDEN)])

        return _Inputs(grow(inputs.x0), grow(inputs.x1), grow(inputs.residual))

    def stage_class(self) -> type:
        from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.moe.stage import (
            MkMoe,
        )

        return MkMoe

    # DecodeNumerics
    def build(self, width: int, seed: int) -> _Inputs:
        g = torch.Generator(device="cuda").manual_seed(seed)
        tokens = width * self.q

        def draw(scale: float) -> torch.Tensor:
            x = torch.randn(tokens, HIDDEN, device="cuda", generator=g) * scale
            return x.bfloat16()

        return _Inputs(draw(1.0), draw(1.0), draw(4.0))

    def own(self, inputs: _Inputs) -> _Own:
        """One launch (the first layer) on a fresh workspace, with what it
        leaves in the workspace."""
        inputs = self.clone(inputs)
        workspace = self.workspace()
        tokens = inputs.x0.shape[0]
        out = torch.empty_like(inputs.x0)
        self._kernel(workspace)(inputs.x0, inputs.residual, out, 0)
        torch.accelerator.synchronize()
        mk, o = self.mk, workspace.mk.outs
        h = workspace.mk.hbuf.view(torch.float32).view(2, mk.SLOTS, INTER)[0]
        return _Own(
            out=out,
            residual=inputs.residual,
            hn=o.hn.view(-1, HIDDEN)[:tokens].clone(),
            xq=o.xq.view(-1, HIDDEN)[:tokens].view(torch.float8_e4m3fn).clone(),
            xs=o.xs.view(-1, HIDDEN // BLOCK)[:tokens].clone(),
            ids=o.ids.view(-1, SLOTS)[:tokens].long().clone(),
            h=h[: tokens * SLOTS].clone(),
        )

    def _logits(self, hn: torch.Tensor) -> B.Bounded:
        rows = torch.cat([self.w.router, self.w.shared_gate])
        raw = B.dot(B.Bounded.exact(hn), B.Bounded.exact(rows), depth=ROUTER_DEPTH)
        return _stored_bf16(raw)

    def route(self, inputs: _Inputs) -> Routing:
        own = self.own(inputs)
        logits = self._logits(own.hn)
        scores = B.Bounded(logits.value[:, :EXPERTS], logits.error[:, :EXPERTS])
        return _LowestIdFirst(chosen=own.ids[:, :TOPK], scores=scores, topk=TOPK)

    def down_input(
        self, hidden: B.Bounded, h: torch.Tensor, usable: torch.Tensor
    ) -> B.Bounded:
        """What the down projection read for these slots: the kernel's own
        float32 intermediate, quantized on load, where it is within the
        declared SiLU-mul (`usable` rows only); else the reference's
        quantization with its neighbours charged."""
        loose = _quantize(hidden, False)
        h = h.double()
        ok = ((h - hidden.value).abs() <= hidden.error).all(-1) & usable
        own = _quantize(B.Bounded.exact(h), False)
        self.admitted[0] += int(ok.sum())
        self.admitted[1] += ok.numel()
        pick = ok[:, None]
        return B.Bounded(
            torch.where(pick, own.value, loose.value),
            torch.where(pick, own.error, loose.error),
        )

    def declare(self, inputs: _Inputs) -> B.Bounded:
        w = self.w
        own = self.own(inputs)
        tokens = own.hn.shape[0]
        logits = self._logits(own.hn)
        scores = B.Bounded(logits.value[:, :EXPERTS], logits.error[:, :EXPERTS])
        reference = torch.sort(-scores.value, dim=-1, stable=True).indices[:, :TOPK]
        kernel = own.ids[:, :TOPK]
        ok = _LowestIdFirst(chosen=kernel, scores=scores, topk=TOPK).admissible()
        chosen = torch.where(ok[:, None], kernel, reference)

        # Softmax over the 256 bf16 logits (the shift by the maximum is exact
        # and cancels), renormalized over the chosen eight; the shared expert's
        # weight is the sigmoid of its gate's logit.
        shifted = B.Bounded(
            scores.value - scores.value.amax(-1, keepdim=True), scores.error
        )
        probs = B.normalize(_exp(shifted), depth=EXPERTS + 4)
        picked = B.Bounded(
            probs.value.gather(-1, chosen), probs.error.gather(-1, chosen)
        )
        weights = B.normalize(picked, depth=TOPK + 4)
        gate = _sigmoid(B.Bounded(logits.value[:, EXPERTS:], logits.error[:, EXPERTS:]))

        xq = _quantize(B.Bounded.exact(own.hn), False)
        value = torch.zeros(tokens, SLOTS, HIDDEN, dtype=R.F64, device="cuda")
        error = torch.zeros_like(value)
        self.admitted = [0, 0]
        for e in torch.unique(chosen).tolist():
            tok, k = (chosen == e).nonzero(as_tuple=True)
            hidden = _gate_up(_rows(xq, tok), w.w13[e], w.w13_s[e])
            down_in = self.down_input(hidden, own.h[tok * SLOTS + k], ok[tok])
            out = _fp8_linear(
                down_in, dequant_block_fp8(w.w2[e], w.w2_s[e], (BLOCK, BLOCK))
            )
            value[tok, k], error[tok, k] = out.value, out.error
        hidden = _gate_up(xq, w.sh_w13, w.sh_w13_s)
        every = torch.ones(tokens, dtype=torch.bool, device="cuda")
        shared_slots = torch.arange(tokens, device="cuda") * SLOTS + TOPK
        down_in = self.down_input(hidden, own.h[shared_slots], every)
        shared = _fp8_linear(
            down_in, dequant_block_fp8(w.sh_w2, w.sh_w2_s, (BLOCK, BLOCK))
        )
        value[:, TOPK], error[:, TOPK] = shared.value, shared.error
        mix = B.Bounded(
            torch.cat([weights.value, gate.value], -1)[..., None],
            torch.cat([weights.error, gate.error], -1)[..., None],
        )
        # Each slot's float32 partial times its weight, the nine summed in
        # float64 in slot order: within a float32 sum in any order.
        out = B.weighted_sum(B.Bounded(value, error), mix, dim=-2, depth=TOPK)
        return B.rounded(out, relative=BF16_ROUNDOFF)


def _perturb_rows(inputs: _Inputs, rows, nonfinite: bool) -> None:
    """Other values in `rows` of both layers' mixer outputs, or inf and NaN."""
    for x in (inputs.x0, inputs.x1):
        if nonfinite:
            x[rows, 0] = torch.inf
            x[rows, 1] = -torch.inf
            x[rows, 2:] = torch.nan
        else:
            x[rows] = (x[rows].float() * -0.5 + 0.25).bfloat16()


def _stuck_launch() -> None:
    """`PartChecks.test_a_withheld_release_traps`'s child: the build in which
    CTA 0 never publishes its rows, launched and left running."""
    spec = MkMoeBlock()
    inputs = spec.build(1, seed=1)
    ws = spec.mk.Mk1Workspace(torch.device("cuda"))
    config = spec.mk.Mk1Config(withhold=True)
    kernel = spec.mk.MoEMk1(spec.block, spec.w.norm, EPS, ws, config)
    kernel(inputs.x0, inputs.residual, torch.empty_like(inputs.x0), 0)


# ------------------------------------------------------------------- tests
@_gpu
class TestMkMoeBlock(PartChecks, DecodeNumerics):
    @pytest.fixture
    def spec(self) -> MkMoeBlock:
        return MkMoeBlock()

    def test_the_residual_is_the_bf16_sum(self, spec: MkMoeBlock):
        inputs = spec.build(1, seed=21)
        own = spec.own(inputs)
        want = layer_sum(inputs.x0, inputs.residual).bfloat16()
        assert_same_bits({"residual": own.residual}, {"residual": want}, "residual")

    def test_the_normed_rows_are_within_the_front_declaration(self, spec: MkMoeBlock):
        inputs = spec.build(1, seed=22)
        own = spec.own(inputs)
        front = declare_front(layer_sum(inputs.x0, inputs.residual), spec.w.norm, EPS)
        over = (own.hn.double() - front.value).abs() > front.error
        assert not over.any(), (
            f"{int(over.sum())} of {over.numel()} normed elements outside the "
            f"front declaration, first at {over.nonzero()[0].tolist()}"
        )

    def test_x_quantization_matches_per_token_group_quant_fp8(self, spec: MkMoeBlock):
        """Routed and shared experts read one quantization of the normed rows:
        `per_token_group_quant_fp8` with float32 scales."""
        own = spec.own(spec.build(1, seed=23))
        assert_stock_quant(own.hn, own.xq, own.xs, ue8m0=False, what="x quantization")

    def test_the_intermediate_is_within_its_bound(self, spec: MkMoeBlock):
        """Every slot's float32 SiLU-mul row is within its declared bound. The
        output is declared from the kernel's own rows, so this is where the
        gate/up projection is held to its arithmetic."""
        spec.declare(spec.build(1, seed=24))
        admitted, rows = spec.admitted
        print(f"{admitted} of {rows} intermediate rows within their bound")
        assert rows == Q * SLOTS, f"{rows} rows compared, not every slot's"
        assert admitted == rows, f"{rows - admitted} of {rows} rows outside their bound"

    def test_a_wrong_intermediate_is_not_admitted(self, spec: MkMoeBlock):
        """The check above is not vacuous: one value of the shared expert's row
        moved three bounds rejects that row and no other."""
        inputs = spec.build(1, seed=25)
        own = spec.own(inputs)
        xq = _quantize(B.Bounded.exact(own.hn), False)
        hidden = _gate_up(xq, spec.w.sh_w13, spec.w.sh_w13_s)
        slots = torch.arange(Q, device="cuda") * SLOTS + TOPK
        rows = own.h[slots].clone()
        every = torch.ones(Q, dtype=torch.bool, device="cuda")
        spec.admitted = [0, 0]
        spec.down_input(hidden, rows, every)
        assert spec.admitted == [Q, Q], spec.admitted
        row = Q // 2
        col = int(hidden.value[row].abs().argmax())
        step = 3 * hidden.error[row, col] + hidden.value[row, col].abs() * 2**-10
        rows[row, col] += float(step)
        spec.admitted = [0, 0]
        spec.down_input(hidden, rows, every)
        assert spec.admitted == [Q - 1, Q], spec.admitted

    def test_the_kernel_reads_the_loaded_weights_in_place(self, spec: MkMoeBlock):
        """No copy of an expert weight or its scales (the shipped values, no
        re-quantization): the kernel's operands share the parameters' memory."""
        kernel = spec._kernel(spec.workspace())
        held = {t.data_ptr() for t in kernel._keep}
        w = spec.w
        names = ("router", "shared_gate", "w13", "w13_s", "w2", "w2_s")
        for name in (*names, "sh_w13", "sh_w13_s", "sh_w2", "sh_w2_s"):
            assert getattr(w, name).data_ptr() in held, f"{name} was copied"

    @pytest.mark.parametrize("nonfinite", [False, True], ids=["values", "nonfinite"])
    def test_one_token_changes_no_other_token(self, spec: MkMoeBlock, nonfinite: bool):
        """`PartChecks`' request isolation at the token level (one request is
        all this kernel serves): a token's rows reach only its own outputs,
        and an inf or NaN row stalls no hand-off."""
        inputs = spec.build(1, seed=26)
        changed = spec.clone(inputs)
        victim = Q // 2
        _perturb_rows(changed, slice(victim, victim + 1), nonfinite)
        base = spec.launch(spec.clone(inputs), spec.workspace())
        base = {name: t.clone() for name, t in base.items()}
        other = spec.launch(changed, spec.workspace())
        torch.accelerator.synchronize()
        failures, reached = [], False
        for name, want in base.items():
            for t in range(Q):
                same = torch.equal(bits(want[t]), bits(other[name][t]))
                if t == victim:
                    reached |= not same
                elif not same:
                    failures.append(f"{name}, token {t}")
        assert not failures, f"changing token {victim} changed " + ", ".join(failures)
        assert reached, f"the change to token {victim} reached none of its outputs"
        if nonfinite:
            # Its NaN probabilities still pick 8 distinct real experts.
            ids = spec.own(changed).ids[victim, :TOPK].tolist()
            assert len(set(ids)) == TOPK, f"non-finite token picked {ids}"
            assert all(0 <= e < EXPERTS for e in ids), f"non-finite token picked {ids}"


# ------------------------------------------------------------------ stage
def _layer(w, norm, *, layer_idx: int = 0, router=None, rsf: float = 1.0):
    """A decoder layer as the stage reads it: the MoE block's gate, shared
    expert and its gate, the runner (router, routed experts) and the norm."""
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        FusedTopKRouter,
    )

    if router is None:
        router = FusedTopKRouter(top_k=TOPK, global_num_experts=EXPERTS)
    experts = SimpleNamespace(
        w13_weight=w.w13,
        w13_weight_scale_inv=w.w13_s,
        w2_weight=w.w2,
        w2_weight_scale_inv=w.w2_s,
    )
    runner = SimpleNamespace(
        router=router, routed_experts=experts, routed_scaling_factor=rsf
    )
    mlp = SimpleNamespace(
        gate=SimpleNamespace(weight=w.router),
        shared_expert_gate=SimpleNamespace(weight=w.shared_gate),
        experts=runner,
        shared_expert=SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=w.sh_w13, weight_scale_inv=w.sh_w13_s),
            down_proj=SimpleNamespace(weight=w.sh_w2, weight_scale_inv=w.sh_w2_s),
        ),
    )
    return SimpleNamespace(mlp=mlp, post_attention_layernorm=norm, layer_idx=layer_idx)


def _meta_weights() -> SimpleNamespace:
    def t(*shape, dtype=torch.float8_e4m3fn):
        return torch.empty(*shape, dtype=dtype, device="meta")

    f32, bf16 = torch.float32, torch.bfloat16
    return SimpleNamespace(
        router=t(EXPERTS, HIDDEN, dtype=bf16),
        shared_gate=t(1, HIDDEN, dtype=bf16),
        w13=t(EXPERTS, 2 * INTER, HIDDEN),
        w13_s=t(EXPERTS, 2 * INTER // BLOCK, HIDDEN // BLOCK, dtype=f32),
        w2=t(EXPERTS, HIDDEN, INTER),
        w2_s=t(EXPERTS, HIDDEN // BLOCK, INTER // BLOCK, dtype=f32),
        sh_w13=t(2 * INTER, HIDDEN),
        sh_w13_s=t(2 * INTER // BLOCK, HIDDEN // BLOCK, dtype=f32),
        sh_w2=t(HIDDEN, INTER),
        sh_w2_s=t(HIDDEN // BLOCK, INTER // BLOCK, dtype=f32),
    )


def _stage_module():
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.moe import stage

    return stage


def test_the_stage_is_registered():
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime.policy import Policy
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime.registry import (
        STAGES,
    )

    assert STAGES["moe"]["mk"] == ("..hopper.moe.stage", "MkMoe")
    policy = Policy({"body": "1-8:layers", "moe": "8:mk"})
    assert policy("moe", 8) == "mk"


def _unsupported(monkeypatch, layer, e8m0: bool = False) -> list[str]:
    stage = _stage_module()
    monkeypatch.setattr(stage, "is_deep_gemm_e8m0_used", lambda: e8m0)
    return stage.MkMoe.unsupported(layer)


def test_the_checkpoint_layout_is_supported(monkeypatch, default_vllm_config):
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    layer = _layer(_meta_weights(), GemmaRMSNorm(HIDDEN, eps=EPS))
    assert _unsupported(monkeypatch, layer) == []


def _mutations():
    """(id, change to the meta layer, words the reason must contain)."""
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        FusedTopKRouter,
    )
    from vllm.model_executor.layers.layernorm import RMSNorm

    def weights(**kw):
        w = _meta_weights()
        for k, v in kw.items():
            setattr(w, k, v)
        return w

    def strided():
        return (
            torch.empty(EXPERTS, HIDDEN, 2 * INTER, device="meta")
            .to(torch.float8_e4m3fn)
            .transpose(1, 2)
        )

    def router(**kw):
        return FusedTopKRouter(
            top_k=kw.pop("top_k", TOPK), global_num_experts=EXPERTS, **kw
        )

    return [
        (
            "bf16 scales",
            {
                "w": weights(
                    w2_s=torch.empty(
                        EXPERTS, 16, 4, dtype=torch.bfloat16, device="meta"
                    )
                )
            },
            "experts.w2 scales",
        ),
        ("transposed w13", {"w": weights(w13=strided())}, "strides"),
        ("top-4", {"router": router(top_k=4)}, "top-4"),
        ("sigmoid", {"router": router(scoring_func="sigmoid")}, "sigmoid scoring"),
        ("no renormalize", {"router": router(renormalize=False)}, "renormalization"),
        ("scaled", {"rsf": 2.5}, "routed_scaling_factor 2.5"),
        (
            "other router",
            {"router": SimpleNamespace(top_k=TOPK)},
            "router SimpleNamespace",
        ),
        (
            "plain RMSNorm",
            {"norm": RMSNorm(HIDDEN, eps=EPS)},
            "post-attention norm RMSNorm",
        ),
    ]


def test_every_unsupported_layout_is_named(monkeypatch, default_vllm_config):
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    for what, change, words in _mutations():
        w = change.get("w", _meta_weights())
        norm = change.get("norm", GemmaRMSNorm(HIDDEN, eps=EPS))
        layer = _layer(w, norm, router=change.get("router"), rsf=change.get("rsf", 1.0))
        reasons = _unsupported(monkeypatch, layer)
        assert any(words in r for r in reasons), f"{what}: {reasons}"
    layer = _layer(_meta_weights(), GemmaRMSNorm(HIDDEN, eps=EPS))
    layer.mlp.shared_expert = None
    assert any("shared expert" in r for r in _unsupported(monkeypatch, layer))


def test_the_served_norm_is_supported(monkeypatch, default_vllm_config):
    """On CUDA the decoder layer's post-attention norm is the model's own
    `Qwen3_5RMSNorm`, which computes x * (1 + w) as `GemmaRMSNorm` does. One
    that absorbs a tensor-parallel all-reduce (`reduce_inputs`) is refused:
    the kernel reduces nothing."""
    from vllm.models.qwen3_5.nvidia.model import Qwen3_5RMSNorm

    served = Qwen3_5RMSNorm(HIDDEN, eps=EPS)
    assert _unsupported(monkeypatch, _layer(_meta_weights(), served)) == []
    partial = Qwen3_5RMSNorm(HIDDEN, eps=EPS, reduce_inputs=True)
    reasons = _unsupported(monkeypatch, _layer(_meta_weights(), partial))
    assert len(reasons) == 1 and "reduce_inputs" in reasons[0], reasons


@pytest.mark.parametrize("e8m0", [False, True])
def test_e8m0_activation_scales_are_refused(monkeypatch, default_vllm_config, e8m0):
    """The kernel quantizes with float32 scales; under DeepGEMM's E8M0 scales
    the engine's would differ, so the stage refuses and nothing is built.
    With them off, the same layer is eligible."""
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    layer = _layer(_meta_weights(), GemmaRMSNorm(HIDDEN, eps=EPS))
    reasons = _unsupported(monkeypatch, layer, e8m0=e8m0)
    if not e8m0:
        assert reasons == [], reasons
        return
    assert len(reasons) == 1, reasons
    assert "E8M0" in reasons[0] and "VLLM_USE_DEEP_GEMM_E8M0=0" in reasons[0]


def _bare_stage(decode, tokens, w, norm, layer_idx=0):
    """An `MkMoe` without its kernel (prepare_kv reads no weights)."""
    stage = _stage_module()
    s = stage.MkMoe.__new__(stage.MkMoe)
    s.decode, s.layer, s.tokens = decode, _layer(w, norm, layer_idx=layer_idx), tokens
    s.config = stage.mk.Mk1Config()
    return s


@_gpu
def test_prepare_kv_names_what_the_kernel_cannot_serve(default_vllm_config):
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime.draft import (
        DraftDecode,
    )

    w = _weights(Q)
    norm = GemmaRMSNorm(HIDDEN, eps=EPS).cuda()
    target = SimpleNamespace(policy=lambda kind, tokens: None)
    assert _bare_stage(target, (8,), w, norm).prepare_kv() == []
    reasons = _bare_stage(target, (1, 4, 8, 16), w, norm).prepare_kv()
    served = "(the MoE kernel serves 8 tokens a step)"
    assert reasons == [f"{t}-token steps {served}" for t in (1, 4, 16)], reasons
    draft = DraftDecode.__new__(DraftDecode)
    reasons = _bare_stage(draft, (8,), w, norm).prepare_kv()
    assert len(reasons) == 1 and "drafter" in reasons[0], reasons
    whole = SimpleNamespace(
        policy=lambda kind, t: "mk" if kind == "gdn_layer" else None
    )
    reasons = _bare_stage(whole, (8,), w, norm).prepare_kv()
    assert len(reasons) == 1 and reasons[0].startswith("gdn_layer at 8"), reasons


@_gpu
def test_prepare_kv_refuses_layers_that_break_the_alternation(default_vllm_config):
    """Layer i launches on half i % 2 of the row buffer, so the decoder layers
    must be 0 to N - 1 in order with N even: otherwise two launches in a row
    would use one half, and the second would read the first's rows."""
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    w = _weights(Q)
    norm = GemmaRMSNorm(HIDDEN, eps=EPS).cuda()

    def reasons(indices):
        target = SimpleNamespace(
            policy=lambda kind, tokens: None,
            layers=[SimpleNamespace(layer_idx=i) for i in indices],
        )
        return _bare_stage(target, (8,), w, norm).prepare_kv()

    assert reasons(range(40)) == []
    odd = reasons(range(39))
    assert len(odd) == 1 and odd[0].startswith("39 decoder layers"), odd
    gap = reasons([0, 1, 3, 4])
    assert len(gap) == 1 and gap[0].startswith("decoder layer 2 has layer_idx 3"), gap


@_gpu
def test_reset_restores_the_alternation(default_vllm_config):
    """Layer i launches on half i % 2 of the row buffer, so a forward of two
    layers keeps the alternation; after one stray launch, `Shared.reset()`
    (which the decode runs after warmup) re-arms both halves, and forwards
    give a fresh decode's bits again."""
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime.stages import Shared

    stage = _stage_module()
    w = _weights(Q)
    norm = GemmaRMSNorm(HIDDEN, eps=EPS).cuda()
    norm.weight.data.copy_(w.norm)
    spec = MkMoeBlock()
    inputs = spec.build(1, seed=31)

    def decode():
        d = SimpleNamespace(shared=Shared(), policy=None)
        layers = [stage.MkMoe(d, _layer(w, norm, layer_idx=i), (Q,)) for i in range(2)]
        return d, layers

    def forward(layers):
        x = spec.clone(inputs)
        outs = [
            layers[0](x.x0, x.residual, None)[0],
            layers[1](x.x1, x.residual, None)[0],
        ]
        torch.accelerator.synchronize()
        return {"out0": outs[0], "out1": outs[1], "residual": x.residual}

    _, fresh = decode()
    want = forward(fresh)
    d, layers = decode()
    stray = spec.clone(inputs)
    layers[0](stray.x0, stray.residual, None)
    d.shared.reset()
    for i in range(2):
        assert_same_bits(forward(layers), want, f"forward {i} after reset")
