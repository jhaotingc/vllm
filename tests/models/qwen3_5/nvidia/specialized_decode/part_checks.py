# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What every part kernel of the Qwen3.5/3.6 Hopper specialized decode is
held to besides its T2 declaration.

A part kernel runs one piece of a decode step in one launch: a GDN layer, an
attention layer, the MoE block, the head and sampler, or the drafter. Inside
the launch its phases hand work to each other through flag words and
counters; across launches it overlaps its neighbours through programmatic
dependent launch. `DecodeNumerics` holds its arithmetic to its declaration.
`PartChecks` holds that machinery to changing no bit:

- `test_graph_replay_gives_the_eager_bits`: a CUDA graph replay, twice in a
  row, gives an eager launch's bits, so every counter and epoch the part uses
  is back where it started after a launch;
- `test_a_used_workspace_gives_a_fresh_ones_bits`: a launch on a workspace
  that earlier launches (at the largest width) used gives the bits of a launch
  on a fresh one, so no stale flag word, counter or row is read;
- `test_serialized_handoffs_give_the_same_bits`: the part with every
  hand-off serialized gives the bits of the part as served, so no hand-off
  lets a reader run ahead of its writer;
- `test_two_launches_give_the_same_bits`: launches on the same inputs agree,
  or, for a part whose declaration names an order-free reduction (atomics),
  agree in its exact mode;
- `test_one_request_changes_no_other_request`: changing one request's inputs,
  to other values or to non-finite ones, changes no other request's outputs.
  A non-finite row must not stall a hand-off either: a bf16 NaN can equal a
  flag word's sentinel;
- `test_padding_changes_no_request`: padding the batch to a captured size
  changes no real request's outputs.

Every comparison is bitwise, so NaN payloads compare as bits too.

And the declaration pieces the parts share:

- `declare_front`: the residual add and Gemma RMSNorm that open a layer, as
  stock's `GemmaRMSNorm` with a residual computes them;
- `stored`: a float32 result stored to a 16-bit format, emulated;
- `scale_ue8m0` and `assert_stock_quant`: the activation scale format the
  engine's own linear uses at a row count, and the FP8 codes and scales a
  part writes held to `per_token_group_quant_fp8` bit for bit;
- `assert_capture_flag`: a captured decode step serves as a reference only
  if it was captured under the E8M0 setting the test runs with.

A part's test subclasses `PartSpec` and supplies `build`, `declare`,
`workspace`, `launch`, `perturb` and `pad` (and `request_rows` for outputs
not laid out by token or request). It mixes `PartChecks` into its
`DecodeNumerics` test class, one spec per output, as the GDN verify's T2 does
with `what`:

    class TestGdnLayerOutput(PartChecks, DecodeNumerics):
        @pytest.fixture
        def spec(self) -> GdnLayer:
            return GdnLayer(output="y")

And the persistent-kernel checks, for a part whose CTAs wait on each other:

- `test_residency_is_declared_and_refused_where_sms_are_shared`: the stage
  class declares that it needs every SM, and is refused where SMs are shared;
- `test_a_withheld_release_traps`: a launch with one release withheld ends
  in the part's fault form, never a hang: a trap (`fault_form = "trap"`), or
  for a part that must not trap (wgmma), every warp exits and the launch
  returns (`"exit"`);
- `test_the_fault_record_is_complete`: that launch leaves the fault record
  complete, so the host can name the wait that gave up.

A width is a request count: a part takes whole requests of `q` tokens each.
Not here: occupancy and dynamic shared memory, which live with each kernel's
own harness.
"""

import copy
import dataclasses
import json
import os
import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from tests.models.common.specialized_decode import bounds as B
from tests.models.common.specialized_decode import reference as R
from tests.models.qwen3_5.nvidia.specialized_decode.numerics import (
    BLOCK,
    CAPTURED_REQUESTS,
    Qwen35Spec,
    box_rms_norm,
)

# ------------------------------------------------------------- declaration
# `rsqrtf`, which stock's norm reaches through `torch.rsqrt`, is accurate to 2
# ulp (CUDA C++ Programming Guide, "Mathematical Functions"), and
# `rsqrt.approx.f32` to 2^-22.9 relative (PTX ISA). `box_rms_norm` charges
# 2^-23 for it, so this is charged on top, as the DFlash drafter's T2 does.
RSQRT_RELATIVE = 2.0**-22


def stored(x: B.Bounded, round_to=R.bf16_rne) -> B.Bounded:
    """A float32 result stored to a 16-bit format, emulated: the kernel's
    value is the reference's rounded value unless `value +- error` rounds
    elsewhere, in which case it may be that neighbour (round-to-nearest is
    monotone). Exact where no rounding boundary lies inside the bound."""
    value = round_to(x.value)
    low = round_to(x.value - x.error)
    high = round_to(x.value + x.error)
    return B.Bounded(value, torch.maximum(high - value, value - low))


def layer_sum(x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """`float(x) + float(residual)` rounded once to float32, as stock's fused
    add computes it: the value the norm reads and, rounded to bf16, the
    residual it stores."""
    return R.f32_rne(x.double() + residual.double())


def declare_front(s: torch.Tensor, weight: torch.Tensor, eps: float) -> B.Bounded:
    """The Gemma RMSNorm that opens a layer, from the float32 residual sum
    `s` (`layer_sum`): `bf16(s * rsqrt(mean(s^2) + eps) * f32(1 + w))`.

    Stock's `GemmaRMSNorm` with a residual is `fused_add_rms_norm` with the
    float32 weight `weight.float() + 1.0`: the sum of squares and the
    normalization in float32, one float32 product with the weight, one bf16
    store. `s` is exact (the sum is emulated), the norm's own rounding is
    `box_rms_norm`'s plus `RSQRT_RELATIVE`, the product adds one float32
    rounding and the store is emulated, so a part that normalizes in another
    order lands within it, and one that rounds `s` to bf16 first need not."""
    normed = B.rounded(box_rms_norm(B.Bounded.exact(s), eps), relative=RSQRT_RELATIVE)
    gain = R.f32_rne(1.0 + weight.double()).expand_as(normed.value).clone()
    return stored(B.mul(normed, B.Bounded.exact(gain)))


def scale_ue8m0(tokens: int, engine_ue8m0: bool = True) -> bool:
    """The activation scale format the engine's own block-FP8 linear uses at
    `tokens` rows: power-of-two (UE8M0) scales from `UE8M0_MIN_TOKENS` rows
    when the engine uses them, float32 below. Below that many rows the
    engine's linear quantizes inside FlashInfer's GEMM, which an FP8-input
    GEMM cannot reproduce, so a part's float32-scale codes there are held to
    `per_token_group_quant_fp8` and declared, not equal to stock's."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gemm.linear import (
        UE8M0_MIN_TOKENS,
    )

    return engine_ue8m0 and tokens >= UE8M0_MIN_TOKENS


def assert_stock_quant(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    ue8m0: bool,
    what: str,
) -> None:
    """The part's FP8 `codes` `[M, K]` and float32 `scales` `[M, K / 128]`
    (row-major) of `x` are `per_token_group_quant_fp8`'s, bit for bit."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    want_codes, want_scales = per_token_group_quant_fp8(
        x.contiguous(), BLOCK, use_ue8m0=ue8m0
    )
    assert_same_bits(
        {"codes": codes, "scales": scales.float()},
        {"codes": want_codes, "scales": want_scales.float()},
        f"{what} (ue8m0={ue8m0})",
    )


def capture_e8m0_used(meta: Mapping[str, Any]) -> bool:
    """Whether the engine that captured a decode step used UE8M0 scales: its
    own `is_deep_gemm_e8m0_used()` where the capture recorded it as a bool
    (`meta["e8m0_used"]`; a str there records that the call failed), else
    the `VLLM_USE_DEEP_GEMM_E8M0` it ran under (`meta["env"]`, the raw string
    or None for unset, parsed as vLLM parses it: unset means on)."""
    used = meta.get("e8m0_used")
    if isinstance(used, bool):
        return used
    env = meta.get("env") or {}
    assert "VLLM_USE_DEEP_GEMM_E8M0" in env, (
        "the capture records neither `e8m0_used` nor `VLLM_USE_DEEP_GEMM_E8M0`"
    )
    raw = env["VLLM_USE_DEEP_GEMM_E8M0"]
    return bool(int("1" if raw is None else raw))


def assert_capture_flag(meta: Mapping[str, Any], gate: bool | None = None) -> None:
    """A captured step's stock outputs come from the scales its E8M0 setting
    picked, so it is a reference only for a test that runs with the same
    setting. `gate` defaults to this process's `is_deep_gemm_e8m0_used()`."""
    if gate is None:
        from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

        gate = is_deep_gemm_e8m0_used()
    used = capture_e8m0_used(meta)
    assert used == gate, (
        f"the capture ran with E8M0 {'on' if used else 'off'} and this test "
        f"with it {'on' if gate else 'off'}: its stock outputs are not this "
        "test's reference"
    )


# ------------------------------------------------------------ long horizon
# The GDN state error against float64 after vllm#69180's 2,000-step
# test, an absolute bar (fp16 state). It holds on a 132-SM GPU, where that
# test's CUDA draws were made.
STATE_ERROR_BAR = 7.2e-4
# A part's state error over the same test and seeds stays within this factor
# of the stock kernels' (the README's claim for the verify core).
STATE_ERROR_STOCK_FACTOR = 1.02
# The FP8 KV cache a step writes: V bit for bit; K at most one code from
# stock's, on at most this share of elements.
K_CODE_SHARE = 1e-3


def assert_state_error(part: float, stock: float, what: str) -> None:
    """A part's 2,000-step state error against the absolute bar and against
    the stock kernels' error on the same seeds."""
    assert part <= STATE_ERROR_BAR, (
        f"{what}: state error {part:.3e} over the {STATE_ERROR_BAR:.1e} bar"
    )
    assert part <= stock * STATE_ERROR_STOCK_FACTOR, (
        f"{what}: state error {part:.3e} over {STATE_ERROR_STOCK_FACTOR} x "
        f"stock's {stock:.3e}"
    )


def _e4m3_ordinal(codes: torch.Tensor) -> torch.Tensor:
    """E4M3 bit patterns as integers ordered like their values: adjacent
    values are adjacent integers, and +0 and -0 are both 0."""
    raw = codes.view(torch.uint8).int()
    magnitude = raw & 0x7F
    return torch.where(raw >= 0x80, -magnitude, magnitude)


def assert_kv_cache(
    k: torch.Tensor,
    stock_k: torch.Tensor,
    v: torch.Tensor,
    stock_v: torch.Tensor,
    what: str,
) -> None:
    """The FP8 cache rows a step wrote against stock's insert of the same
    rows: V equal; K codes at most one value apart, on at most
    `K_CODE_SHARE` of elements."""
    assert_same_bits({"v": v}, {"v": stock_v}, what)
    differ = bits(k) != bits(stock_k)
    apart = (_e4m3_ordinal(k) - _e4m3_ordinal(stock_k)).abs()
    assert (apart <= 1).all(), f"{what}: a K code moved by {int(apart.max())} codes"
    share = differ.double().mean().item()
    assert share <= K_CODE_SHARE, (
        f"{what}: {share:.2e} of K codes differ, over {K_CODE_SHARE:.0e}"
    )


# ------------------------------------------------------------- comparison
_SAME_SIZE_INT = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def bits(t: torch.Tensor) -> torch.Tensor:
    """`t`'s bits as an integer tensor of its shape: NaN payloads, signed
    zeros and FP8 codes compare as stored."""
    return t.view(_SAME_SIZE_INT[t.element_size()])


def assert_same_bits(
    got: Mapping[str, torch.Tensor], want: Mapping[str, torch.Tensor], what: str
) -> None:
    assert set(got) == set(want), (
        f"{what}: outputs {sorted(got)} where {sorted(want)} were expected"
    )
    failures = []
    for name, expected in want.items():
        actual = got[name]
        assert actual.shape == expected.shape and actual.dtype == expected.dtype, (
            f"{what}: {name} is {tuple(actual.shape)} {actual.dtype}, "
            f"expected {tuple(expected.shape)} {expected.dtype}"
        )
        differ = bits(actual) != bits(expected)
        if differ.any():
            failures.append(
                f"{what}: {name} differs in {int(differ.sum())} of "
                f"{differ.numel()} elements, first at "
                f"{differ.nonzero()[0].tolist()}"
            )
    assert not failures, "\n".join(failures)


# -------------------------------------------------------------- the inputs
def _tensors(obj: Any) -> Iterable[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        yield obj
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            yield from _tensors(getattr(obj, f.name))
    elif isinstance(obj, Mapping):
        for v in obj.values():
            yield from _tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _tensors(v)


def _clone(obj: Any, keep: set[int]) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj if id(obj) in keep else obj.clone()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        new = copy.copy(obj)
        for f in dataclasses.fields(obj):
            object.__setattr__(new, f.name, _clone(getattr(obj, f.name), keep))
        return new
    if isinstance(obj, Mapping):
        return type(obj)((k, _clone(v, keep)) for k, v in obj.items())
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*(_clone(v, keep) for v in obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(_clone(v, keep) for v in obj)
    return obj


def _restore(dst: Any, src: Any) -> None:
    """Copy every tensor of `src` into the matching tensor of `dst`, which
    `PartSpec.clone` made from it."""
    pairs = list(zip(_tensors(dst), _tensors(src), strict=True))
    for d, s in pairs:
        if d is not s:
            d.copy_(s)


def _detached(outputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Copies, so a later launch on the same workspace cannot change them."""
    return {name: t.clone() for name, t in outputs.items()}


# ------------------------------------------------------------------- spec
@dataclass
class PartSpec(Qwen35Spec):
    """A part kernel as `DecodeNumerics` and `PartChecks` see it.

    `output` names the launch output the T2 suite holds to `declare`; a part
    with several outputs (a layer's output, its residual, its caches) makes
    one spec per output. `repeatable` is False only for a part whose
    declaration names an order-free reduction; `launch(..., exact=True)` must
    then fix the order.

    `waits_across_ctas`: the kernel waits on flags or counters other CTAs
    raise, so it needs every CTA of its grid resident (true of every
    persistent part). `stuck_launch` is `"module:function"`, a function that
    launches the part with one release withheld (a test-only build) and
    returns without synchronizing; `test_a_withheld_release_traps` runs it in
    a child process, because a trap poisons the CUDA context. It returns the
    decode's fault record (`runtime.fault.FaultRecord`, the one the kernel
    writes to), or None for a part that writes none yet.

    `fault_form`: what a launch whose wait gives up does, `"trap"` or, for a
    kernel that must not trap (a trap serializes wgmma), `"exit"`: every warp
    exits, none with a counted named barrier that includes it still ahead
    (such a barrier never completes once a warp it counts has exited). An
    exit-form part must write the fault record (`records_fault`): nothing
    else tells the host that its wait gave up."""

    q: int = 8
    max_requests: int = 16
    output: str = "out"
    repeatable: bool = True
    waits_across_ctas: bool = True
    stuck_launch: str = ""
    fault_form: str = "trap"
    records_fault: bool = False

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(r for r in CAPTURED_REQUESTS if r <= self.max_requests)

    @property
    def max_width(self) -> int:
        return self.max_requests

    @property
    def check_widths(self) -> tuple[int, ...]:
        """The widths the bitwise checks run at: one request, a count that
        pads to the next captured graph, and the largest."""
        return tuple(sorted({1, 3, self.max_width} & set(range(1, self.max_width + 1))))

    # Supplied by the part.
    def workspace(self) -> Any:
        """A fresh workspace: every flag word, counter and scratch buffer the
        part's launches share."""
        raise NotImplementedError

    def launch(
        self,
        inputs: Any,
        workspace: Any,
        *,
        serialize: bool = False,
        exact: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Launch the part on `inputs` (which it may update in place: caches,
        the residual) and return its outputs by name, caches included.
        `serialize`: every hand-off between phases (and the PDL edge in)
        serialized. `exact`: an order-free reduction in a fixed order."""
        raise NotImplementedError

    def perturb(self, inputs: Any, request: int, *, nonfinite: bool) -> None:
        """Change request `request`'s inputs in place: to other finite
        values, or (`nonfinite`) put inf and NaN in its activation rows."""
        raise NotImplementedError

    def pad(self, inputs: Any, requests: int) -> Any:
        """`inputs` padded to `requests` requests, the extra ones padded as the
        runtime pads a captured graph (slot -1, `seq_len` 0)."""
        raise NotImplementedError

    def stage_class(self) -> type:
        """The runtime class (a `stages.Stage` or `decode.Body` subclass) that
        serves this part; the residency check reads its `needs_all_sms`."""
        raise NotImplementedError

    def read_only(self, inputs: Any) -> Iterable[torch.Tensor]:
        """Tensors of `inputs` no launch writes (the weights), which `clone`
        shares rather than copies."""
        return ()

    def request_rows(
        self, name: str, out: torch.Tensor, width: int, request: int
    ) -> Any:
        """The index of request `request`'s part of output `name`. Rows are
        tokens (`width * q`) or requests (`width`); a part overrides this
        for an output laid out otherwise, such as a cache indexed by slot."""
        if out.shape[0] == width * self.q:
            return slice(request * self.q, (request + 1) * self.q)
        if out.shape[0] == width:
            return slice(request, request + 1)
        raise NotImplementedError(
            f"output {name} has {out.shape[0]} rows for {width} requests of "
            f"{self.q} tokens; override `request_rows` for it"
        )

    # Provided.
    def clone(self, inputs: Any) -> Any:
        return _clone(inputs, {id(t) for t in self.read_only(inputs)})

    def run(self, inputs: Any) -> torch.Tensor:
        return self.launch(self.clone(inputs), self.workspace())[self.output]


# ------------------------------------------------------------------ checks
def _sync() -> None:
    torch.accelerator.synchronize()


# The child process of the withheld-release tests: it launches, waits, and
# prints the fault record from pinned host memory either way (after a trap no
# CUDA call works, but host memory can still be read).
_STUCK_CHILD = """\
import importlib, json, sys, torch
module, function = sys.argv[1].split(":")
record = getattr(importlib.import_module(module), function)()
print("launched", flush=True)
def show():
    print("record", json.dumps(None if record is None else record.read()), flush=True)
try:
    torch.accelerator.synchronize()
except Exception:
    show()
    raise
print("returned", flush=True)
show()
"""
_STUCK_TIMEOUT = 600
_STUCK_RUNS: dict[str, subprocess.CompletedProcess | None] = {}


def _stuck_run(spec: PartSpec) -> subprocess.CompletedProcess:
    """The stuck launch's child run, once per `stuck_launch` (a compile can
    take minutes); a hang fails here, at the timeout."""
    if not spec.waits_across_ctas:
        pytest.skip("the part waits on no other CTA")
    assert spec.stuck_launch, (
        "a part that waits on other CTAs names its withheld-release launch "
        "(`stuck_launch`)"
    )
    assert spec.fault_form in ("trap", "exit"), spec.fault_form
    if spec.stuck_launch not in _STUCK_RUNS:
        # The child imports `stuck_launch` from the test's own import path.
        path = os.pathsep.join(p for p in sys.path if p)
        try:
            _STUCK_RUNS[spec.stuck_launch] = subprocess.run(
                [sys.executable, "-c", _STUCK_CHILD, spec.stuck_launch],
                capture_output=True,
                text=True,
                timeout=_STUCK_TIMEOUT,
                env={**os.environ, "PYTHONPATH": path},
            )
        except subprocess.TimeoutExpired:
            _STUCK_RUNS[spec.stuck_launch] = None
    done = _STUCK_RUNS[spec.stuck_launch]
    if done is None:
        pytest.fail(f"the launch with a withheld release hung past {_STUCK_TIMEOUT} s")
    return done


class PartChecks:
    """Mix into a `DecodeNumerics` test class whose `spec` fixture returns a
    `PartSpec`."""

    def test_graph_replay_gives_the_eager_bits(self, spec: PartSpec):
        exact = not spec.repeatable
        for width in spec.check_widths:
            inputs = spec.build(width, seed=width)
            eager = _detached(
                spec.launch(spec.clone(inputs), spec.workspace(), exact=exact)
            )
            static, workspace = spec.clone(inputs), spec.workspace()
            # Compile and first use outside the capture.
            spec.launch(static, workspace, exact=exact)
            _sync()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = spec.launch(static, workspace, exact=exact)
            for replay in range(2):
                _restore(static, inputs)
                graph.replay()
                _sync()
                assert_same_bits(out, eager, f"width {width}, replay {replay}")

    def test_a_used_workspace_gives_a_fresh_ones_bits(self, spec: PartSpec):
        exact = not spec.repeatable
        before = spec.build(spec.max_width, seed=10_000)
        for width in spec.check_widths:
            workspace = spec.workspace()
            # Twice, so a workspace that alternates by launch has used both.
            for _ in range(2):
                spec.launch(spec.clone(before), workspace, exact=exact)
            inputs = spec.build(width, seed=width)
            used = _detached(spec.launch(spec.clone(inputs), workspace, exact=exact))
            fresh = spec.launch(spec.clone(inputs), spec.workspace(), exact=exact)
            _sync()
            assert_same_bits(used, fresh, f"width {width} after width {spec.max_width}")

    def test_serialized_handoffs_give_the_same_bits(self, spec: PartSpec):
        exact = not spec.repeatable
        for width in spec.check_widths:
            inputs = spec.build(width, seed=width)
            served = _detached(
                spec.launch(spec.clone(inputs), spec.workspace(), exact=exact)
            )
            serial = spec.launch(
                spec.clone(inputs), spec.workspace(), serialize=True, exact=exact
            )
            _sync()
            assert_same_bits(serial, served, f"width {width}, serialized")

    def test_two_launches_give_the_same_bits(self, spec: PartSpec):
        """Run to run, as served; or, for a part with a declared order-free
        reduction, in its exact mode, where the order is fixed."""
        exact = not spec.repeatable
        for width in spec.check_widths:
            inputs = spec.build(width, seed=width)
            first = _detached(
                spec.launch(spec.clone(inputs), spec.workspace(), exact=exact)
            )
            second = spec.launch(spec.clone(inputs), spec.workspace(), exact=exact)
            _sync()
            assert_same_bits(second, first, f"width {width}, second launch")

    @pytest.mark.parametrize("nonfinite", [False, True], ids=["values", "nonfinite"])
    def test_one_request_changes_no_other_request(
        self, spec: PartSpec, nonfinite: bool
    ):
        exact = not spec.repeatable
        for width in spec.check_widths:
            if width < 2:
                continue
            inputs = spec.build(width, seed=width)
            changed = spec.clone(inputs)
            victim = width // 2
            spec.perturb(changed, victim, nonfinite=nonfinite)
            base = _detached(
                spec.launch(spec.clone(inputs), spec.workspace(), exact=exact)
            )
            other = spec.launch(changed, spec.workspace(), exact=exact)
            _sync()
            reached = False
            failures = []
            for name, expected in base.items():
                for request in range(width):
                    rows = spec.request_rows(name, expected, width, request)
                    same = torch.equal(bits(expected[rows]), bits(other[name][rows]))
                    if request == victim:
                        reached |= not same
                    elif not same:
                        failures.append(f"{name}, request {request}")
            assert not failures, (
                f"width {width}: changing request {victim} "
                f"({'non-finite' if nonfinite else 'values'}) changed "
                + ", ".join(failures)
            )
            assert reached, (
                f"width {width}: the change to request {victim} reached none of "
                "its own outputs, so this compared nothing"
            )

    def test_padding_changes_no_request(self, spec: PartSpec):
        exact = not spec.repeatable
        for width in spec.check_widths:
            padded_width = next((r for r in CAPTURED_REQUESTS if r > width), None)
            if padded_width is None or padded_width > spec.max_width:
                continue
            inputs = spec.build(width, seed=width)
            plain = _detached(
                spec.launch(spec.clone(inputs), spec.workspace(), exact=exact)
            )
            padded = spec.launch(
                spec.pad(spec.clone(inputs), padded_width),
                spec.workspace(),
                exact=exact,
            )
            _sync()
            failures = []
            for name, expected in plain.items():
                for request in range(width):
                    want = expected[spec.request_rows(name, expected, width, request)]
                    got = padded[name][
                        spec.request_rows(name, padded[name], padded_width, request)
                    ]
                    if not torch.equal(bits(want), bits(got)):
                        failures.append(f"{name}, request {request}")
            assert not failures, (
                f"width {width} padded to {padded_width} changed " + ", ".join(failures)
            )

    # ------------------------------------------------- persistent safety
    def test_residency_is_declared_and_refused_where_sms_are_shared(
        self, spec: PartSpec, monkeypatch
    ):
        """A part whose kernel waits on other CTAs needs every CTA resident,
        so its runtime class says so, and the startup check names it where
        another process can hold SMs (an MPS client)."""
        from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import (
            decode as D,
        )

        cls = spec.stage_class()
        assert cls.needs_all_sms == spec.waits_across_ctas, (
            f"{cls.__name__}.needs_all_sms is {cls.needs_all_sms}, but the "
            f"part {'waits' if spec.waits_across_ctas else 'does not wait'} "
            "on other CTAs"
        )
        shared = "an MPS client (other clients' blocks share its SMs)"
        monkeypatch.setattr(D, "sm_sharing_reasons", lambda: [shared])
        reasons = D.residency_reasons({"part": cls})
        if spec.waits_across_ctas:
            assert len(reasons) == 1 and reasons[0].startswith("part: "), reasons
        else:
            assert reasons == []

    def test_a_withheld_release_traps(self, spec: PartSpec):
        """A wait whose release never comes ends in the part's fault form,
        never a hang: a trap, or for an exit-form part a launch that returns.
        The child prints `launched` once the launch is issued, so a failure to
        build or compile cannot pass for the trap."""
        done = _stuck_run(spec)
        words = done.stdout.split()
        assert "launched" in words, (
            "the stuck launch was never issued:\n" + done.stderr[-2000:]
        )
        if spec.fault_form == "trap":
            assert done.returncode != 0 and "returned" not in words, (
                "a launch with a withheld release completed"
            )
        else:
            assert done.returncode == 0 and "returned" in words, (
                "an exit-form launch with a withheld release did not return:\n"
                + done.stderr[-2000:]
            )

    def test_the_fault_record_is_complete(self, spec: PartSpec):
        """The launch with a withheld release leaves the fault record complete
        (word 0 COMPLETE, after every field), read in the child from pinned
        host memory, with no CUDA call after the error."""
        if not spec.records_fault:
            assert spec.fault_form == "trap", (
                "an exit-form part must write the fault record (`records_fault`)"
            )
            pytest.skip("the part does not write the fault record yet")
        done = _stuck_run(spec)
        records = [
            json.loads(line[len("record ") :])
            for line in done.stdout.splitlines()
            if line.startswith("record ")
        ]
        assert records, "the child printed no record:\n" + done.stderr[-2000:]
        assert records[-1], "the fault record is not complete"
