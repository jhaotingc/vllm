# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer stages of the `layers` body, and the stock ones.

A decoder layer's decode is two stages, split where the stock layer splits:

- the **mixer** (`gdn` or `attention`): `input_layernorm` (residual add,
  RMSNorm and the in-projection's block-FP8 quantization), then the token
  mixer up to and including its output projection;
- the **moe**: `post_attention_layernorm` (residual add, RMSNorm), the router,
  the routed and shared experts and their sum.

Each takes the incoming `(hidden, residual)` and returns the outgoing pair, as
`Qwen3_5DecoderLayer.forward` does: `residual` is the running sum before the
norm (None entering layer 0, whose input is the embeddings), `hidden` the
sublayer's output. A stage runs inside a FULL CUDA graph capture: it may only
read host state that is fixed for the graph's lifetime (shapes, the step's
metadata objects), and keeps any scratch in buffers it allocated at build.

A stage may take its incoming hidden states from a buffer of its own
(`Stage.input_buffer`): the stage before it stores its output there
(`Stage.write_into`), or else the buffer's stage copies it in
(`Stage.store_input`), as it does the embeddings entering the first stage
(`run_stages`).

Two stages may instead hand each other the residual sum (`Boundary`): the
writer does the residual add, `s = float(hidden) + float(residual)` in fp32,
and stores `s`; the reader normalizes `s` as it is, and takes the residual as
its bf16 rounding. That is what stock's fused add + RMSNorm computes, so it
changes no value. A boundary takes this form when the stage before it lists
it in `out_forms` and the stage after it in `in_forms`; every other boundary
is the `(hidden, residual)` pair. A chain with a stage that cannot take its
boundary's form is refused at startup (`boundary_reasons`).
"""

from collections.abc import Callable, Hashable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from .decode import SpecializedDecode, Step
    from .draft import DraftDecode

logger = init_logger(__name__)

#: The `(hidden, residual)` pair, bf16, as the stock decoder layer hands it on:
#: the reader does the residual add.
PAIR = "pair"
#: The residual sum, fp32 `[tokens, hidden]`: the writer did the add.
SUM = "sum"


class Boundary(NamedTuple):
    """What one stage hands the next at one token count: `form` is `PAIR` or
    `SUM`. For `SUM`, `s` is the buffer the sum goes through (the decode's,
    the same at every replay), and `tap`, if not None, a bf16 buffer the
    writer also stores the sum's bf16 rounding into: the drafter's aux hidden
    state after this layer (stock: `hidden + residual`).

    Boundary k's sum goes through the buffer boundary k - 2 used, which the
    stage before the writer may still be reading under PDL: a `SUM` writer
    stores nothing into `s` or `tap` (no zero-fill, no partial or atomic
    accumulation) before its grid dependency wait."""

    form: str
    s: torch.Tensor | None = None
    tap: torch.Tensor | None = None


class Stage:
    """One part of one decoder layer's decode, built once the weights load.

    `tokens`: the token counts the policy runs this implementation at; the
    stage prepares (compiles, allocates) for exactly those.
    """

    #: Whether a kernel of this stage has CTAs that wait on other CTAs of its
    #: own grid (a persistent grid spinning on flags or counters), so that it
    #: needs every CTA resident at once. Such stages are refused where that
    #: cannot be guaranteed: an MPS client (other clients' blocks share its
    #: SMs). Waits inside one thread-block cluster and last-arriver counters do
    #: not count. A stage that does not say counts as needing it.
    needs_all_sms: bool = True

    #: The boundary forms this stage reads (`in_forms`) and writes
    #: (`out_forms`). A stage that lists `SUM` also runs `run_boundaries`.
    #: Class attributes: the startup check reads them before any stage is built.
    in_forms: tuple[str, ...] = (PAIR,)
    out_forms: tuple[str, ...] = (PAIR,)

    def __init__(
        self,
        decode: "SpecializedDecode | DraftDecode",
        layer: Any,
        tokens: tuple[int, ...],
    ):
        self.decode = decode
        self.layer = layer
        self.tokens = tokens

    @classmethod
    def unsupported(cls, layer: Any) -> list[str]:
        """Every reason this implementation cannot run `layer` (model stage:
        the weights are loaded). Collected over all selected stages and raised
        together at startup."""
        return []

    def prepare_kv(self) -> list[str]:
        """Bind this layer's caches once the runner bound them (cache stage).
        Returns every reason this stage cannot serve the bound caches, its
        token counts, q or this device (a grid that cannot launch, a tuned
        config that does not fit). It returns them rather than raising, and
        `__init__` raises none that `unsupported` has not already reported,
        so the cache stage refuses once with every stage's reasons, the
        target's and the drafter's. A device limit that needs no token count
        may be reported by `unsupported` instead."""
        return []

    def warmup(self) -> None:
        """Compile and run this stage's own kernels once at each of its token
        counts, eagerly, after `prepare_kv` and before any graph capture: the
        captures must not JIT-compile. Kernels the stock forward also runs are
        compiled by the runner's warmup already."""

    def process_weights_after_loading(self) -> None:
        """Refresh any copy derived from the layer's weights after a reload.
        Stages that read the layer's parameters in place have nothing to do."""

    def __call__(
        self, x: torch.Tensor, residual: torch.Tensor | None, step: "Step"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def bind_boundaries(self, tokens: int, inp: Boundary, out: Boundary) -> None:
        """The boundaries this stage reads and writes at `tokens`, given once
        per token count where one of them is `SUM`, after `prepare_kv` and
        before `warmup` (so the warmup compiles the forms it will run). Their
        buffers are the ones every capture and replay at `tokens` uses."""
        raise NotImplementedError(
            f"{type(self).__name__} lists a {SUM!r} boundary form but does not "
            "bind boundaries"
        )

    def run_boundaries(
        self,
        x: torch.Tensor | None,
        residual: torch.Tensor | None,
        step: "Step",
        inp: Boundary,
        out: Boundary,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """`__call__` at a token count where `inp` or `out` is `SUM`. Reads
        `(x, residual)` for a `PAIR` input, else `inp.s`. Returns the outgoing
        pair for a `PAIR` output; for a `SUM` output it stores into `out.s`
        (and `out.tap`) and returns `(None, None)`."""
        raise NotImplementedError(
            f"{type(self).__name__} lists a {SUM!r} boundary form but does not "
            "run boundaries"
        )

    def input_buffer(self, step: "Step") -> torch.Tensor | None:
        """The buffer, `[step.tokens, hidden]`, this stage reads its incoming
        hidden states from at the step's width, or None to take them from
        wherever the stage before it left them.

        A stage whose kernel waits on the data itself rather than on the
        kernel that wrote it (a flag or a Lamport sentinel poll) needs such a
        buffer: one nothing else in the step writes. A tensor from the
        graph's memory pool may be handed to another op later in the step.
        If the stage's kernels overwrite the buffer (re-arm a sentinel),
        nothing it returns may alias it, its outgoing residual included:
        entering the first layer, the stock norm returns the incoming hidden
        states themselves as the residual. The graph records the buffer's
        address, so a stage returns the same tensor at capture as at its
        warmup and every later call for that width; stages may share one.
        """
        return None

    def store_input(
        self, out: torch.Tensor, hidden: torch.Tensor, residual: torch.Tensor | None
    ) -> None:
        """Copy incoming hidden states into this stage's `input_buffer`
        `out`, for a stage before it that cannot store there itself. A
        buffer with a reserved bit pattern (a Lamport sentinel) overrides
        this to keep the pattern out: `copy_` stores raw bits."""
        out.copy_(hidden)

    def write_into(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        step: "Step",
        store: Callable[[torch.Tensor, torch.Tensor, Any], None],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`__call__`, with the outgoing hidden states stored into `out`, the
        next stage's `input_buffer`. This one runs `__call__`, then `store`
        (the next stage's `store_input`): one more kernel. A stage whose last
        kernel can store into `out` directly overrides it, and stores what
        the next stage's buffer protocol requires (e.g. canonical NaNs)."""
        hidden, residual = self(x, residual, step)
        logger.info_once(
            "Qwen3.5 specialized decode: %s copies its output into the input "
            "buffer of the stage after it",
            type(self).__name__,
        )
        store(out, hidden, residual)
        return out, residual


class Shared:
    """Objects several stages of one decode share, by key, each built on
    first use: e.g. one synchronization arena per captured graph that every
    persistent kernel of the step counts in. The target and each drafter have
    their own (`decode.shared`).

    A decode calls `reset()` once its stages have warmed up and before any
    capture: each object that has a `reset()` method is reset, so what the
    eager warmup launches advanced (counters, epochs, consumed sentinels)
    starts the first replay from its initial state."""

    def __init__(self) -> None:
        self._objects: dict[Hashable, Any] = {}

    def get(self, key: Hashable, make: Callable[[], Any]) -> Any:
        if key not in self._objects:
            self._objects[key] = make()
        return self._objects[key]

    def reset(self) -> None:
        resets = [
            reset
            for obj in self._objects.values()
            if (reset := getattr(obj, "reset", None)) is not None
        ]
        for reset in resets:
            reset()
        if resets and torch.accelerator.is_available():
            # Before any capture or replay, on whichever stream it runs.
            torch.accelerator.synchronize()


def boundary_forms(stages: Sequence[Stage | type[Stage]]) -> list[str]:
    """The form of each of the `len(stages) + 1` boundaries: the step's input
    and output are the pair; between two stages, `SUM` where both take it."""
    inner = [
        SUM if SUM in before.out_forms and SUM in after.in_forms else PAIR
        for before, after in zip(stages, stages[1:])
    ]
    return [PAIR, *inner, PAIR]


def boundary_reasons(
    stages: Sequence[Stage | type[Stage]], names: Sequence[str]
) -> list[str]:
    """Every boundary of the chain `stages` (named `names`) whose form
    (`boundary_forms`) the stage before it does not write or the stage after
    it does not read: the reasons the chain cannot run, none where it can."""
    if not stages:
        return []
    reasons = []
    for k, form in enumerate(boundary_forms(stages)):
        if k == 0:
            at = f"the step's input is the {form}"
        elif k == len(stages):
            at = f"the step's output is the {form}"
        else:
            at = f"{names[k - 1]} -> {names[k]}: the boundary needs the {form}"
        if k > 0 and form not in stages[k - 1].out_forms:
            writes = _only(stages[k - 1].out_forms)
            reasons.append(f"{at}, {names[k - 1]} writes {writes}")
        if k < len(stages) and form not in stages[k].in_forms:
            reasons.append(f"{at}, {names[k]} reads {_only(stages[k].in_forms)}")
    return reasons


def _only(forms: Sequence[str]) -> str:
    return f"only {' and '.join(forms)}" if forms else "no form"


def run_stages(
    stages: Sequence[Stage],
    x: torch.Tensor,
    residual: torch.Tensor | None,
    step: "Step",
    after_each: Callable[[int, torch.Tensor | None, Any], None] | None = None,
    bounds: Sequence[Boundary] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run `stages` in order on `(x, residual)`; each one that has an input
    buffer gets its incoming hidden states there (pair boundaries only: a
    stage reading the sum reads `inp.s`). `after_each(k, x, residual)`, if
    given, runs after stage `k` (both None after a `SUM` boundary). `bounds`,
    if given, are the step's `len(stages) + 1` bound boundaries."""
    hidden: torch.Tensor | None = x
    first = stages[0].input_buffer(step) if stages else None
    if first is not None:
        stages[0].store_input(first, x, residual)
        hidden = first
    for k, stage in enumerate(stages):
        after = stages[k + 1] if k + 1 < len(stages) else None
        out = None if after is None else after.input_buffer(step)
        if bounds is not None and SUM in (bounds[k].form, bounds[k + 1].form):
            hidden, residual = stage.run_boundaries(
                hidden, residual, step, bounds[k], bounds[k + 1]
            )
            if out is not None and bounds[k + 1].form == PAIR:
                assert after is not None and hidden is not None
                after.store_input(out, hidden, residual)
                hidden = out
        else:
            assert hidden is not None  # a pair boundary carries hidden states
            if out is None:
                hidden, residual = stage(hidden, residual, step)
            else:
                assert after is not None
                hidden, residual = stage.write_into(
                    out, hidden, residual, step, after.store_input
                )
        if after_each is not None:
            after_each(k, hidden, residual)
    assert hidden is not None  # the step's output is the pair
    return hidden, residual


class StockGdn(Stage):
    """The stock GDN mixer: fused norm + quant, then `forward_cuda`."""

    needs_all_sms = False

    def __call__(self, x, residual, step):
        layer = self.layer
        attn = layer.linear_attn
        # in_proj_ba reads the unquantized normed activation (write_y).
        qkvz_input, hidden, residual = layer.input_layernorm.forward_fused(
            x, residual, attn.in_proj_qkvz, write_y=True
        )
        return attn.forward_cuda(hidden, qkvz_input=qkvz_input), residual


class StockAttention(Stage):
    """The stock gated full attention: fused norm + quant, then the module."""

    needs_all_sms = False

    def __call__(self, x, residual, step):
        layer = self.layer
        attn = layer.self_attn
        qkv_input, hidden, residual = layer.input_layernorm.forward_fused(
            x, residual, attn.qkv_proj
        )
        out = attn(
            hidden_states=hidden if qkv_input is None else qkv_input,
            positions=step.positions,
        )
        return out, residual


class StockMoe(Stage):
    """The stock MoE block: fused residual add + norm, then the module (the
    router needs the unquantized activation)."""

    needs_all_sms = False

    def __call__(self, x, residual, step):
        layer = self.layer
        moe_input, hidden, residual = layer.post_attention_layernorm.forward_fused(
            x, residual, None
        )
        return layer.mlp(hidden if moe_input is None else moe_input), residual
