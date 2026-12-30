# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode executor over the stock Qwen3.5 backbone: one routing
decision per captured step (`plan`), then the step's body (`run`).

`plan()` runs while MRV2 captures a FULL decode CUDA graph, so "once per step"
means once per captured `(requests, q)` graph: a replay runs what was captured,
with no Python. Every other step (prefill, mixed, PIECEWISE, eager, profiling)
runs the stock forward.
"""

import importlib
from collections.abc import Callable
from typing import Any, NamedTuple

import torch

from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger

from . import LAYER_TYPES, DecodeConfig, measured_note
from .metadata import classify
from .policy import Policy
from .registry import BODIES, LAYER_KINDS, SPLIT, STAGES
from .stages import (
    PAIR,
    SUM,
    Boundary,
    Shared,
    Stage,
    boundary_forms,
    boundary_reasons,
    run_stages,
)

logger = init_logger(__name__)


class Step(NamedTuple):
    tokens: int  # rows: requests x q, the captured graph's width
    requests: int
    q: int  # tokens per request
    body: str  # the policy's body at this token count
    positions: torch.Tensor  # [3, tokens] M-RoPE positions (or [tokens])
    metadata: dict[str, Any]  # attention metadata by layer name
    slot_mapping: Any  # the forward context's slot mappings by layer name


def _resolve(spec: tuple[str, str]) -> Any:
    module, name = spec
    return getattr(importlib.import_module(module, __package__), name)


def _mps_client() -> bool | str:
    """Whether contexts on torch's current device are shared through MPS
    (`CU_DEVICE_ATTRIBUTE_MPS_ENABLED`), or the name of the error that kept it
    from being read. A device attribute: no current context needed."""
    from cuda.bindings import driver

    ok = driver.CUresult.CUDA_SUCCESS
    err, device = driver.cuDeviceGet(torch.accelerator.current_device_index())
    if err != ok:
        return err.name
    err, enabled = driver.cuDeviceGetAttribute(
        driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MPS_ENABLED, device
    )
    if err != ok:
        return err.name
    return bool(enabled)


def sm_sharing_reasons() -> list[str]:
    """Every reason the CTAs of a grid sized to the device's multiprocessor
    count may not all be resident at once (model stage: CUDA is initialized).

    Under MPS that count follows the client's SM limit, whether the client or
    the control daemon sets it, so such a grid fits the client; but other
    clients' blocks share those SMs. A MIG instance reports its own SMs and is
    not shared: allowed. (Green contexts refuse the whole backend at the config
    stage: `unsupported_deployment`.)"""
    mps = _mps_client()
    if isinstance(mps, str):
        return [f"an MPS state that cannot be read ({mps})"]
    if mps:
        return ["an MPS client (other clients' blocks share its SMs)"]
    return []


def residency_reasons(selected: "dict[str, type[Stage] | type[Body]]") -> list[str]:
    """`selected`: each selected stage and body class by its policy name. The
    ones whose kernels need every CTA resident are refused where the SMs may be
    shared or fewer than the device shows."""
    needing = [name for name, cls in selected.items() if cls.needs_all_sms]
    if not needing:
        return []
    return [
        f"{', '.join(needing)}: {reason}; their kernels need every CTA of a "
        "grid resident at once"
        for reason in sm_sharing_reasons()
    ]


def unsupported_model(backbone) -> list[str]:
    """Every reason the loaded backbone cannot be served (model stage)."""
    from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock

    layers = list(backbone.layers[backbone.start_layer : backbone.end_layer])
    reasons = []
    if (backbone.start_layer, backbone.end_layer) != (0, len(LAYER_TYPES)):
        reasons.append(
            f"layers {backbone.start_layer}-{backbone.end_layer} "
            f"(expects all {len(LAYER_TYPES)} on this rank)"
        )
    types = tuple(getattr(layer, "layer_type", None) for layer in layers)
    if types != LAYER_TYPES[: len(types)]:
        reasons.append("decoder layer types other than the checkpoint geometry")
    if not all(isinstance(layer.mlp, Qwen3NextSparseMoeBlock) for layer in layers):
        reasons.append("decoder layers without the sparse MoE block")
    if any(
        getattr(layer, "use_attn_reduce_scatter_for_moe", False) for layer in layers
    ):
        reasons.append("sequence-parallel MoE layers")
    if getattr(backbone, "mlp_output_is_partial", False):
        reasons.append("un-reduced (tensor-parallel) MoE outputs")
    return reasons


def layer_chain(policy: Policy, mixer: str, tokens: int) -> list[tuple[str, str]]:
    """The `(kind, choice)` stages a layer with token mixer `mixer` runs at
    `tokens` in the `layers` body: its whole-layer stage, or else (`SPLIT`)
    its mixer stage, then its MoE stage."""
    choice = policy(LAYER_KINDS[mixer], tokens)
    assert choice is not None  # stage entries always fall back
    if choice != SPLIT:
        return [(LAYER_KINDS[mixer], choice)]
    chain = []
    for kind in (mixer, "moe"):
        choice = policy(kind, tokens)
        assert choice is not None
        chain.append((kind, choice))
    return chain


def form_reasons(
    mixers: list[str], policy: Policy, stage_class: Callable[[str, str], type[Stage]]
) -> list[str]:
    """Every boundary that the `layers` body's chain, over layers with token
    mixers `mixers`, cannot hand on (`stages.boundary_reasons`), with the token
    counts at which it does so."""
    by_chain: dict[tuple[tuple[str, str], ...], list[str]] = {}
    found: dict[str, list[int]] = {}
    for tokens in policy.tokens("body", "layers"):
        chain = tuple(
            entry for mixer in mixers for entry in layer_chain(policy, mixer, tokens)
        )
        if chain not in by_chain:
            by_chain[chain] = list(
                dict.fromkeys(
                    boundary_reasons(
                        [stage_class(kind, choice) for kind, choice in chain],
                        [f"{kind}={choice}" for kind, choice in chain],
                    )
                )
            )
        for reason in by_chain[chain]:
            found.setdefault(reason, []).append(tokens)
    return [
        f"{reason} (at {_ranges(widths)} tokens)" for reason, widths in found.items()
    ]


def model_reasons(
    backbone, policy: Policy
) -> "tuple[list[str], dict[str, type[Stage] | type[Body]]]":
    """Every reason the policy's bodies and stages cannot serve the loaded
    backbone, and those classes by policy name (for `residency_reasons`)."""
    reasons = unsupported_model(backbone)
    bodies = {name: _resolve(BODIES[name]) for name in policy.choices("body")}
    selected: dict[str, type[Stage] | type[Body]] = {
        f"body={name}": cls for name, cls in bodies.items()
    }
    if "layers" in bodies:
        layers = backbone.layers[backbone.start_layer : backbone.end_layer]
        for layer in layers:
            mixer = SpecializedDecode._layer_kind(layer)
            for kind in (mixer, "moe", LAYER_KINDS[mixer]):
                for choice in sorted(policy.choices(kind) - {SPLIT}):
                    cls = SpecializedDecode.stage_class(kind, choice)
                    selected[f"{kind}={choice}"] = cls
                    reasons += [
                        f"{kind}={choice}: {reason}"
                        for reason in cls.unsupported(layer)
                    ]
        reasons += form_reasons(
            [SpecializedDecode._layer_kind(layer) for layer in layers],
            policy,
            SpecializedDecode.stage_class,
        )
    return reasons, selected


class Body:
    """How `run()` walks a planned step. Built once the weights load, for the
    token counts the policy gives it; returns the normalized hidden states, plus
    the aux hidden states when a drafter collects them (DFlash, EAGLE-3)."""

    #: As `Stage.needs_all_sms`, for kernels the body launches itself.
    needs_all_sms: bool = True

    def __init__(self, decode: "SpecializedDecode", tokens: tuple[int, ...]):
        self.decode = decode
        self.tokens = tokens

    def prepare_kv(self) -> list[str]:
        return []

    def warmup(self) -> None:
        """Compile this body's own kernels before any capture (`Stage.warmup`)."""

    def stages_at(self, tokens: int) -> list[Stage]:
        """The stages a step of `tokens` rows runs, in order: none for a body
        that runs no per-layer stages."""
        return []

    def stage_lines(self, planned: list[tuple[int, int]]) -> list[str]:
        """One line per stage implementation that the captured `(requests,
        q)` graphs of `planned` run: which of them, on how many layers."""
        return []

    def __call__(
        self, step: Step, x: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        raise NotImplementedError


class StockBody(Body):
    """`Qwen3_5Model.forward` for one rank holding every layer (TP1, no SP):
    the stock decoder layers, captured into the FULL decode graph."""

    needs_all_sms = False

    def __call__(self, step, x):
        backbone = self.decode.backbone
        residual = None
        aux = backbone._maybe_add_hidden_state([], 0, x, residual)
        for index, layer in enumerate(self.decode.layers):
            x, residual = layer(
                positions=step.positions, hidden_states=x, residual=residual
            )
            backbone._maybe_add_hidden_state(aux, index + 1, x, residual)
        x, _ = backbone.norm(x, residual)
        return (x, aux) if aux else x


class LayersBody(Body):
    """Every decoder layer as its whole-layer stage, or else as its mixer stage
    then its MoE stage, each the implementation the policy picks at the step's
    token count."""

    needs_all_sms = False  # its stages declare their own

    def __init__(self, decode, tokens):
        super().__init__(decode, tokens)
        policy = decode.policy
        # [layer] -> {kind: {choice: Stage}}, and its token mixer
        self.stages: list[dict[str, dict[str, Any]]] = []
        self.mixers: list[str] = []
        for layer in decode.layers:
            mixer = "gdn" if layer.layer_type == "linear_attention" else "attention"
            whole = LAYER_KINDS[mixer]
            built: dict[str, dict[str, Any]] = {
                whole: {
                    choice: decode.stage_class(whole, choice)(
                        decode, layer, policy.tokens(whole, choice)
                    )
                    for choice in sorted(policy.choices(whole) - {SPLIT})
                }
            }
            # The split stages skip the token counts a whole-layer stage serves.
            taken = {t for c in built[whole] for t in policy.tokens(whole, c)}
            for kind in (mixer, "moe"):
                built[kind] = {
                    choice: decode.stage_class(kind, choice)(
                        decode,
                        layer,
                        tuple(t for t in policy.tokens(kind, choice) if t not in taken),
                    )
                    for choice in sorted(policy.choices(kind))
                }
            self.stages.append(built)
            self.mixers.append(mixer)
        # The bound boundaries of each token count where two stages hand each
        # other the residual sum (`stages.Boundary`); bound at warmup.
        self.bounds: dict[int, list[Boundary]] = {}

    def all_stages(self):
        for built in self.stages:
            for by_choice in built.values():
                yield from by_choice.values()

    def prepare_kv(self):
        return [
            f"{kind}={choice}: {reason}"
            for built in self.stages
            for kind, by_choice in built.items()
            for choice, stage in by_choice.items()
            for reason in stage.prepare_kv()
        ]

    def warmup(self):
        self._bind_boundaries()
        for stage in self.all_stages():
            stage.warmup()

    def _bind_boundaries(self) -> None:
        """Give each stage its boundaries at every token count where one of
        them carries the residual sum, before any warmup. The sums go through
        two fp32 buffers of the decode, boundary `k` through buffer `k % 2`,
        so no stage reads and writes the same one; a boundary that ends a
        layer whose output the drafter collects also gets a bf16 tap buffer.
        Each is sized to the widest such token count and shared by all of
        them (one graph replays at a time)."""
        plans: dict[int, tuple[list[tuple[int, Stage]], list[str]]] = {}
        for tokens in self.tokens:
            chain = self._chain(tokens)
            # From the classes, as the startup check (`form_reasons`) read them.
            forms = boundary_forms([type(stage) for _, stage in chain])
            if SUM in forms:
                plans[tokens] = (chain, forms)
        if not plans:
            return
        backbone = self.decode.backbone
        shared = self.decode.shared
        weight = backbone.embed_tokens.weight
        rows, hidden = max(plans), weight.shape[-1]
        sums = shared.get(
            ("boundary sums", rows),
            lambda: torch.empty(
                (2, rows, hidden), dtype=torch.float32, device=weight.device
            ),
        )

        def tap(layer_index: int) -> torch.Tensor:
            return shared.get(
                ("boundary tap", rows, layer_index),
                lambda: torch.empty(
                    (rows, hidden), dtype=weight.dtype, device=weight.device
                ),
            )

        groups: dict[tuple[int, int, int], list[int]] = {}
        for tokens, (chain, forms) in sorted(plans.items()):
            bounds = []
            for k, form in enumerate(forms):
                if form == PAIR:
                    bounds.append(Boundary(PAIR))
                    continue
                # A sum boundary sits between two stages: 0 < k < len(chain).
                index = chain[k - 1][0]
                collected = chain[k][0] != index and _collects(backbone, index + 1)
                bounds.append(
                    Boundary(
                        SUM,
                        sums[k % 2, :tokens],
                        tap(index + 1)[:tokens] if collected else None,
                    )
                )
            for k, (_, stage) in enumerate(chain):
                if SUM in (forms[k], forms[k + 1]):
                    stage.bind_boundaries(tokens, bounds[k], bounds[k + 1])
            self.bounds[tokens] = bounds
            counts = (
                forms.count(SUM),
                len(forms),
                sum(b.tap is not None for b in bounds),
            )
            groups.setdefault(counts, []).append(tokens)
        for (sums_n, total, taps), widths in sorted(groups.items()):
            logger.info(
                "Qwen3.5 specialized decode: at %s tokens, %d of %d boundaries "
                "carry the residual sum (%d with a drafter tap)",
                _ranges(widths),
                sums_n,
                total,
                taps,
            )

    def _chain(self, tokens: int) -> list[tuple[int, Stage]]:
        """`stages_at(tokens)`, each with its layer's index."""
        policy = self.decode.policy
        return [
            (index, built[kind][choice])
            for index, (built, mixer) in enumerate(zip(self.stages, self.mixers))
            for kind, choice in layer_chain(policy, mixer, tokens)
        ]

    def stages_at(self, tokens):
        return [stage for _, stage in self._chain(tokens)]

    def __call__(self, step, x):
        backbone = self.decode.backbone
        chain = self._chain(step.tokens)
        bounds = self.bounds.get(step.tokens)
        aux = backbone._maybe_add_hidden_state([], 0, x, None)

        def layer_done(k, x, residual):
            index = chain[k][0]
            if k + 1 == len(chain) or chain[k + 1][0] != index:
                if bounds is not None and bounds[k + 1].form == SUM:
                    # The stage stored the capture with the sum.
                    tap = bounds[k + 1].tap
                    if tap is not None:
                        aux.append(tap)
                else:
                    backbone._maybe_add_hidden_state(aux, index + 1, x, residual)

        stages = [stage for _, stage in chain]
        x, residual = run_stages(stages, x, None, step, layer_done, bounds)
        x, _ = backbone.norm(x, residual)
        return (x, aux) if aux else x

    def stage_lines(self, planned):
        names = {
            id(stage): (kind, choice)
            for built in self.stages
            for kind, by_choice in built.items()
            for choice, stage in by_choice.items()
        }
        runs: dict[tuple[str, str, str], dict[int, set[int]]] = {}
        layers: dict[tuple[str, str, str], set[int]] = {}
        for requests, q in planned:
            for index, stage in self._chain(requests * q):
                key = (*names[id(stage)], type(stage).__name__)
                runs.setdefault(key, {}).setdefault(q, set()).add(requests)
                layers.setdefault(key, set()).add(index)
        lines = []
        for key, by_q in sorted(runs.items()):
            kind, choice, name = key
            graphs = "; ".join(
                f"{_ranges(r)} at q={q} ({_ranges(n * q for n in r)} tokens)"
                for q, r in sorted(by_q.items())
            )
            count = len(layers[key])
            lines.append(
                f"stage {kind}={choice} ({name}) on {count} "
                f"layer{'' if count == 1 else 's'} runs in the captured graphs "
                f"of requests {graphs}"
            )
        return lines


def _collects(backbone, layer_index: int) -> bool:
    """Whether the drafter collects the hidden states entering `layer_index`
    (`_maybe_add_hidden_state`'s condition)."""
    return layer_index >= getattr(
        backbone, "_aux_first_local_layer", 0
    ) and layer_index in getattr(backbone, "aux_hidden_state_layers", ())


def check_model(
    backbone, config: DecodeConfig, drafters: list[Any], model: Any
) -> None:
    """The weights stage for a target, its MTP drafters and the fused head,
    before any executor is built: refuses once with every reason the policy's
    bodies and stages cannot serve the loaded target or drafter layers, or
    cannot keep every CTA of their grids resident, and every reason the fused
    head cannot serve the loaded lm_head (`model`: the model the runner
    loaded, whose language model holds it)."""
    from ..hopper.head.checks import unsupported_model as head_unsupported
    from .draft import drafter_reasons

    policy = Policy(dict(config.policy))
    reasons, selected = model_reasons(backbone, policy)
    for drafter in drafters:
        found, classes = drafter_reasons(drafter, policy, SpecializedDecode.stage_class)
        reasons += found
        selected |= classes
    reasons += [
        f"head: {reason}" for reason in head_unsupported(model, policy.choices("head"))
    ]
    reasons += residency_reasons(selected)
    if reasons:
        raise ValueError(
            "The Qwen3.5 specialized decode cannot serve this model "
            "(checked once the weights are loaded):\n  - "
            + "\n  - ".join(dict.fromkeys(reasons))
            + measured_note(config.measured)
        )


def bind_kv(target: "SpecializedDecode", drafts: list[Any]) -> None:
    """The cache stage for a target and its drafters: binds every cache, then
    refuses once with every reason any of them cannot serve this deployment
    (a cache layout, a token count a kernel cannot launch at), then compiles
    them all. Nothing is compiled before every check has passed, and all of
    it runs before any graph capture."""
    reasons = target.prepare_kv()
    for draft in drafts:
        reasons += draft.prepare_kv()
    if reasons:
        raise ValueError(
            "The Qwen3.5 specialized decode cannot serve this deployment "
            "(checked once the caches are bound):\n  - "
            + "\n  - ".join(dict.fromkeys(reasons))
            + measured_note(target.config.measured)
        )
    target.warmup()
    for draft in drafts:
        draft.warmup()


class SpecializedDecode:
    """Built by the model state once the weights load and `check_model` has
    passed. Reads the backbone and calls its modules; never modifies it."""

    def __init__(self, backbone, config: DecodeConfig):
        self.backbone = backbone
        self.config = config
        self.q = config.q
        self.policy = Policy(dict(config.policy))
        self.layers = list(backbone.layers[backbone.start_layer : backbone.end_layer])
        # A backstop: `check_model` has refused these, with the drafters'.
        reasons, selected = model_reasons(backbone, self.policy)
        reasons += residency_reasons(selected)
        if reasons:
            raise ValueError(
                "The Qwen3.5 specialized decode cannot serve this model:\n  - "
                + "\n  - ".join(dict.fromkeys(reasons))
                + measured_note(config.measured)
            )
        # State the stages of this decode share (`stages.Shared`).
        self.shared = Shared()
        self.bodies: dict[str, Body] = {
            name: _resolve(BODIES[name])(self, self.policy.tokens("body", name))
            for name in self.policy.choices("body")
        }
        self.kv_bound = False
        # The drafters' executors built on this one (`draft.DraftDecode`).
        self.drafts: list[Any] = []
        # Coverage, for logs and tests: the body of each captured
        # (requests, q) graph this decode planned, and why it left other
        # captures (by token count) to the stock forward.
        self.planned: dict[tuple[int, int], str] = {}
        self.skipped: dict[int, str] = {}
        logger.info(
            "Qwen3.5 specialized decode built: q=%d, bodies %s",
            self.q,
            {name: _ranges(body.tokens) for name, body in self.bodies.items()},
        )
        if config.measured:
            logger.info(
                "Qwen3.5 specialized decode: no policy given, so the stages are "
                "the measured defaults for %s: %s",
                config.measured,
                dict(config.policy),
            )

    @staticmethod
    def _layer_kind(layer) -> str:
        return "gdn" if layer.layer_type == "linear_attention" else "attention"

    @staticmethod
    def stage_class(kind: str, choice: str) -> type[Stage]:
        return _resolve(STAGES[kind][choice])

    def prepare_kv(self) -> list[str]:
        """Bind the caches the runner allocated (cache stage). Returns every
        reason this decode cannot serve them or a token count its kernels
        cannot launch at; `bind_kv` raises once with the drafters' too."""
        reasons = self._check_caches()
        for body in self.bodies.values():
            reasons += body.prepare_kv()
        return reasons

    def warmup(self) -> None:
        """Compile every body's kernels, before any capture, then reset what
        their eager launches advanced in the shared state."""
        for body in self.bodies.values():
            body.warmup()
        self.shared.reset()
        self.kv_bound = True

    def stages_at(self, step: Step) -> list[Stage]:
        """The stages a planned step runs, in order (at capture: a stage may
        read which of them share its state, e.g. which launches last in the
        step)."""
        return self.bodies[step.body].stages_at(step.tokens)

    def _check_caches(self) -> list[str]:
        reasons = []
        for layer in self.layers:
            if layer.layer_type != "linear_attention":
                continue
            cache = layer.linear_attn.kv_cache
            if not isinstance(cache, (tuple, list)) or len(cache) != 6:
                reasons.append(
                    "GDN caches other than ReplaySSM's (conv, ssm, d, k, g, trackers)"
                )
            elif cache[1].dtype != torch.float16:
                reasons.append(
                    f"a GDN recurrent state of {cache[1].dtype} (expects fp16)"
                )
        return reasons

    def _skip(self, tokens: int, reason: str) -> None:
        if tokens not in self.skipped:
            self.skipped[tokens] = reason
            logger.debug(
                "Qwen3.5 specialized decode skips a %d-token capture: %s",
                tokens,
                reason,
            )

    def plan(self, positions: torch.Tensor, intermediate_tensors) -> Step | None:
        """This step's plan, or None to run the stock forward.

        Steps that run the stock forward:
        - steps outside a CUDA graph capture (profiling, warmup, eager steps);
        - PIECEWISE captures (keyed by token count alone, so mixed steps replay
          them too);
        - pipeline-parallel stage inputs;
        - captures before the KV cache is bound (memory profiling);
        - steps with prompt rows, and verify steps whose requests do not all
          verify q tokens;
        - token counts the policy gives no body.
        """
        tokens = positions.shape[-1]  # M-RoPE positions are [3, tokens]
        if intermediate_tensors is not None:
            return None
        if not torch.cuda.is_current_stream_capturing():
            return None
        if not is_forward_context_available():
            return None
        context = get_forward_context()
        if context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
            return None
        metadata = context.attn_metadata
        if not isinstance(metadata, dict):
            self._skip(tokens, "micro-batched attention metadata")
            return None
        if not self.kv_bound:
            self._skip(tokens, "KV cache not bound yet")
            return None
        shape = classify(metadata, tokens, self.q)
        if isinstance(shape, str):
            self._skip(tokens, shape)
            return None
        requests, q = shape
        body = self.policy("body", tokens)
        if body is None:
            self._skip(tokens, "no body at this token count (policy)")
            return None
        self.planned[(requests, q)] = body
        self.skipped.pop(tokens, None)
        return Step(
            tokens,
            requests,
            q,
            body,
            positions,
            metadata,
            context.slot_mapping,
        )

    def run(self, step: Step, input_ids, inputs_embeds):
        """Normalized hidden states (and aux hidden states) of a planned step."""
        x = inputs_embeds
        if x is None:
            x = self.backbone.embed_input_ids(input_ids)
        return self.bodies[step.body](step, x)

    def stage_coverage(self) -> list[str]:
        """Per stage implementation, the captured graphs that run it."""
        lines = []
        for name, body in self.bodies.items():
            planned = [key for key, b in sorted(self.planned.items()) if b == name]
            lines += body.stage_lines(planned)
        return lines

    def coverage(self) -> str:
        """One line on which captured widths run which body."""
        by_body: dict[str, list[int]] = {}
        for (requests, q), body in sorted(self.planned.items()):
            by_body.setdefault(f"{body} q={q}", []).append(requests)
        skipped: dict[str, list[int]] = {}
        for tokens, reason in sorted(self.skipped.items()):
            skipped.setdefault(reason, []).append(tokens)
        planned = ", ".join(f"{b}: {_ranges(t)}" for b, t in by_body.items())
        left = ", ".join(f"{_ranges(t)}: {r}" for r, t in skipped.items())
        return (
            f"planned requests {{{planned}}}; "
            f"captures left to the stock forward {{{left}}}"
        )


def _ranges(values) -> str:
    """[1, 2, 3, 8] -> "1-3,8"."""
    runs: list[list[int]] = []
    for value in sorted(values):
        if runs and value == runs[-1][1] + 1:
            runs[-1][1] = value
        else:
            runs.append([value, value])
    return ",".join(str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in runs)
