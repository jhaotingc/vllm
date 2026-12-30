# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode of the MTP drafter (`Qwen3_5MultiTokenPredictor`).

The speculator runs the drafter in FULL CUDA graphs of two kinds per verify
step: the draft prefill over the target's verify batch (requests x q tokens,
the target's attention metadata) and the draft decodes (one token per request,
once per further draft token). `plan()` runs while each is captured, as the
target's does, and the policy's `mtp` entry picks the token counts it
serves; every other drafter forward (eager, PIECEWISE, prefill and mixed steps)
runs the stock module. The drafter's decoder layer runs as the target's
per-layer stages (`attention`, `moe`), chosen by the step's token count.
Embedding, the pre-fc norms, `fc` and the final norm are the stock modules';
the draft logits and sampling stay with the speculator.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.kernels.triton.fused_pre_fc_norms import fused_pre_fc_norms
from vllm.logger import init_logger

from .metadata import classify_draft
from .stages import PAIR, Shared, Stage, run_stages

if TYPE_CHECKING:
    from .decode import SpecializedDecode, Step

logger = init_logger(__name__)

KINDS = ("attention", "moe")


def unsupported_draft(predictor) -> list[str]:
    """Every reason the loaded drafter cannot be served."""
    from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock

    layers = list(predictor.layers)
    if len(layers) != 1:
        return [f"MTP with {len(layers)} layers (expects 1)"]
    (layer,) = layers
    reasons = []
    if getattr(layer, "layer_type", None) != "full_attention":
        reasons.append("an MTP layer other than gated full attention")
    if not isinstance(layer.mlp, Qwen3NextSparseMoeBlock):
        reasons.append("an MTP layer without the sparse MoE block")
    if getattr(layer, "use_attn_reduce_scatter_for_moe", False):
        reasons.append("a sequence-parallel MTP layer")
    if getattr(layer, "mlp_output_is_partial", False):
        reasons.append("an un-reduced (tensor-parallel) MTP MoE output")
    if getattr(layer, "layer_scale", False):
        reasons.append("an MTP layer with layer_scale")
    return reasons


def drafter_reasons(
    predictor, policy, stage_class: Callable[[str, str], Any]
) -> tuple[list[str], dict[str, Any]]:
    """Every reason the policy's stages cannot serve the loaded drafter, and
    those classes by policy name (for `decode.residency_reasons`). The stages'
    own checks read the drafter layer, so they run only on a drafter
    `unsupported_draft` accepts. The drafter hands its stages the pair at every
    boundary (`run_stages` without bounds), so each must read and write it."""
    tokens = policy.tables["mtp"]
    if not tokens:
        return [], {}
    reasons = unsupported_draft(predictor)
    layer_ok = not reasons
    selected: dict[str, Any] = {}
    for kind in KINDS:
        for choice in {policy(kind, m) or "stock" for m in tokens}:
            cls = stage_class(kind, choice)
            selected[f"drafter {kind}={choice}"] = cls
            missing = [
                verb
                for verb, forms in (("read", cls.in_forms), ("write", cls.out_forms))
                if PAIR not in forms
            ]
            if missing:
                reasons.append(
                    f"drafter {kind}={choice}: the drafter's boundaries are the "
                    f"{PAIR}, which this stage does not {' or '.join(missing)}"
                )
            if layer_ok:
                reasons += [
                    f"drafter {kind}={choice}: {reason}"
                    for reason in cls.unsupported(predictor.layers[0])
                ]
    return reasons, selected


class DraftDecode:
    """Built by the target's model state, on the target's `SpecializedDecode`
    (whose `q` and policy it shares), once `decode.check_model` has passed;
    reads the drafter and calls its modules, never modifies them."""

    def __init__(self, target: "SpecializedDecode", predictor: Any):
        self.target = target
        self.predictor = predictor
        self.q = target.q
        self.policy = target.policy
        # The drafter token counts the policy plans.
        self.tokens = tuple(sorted(self.policy.tables["mtp"]))
        self.layer = predictor.layers[0] if len(predictor.layers) else None
        self.shared = Shared()
        self.stages: dict[str, dict[str, Any]] = {}
        # A backstop: `decode.check_model` has refused these, with the target's.
        reasons, selected = drafter_reasons(predictor, self.policy, target.stage_class)
        if selected:
            from .decode import residency_reasons

            reasons += residency_reasons(selected)
        if reasons:
            raise ValueError(
                "The Qwen3.5 specialized decode cannot serve this MTP drafter:\n"
                "  - " + "\n  - ".join(dict.fromkeys(reasons))
            )
        if self.tokens:
            # Stages get this executor as their `decode` (they read `q`).
            self.stages = {
                kind: {
                    choice: target.stage_class(kind, choice)(
                        self, self.layer, self._tokens(kind, choice)
                    )
                    for choice in self._choices(kind)
                }
                for kind in KINDS
            }
            # check_model refused every drafter without exactly one layer.
            assert self.layer is not None
            self.layer_name = self.layer.self_attn.attn.layer_name
        self.kv_bound = False
        self.planned: dict[tuple[int, int], str] = {}
        self.skipped: dict[int, str] = {}
        self._logged = False
        target.drafts.append(self)

    def _choices(self, kind: str) -> set[str]:
        return {self.policy(kind, m) or "stock" for m in self.tokens}

    def _tokens(self, kind: str, choice: str) -> tuple[int, ...]:
        return tuple(m for m in self.tokens if self.policy(kind, m) == choice)

    def all_stages(self):
        for by_choice in self.stages.values():
            yield from by_choice.values()

    def prepare_kv(self) -> list[str]:
        """Bind the drafter layer's caches (after the target's `prepare_kv`).
        Returns every reason its stages cannot serve them; `decode.bind_kv`
        raises once with the target's reasons too."""
        return [
            f"drafter {kind}={choice}: {reason}"
            for kind, by_choice in self.stages.items()
            for choice, stage in by_choice.items()
            for reason in stage.prepare_kv()
        ]

    def warmup(self) -> None:
        """Compile the drafter's stages, before any capture."""
        for stage in self.all_stages():
            stage.warmup()
        self.shared.reset()
        self.kv_bound = True

    def stages_at(self, step: "Step") -> list[Stage]:
        """The drafter layer's stages a planned step runs, in order."""
        return [
            by_choice[self.policy(kind, step.tokens) or "stock"]
            for kind, by_choice in self.stages.items()
        ]

    def _skip(self, tokens: int, reason: str) -> None:
        if tokens not in self.skipped:
            self.skipped[tokens] = reason
            logger.debug(
                "Qwen3.5 specialized decode skips a %d-token drafter capture: %s",
                tokens,
                reason,
            )

    def plan(self, positions: torch.Tensor) -> "Step | None":
        """This drafter step's plan, or None to run the stock drafter: as the
        target's `plan`, for the drafter's FULL graphs."""
        from .decode import Step

        if not self.tokens:
            return None
        tokens = positions.shape[-1]
        if not torch.cuda.is_current_stream_capturing():
            if self.planned and not self._logged:
                # The first drafter forward after the captures.
                self._logged = True
                logger.info(
                    "Qwen3.5 specialized decode, MTP drafter: %s", self.coverage()
                )
            return None
        if not is_forward_context_available():
            return None
        context = get_forward_context()
        if context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
            return None
        if not self.kv_bound:
            self._skip(tokens, "KV cache not bound yet")
            return None
        metadata = context.attn_metadata
        if not isinstance(metadata, dict):
            self._skip(tokens, "micro-batched attention metadata")
            return None
        shape = classify_draft(metadata, self.layer_name, tokens, self.q)
        if isinstance(shape, str):
            self._skip(tokens, shape)
            return None
        if tokens not in self.policy.tables["mtp"]:
            self._skip(tokens, "no drafter entry at this token count (policy)")
            return None
        requests, q = shape
        self.planned[(requests, q)] = "layers"
        self.skipped.pop(tokens, None)
        return Step(
            tokens,
            requests,
            q,
            "layers",
            positions,
            metadata,
            context.slot_mapping,
        )

    def run(
        self,
        step: "Step",
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        """The drafter's normalized hidden states for a planned step, as
        `Qwen3_5MultiTokenPredictor.forward` computes them."""
        p = self.predictor
        if inputs_embeds is None:
            inputs_embeds = p.embed_input_ids(input_ids)
        x = fused_pre_fc_norms(
            inputs_embeds,
            hidden_states,
            p.pre_fc_norm_embedding.weight,
            p.pre_fc_norm_hidden.weight,
            p.pre_fc_norm_embedding.variance_epsilon,
        )
        x = p.fc(x)
        x, residual = run_stages(self.stages_at(step), x, None, step)
        x, _ = p.norm(x, residual)
        return x

    def coverage(self) -> str:
        from .decode import _ranges

        by_q: dict[int, list[int]] = {}
        for requests, q in sorted(self.planned):
            by_q.setdefault(q, []).append(requests)
        skipped: dict[str, list[int]] = {}
        for tokens, reason in sorted(self.skipped.items()):
            skipped.setdefault(reason, []).append(tokens)
        planned = ", ".join(f"q={q}: {_ranges(r)}" for q, r in sorted(by_q.items()))
        left = ", ".join(f"{_ranges(t)}: {r}" for r, t in skipped.items())
        return (
            f"planned requests {{{planned}}}; "
            f"captures left to the stock drafter {{{left}}}"
        )
