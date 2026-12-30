# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MoE block as one persistent kernel per layer (`mk1.py`).

`MkMoe` runs, in one launch, what the stock MoE stage chains: the
post-attention residual add and Gemma RMSNorm, the router and its top-8, the
activation's block-FP8 quantization, the routed and shared experts' gate/up and
down projections, and their weighted sum. It serves 8-token steps (one DFlash
request with 7 draft tokens, or two MTP requests of 4), with fp32 activation
scales; any other token count or deployment is refused at startup, with every
reason named.

The kernel's CTAs hand each other the experts' intermediate rows through a
buffer of sentinel-filled words with two halves; consecutive launches use
alternate halves, each re-filling the other. Layer `i` uses half `i % 2`, so
the target's 40 MoE layers alternate within a step and from one step to the
next; `reset()` re-fills both halves after the eager warmup.
"""

from typing import Any, NamedTuple

import torch

from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

from ...runtime.draft import DraftDecode
from ...runtime.registry import LAYER_KINDS, SPLIT
from ...runtime.stages import Stage
from . import mk1 as mk

# Shared memory the driver reserves per CTA on SM90.
_RESERVED_SMEM_PER_CTA = 1024

HIDDEN, EXPERTS, TOP_K, INTER, GROUP = (
    mk.HIDDEN,
    mk.EXPERTS,
    mk.TOP_K,
    mk.INTER,
    mk.GROUP,
)


class _Block(NamedTuple):
    """Views of one layer's MoE parameters, in the form `mk1.MoEMk1` reads."""

    router_w: torch.Tensor
    # The shared expert's gate, gate/up weight and scales, down weight and scales.
    keep: tuple[torch.Tensor, ...]
    w13: torch.Tensor
    w13_s: torch.Tensor
    w2: torch.Tensor
    w2_s: torch.Tensor


def _scale(module: Any) -> torch.Tensor | None:
    for name in ("weight_scale_inv", "weight_scale"):
        t = getattr(module, name, None)
        if isinstance(t, torch.Tensor):
            return t
    return None


def _experts(mlp: Any) -> Any:
    """The module that owns the routed experts' `w13_weight`."""
    runner = getattr(mlp, "experts", None)
    for m in (runner, getattr(runner, "routed_experts", None)):
        if m is not None and isinstance(getattr(m, "w13_weight", None), torch.Tensor):
            return m
    return None


def _expert_scale(ex: Any, name: str) -> torch.Tensor | None:
    for attr in (f"{name}_weight_scale_inv", f"{name}_weight_scale"):
        t = getattr(ex, attr, None)
        if isinstance(t, torch.Tensor):
            return t
    return None


def _shapes(
    mlp: Any,
) -> list[tuple[str, torch.Tensor | None, torch.dtype, tuple[int, ...]]]:
    """(name, tensor, dtype, shape) for every weight the kernel reads."""
    ex, sh = _experts(mlp), getattr(mlp, "shared_expert", None)
    gu = getattr(sh, "gate_up_proj", None)
    dn = getattr(sh, "down_proj", None)
    kb1, kb2 = HIDDEN // GROUP, INTER // GROUP
    f8, f32, bf16 = torch.float8_e4m3fn, torch.float32, torch.bfloat16
    return [
        (
            "gate",
            getattr(getattr(mlp, "gate", None), "weight", None),
            bf16,
            (EXPERTS, HIDDEN),
        ),
        (
            "shared_expert_gate",
            getattr(getattr(mlp, "shared_expert_gate", None), "weight", None),
            bf16,
            (1, HIDDEN),
        ),
        (
            "experts.w13",
            getattr(ex, "w13_weight", None),
            f8,
            (EXPERTS, 2 * INTER, HIDDEN),
        ),
        (
            "experts.w13 scales",
            _expert_scale(ex, "w13"),
            f32,
            (EXPERTS, 2 * INTER // GROUP, kb1),
        ),
        ("experts.w2", getattr(ex, "w2_weight", None), f8, (EXPERTS, HIDDEN, INTER)),
        (
            "experts.w2 scales",
            _expert_scale(ex, "w2"),
            f32,
            (EXPERTS, HIDDEN // GROUP, kb2),
        ),
        (
            "shared_expert.gate_up_proj",
            getattr(gu, "weight", None),
            f8,
            (2 * INTER, HIDDEN),
        ),
        (
            "shared_expert.gate_up_proj scales",
            _scale(gu) if gu is not None else None,
            f32,
            (2 * INTER // GROUP, kb1),
        ),
        ("shared_expert.down_proj", getattr(dn, "weight", None), f8, (HIDDEN, INTER)),
        (
            "shared_expert.down_proj scales",
            _scale(dn) if dn is not None else None,
            f32,
            (HIDDEN // GROUP, kb2),
        ),
    ]


def _block(mlp: Any) -> _Block:
    t = {name: w for name, w, _, _ in _shapes(mlp)}
    return _Block(
        t["gate"],
        (
            t["shared_expert_gate"],
            t["shared_expert.gate_up_proj"],
            t["shared_expert.gate_up_proj scales"],
            t["shared_expert.down_proj"],
            t["shared_expert.down_proj scales"],
        ),
        t["experts.w13"],
        t["experts.w13 scales"],
        t["experts.w2"],
        t["experts.w2 scales"],
    )


def _alternation_reasons(layers: Any) -> list[str]:
    """Layer i launches on half i % 2 of the row buffer and re-arms the other
    half, so every launch must follow one on the other half, within a step and
    from one step to the next: the decoder layers 0 to N - 1 in order, every
    one running this stage (`unsupported` refuses a layer it cannot run), with
    N even."""
    if layers is None:
        return []
    for k, layer in enumerate(layers):
        if layer.layer_idx != k:
            return [
                (
                    f"decoder layer {k} has layer_idx {layer.layer_idx}: the "
                    "MoE kernel runs layer i on half i % 2 of its row buffer, so "
                    "it needs the layers 0 to N - 1 in order"
                )
            ]
    if len(layers) % 2:
        return [
            (
                f"{len(layers)} decoder layers: the MoE kernel runs layer i on "
                "half i % 2 of its row buffer, so with an odd count the last "
                "layer and the next step's first would run on the same half"
            )
        ]
    return []


class MkMoe(Stage):
    """The MoE block, post-attention norm through the expert sum, as one
    persistent kernel per layer and step."""

    # The kernel's CTAs wait on each other's counters and rows.
    needs_all_sms = True

    @classmethod
    def unsupported(cls, layer):
        # Imported here: the model module imports the specialized decode.
        from vllm.models.qwen3_5.nvidia.model import Qwen3_5RMSNorm

        reasons = []
        mlp = getattr(layer, "mlp", None)
        if getattr(mlp, "shared_expert", None) is None:
            reasons.append("an MoE block without a separate shared expert module")
        if _experts(mlp) is None:
            reasons.append(
                "no module under the MoE block holds the routed experts' w13_weight"
            )
        for name, w, dtype, shape in _shapes(mlp):
            if w is None or w.dtype != dtype or tuple(w.shape) != shape:
                got = "missing" if w is None else f"{w.dtype} {tuple(w.shape)}"
                reasons.append(f"{name}: {got}, the MoE kernel reads {dtype} {shape}")
            elif not w.is_contiguous():
                reasons.append(
                    f"{name}: strides {w.stride()}, the MoE kernel reads it row-major"
                )
        runner = getattr(mlp, "experts", None)
        router = getattr(runner, "router", None)
        if not isinstance(router, FusedTopKRouter):
            reasons.append(
                f"router {type(router).__name__} (the MoE kernel runs softmax "
                "top-k routing without groups, bias or a custom function)"
            )
        else:
            if router.top_k != TOP_K:
                reasons.append(f"top-{router.top_k} routing (the MoE kernel: top-8)")
            if router.scoring_func != "softmax":
                reasons.append(
                    f"{router.scoring_func} scoring (the MoE kernel: softmax)"
                )
            if not router.renormalize:
                reasons.append(
                    "routing weights without renormalization (the MoE kernel "
                    "renormalizes)"
                )
        rsf = getattr(runner, "routed_scaling_factor", 1.0)
        if rsf != 1.0:
            reasons.append(f"routed_scaling_factor {rsf} (the MoE kernel applies none)")
        # The served layer's norm is the model's own Qwen3_5RMSNorm; it and
        # GemmaRMSNorm both compute x * (1 + w).
        norm = getattr(layer, "post_attention_layernorm", None)
        if not isinstance(norm, (GemmaRMSNorm, Qwen3_5RMSNorm)):
            reasons.append(
                f"post-attention norm {type(norm).__name__} (the MoE kernel runs "
                "x * (1 + w), as GemmaRMSNorm and Qwen3_5RMSNorm do)"
            )
        elif getattr(norm, "reduce_inputs", False):
            reasons.append(
                "a post-attention norm that absorbs a tensor-parallel all-reduce "
                "(reduce_inputs; the MoE kernel reduces nothing)"
            )
        if is_deep_gemm_e8m0_used():
            reasons.append(
                "DeepGEMM E8M0 scales are on; the MoE kernel computes fp32 "
                "activation scales; serve with VLLM_USE_DEEP_GEMM_E8M0=0"
            )
        return reasons

    def __init__(self, decode, layer, tokens):
        super().__init__(decode, layer, tokens)
        norm = layer.post_attention_layernorm
        dev = norm.weight.device
        self.workspace = decode.shared.get(("moe.mk", "ws"), lambda: _Workspace(dev))
        self.config = mk.Mk1Config()
        # Consecutive launches alternate halves of the intermediate rows
        # (`_alternation_reasons` refuses a layer order where they would not).
        self.par = layer.layer_idx % 2
        self.kernel = mk.MoEMk1(
            _block(layer.mlp),
            norm.weight,
            norm.variance_epsilon,
            self.workspace,
            self.config,
        )

    def prepare_kv(self):
        reasons = []
        decode = self.decode
        if isinstance(decode, DraftDecode):
            reasons.append(
                "the MTP drafter's MoE layer: the MoE kernel alternates two "
                "halves of its row buffer between consecutive launches, and "
                "the drafter's graph launches it once"
            )
        else:
            reasons += _alternation_reasons(getattr(decode, "layers", None))
        policy = getattr(decode, "policy", None)
        for tokens in self.tokens:
            # The tests cover MAX_T-token steps; the kernel itself takes 1 to
            # MAX_T tokens.
            if tokens != mk.MAX_T:
                reasons.append(
                    f"{tokens}-token steps (the MoE kernel serves {mk.MAX_T} tokens "
                    "a step)"
                )
            if policy is not None:
                for kind in LAYER_KINDS.values():
                    if policy(kind, tokens) not in (None, SPLIT):
                        reasons.append(
                            f"{kind} at {tokens} tokens: a whole-layer stage "
                            "beside the MoE kernel breaks the alternation of its "
                            "row buffer (every layer's MoE must run it)"
                        )
        dev = self.layer.post_attention_layernorm.weight.device
        p = torch.cuda.get_device_properties(dev)
        if p.multi_processor_count < mk.UNITS + 4:
            reasons.append(
                f"{p.multi_processor_count} SMs (the MoE kernel needs "
                f"{mk.UNITS + 4}, one CTA each)"
            )
        else:
            smem = mk.Sm90MoEMk1(self.config, p.multi_processor_count).smem_bytes()
            optin = getattr(p, "shared_memory_per_block_optin", None)
            if optin is not None and smem > optin:
                reasons.append(
                    f"{smem} B of shared memory per CTA > the {optin} B opt-in limit"
                )
            per_sm = getattr(p, "shared_memory_per_multiprocessor", None)
            if per_sm is not None and smem + _RESERVED_SMEM_PER_CTA > per_sm:
                reasons.append(
                    f"{smem} + {_RESERVED_SMEM_PER_CTA} B of shared memory > "
                    f"{per_sm} B per SM"
                )
            if p.max_threads_per_multi_processor < mk.THREADS:
                reasons.append(
                    f"{mk.THREADS} threads > {p.max_threads_per_multi_processor} per SM"
                )
        return list(dict.fromkeys(reasons))

    def process_weights_after_loading(self):
        # The kernel reads every weight in place but the norm's, which it holds
        # as float32 (1 + w).
        w = self.layer.post_attention_layernorm.weight
        self.kernel.gw.copy_(1.0 + w.reshape(-1).float())

    def warmup(self):
        # Compiled once for every width (the token count is a runtime argument).
        mk.compile_mk1(self.config, self.layer.post_attention_layernorm.weight.device)

    def __call__(self, x, residual, step):
        assert residual is not None, "the MoE stage follows the layer's mixer"
        out = torch.empty_like(x)
        # out <- the MoE block of x; residual <- bf16(x + residual), in place.
        self.kernel(x, residual, out, self.par)
        return out, residual


class _Workspace(mk.Mk1Workspace):
    """One per decode, shared by its layers (one launch at a time)."""

    def reset(self):
        # Both halves back to the sentinel, the counters to zero (`Shared.reset`).
        self.rearm()
