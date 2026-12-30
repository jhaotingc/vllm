# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Why the fused head cannot serve a deployment, by what each reason needs.

The specialized decode gathers these with its own refusals, so a deployment
that fails several checks is refused once, naming every reason:
`unsupported_config` in the config pass (nothing loaded yet) and
`unsupported_model` in the weights pass. `runner.install_fused_head` checks
both again, with the sampler's own. This module imports no kernels, so the
config pass stays cheap.

`choices` is the policy's `head` entries (`fused`, `lossless`, `planes`,
`split`, `stock`); when every one is `stock`, the head is not used and
nothing is refused.
"""

from collections.abc import Iterable

import torch

import vllm.envs as envs

from . import encode as head_encode


def language_model(model):
    """The causal LM (lm_head, logits processor) of a possibly multimodal model."""
    if hasattr(model, "get_language_model"):
        return model.get_language_model()
    return getattr(model, "language_model", model)


def requested(choices: Iterable[str]) -> bool:
    """Whether the policy runs the head at any row count."""
    return any(c != "stock" for c in choices)


def unsupported_config(vllm_config, choices: Iterable[str]) -> list[str]:
    """Every reason the fused head cannot serve this deployment that its
    configuration shows. TP or PP above 1 is the specialized decode's own
    refusal, so it is not repeated here."""
    if not requested(choices):
        return []
    reasons = []
    par = vllm_config.parallel_config
    if getattr(par, "enable_batch_sharded_sampling", False):
        reasons.append("batch-sharded sampling")
    if getattr(vllm_config, "watermark_config", None) is not None:
        reasons.append("watermarking")
    mc = vllm_config.model_config
    if (
        getattr(mc, "enable_trace_replay", False)
        or getattr(mc, "return_sampling_mask", False)
        or getattr(mc, "use_fp64_gumbel", False)
    ):
        reasons.append("trace replay, sampling masks or fp64 Gumbel noise")
    if mc.masked_token_ids:
        reasons.append("masked token ids")
    if envs.VLLM_COMPUTE_NANS_IN_LOGITS:  # what `Sampler.compute_nans` reads
        reasons.append("NaN counting")
    spec = vllm_config.speculative_config
    if spec is None:
        reasons.append("no speculative decoding (the head serves verify steps)")
    else:
        method = getattr(spec, "draft_sample_method", "greedy")
        if method not in ("greedy", "probabilistic"):
            reasons.append(f"draft sample method {method}")
        if getattr(spec, "rejection_sample_method", None) not in (None, "standard"):
            reasons.append(f"rejection sampling method {spec.rejection_sample_method}")
        if getattr(spec, "enable_adaptive_verification", False) or getattr(
            spec, "draft_early_exit", False
        ):
            reasons.append("adaptive verification or draft early exit")
        if getattr(spec, "draft_temperature_scale", None) not in (None, 1.0):
            reasons.append("a draft temperature scale")
    return reasons


def unsupported_model(model, choices: Iterable[str]) -> list[str]:
    """Every reason the fused head cannot serve the loaded model: its lm_head
    and logits processor, the lossless encoding's limits when the policy
    picks `lossless`, and SMs that other clients may share when it picks
    `planes` (its edge waits for every CTA of its grid). Here, not in
    `unsupported_config`: the SM check reads the device through the driver,
    which is initialized by the weights pass."""
    choices = set(choices)
    if not requested(choices):
        return []
    reasons = []
    lm = language_model(model)
    head = getattr(lm, "lm_head", None)
    weight = getattr(head, "weight", None)
    if weight is None or weight.dtype != torch.bfloat16 or weight.dim() != 2:
        reasons.append("the lm_head is not an unquantized bf16 matrix")
    elif "lossless" in choices:
        vocab = int(getattr(head, "org_vocab_size", weight.shape[0]))
        reason = head_encode.unsupported_reason(weight[:vocab])
        if reason:
            reasons.append(f"no lossless lm_head: {reason}")
    lp = getattr(lm, "logits_processor", None)
    if lp is None or lp.scale != 1.0 or lp.soft_cap is not None:
        reasons.append("logits are scaled or soft-capped")
    if "planes" in choices:
        from ...runtime.decode import sm_sharing_reasons

        reasons += [
            f"planes: {reason}; its edge needs all its CTAs resident at once"
            for reason in sm_sharing_reasons()
        ]
    return reasons
