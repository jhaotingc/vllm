# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5/3.6 MoE specialized decode on Hopper: the switch and the refusal.

Opt-in only: `--additional-config '{"decode_backend": "latency_specialized"}'`
(or `--monokernel`, the same switch). Any other value, or none, keeps the stock
decode and builds nothing. A deployment the specialized decode cannot serve is
refused at startup with every failing reason; it never falls back silently.
"""

import weakref
from dataclasses import dataclass
from typing import Any

DECODE_BACKEND = "latency_specialized"
# decode_backend values that keep the stock decode.
STOCK_BACKENDS = (None, "auto", "stock")

# Tokens per request in a verify step: 1 + draft tokens. The ReplaySSM verify
# kernel takes at most 8 (vLLM #69180), and so do the specialized ones.
MAX_Q = 8


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    # Tokens per request in a decode step (1 + draft tokens; 1 without
    # speculation).
    q: int
    # The entries that replace `policy.DEFAULT`: `additional_config["policy"]`
    # when given, otherwise the setup's measured ones (`policy.MEASURED`).
    policy: tuple[tuple[str, str], ...] = ()
    # The setup whose measured entries `policy` holds, e.g. "dflash with 7
    # draft tokens"; empty for an explicit policy or a setup without any.
    # Refusals name it (`measured_note`).
    measured: str = ""


def measured_note(measured: str) -> str:
    """The line a refusal adds when no policy was given and the stages are a
    setup's measured defaults: names them, and the opt-out that keeps the
    backend on the stock body where a reason comes from one of them. Empty
    otherwise."""
    if not measured:
        return ""
    return (
        f"\nNo policy was given, so the stages are the measured defaults for "
        f"{measured} (`policy.MEASURED`). Where a reason above names one of "
        'these stages, additional_config {"policy": {}} keeps decode_backend '
        "on the stock body."
    )


# The geometry the specialized kernels are written for, from the checkpoint's
# text config (Qwen3.6-35B-A3B): hidden size, gated full attention every 4th
# layer, GDN heads and conv width, the routed and shared experts.
GEOMETRY = {
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "full_attention_interval": 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "attn_output_gate": True,
    "partial_rotary_factor": 0.25,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "hidden_act": "silu",
}


def requested(vllm_config) -> bool:
    """Whether the deployment asks for the specialized decode."""
    extra = vllm_config.additional_config
    extra = extra if isinstance(extra, dict) else {}
    backend = extra.get("decode_backend")
    if backend not in (*STOCK_BACKENDS, DECODE_BACKEND):
        raise ValueError(
            f"decode_backend={backend!r}: Qwen3.5 on NVIDIA supports "
            f"{DECODE_BACKEND!r} (opt-in) or 'auto'/'stock' (the stock decode)"
        )
    return backend == DECODE_BACKEND or bool(
        getattr(vllm_config.kernel_config, "monokernel", False)
    )


def specialized_decode_config(vllm_config) -> DecodeConfig | None:
    """The deployment's specialized decode settings, or None for the stock
    decode. Raises, naming every reason, when it is requested but unsupported."""
    if not requested(vllm_config):
        return None
    from .policy import Policy, measured_entries

    spec = vllm_config.speculative_config
    extra = vllm_config.additional_config
    measured = ""
    if isinstance(extra, dict) and "policy" in extra:
        overrides = dict(extra["policy"])
    else:
        overrides = measured_entries(
            None if spec is None else spec.method,
            0 if spec is None else spec.num_speculative_tokens,
        )
        if overrides:
            assert spec is not None  # no speculation has no measured entries
            measured = f"{spec.method} with {spec.num_speculative_tokens} draft tokens"
    reasons = unsupported_deployment(vllm_config)
    policy = None
    try:
        policy = Policy(overrides)
    except ValueError as e:
        reasons.append(f"policy overrides: {e}")
    drafter = None
    if policy is not None and spec is not None and spec.method == "dflash":
        variants = sorted(policy.choices("dflash") - {"stock"})
        if len(variants) > 1:
            reasons.append(
                "policy dflash: one drafter variant for every row count, "
                f"got {variants}"
            )
        elif variants:
            drafter = variants[0]
    if policy is not None:
        # The fused head's own needs, when the policy selects it at any row
        # count (`hopper/head/checks.py` loads no kernels).
        from ..hopper.head.checks import unsupported_config as head_unsupported

        reasons += [
            f"head: {reason}"
            for reason in head_unsupported(vllm_config, policy.choices("head"))
        ]
    if reasons:
        raise ValueError(
            "The Qwen3.5 specialized decode (decode_backend=latency_specialized) "
            "does not support this deployment:\n  - "
            + "\n  - ".join(reasons)
            + measured_note(measured)
            + "\nDrop decode_backend to run the stock decode."
        )
    if drafter is not None:
        # Before the speculator loads the draft model (model-class extension
        # point, as the Kimi K3 drafter does).
        from ..drafter import register as register_dflash_drafter

        register_dflash_drafter(drafter, measured)
    return DecodeConfig(
        q=1 + spec.num_speculative_tokens if spec is not None else 1,
        policy=tuple(sorted(overrides.items())),
        measured=measured,
    )


# The MTP drafters loaded with decode_backend=latency_specialized and not yet
# given a decode executor. The speculator loads the drafter before the model
# runner creates the target's model state, which builds theirs on the target's
# (`take_drafts`).
_drafts: list["weakref.ref[Any]"] = []


def register_draft(draft: Any) -> None:
    """Have the target model's state build `draft` (a module with
    `build_specialized_decode(target)`) a decode executor."""
    _drafts.append(weakref.ref(draft))


def take_drafts() -> list[Any]:
    """The live drafters registered since the last call, in registration order."""
    drafts = [draft for ref in _drafts if (draft := ref()) is not None]
    _drafts.clear()
    return drafts


# Gated full attention every 4th layer (3, 7, ..., 39), GDN elsewhere.
LAYER_TYPES = tuple(
    "full_attention"
    if (i + 1) % GEOMETRY["full_attention_interval"] == 0
    else "linear_attention"
    for i in range(GEOMETRY["num_hidden_layers"])
)


def _text_value(text, name: str):
    """A text-config value; RoPE settings may live under `rope_parameters`."""
    value = getattr(text, name, None)
    if value is None:
        rope = getattr(text, "rope_parameters", None)
        if isinstance(rope, dict):
            value = rope.get(name)
    return value


def unsupported_deployment(vllm_config) -> list[str]:
    """Every reason this deployment cannot run the specialized decode (config
    stage: before the weights load). Empty when it can."""
    import torch

    from vllm import envs
    from vllm.config import CompilationMode, CUDAGraphMode
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator
    from vllm.platforms import current_platform
    from vllm.utils.import_utils import has_cutedsl

    model = vllm_config.model_config
    parallel = vllm_config.parallel_config
    cache = vllm_config.cache_config
    spec = vllm_config.speculative_config
    quant = vllm_config.quant_config
    compilation = vllm_config.compilation_config
    text = model.hf_text_config
    graphs = compilation.cudagraph_mode
    offload = vllm_config.offload_config
    aux = vllm_config.aux_output_config

    geometry = [
        f"{name}={_text_value(text, name)!r} (expects {value!r})"
        for name, value in GEOMETRY.items()
        if _text_value(text, name) != value
    ]
    layer_types = tuple(getattr(text, "layer_types", None) or ())
    try:
        state_dtypes = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            model.dtype,
            cache.mamba_cache_dtype,
            cache.mamba_ssm_cache_dtype,
            cache.use_replayssm,
        )
    except ValueError:  # e.g. an 8-bit SSM state, which GDN does not have
        state_dtypes = ()
    methods = ("mtp", "dflash")
    checks = (
        # Hardware and toolchain.
        (
            not current_platform.is_cuda()
            or not current_platform.is_device_capability_family(90),
            "this GPU (requires NVIDIA SM90: H100/H200)",
        ),
        (not has_cutedsl(), "missing CuTe DSL (nvidia-cutlass-dsl)"),
        # SM partitions: the decode GEMMs size their grids, and check that
        # their clusters fit, against the whole device, which a green context
        # does not have.
        (
            envs.VLLM_USE_LOCALITY_DOMAINS,
            (
                "locality-domain green contexts (VLLM_USE_LOCALITY_DOMAINS): the "
                "kernels size their grids to the whole device"
            ),
        ),
        # Parallelism: one GPU.
        (parallel.tensor_parallel_size != 1, "tensor parallelism (TP must be 1)"),
        (parallel.pipeline_parallel_size != 1, "pipeline parallelism"),
        (parallel.data_parallel_size != 1, "data parallelism"),
        (parallel.enable_expert_parallel, "expert parallelism"),
        (parallel.enable_eplb, "EPLB"),
        (parallel.use_sequence_parallel_moe, "sequence-parallel MoE"),
        (parallel.use_ubatching, "DBO (micro-batching)"),
        (parallel.decode_context_parallel_size != 1, "decode context parallelism"),
        (parallel.prefill_context_parallel_size != 1, "prefill context parallelism"),
        # The checkpoint.
        (model.dtype != torch.bfloat16, "activation dtypes other than BF16"),
        (
            model.quantization != "fp8"
            or quant is None
            or not getattr(quant, "is_checkpoint_fp8_serialized", False)
            or getattr(quant, "weight_block_size", None) != [128, 128]
            or getattr(quant, "activation_scheme", None) != "dynamic",
            (
                "checkpoints other than native block-FP8 (128x128) with dynamic "
                "activation quantization"
            ),
        ),
        (
            getattr(quant, "online_quantization_config", None) is not None,
            "online quantization (--quantization-config)",
        ),
        (bool(geometry), "this model geometry: " + ", ".join(geometry)),
        (
            not geometry and layer_types != LAYER_TYPES,
            "layer types other than gated full attention every 4th layer",
        ),
        (bool(getattr(text, "layer_scale", False)), "layer_scale"),
        # Caches and recurrent state.
        (
            cache.cache_dtype not in ("fp8", "fp8_e4m3"),
            f"KV cache dtype {cache.cache_dtype!r} (requires fp8)",
        ),
        (
            bool(
                getattr(cache, "kv_cache_dtype_skip_layers", None)
                or getattr(cache, "kv_cache_dtype_per_layer", None)
            ),
            "per-layer KV cache dtypes",
        ),
        (not cache.use_replayssm, "GDN without ReplaySSM (--use-replayssm)"),
        (
            tuple(state_dtypes[:2]) != (torch.bfloat16, torch.float16),
            (
                "GDN state dtypes other than a BF16 conv state and an FP16 "
                f"recurrent state (got {tuple(str(d) for d in state_dtypes[:2])}; "
                "--mamba-ssm-cache-dtype float16)"
            ),
        ),
        # Speculative decoding.
        (
            spec is not None and spec.method not in methods,
            (
                f"speculative method {getattr(spec, 'method', None)!r} (supports "
                f"{', '.join(methods)} or none)"
            ),
        ),
        (
            spec is not None and spec.num_speculative_tokens + 1 > MAX_Q,
            f"more than {MAX_Q - 1} speculative tokens",
        ),
        (
            spec is not None and getattr(spec, "enable_adaptive_verification", False),
            "adaptive verification",
        ),
        # Execution.
        (
            compilation.mode == CompilationMode.STOCK_TORCH_COMPILE,
            "torch.compile of the model forward",
        ),
        (
            graphs is None or graphs.decode_mode() != CUDAGraphMode.FULL,
            (
                "deployments without FULL decode CUDA graphs (e.g. --enforce-eager); "
                "use cudagraph_mode FULL_AND_PIECEWISE or FULL_DECODE_ONLY"
            ),
        ),
        # Features.
        (vllm_config.lora_config is not None, "LoRA"),
        (model.enable_sleep_mode, "sleep mode"),
        (envs.VLLM_BATCH_INVARIANT, "batch invariance"),
        (vllm_config.kv_transfer_config is not None, "KV connectors"),
        # Stages keep derived copies of some weights (fp32 parameters, TMA
        # descriptors), built once after loading.
        (vllm_config.weight_transfer_config is not None, "weight updates"),
        (
            offload.uva.cpu_offload_gb > 0 or offload.prefetch.offload_group_size > 0,
            "CPU weight offload",
        ),
        (
            bool(getattr(aux, "enable_return_routed_experts", False)),
            "routed-expert capture",
        ),
        (
            bool(getattr(aux, "enable_return_hidden_states", False)),
            "hidden-state capture",
        ),
    )
    return [reason for failed, reason in checks if failed]
