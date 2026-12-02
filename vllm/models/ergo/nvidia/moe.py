# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo feed-forward layers: the dense ReLU² MLP and the MoE with a per-expert
output RMSNorm before the top-k sum, plus a shared expert; on SM100 the MoE
can run on DeepGEMM MegaMoE."""

from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.communication_op import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.activation import ReLUSquaredActivation
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    MoERunner,
    RoutedExperts,
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_BF16,
    MEGA_MOE_MXFP4,
    MEGA_MOE_MXFP8,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
    MegaMoEWeightFormat,
    MegaMoEWeightSpec,
)
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    DeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
    TrtLlmMxfp4ExpertsModularBase,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.post_expert_norm import (
    fused_post_expert_finalize,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    fused_topk_bias,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.common.ops.sequence_parallel import (
    opaque_sp_all_gather,
    opaque_sp_reduce_scatter,
    opaque_sp_shard,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import direct_register_custom_op

from ..configs import ErgoConfig
from .norm import ErgoNormScale
from .ops.moe import pack_routes


def non_expert_linear_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Pre-quantized Ergo MXFP8 checkpoints only quantize routed experts;
    attention, dense FFN and shared-expert linears stay BF16 even though
    `config.json` omits `ignored_layers`."""
    if isinstance(quant_config, ModelOptMxFp8Config):
        return None
    return quant_config


class ErgoMLP(nn.Module):
    """Dense ReLU² FFN of the leading layers of MoE models."""

    def __init__(
        self,
        config: ErgoConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
        sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        assert config.first_dense_intermediate_size is not None
        self.sequence_parallel = sequence_parallel
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            reduce_results=not sequence_parallel,
            quant_config=quant_config,
            prefix=f"{prefix}.down",
        )
        self.act_fn = ReLUSquaredActivation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Under sequence parallelism `x` and the output are token shards."""
        if self.sequence_parallel:
            x = opaque_sp_all_gather(x)
        up, _ = self.up(x)
        output, _ = self.down(self.act_fn(up))
        return opaque_sp_reduce_scatter(output) if self.sequence_parallel else output


def _resolve_mega_moe_weight_format(
    vllm_config: VllmConfig, prefix: str
) -> MegaMoEWeightFormat:
    """Resolve MegaMoE weight format for Ergo: pre-quantized MXFP4 checkpoints
    run `MEGA_MOE_MXFP4`, pre-quantized MXFP8 checkpoints run `MEGA_MOE_MXFP8`,
    and BF16 checkpoints require online MXFP8."""
    if isinstance(vllm_config.quant_config, Mxfp4Config):
        return MEGA_MOE_MXFP4
    if isinstance(vllm_config.quant_config, ModelOptMxFp8Config):
        return MEGA_MOE_MXFP8
    _check_mega_moe_quantization(vllm_config, prefix)
    return MEGA_MOE_MXFP8


def _check_mega_moe_quantization(vllm_config: VllmConfig, prefix: str) -> None:
    """MegaMoE quantizes the BF16 checkpoint experts to MXFP8 as they load;
    require the online config that asks for it on the FusedMoE path.

    Raises:
        NotImplementedError: If the experts at `prefix` are not set to online
            MXFP8.

    """
    quant_config = vllm_config.quant_config
    online_config = (
        quant_config
        if isinstance(quant_config, OnlineQuantizationConfig)
        else getattr(quant_config, "online_quantization_config", None)
    )
    if (
        online_config is None
        or (resolved := online_config.resolve_quant_method_cls(RoutedExperts, prefix))
        is None
        or resolved[3].weight != kMxfp8Static
    ):
        raise NotImplementedError(
            "Ergo MegaMoE runs MXFP8 routed experts; pass --quantization online "
            """--quantization-config '{"moe": "mxfp8"}'."""
        )
    source, quant_key_str, target_pattern, _, _ = resolved
    # Counted in the online quantization summary like a FusedMoE layer.
    online_config.quantized_layers[prefix] = (
        source.value,
        quant_key_str,
        target_pattern,
    )


def load_mxfp8_expert_slab(
    experts: DeepGemmMegaMoEExperts,
    param_name: str,
    first: int,
    slab: torch.Tensor,
) -> tuple[str, str]:
    """Quantize the local logical experts `first`.. of a BF16 `[num, in, out]`
    `up_proj` / `down_proj` slab to MXFP8 as the online MXFP8 MoE method does,
    once per logical expert; the MegaMoE loader writes every local replica.

    Returns:
        The names of the weight and scale parameters written.

    """
    shard_id = "w1" if param_name.startswith("w13") else "w2"
    names = (param_name, f"{param_name}_scale")
    params = [getattr(experts, n) for n in names]
    device = params[0].device
    local_logicals = {
        p % experts.num_logical_experts
        for p in range(experts.experts_start_idx, experts.experts_end_idx)
    }
    for logical in sorted(local_logicals):
        if not first <= logical < first + slab.shape[0]:
            continue
        weight = slab[logical - first].t().to(device=device, dtype=torch.bfloat16)
        quantized = mxfp8_e4m3_quantize(weight.contiguous())
        for name, param, tensor in zip(names, params, quantized):
            param.weight_loader(
                param, tensor, name, shard_id=shard_id, expert_id=logical
            )
    return names


# Routed-expert checkpoint tensors and the MegaMoE parameters they fill.
_MEGA_MOE_EXPERT_PARAMS = {
    "up_proj": "w13_weight",
    "up_proj_scale": "w13_weight_scale",
    "down_proj": "w2_weight",
    "down_proj_scale": "w2_weight_scale",
}
# Shared-expert tensors and their MegaMoE shard; None is the norm scale.
_SHARED_EXPERT_SHARDS = {
    "shared_up_proj.weight": "w1",
    "shared_down_proj.weight": "w2",
    "shared_expert_output_norm.scale": None,
}


def _ergo_mega_moe(x: torch.Tensor, layer_name: str) -> torch.Tensor:
    layer = get_forward_context().no_compile_layers[layer_name]
    return layer.forward_mega_moe(x)


def _ergo_mega_moe_fake(x: torch.Tensor, layer_name: str) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="ergo_mega_moe",
    op_func=_ergo_mega_moe,
    fake_impl=_ergo_mega_moe_fake,
)


class ErgoMegaMoEExperts(DeepGemmMegaMoEExperts):
    """MegaMoE experts that fuse Ergo's BF16 shared expert, whose unsharded
    weights they own."""

    def __init__(
        self, vllm_config: VllmConfig, *, shared_intermediate_size: int, **kwargs
    ):
        self._shared_intermediate_size = shared_intermediate_size
        super().__init__(vllm_config, **kwargs)

    def _fusable_shared_experts(
        self, shared_experts: nn.Module | None
    ) -> tuple[int, MegaMoEWeightSpec | None]:
        """Ergo's shared expert, fused unconditionally.

        Raises:
            NotImplementedError: If the kernel cannot fuse it.

        """
        size, spec = self._shared_intermediate_size, MEGA_MOE_BF16.routed
        if size % self.intermediate_size:
            raise NotImplementedError(
                f"Ergo's shared expert width {size} is not a multiple of the "
                f"routed {self.intermediate_size}."
            )
        if not self._kernel_fuses_shared_experts(spec):
            raise NotImplementedError(
                "The installed DeepGEMM cannot fuse Ergo's BF16 shared expert; "
                "install the build pinned in cmake/external_projects/deepgemm.cmake."
            )
        return size // self.intermediate_size, spec


class ErgoMoE(nn.Module):
    """Sigmoid-routed ReLU² experts plus a tensor-parallel shared expert.
    Each expert's output is RMS-normalized with its own scale before the
    weighted sum.

    With `--moe-backend deep_gemm_mega_moe` the routed experts and the BF16
    shared expert run as one MXFP8 MegaMoE launch, which also applies every
    norm. The shared expert is then replicated on every rank (about 12.7 GB
    more per GPU than TP4 on the released model) and needs no TP collective.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: ErgoConfig,
        prefix: str,
        sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.sequence_parallel = sequence_parallel
        hidden_size = config.hidden_size
        num_experts = config.num_experts
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        if not config.moe_expert_output_rms_norm:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=true")
        self.eps = config.rms_norm_eps
        parallel_config = vllm_config.parallel_config
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe
        enable_eplb = parallel_config.enable_eplb
        if parallel_config.enable_elastic_ep:
            # A reconfigured experts kernel would drop the per-expert norm hook.
            raise NotImplementedError("Ergo does not support elastic EP yet.")
        self.n_logical_experts = num_experts
        self.n_redundant_experts = (
            parallel_config.eplb_config.num_redundant_experts if enable_eplb else 0
        )
        self.n_physical_experts = num_experts + self.n_redundant_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor or 1.0
        self.prefix = prefix
        is_prequant_experts = isinstance(
            vllm_config.quant_config, (Mxfp4Config, ModelOptMxFp8Config)
        )
        self.is_prequant_experts = is_prequant_experts

        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.gate",
        )
        self.router_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        self.experts: MoERunner | DeepGemmMegaMoEExperts
        self.fuses_shared_expert = (
            vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        )
        if self.fuses_shared_expert:
            self._init_mega_moe_experts(vllm_config, config, prefix)
            return
        # The token-sharded residual stream runs only on MegaMoE.
        assert not sequence_parallel
        self.experts = FusedMoEFactory(
            num_experts=num_experts,
            top_k=self.top_k,
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=True,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.experts",
            scoring_func="sigmoid",
            e_score_correction_bias=self.router_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_scale_mode=RoutedScaleMode.ROUTER,
            activation="relu2_no_mul",
            is_sequence_parallel=self.is_sequence_parallel,
            ckpt_names=("up_proj", "down_proj", None),
            router_logits_dtype=torch.float32,
            enable_eplb=enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            # The reference runs its MXFP8 and MXFP4 experts on MXFP8
            # activations.
            qat_activation_key=kMxfp8Dynamic if is_prequant_experts else None,
            # Pre-quantized experts are stored `[E, out, in]`, others `[E, in, out]`.
            is_fused_checkpoint_transposed=not is_prequant_experts,
        )
        routed_experts = self.experts.routed_experts
        moe_parallel = routed_experts.moe_config.moe_parallel_config
        # Without EP the experts are TP-sharded and their rows partial: the
        # hook all-reduces them with the shared expert's before the norm.
        self.tp_experts = moe_parallel.tp_size > 1
        if self.tp_experts:
            if moe_parallel.dp_size > 1 or self.is_sequence_parallel:
                raise NotImplementedError(
                    "Ergo's TP-sharded experts need DP=1 without sequence "
                    "parallelism; enable expert parallelism instead."
                )
            routed_experts.moe_config.skip_final_all_reduce = True
        self._tp_shared: torch.Tensor | None = None
        self.n_local_physical_experts = routed_experts.local_num_experts
        # Logical expert of each local slot in the initial EPLB arrangement.
        physical_to_logical = EplbState.build_initial_global_physical_to_logical_map(
            num_experts, self.n_redundant_experts
        )
        expert_map = routed_experts.expert_map
        local_physical = (
            range(self.n_physical_experts)
            if expert_map is None
            # Remote experts (-1) sort first, then local slots in order.
            else expert_map.argsort()[-self.n_local_physical_experts :].tolist()
        )
        local_logical = [physical_to_logical[p] for p in local_physical]
        # One row per local expert slot, on the routed experts so that EPLB
        # moves it with the expert weights.
        expert_output_norm_scale = nn.Parameter(
            torch.empty(
                self.n_local_physical_experts, hidden_size, dtype=torch.float32
            ),
            requires_grad=False,
        )
        set_weight_attrs(
            expert_output_norm_scale,
            {
                "weight_loader": lambda param, weight: default_weight_loader(
                    param, weight[local_logical]
                )
            },
        )
        routed_experts.register_parameter(
            "expert_output_norm_scale", expert_output_norm_scale
        )
        # TP-sharded: its output is reduced before the norm, which needs
        # whole rows, together with the routes' when the experts are too.
        linear_quant_config = non_expert_linear_quant_config(vllm_config.quant_config)
        self.shared_up_proj = ColumnParallelLinear(
            hidden_size,
            config.shared_intermediate_size,
            bias=False,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_up_proj",
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=not self.tp_experts,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_down_proj",
        )
        self.shared_act_fn = ReLUSquaredActivation()
        self.shared_expert_output_norm = ErgoNormScale(hidden_size)

    def _init_mega_moe_experts(
        self, vllm_config: VllmConfig, config: ErgoConfig, prefix: str
    ) -> None:
        parallel_config = vllm_config.parallel_config
        if not parallel_config.enable_expert_parallel:
            raise NotImplementedError(
                "Ergo MegaMoE requires expert parallel. Enable it with "
                "--enable-expert-parallel."
            )
        weight_format = _resolve_mega_moe_weight_format(
            vllm_config, f"{prefix}.experts"
        )
        ep_group = get_ep_group()
        if self.n_physical_experts % ep_group.world_size:
            raise ValueError(
                f"{self.n_physical_experts} experts do not divide evenly over "
                f"{ep_group.world_size} EP ranks."
            )
        self.n_local_physical_experts = self.n_physical_experts // ep_group.world_size
        # Each TP rank routes only its shard of the batch.
        max_num_tokens = cdiv(
            vllm_config.scheduler_config.max_num_batched_tokens,
            get_tensor_model_parallel_world_size(),
        )
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        self.experts = ErgoMegaMoEExperts(
            vllm_config,
            shared_intermediate_size=config.shared_intermediate_size,
            num_experts=self.n_physical_experts,
            num_local_experts=self.n_local_physical_experts,
            experts_start_idx=ep_group.rank_in_group * self.n_local_physical_experts,
            num_logical_experts=self.n_logical_experts,
            top_k=self.top_k,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            activation=MegaMoEActivation("relu2"),
            weight_format=weight_format,
            max_num_tokens=max_num_tokens,
            post_expert_norm_eps=self.eps,
            prefix=f"{prefix}.experts",
        )
        # The MegaMoE op looks this layer up by name inside compiled graphs.
        static_forward_context = vllm_config.compilation_config.static_forward_context
        if prefix in static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_forward_context[prefix] = self

    def _load_mega_moe_weight(self, name: str, weight: torch.Tensor) -> list[str]:
        """Load one checkpoint tensor into the MegaMoE layer, which holds the
        routed experts, the fused shared expert and both norm scales; return
        the names of the experts' parameters written, empty for a tensor of
        another parameter."""
        experts = self.experts
        assert isinstance(experts, DeepGemmMegaMoEExperts)
        if (param_name := _MEGA_MOE_EXPERT_PARAMS.get(name)) is not None:
            if not self.is_prequant_experts:
                if param_name.endswith("_scale"):
                    raise ValueError(
                        f"Unexpected expert scale {name} without pre-quantized "
                        "expert quantization_config"
                    )
                return list(load_mxfp8_expert_slab(experts, param_name, 0, weight))
            # Pre-quantized `[E, out, in]`: MegaMoE takes logical expert ids,
            # writes every local replica and skips the other ranks' experts.
            shard_id = "w1" if param_name.startswith("w13") else "w2"
            param = getattr(experts, param_name)
            for expert_id, expert in enumerate(weight):
                param.weight_loader(
                    param, expert, param_name, shard_id=shard_id, expert_id=expert_id
                )
            return [param_name]
        if name == "experts.routed_experts.expert_output_norm_scale":
            # [num_experts, hidden]: the loader keeps the rows of the local slots.
            param = experts.post_expert_norm_scale
            param.weight_loader(param, weight)
            return ["post_expert_norm_scale"]
        if name not in _SHARED_EXPERT_SHARDS:
            return []
        shard_id = _SHARED_EXPERT_SHARDS[name]
        if shard_id is None:
            param = experts.shared_post_expert_norm_scale
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            return ["shared_post_expert_norm_scale"]
        loaded = experts.load_shared_expert_weight(
            f"shared_experts.{shard_id}.weight", weight.to(torch.bfloat16)
        )
        return [loaded.removeprefix("experts.")]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, weight in weights:
            if isinstance(self.experts, DeepGemmMegaMoEExperts) and (
                written := self._load_mega_moe_weight(name, weight)
            ):
                loaded.update(f"experts.{n}" for n in written)
                continue
            if name.startswith(("up_proj", "down_proj")):
                # Stacked `[E, ...]` routed experts and their scales.
                experts_loaded = self.experts.load_weights([(name, weight)])
                loaded.update(f"experts.{n}" for n in experts_loaded)
                continue
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        return loaded

    def process_weights_after_loading(self) -> None:
        if isinstance(self.experts, DeepGemmMegaMoEExperts):
            return
        quant_method = self.experts.routed_experts.quant_method
        moe_kernel = getattr(quant_method, "moe_kernel", None)
        experts = None if moe_kernel is None else moe_kernel.fused_experts
        hookable = (
            DeepGemmExperts,
            MarlinExperts,
            TritonExperts,
            TrtLlmMxfp4ExpertsModularBase,
        )
        if not isinstance(experts, hookable):
            raise NotImplementedError(
                "Ergo normalizes every route before the top-k sum, which needs "
                "DeepGEMM, Marlin, Triton or TRTLLM-Gen MXFP4 experts; got "
                f"{type(experts).__name__} from {type(quant_method).__name__}."
            )
        experts.post_gemm2_hook = self._finalize_routes

    def _finalize_routes(
        self, unfinalized: UnfinalizedMoEOutput, output: torch.Tensor
    ) -> None:
        assert isinstance(self.experts, MoERunner)
        routed_experts = self.experts.routed_experts
        routed = unfinalized.gemm2_permuted
        permuted_idx: torch.Tensor | None = unfinalized.expanded_idx_to_permuted_idx
        if self.tp_experts:
            assert self._tp_shared is not None
            rows = tensor_model_parallel_all_reduce(
                pack_routes(routed, permuted_idx, self._tp_shared)
            )
            self._tp_shared = rows[-1]
            routed, permuted_idx = rows[:-1].transpose(0, 1), None
        fused_post_expert_finalize(
            routed,
            routed_experts.expert_output_norm_scale,
            unfinalized.expert_weights,
            self.eps,
            0.0,
            False,
            output,
            topk_ids=unfinalized.topk_ids,
            expert_map=routed_experts.expert_map,
            permuted_idx=permuted_idx,
            round_routes=True,
        )

    def forward_mega_moe(self, x: torch.Tensor) -> torch.Tensor:
        """Routed plus shared output of the rows of `x`. Under sequence
        parallelism `x` is this rank's token shard; otherwise, with TP > 1,
        each rank routes its shard of the replicated `x` and the shards are
        all-gathered. With TP > 1 the forward context holds the shard's
        padding mask (`ErgoModel.shard_moe_padding_mask`)."""
        if self.sequence_parallel or get_tensor_model_parallel_world_size() == 1:
            return self._forward_mega_moe_local(x)
        num_tokens = x.shape[0]
        output = self._forward_mega_moe_local(opaque_sp_shard(x))
        return opaque_sp_all_gather(output)[:num_tokens]

    def _forward_mega_moe_local(self, x: torch.Tensor) -> torch.Tensor:
        router_logits, _ = self.gate(x)
        topk_weights, topk_ids = fused_topk_bias(
            hidden_states=x,
            gating_output=router_logits,
            scoring_func="sigmoid",
            e_score_correction_bias=self.router_bias,
            topk=self.top_k,
            renormalize=True,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        assert isinstance(self.experts, DeepGemmMegaMoEExperts)
        return self.experts(x, topk_weights, topk_ids)

    def _shared_expert(self, x: torch.Tensor) -> torch.Tensor:
        """The TP-sharded shared expert before its norm, on the rows of `x`."""
        up, _ = self.shared_up_proj(x)
        shared, _ = self.shared_down_proj(self.shared_act_fn(up))
        return shared

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The routed output and the shared expert's output before its norm,
        which the block boundary applies, on the rows of `x` (a token shard
        under sequence parallelism). A fused shared expert is already normed
        and summed into the routed output; the second output is then None."""
        if self.fuses_shared_expert:
            return torch.ops.vllm.ergo_mega_moe(x, self.prefix), None
        shared = self._shared_expert(x)
        # The hook swaps the partial shared row for the reduced one.
        self._tp_shared = shared if self.tp_experts else None
        num_tokens = x.shape[0]
        routed_input = sequence_parallel_chunk(x) if self.is_sequence_parallel else x
        router_logits, _ = self.gate(routed_input)
        routed = self.experts(hidden_states=routed_input, router_logits=router_logits)
        if self.is_sequence_parallel:
            routed = tensor_model_parallel_all_gather(routed, 0)[:num_tokens]
        if self.tp_experts:
            shared, self._tp_shared = self._tp_shared, None
        return routed, shared
