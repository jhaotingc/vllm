# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo MoE text model.

The residual stream stays in fp32 and is rounded to the model dtype only at
projection inputs. Module names follow the checkpoint.

On MegaMoE with TP > 1 the residual stream is token-sharded over the TP group:
each rank holds its `sp_shard` rows of the batch padded to a multiple of the TP
size. TP-sharded projections all-gather their normed input and reduce-scatter
their output, and the norms, residual mixes and the MoE layers (routed plus
fused shared expert) run on the shard.
"""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.models.common.ops.sequence_parallel import (
    opaque_sp_all_gather,
    opaque_sp_shard,
    sp_padding_mask,
)
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv

from ..configs import ErgoConfig
from .attention import ErgoAttention
from .moe import ErgoMLP, ErgoMoE, non_expert_linear_quant_config
from .norm import ErgoResidual
from .ops.norm import residual_norm
from .ops.sequence_parallel import ProjectionFusion, init_projection_fusion


def use_sequence_parallel_residual(vllm_config: VllmConfig) -> bool:
    """Whether the residual stream is token-sharded: Ergo on MegaMoE under
    expert parallelism with TP > 1."""
    parallel_config = vllm_config.parallel_config
    return (
        vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        and parallel_config.enable_expert_parallel
        and parallel_config.tensor_parallel_size > 1
    )


class ErgoDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_id: int,
        prefix: str,
        sequence_parallel: bool,
        fusion: ProjectionFusion,
    ) -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps
        quant_config = vllm_config.quant_config
        linear_quant_config = non_expert_linear_quant_config(quant_config)
        self.attention_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.attention = ErgoAttention(
            config,
            layer_id,
            vllm_config,
            linear_quant_config,
            prefix=f"{prefix}.attention",
            sequence_parallel=sequence_parallel,
            fusion=fusion,
        )
        self.post_attention_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.post_attention_residual = ErgoResidual(hidden_size)
        self.ffn_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.feed_forward: nn.Module
        if not config.num_experts:
            raise NotImplementedError("Dense Ergo models are not supported yet")
        if config.is_moe_layer(layer_id):
            self.feed_forward = ErgoMoE(
                vllm_config,
                config,
                prefix=f"{prefix}.feed_forward",
                sequence_parallel=sequence_parallel,
            )
        else:
            self.feed_forward = ErgoMLP(
                config,
                linear_quant_config,
                prefix=f"{prefix}.feed_forward",
                sequence_parallel=sequence_parallel,
            )
        self.post_ffn_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.post_ffn_residual = ErgoResidual(hidden_size)

    def forward(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        attention_input: torch.Tensor,
        next_norm: RMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Takes the normed attention input, returns the new residual and the
        input of `next_norm`'s projection (the next block or the head); all
        three are token shards under sequence parallelism."""
        residual, ffn_input = residual_norm(
            self.attention(positions, attention_input),
            residual,
            self.post_attention_norm.weight,
            self.post_attention_residual.branch_coefficient,
            self.post_attention_residual.residual_coefficient,
            self.ffn_norm.weight,
            self.post_attention_norm.variance_epsilon,
        )
        shared = shared_scale = None
        if isinstance(self.feed_forward, ErgoMoE):
            ffn_output, shared = self.feed_forward(ffn_input)
            if shared is not None:
                shared_scale = self.feed_forward.shared_expert_output_norm.scale
        else:
            ffn_output = self.feed_forward(ffn_input)
        return residual_norm(
            ffn_output,
            residual,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.branch_coefficient,
            self.post_ffn_residual.residual_coefficient,
            next_norm.weight,
            self.post_ffn_norm.variance_epsilon,
            shared=shared,
            shared_scale=shared_scale,
        )


class ErgoModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self.dtype = vllm_config.model_config.dtype
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self.sequence_parallel = use_sequence_parallel_residual(vllm_config)
        tp_size = get_tensor_model_parallel_world_size()
        moe_padding_shard = None
        if (
            vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
            and tp_size > 1
            and envs.VLLM_MOE_SKIP_PADDING
        ):
            moe_padding_shard = torch.empty(
                cdiv(vllm_config.scheduler_config.max_num_batched_tokens, tp_size),
                dtype=torch.bool,
            )
        self.register_buffer("moe_padding_shard", moe_padding_shard, persistent=False)
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.float32,
            prefix=f"{prefix}.embed_tokens",
        )
        fusion = (
            init_projection_fusion(vllm_config, config.hidden_size)
            if self.sequence_parallel
            else ProjectionFusion()
        )
        self.layers = nn.ModuleList(
            ErgoDecoderLayer(
                vllm_config,
                layer_id,
                prefix=f"{prefix}.layers.{layer_id}",
                sequence_parallel=self.sequence_parallel,
                fusion=fusion,
            )
            for layer_id in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=torch.float32
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    @contextmanager
    def shard_moe_padding_mask(self, num_tokens: int) -> Iterator[None]:
        """Inside the block the forward context's padding mask is this TP
        rank's shard of a `num_tokens`-row batch, which MegaMoE routes; the
        rows padding the batch to a multiple of the TP size are padding.
        Computed once per forward, outside the compiled forward, into a static
        buffer whose address the captured graphs read."""
        if self.moe_padding_shard is None or not is_forward_context_available():
            yield
            return
        forward_context = get_forward_context()
        is_padding = forward_context.is_padding
        mask = sp_padding_mask(
            None if is_padding is None else is_padding[:num_tokens],
            self.moe_padding_shard.new_empty(num_tokens),
        )
        shard = self.moe_padding_shard[: mask.shape[0]]
        shard.copy_(mask)
        forward_context.is_padding = shard
        try:
            yield
        finally:
            forward_context.is_padding = is_padding

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        num_tokens = positions.shape[0]
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        if self.sequence_parallel:
            inputs_embeds = opaque_sp_shard(inputs_embeds)
        residual = inputs_embeds.float()
        hidden_states = self.layers[0].attention_norm(residual).to(self.dtype)
        aux_hidden_states: list[torch.Tensor] = []
        for layer_id, layer in enumerate(self.layers):
            # The aux state of layer i is the output of layer i - 1.
            if layer_id in self.aux_hidden_state_layers:
                aux = residual.to(self.dtype)
                if self.sequence_parallel:
                    aux = opaque_sp_all_gather(aux)[:num_tokens]
                aux_hidden_states.append(aux)
            next_norm = (
                self.layers[layer_id + 1].attention_norm
                if layer_id + 1 < len(self.layers)
                else self.norm
            )
            residual, hidden_states = layer(
                positions, residual, hidden_states, next_norm
            )
        if self.sequence_parallel:
            hidden_states = opaque_sp_all_gather(hidden_states)[:num_tokens]
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class ErgoForCausalLM(nn.Module, SupportsEagle3, MixtureOfExperts):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "tok_embeddings.": "model.embed_tokens.",
            "layers.": "model.layers.",
            "norm.": "model.norm.",
            "output.": "lm_head.",
        },
        orig_to_new_suffix={
            ".gate_kernel": ".gate.weight",
            ".shared_up_proj": ".shared_up_proj.weight",
            ".shared_down_proj": ".shared_down_proj.weight",
            ".expert_output_norm.scale": (
                ".experts.routed_experts.expert_output_norm_scale"
            ),
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self.model = ErgoModel(vllm_config=vllm_config, prefix=f"{prefix}model")
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}lm_head",
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

        moe_ffns = [m for m in self.modules() if isinstance(m, ErgoMoE)]
        self.moe_layers = [m.experts for m in moe_ffns]
        example = moe_ffns[0]
        self.num_moe_layers = len(moe_ffns)
        self.num_expert_groups = 1
        self.num_logical_experts = example.n_logical_experts
        self.num_physical_experts = example.n_physical_experts
        self.num_local_physical_experts = example.n_local_physical_experts
        self.num_routed_experts = example.n_logical_experts
        # The shared expert is never a routed (EPLB) expert slot.
        self.num_shared_experts = 0
        self.num_redundant_experts = example.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        raise NotImplementedError("Ergo does not support elastic EP.")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        with self.model.shard_moe_padding_mask(positions.shape[0]):
            return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This TP rank's vocab shard of `compute_logits`, not gathered."""
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    @staticmethod
    def _transpose_in_out(
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[tuple[str, torch.Tensor]]:
        # The router and shared-expert weights are stored `[in, out]`.
        for name, weight in weights:
            if name.endswith((".gate_kernel", ".shared_up_proj", ".shared_down_proj")):
                weight = weight.t()
            yield name, weight

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            self._transpose_in_out(weights), mapper=self.hf_to_vllm_mapper
        )
