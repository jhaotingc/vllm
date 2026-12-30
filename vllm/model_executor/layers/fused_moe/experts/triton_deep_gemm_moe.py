# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    DeepGemmExperts,
    _use_deep_gemm_for_shape,
    _valid_deep_gemm,
    sm90_narrow_experts,
)
from vllm.model_executor.layers.fused_moe.experts.fallback import FallbackExperts
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    deepgemm_post_process_fp8_weight_block,
)
from vllm.utils.deep_gemm import (
    is_deep_gemm_e8m0_used,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts


class TritonOrDeepGemmExperts(FallbackExperts):
    """DeepGemm with fallback to Triton for low latency shapes.

    On Hopper, narrow experts (`sm90_narrow_experts`) are dispatched per call
    even with E8M0: Triton below `SM90_NARROW_EXPERTS_MIN_M` tokens, DeepGEMM
    from there. Both kernels then read the checkpoint's FP8 weights and fp32
    block scales, which SM90 DeepGEMM consumes as they are, so these weights
    are not re-quantized to UE8M0.
    """

    @staticmethod
    def prepare_fp8_weights(
        layer: "RoutedExperts",
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not sm90_narrow_experts(w2.size(-1)):
            return DeepGemmExperts.prepare_fp8_weights(
                layer, w13, w2, w13_scale, w2_scale, w13_input_scale, w2_input_scale
            )
        assert hasattr(layer, "weight_block_size")
        block_shape = tuple(layer.weight_block_size)
        w13, w13_scale = deepgemm_post_process_fp8_weight_block(
            wq=w13, ws=w13_scale, quant_block_shape=block_shape, use_e8m0=False
        )
        w2, w2_scale = deepgemm_post_process_fp8_weight_block(
            wq=w2, ws=w2_scale, quant_block_shape=block_shape, use_e8m0=False
        )
        return w13, w2, w13_scale, w2_scale

    @staticmethod
    def _deep_gemm_for_all_shapes(N: int) -> bool:
        """With E8M0 every shape runs DeepGEMM (its weights carry UE8M0 scales),
        except narrow experts on Hopper. N is the width after the activation."""
        return is_deep_gemm_e8m0_used() and not sm90_narrow_experts(N)

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(
            experts=DeepGemmExperts(moe_config, quant_config),
            fallback_experts=TritonExperts(moe_config, quant_config),
        )

    @staticmethod
    def get_clses() -> tuple[
        type[mk.FusedMoEExpertsModular],
        type[mk.FusedMoEExpertsModular],
    ]:
        return (DeepGemmExperts, TritonExperts)

    @property
    def expects_unquantized_inputs(self) -> bool:
        # With E8M0, DeepGEMM quantizes the input in its permute. Only narrow
        # experts on Hopper can still pick Triton; apply() quantizes for it.
        return is_deep_gemm_e8m0_used() and self.experts.expects_unquantized_inputs

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        # Match the w2 width used for dispatch. DeepGEMM sizes workspace13
        # in FP8 bytes, while the Triton fallback needs activation-dtype rows.
        act_N = self.adjust_N_for_activation(N, activation)
        if self._deep_gemm_for_all_shapes(act_N) or _use_deep_gemm_for_shape(
            M, act_N, K
        ):
            return self.experts.workspace_shapes(
                M,
                N,
                K,
                topk,
                global_num_experts,
                local_num_experts,
                expert_tokens_meta,
                activation,
            )
        else:
            return self.fallback_experts.workspace_shapes(
                M,
                N,
                K,
                topk,
                global_num_experts,
                local_num_experts,
                expert_tokens_meta,
                activation,
            )

    def _select_experts_impl(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
    ) -> mk.FusedMoEExpertsModular:
        if self._deep_gemm_for_all_shapes(w2.size(-1)) or _valid_deep_gemm(
            hidden_states, w1, w2
        ):
            return self.experts
        else:
            return self.fallback_experts

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        if (
            a1q_scale is None
            and self.expects_unquantized_inputs
            and self._select_experts_impl(hidden_states, w1, w2)
            is self.fallback_experts
        ):
            # Prepare deferred the input quant to DeepGEMM's permute; Triton
            # takes the same quantized input the prepare step would produce.
            qc = self.quant_config
            hidden_states, a1q_scale = moe_kernel_quantize_input(
                hidden_states,
                qc.a1_scale,
                quant_dtype=qc.quant_dtype,
                per_act_token_quant=qc.per_act_token_quant,
                block_shape=qc.block_shape,
                is_scale_transposed=qc.is_scale_transposed,
            )
        super().apply(
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        )
