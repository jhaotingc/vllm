# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo attention: GQA with per-head QK RMSNorm; sliding-window layers use
interleaved RoPE, global layers use no position encoding."""

import torch
from torch import nn

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.config import CacheConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.common.ops.sequence_parallel import (
    SPAllGatherLinear,
    sp_reduce_scatter,
)

from ..configs import ErgoConfig


class ErgoAttention(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        layer_id: int,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
        sequence_parallel: bool = False,
    ) -> None:
        """With `sequence_parallel`, `forward` can take and return token
        shards, so `wo` leaves its reduction to `forward`."""
        super().__init__()
        self.head_dim = config.head_dim
        self.eps = config.rms_norm_eps
        self.sequence_parallel = sequence_parallel
        is_local = config.is_local_layer(layer_id)
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wqkv",
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            reduce_results=not sequence_parallel,
            quant_config=quant_config,
            prefix=f"{prefix}.wo",
        )
        self.wqkv_sp = (
            SPAllGatherLinear(self.wqkv, envs.VLLM_ERGO_SP_AG_MATMUL_MIN_ROWS)
            if sequence_parallel
            else None
        )
        self.q_size = self.wqkv.num_heads * self.head_dim
        self.kv_size = self.wqkv.num_kv_heads * self.head_dim
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps, dtype=torch.float32)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps, dtype=torch.float32)
        self.rotary_emb = (
            get_rope(
                config.head_dim,
                max_position=config.max_position_embeddings,
                is_neox_style=False,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": config.rope_theta,
                },
                # fp32 cos/sin and rotation, as in the reference implementation.
                dtype=torch.float32,
            )
            if is_local
            else None
        )
        scale = config.head_dim**-0.5
        if not is_local and config.global_attention_scale is not None:
            scale *= config.global_attention_scale
        self.attn = Attention(
            self.wqkv.num_heads,
            config.head_dim,
            scale,
            num_kv_heads=self.wqkv.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            # vLLM's window counts the current token.
            per_layer_sliding_window=config.local_attention_window
            if is_local
            else None,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self, positions: torch.Tensor, x: torch.Tensor, sp_active: bool = False
    ) -> torch.Tensor:
        """With `sp_active`, `x` and the output are this rank's token shards."""
        if sp_active:
            assert self.wqkv_sp is not None
            # `positions` holds the unpadded length of the gathered batch.
            qkv = self.wqkv_sp(x)[: positions.shape[0]]
        else:
            qkv, _ = self.wqkv(x)
        rope = self.rotary_emb
        ops.fused_qk_norm_rope(
            qkv,
            self.wqkv.num_heads,
            self.wqkv.num_kv_heads,
            self.wqkv.num_kv_heads,
            self.head_dim,
            self.eps,
            self.q_norm.weight,
            self.k_norm.weight,
            None if rope is None else rope.cos_sin_cache,
            False,
            None if rope is None else positions,
        )
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        output, _ = self.wo(self.attn(q, k, v))
        if sp_active:
            return sp_reduce_scatter(output)
        if self.sequence_parallel:
            return tensor_model_parallel_all_reduce(output)
        return output
