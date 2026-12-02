# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The token-sharded stream's attention collectives fused into the attention
projections: the all-gather into `wqkv` (torch symmetric memory) and `wo` into
the reduce-scatter (the GEMM-RS kernel). The ops pick the fused or the plain
path at run time from the row count, so the choice stays out of the compiled
graph; batches below the thresholds (decode, verify) take the plain path."""

import os
from dataclasses import dataclass

import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.utils import cuda_unquantized_gemm
from vllm.models.common.ops import sequence_parallel as common_sp
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)


@dataclass(frozen=True)
class ProjectionFusion:
    # Gathered rows (min, max); the workspace is reserved for max.
    all_gather_rows: tuple[int, int] | None = None
    reduce_scatter_min_rows: int | None = None


# Makes torch route (2048, 4096] gathered rows to `_async_input_mm`, a
# different GEMM than the unfused path's.
_TORCH_NATIVE_ASYNC_TP_ENV = "TORCH_SYMM_MEM_ENABLE_NATIVE_ASYNC_TP"


def init_projection_fusion(
    vllm_config: VllmConfig, hidden_size: int
) -> ProjectionFusion:
    """Sets the fusions up for the token-sharded stream and allocates their
    symmetric memory for the largest batch: the all-gather into `wqkv` from
    `VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS` gathered rows (0: off) and, with
    `VLLM_ENABLE_GEMM_RS`, `wo` into the reduce-scatter from
    `VLLM_ERGO_SP_FUSED_REDUCE_SCATTER_MIN_ROWS` tokens. Collective over the
    TP group."""
    all_gather_rows = None
    reduce_scatter_min_rows = None
    ag_min_rows = envs.VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS
    rs_min_rows = envs.VLLM_ERGO_SP_FUSED_REDUCE_SCATTER_MIN_ROWS
    if ag_min_rows < 0:
        raise ValueError(
            "VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS must be a row count or 0, "
            f"got {ag_min_rows}."
        )
    if rs_min_rows <= 0:
        raise ValueError(
            "VLLM_ERGO_SP_FUSED_REDUCE_SCATTER_MIN_ROWS must be positive, "
            f"got {rs_min_rows}."
        )
    # The fused GEMMs and sums are not batch invariant.
    if envs.VLLM_BATCH_INVARIANT:
        return ProjectionFusion()
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    max_rows = round_up(max_tokens, get_tensor_model_parallel_world_size())
    if (
        0 < ag_min_rows <= max_rows
        and not vllm_config.parallel_config.use_ubatching
        and current_platform.is_cuda()
        and vllm_config.model_config.dtype == torch.bfloat16
        and common_sp._has_fused_all_gather_matmul()
    ):
        if _TORCH_NATIVE_ASYNC_TP_ENV in os.environ:
            logger.warning_once(
                "Ergo keeps the all-gather unfused: %s is set.",
                _TORCH_NATIVE_ASYNC_TP_ENV,
            )
        else:
            common_sp.reserve_all_gather_matmul_workspace(
                max_rows, hidden_size, torch.bfloat16
            )
            all_gather_rows = (ag_min_rows, max_rows)
            logger.info_once(
                "Ergo all-gather fused into wqkv from %d gathered rows.", ag_min_rows
            )
    if envs.VLLM_ENABLE_GEMM_RS and rs_min_rows <= max_tokens:
        from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
            maybe_init_gemm_rs_ar,
        )

        if maybe_init_gemm_rs_ar(vllm_config, N=hidden_size, all_reduce=False):
            reduce_scatter_min_rows = rs_min_rows
    return ProjectionFusion(all_gather_rows, reduce_scatter_min_rows)


def _register_projection(vllm_config: VllmConfig, layer: LinearBase) -> None:
    layers = vllm_config.compilation_config.static_forward_context
    if layer.prefix in layers:
        raise ValueError(f"Duplicate layer name: {layer.prefix}")
    layers[layer.prefix] = layer


def bind_all_gather_linear(vllm_config: VllmConfig, layer: LinearBase) -> bool:
    """Whether the all-gather fuses into `layer`: on when set up and the
    layer's GEMM is the one the fused op runs (cuBLAS, unquantized)."""
    method = layer.quant_method
    if (
        not isinstance(method, UnquantizedLinearMethod)
        or method._gemm_impl is not cuda_unquantized_gemm
        or layer.bias is not None
    ):
        return False
    _register_projection(vllm_config, layer)
    return True


def bind_linear_reduce_scatter(vllm_config: VllmConfig, layer: LinearBase) -> bool:
    """Whether `layer` fuses into the reduce-scatter: on when set up and the
    GEMM-RS kernel can run the layer; call before weight loading."""
    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
        get_gemm_rs_ar,
    )

    gemm_rs = get_gemm_rs_ar()
    if not gemm_rs.can_run(layer):
        gemm_rs.warn_incompatible_projection()
        return False
    _register_projection(vllm_config, layer)
    return True


def _all_gather_linear(
    x: torch.Tensor,
    layer_name: str,
    num_tokens: int,
    min_rows: int,
    max_rows: int,
    output_size: int,
) -> torch.Tensor:
    layer = get_forward_context().no_compile_layers[layer_name]
    if min_rows <= x.shape[0] * get_tensor_model_parallel_world_size() <= max_rows:
        output = common_sp.sp_all_gather_matmul(x, layer.weight, return_gathered=False)
        return output[:num_tokens]
    output, _ = layer(common_sp.sp_all_gather(x)[:num_tokens])
    return output


def _all_gather_linear_fake(
    x: torch.Tensor,
    layer_name: str,
    num_tokens: int,
    min_rows: int,
    max_rows: int,
    output_size: int,
) -> torch.Tensor:
    return x.new_empty((num_tokens, output_size))


def _linear_reduce_scatter(
    x: torch.Tensor, layer_name: str, min_rows: int, output_size: int
) -> torch.Tensor:
    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
        get_gemm_rs_ar,
    )

    layer = get_forward_context().no_compile_layers[layer_name]
    gemm_rs = get_gemm_rs_ar()
    if min_rows <= x.shape[0] <= gemm_rs.max_M:
        return gemm_rs.apply(x.contiguous(), layer)
    output, _ = layer(x)
    return common_sp.sp_reduce_scatter(output)


def _linear_reduce_scatter_fake(
    x: torch.Tensor, layer_name: str, min_rows: int, output_size: int
) -> torch.Tensor:
    tp_size = get_tensor_model_parallel_world_size()
    return x.new_empty((cdiv(x.shape[0], tp_size), output_size))


direct_register_custom_op(
    op_name="ergo_sp_all_gather_linear",
    op_func=_all_gather_linear,
    fake_impl=_all_gather_linear_fake,
)
direct_register_custom_op(
    op_name="ergo_sp_linear_reduce_scatter",
    op_func=_linear_reduce_scatter,
    fake_impl=_linear_reduce_scatter_fake,
)


def sp_all_gather_linear(
    x: torch.Tensor, layer: LinearBase, num_tokens: int, rows: tuple[int, int]
) -> torch.Tensor:
    """The first `num_tokens` rows of the all-gathered shard `x` through a
    layer bound by `bind_all_gather_linear`; from the threshold on, the gather
    overlaps the GEMM."""
    return torch.ops.vllm.ergo_sp_all_gather_linear(
        x, layer.prefix, num_tokens, *rows, layer.weight.shape[0]
    )


def sp_linear_reduce_scatter(
    x: torch.Tensor, layer: LinearBase, min_rows: int
) -> torch.Tensor:
    """This rank's token shard of the summed output of a layer bound by
    `bind_linear_reduce_scatter`; from the threshold on, one GEMM-RS kernel:
    each rank's BF16 partial, summed in FP32 by multimem loads and rounded
    once."""
    return torch.ops.vllm.ergo_sp_linear_reduce_scatter(
        x, layer.prefix, min_rows, layer.output_size
    )
