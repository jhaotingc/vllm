# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DFlash drafter's BF16 GEMMs on FlashInfer's warp split-K (SM90).

At the specialized decode's batch sizes the drafter's GEMMs are a weight
stream: (k + 1) rows per request against 117 MB of BF16 weights per layer, plus
the context projections (`fc`, 67 MB, and the fused K/V copy, 50 MB). On H200 at
8 rows cuBLAS streams them at 43-74% of HBM bandwidth (96 CTAs on 132 SMs, and a
split-K reduce kernel after `fc`, `o_proj` and `down_proj`). FlashInfer's warp
split-K (`flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk`, also behind
GLM-5.2's decode GEMMs) streams them at 63-85% and reduces in-kernel.

`TACTICS` holds the tactic measured per weight shape `(N, K)` and row count on
one H200 (CUDA graph replay, cold L2, PDL on), each kept only where it beat
cuBLAS by at least 5%. A row count `m` runs the tactic of the smallest measured
count `>= m`; past the largest one, or for any shape or layout the table does
not hold, cuBLAS runs. Precision: BF16 operands, FP32 accumulation, one BF16
rounding, as cuBLAS; only the summation order differs.
"""

import functools
from typing import Any

import torch
from torch import nn

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.platforms import current_platform

logger = init_logger(__name__)

# `WarpSplitKTactic` fields: (output_tile, token_tile, k_tile, stages, b_loader_warps).
Tactic = tuple[int, int, int, int, int]

# (N, K) -> {rows: tactic}, measured on H200 at 8, 16 and 32 rows. The drafter's
# shapes: fc (2048, 16384), the fused context K/V and gate_up (12288, 2048),
# qkv (6144, 2048), o_proj (2048, 4096), down (2048, 6144). Cold-L2 time per
# call against cuBLAS, us: 8 rows fc 17.4 / 21.4, K/V and gate_up 13.5 / 15.0,
# qkv 7.9 / 9.5, o_proj 5.9 / 8.6, down 8.0 / 10.8. At 32 rows cuBLAS wins on the
# two 2048-wide-K shapes with N >= 6144, which keep no 32-row entry.
TACTICS: dict[tuple[int, int], dict[int, Tactic]] = {
    (2048, 16384): {
        8: (16, 8, 256, 9, 1),
        16: (32, 16, 256, 9, 2),
        32: (16, 32, 256, 9, 2),
    },
    (12288, 2048): {
        8: (16, 8, 256, 2, 2),
        16: (32, 16, 256, 4, 2),
    },
    (6144, 2048): {
        8: (16, 8, 128, 8, 1),
        16: (32, 16, 256, 4, 2),
    },
    (2048, 4096): {
        8: (16, 8, 256, 16, 2),
        16: (16, 16, 256, 13, 2),
        32: (16, 32, 256, 9, 2),
    },
    (2048, 6144): {
        8: (16, 8, 128, 15, 1),
        16: (32, 16, 256, 9, 2),
        32: (16, 32, 256, 9, 2),
    },
}


@functools.cache
def _warp_splitk_module() -> Any | None:
    try:
        from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk
    except Exception as exc:
        logger.warning_once("DFlash drafter GEMMs on cuBLAS: %s", exc)
        return None
    return dense_bf16_gemm_warp_splitk


def plan_for(n: int, k: int) -> dict[int, Tactic] | None:
    """`{rows: tactic}` for every row count the warp split-K serves for an
    `(N, K)` weight, or None (cuBLAS for every row count)."""
    measured = TACTICS.get((n, k))
    if (
        measured is None
        or envs.VLLM_BATCH_INVARIANT
        or not current_platform.is_device_capability((9, 0))
        or _warp_splitk_module() is None
    ):
        return None
    swept = sorted(measured)
    return {
        m: measured[next(s for s in swept if s >= m)] for m in range(1, swept[-1] + 1)
    }


def _row_major_bf16(t: torch.Tensor) -> bool:
    return (
        t.dim() == 2
        and t.dtype == torch.bfloat16
        and t.is_cuda
        and t.stride() == (t.shape[1], 1)
        and t.data_ptr() % 32 == 0
    )


def run(
    x: torch.Tensor, weight: torch.Tensor, plan: dict[int, Tactic] | None
) -> torch.Tensor | None:
    """`x @ weight.T` on the warp split-K tactic of `x`'s row count, or None:
    the caller then runs its own GEMM."""
    if plan is None or x.dim() != 2:
        return None
    tactic = plan.get(x.shape[0])
    if (
        tactic is None
        or not _row_major_bf16(x)
        or not _row_major_bf16(weight)
        or x.shape[1] != weight.shape[1]
        or x.device != weight.device
    ):
        return None
    module = _warp_splitk_module()
    if module is None:
        return None
    out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    return module.run_warp_splitk_dense(
        x, weight.t(), out, pdl=True, tactic=module.WarpSplitKTactic(*tactic)
    )


def warm_up(weight: torch.Tensor, plan: dict[int, Tactic] | None) -> None:
    """Build every tactic of `plan` (FlashInfer caches each, in process and on
    disk) with one eager call per tactic, so CUDA graph capture never builds."""
    if plan is None:
        return
    assert not torch.cuda.is_current_stream_capturing()
    rows = {}
    for m, tactic in plan.items():
        rows.setdefault(tactic, m)
    for m in rows.values():
        x = torch.zeros(m, weight.shape[1], dtype=weight.dtype, device=weight.device)
        run(x, weight, plan)


class DraftLinearMethod(UnquantizedLinearMethod):
    """An unquantized BF16 linear without bias on the warp split-K at the row
    counts `plan` holds; the stock method otherwise."""

    def __init__(self, plan: dict[int, Tactic]) -> None:
        super().__init__()
        self.plan = plan

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is None:
            out = run(x, layer.weight, self.plan)
            if out is not None:
                return out
        return super().apply(layer, x, bias)


def install(module: nn.Module) -> int:
    """Route every unquantized 2-D BF16 linear under `module` whose shape
    `TACTICS` holds through `DraftLinearMethod`, and build its tactics.
    Idempotent. Returns how many linears run on it."""
    count = 0
    for child in module.modules():
        if not isinstance(child, LinearBase):
            continue
        method = child.quant_method
        weight = getattr(child, "weight", None)
        if weight is None or weight.dim() != 2 or weight.dtype != torch.bfloat16:
            continue
        if type(method) is UnquantizedLinearMethod:
            plan = plan_for(*weight.shape)
            if plan is None:
                continue
            child.quant_method = method = DraftLinearMethod(plan)
        if isinstance(method, DraftLinearMethod):
            warm_up(weight, method.plan)
            count += 1
    return count
