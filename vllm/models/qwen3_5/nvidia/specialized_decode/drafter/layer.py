# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DFlash drafter's query pass with each layer's glue inside its GEMMs.

Per layer the stock query pass runs nine kernels around attention:
`fused_add_rms_norm`, `qkv_proj`, the q/k norm + RoPE + KV insert, attention,
`o_proj`, `fused_add_rms_norm`, `gate_up_proj`, `silu_and_mul`, `down_proj`.
Here it runs six, the GEMMs being `hopper/draft/warp_gemm.py` (FlashInfer's
warp split-K with a fused prologue or epilogue):

    qkv     = rmsnorm(residual, input_layernorm) @ W_qkv.T
    q       = q/k norm + RoPE + KV insert (qkv)       (stock fused op)
    o       = attention(q)                             (stock)
    residual += o @ W_o.T                              (residual epilogue)
    act     = silu_mul(rmsnorm(residual, post_attention_layernorm) @ W_gu.T)
    residual += act @ W_down.T                         (residual epilogue)

then `norm(residual)`. The values are the stock chain's: the residual adds and
the SiLU*mul round where the stock ops do, and the RMSNorms use their formula;
only summation orders differ (the GEMM split, the norm's sum of squares).

It runs at up to `MAX_ROWS` (8) query rows, where it is faster than the
`fused` variant's query pass; above that the drafter runs `fused`'s query pass.
Per layer, the four GEMMs with their RMSNorms, residual adds and SiLU*mul
(attention and the q/k glue left out), in a CUDA graph of the six layers on
H200, took in us at 6 / 8 / 12 / 16 rows: `fused` 42.4 / 42.8 / 44.8 / 45.2,
this pass 37.7 / 40.2 / 49.5 / 52.0.

The two GEMMs with the RMSNorm prologue take the tactics in `NORM_TACTICS`,
tuned for the prologue at 6 and 8 rows (fewer rows take the 6-row tactic); the
other two take `linears.TACTICS`, as in `gemm`.
"""

import dataclasses
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.platforms import current_platform
from vllm.utils.torch_utils import _encode_layer_name

from . import linears

if TYPE_CHECKING:
    from ..hopper.draft.warp_gemm import Tactic

logger = init_logger(__name__)

# The most query rows (requests x (1 + draft tokens)) the fused pass serves.
MAX_ROWS = 8

# Warp split-K tactics (output_tile, token_tile, k_tile, stages, B-loader
# warps) of the RMSNorm-prologue GEMMs per weight shape (N, K) and row count,
# measured on H200 at 6 and 8 rows (`Tactic`; `linears.TACTICS` holds those of
# the plain GEMMs).
NORM_TACTICS: dict[tuple[int, int], dict[int, tuple[int, ...]]] = {
    (6144, 2048): {6: (32, 8, 256, 4, 2), 8: (16, 8, 256, 5, 1)},  # qkv_proj
    (12288, 2048): {6: (32, 8, 128, 4, 2), 8: (32, 8, 128, 4, 1)},  # gate_up_proj
}


@dataclasses.dataclass(frozen=True)
class _RowPlan:
    qkv: "Tactic"
    o: "Tactic"
    gate_up: "Tactic"
    down: "Tactic"


def _weight(linear) -> torch.Tensor | None:
    w = getattr(linear, "weight", None)
    if (
        w is None
        or getattr(linear, "bias", None) is not None
        or w.dim() != 2
        or w.dtype != torch.bfloat16
        or not w.is_contiguous()
    ):
        return None
    return w


class FusedQueryPass:
    """The fused query pass of one drafter model, or the reasons it cannot
    run (`build`)."""

    def __init__(self, model, plans: dict[int, _RowPlan], eps: float) -> None:
        self.model = model
        self.plans = plans
        self.eps = eps
        self.max_rows = max(plans)

    @classmethod
    def build(cls, model) -> "FusedQueryPass | list[str]":
        """Validate every layer and compile every kernel (eagerly, before CUDA
        graph capture). Returns the pass or every reason it cannot run."""
        reasons = []
        if not current_platform.is_device_capability((9, 0)):
            reasons.append("a GPU other than SM90")
        if envs.VLLM_BATCH_INVARIANT:
            reasons.append("VLLM_BATCH_INVARIANT")
        try:
            from ..hopper.draft import warp_gemm
        except Exception as exc:  # the CuTe DSL is missing or broken
            reasons.append(f"the fused GEMM is unavailable ({exc})")
            return reasons
        epsilons: set[float] = set()
        shapes: set[tuple[str, tuple[int, ...]]] = set()
        for i, layer in enumerate(model.layers):
            attn, mlp = layer.self_attn, layer.mlp
            if not attn.fuse_qknorm_rope_kv_insert:
                reasons.append(f"layer {i}: the q/k glue is not fused")
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                if type(norm) is not RMSNorm or not norm.has_weight:
                    reasons.append(f"layer {i}: a norm other than a weighted RMSNorm")
                epsilons.add(norm.variance_epsilon)
            for name, linear in (
                ("qkv_proj", attn.qkv_proj),
                ("o_proj", attn.o_proj),
                ("gate_up_proj", mlp.gate_up_proj),
                ("down_proj", mlp.down_proj),
            ):
                w = _weight(linear)
                if w is None:
                    reasons.append(f"layer {i}: {name} is not a contiguous BF16 weight")
                else:
                    shapes.add((name, tuple(w.shape)))
            if type(mlp.act_fn).__name__ != "SiluAndMul":
                reasons.append(f"layer {i}: an activation other than SiLU*mul")
        if len(epsilons) != 1:
            reasons.append(f"RMSNorm epsilons {sorted(epsilons)}")
        if len(shapes) != 4:
            reasons.append("layers of different shapes")
        if reasons:
            return reasons
        (eps,) = epsilons
        shape = dict(shapes)
        tables = {}
        for name, (n, k) in shape.items():
            table = None
            if name in ("qkv_proj", "gate_up_proj"):
                table = NORM_TACTICS.get((n, k))
            if table is None:
                table = linears.TACTICS.get((n, k))
            if table is None or max(table) < MAX_ROWS:
                why = f"no warp split-K tactic for {name} {(n, k)}"
                return [f"{why} up to {MAX_ROWS} rows"]
            tables[name] = table
        max_rows = MAX_ROWS

        def tactic(name, m):
            table = tables[name]
            return warp_gemm.Tactic(*table[min(s for s in table if s >= m)])

        plans = {
            m: _RowPlan(
                qkv=tactic("qkv_proj", m),
                o=tactic("o_proj", m),
                gate_up=tactic("gate_up_proj", m),
                down=tactic("down_proj", m),
            )
            for m in range(1, max_rows + 1)
        }
        fusions = {
            "qkv": ("qkv_proj", "rmsnorm", "store"),
            "o": ("o_proj", "none", "residual"),
            "gate_up": ("gate_up_proj", "rmsnorm", "silu_mul"),
            "down": ("down_proj", "none", "residual"),
        }
        try:
            for m, plan in plans.items():
                for field, (name, prologue, epilogue) in fusions.items():
                    n, k = shape[name]
                    warp_gemm.validate(
                        getattr(plan, field), m, n, k, prologue, epilogue
                    )
        except ValueError as exc:
            return [str(exc)]
        fused = cls(model, plans, eps)
        fused._warm_up()
        return fused

    def _warm_up(self) -> None:
        """Compile every (tactic, fusion) once, eagerly, on scratch tensors."""
        assert not torch.cuda.is_current_stream_capturing()
        layer = self.model.layers[0]
        hidden = layer.input_layernorm.weight.shape[0]
        built = set()
        for m, plan in self.plans.items():
            key = dataclasses.astuple(plan)
            if key in built:
                continue
            built.add(key)
            residual = torch.zeros(m, hidden, dtype=torch.bfloat16, device="cuda")
            self._layer(layer, plan, residual, positions=None)
        torch.accelerator.synchronize()

    def _layer(self, layer, plan, residual, positions) -> None:
        """One layer, updating `residual` in place. Without `positions` (the
        warm-up) attention is skipped and reads zeros."""
        from ..hopper.draft.warp_gemm import draft_gemm

        attn, mlp = layer.self_attn, layer.mlp
        m = residual.shape[0]
        w_qkv = attn.qkv_proj.weight
        qkv = residual.new_empty(m, w_qkv.shape[0])
        draft_gemm(
            residual,
            w_qkv,
            qkv,
            plan.qkv,
            "rmsnorm",
            "store",
            layer.input_layernorm.weight,
            self.eps,
        )
        if positions is None:
            attn_out = residual.new_zeros(m, attn.o_proj.weight.shape[1])
        else:
            q = torch.ops.vllm.dflash_qknorm_rope_kv_insert(
                qkv,
                attn.q_norm.weight,
                attn.k_norm.weight,
                attn.rotary_emb.cos_sin_cache,
                positions,
                attn.q_size,
                attn.q_norm.variance_epsilon,
                _encode_layer_name(attn.attn.layer_name),
            )
            attn_out = attn.attn(q, None, None)
        draft_gemm(attn_out, attn.o_proj.weight, residual, plan.o, "none", "residual")
        w_gu = mlp.gate_up_proj.weight
        act = residual.new_empty(m, w_gu.shape[0] // 2)
        draft_gemm(
            residual,
            w_gu,
            act,
            plan.gate_up,
            "rmsnorm",
            "silu_mul",
            layer.post_attention_layernorm.weight,
            self.eps,
        )
        draft_gemm(act, mlp.down_proj.weight, residual, plan.down, "none", "residual")

    def serves(self, rows: int) -> bool:
        return rows <= self.max_rows

    def __call__(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        model = self.model
        if input_embeds is None:
            # A fresh tensor: the residual stream is updated in it.
            residual = model.embed_input_ids(input_ids)
        else:
            residual = input_embeds.clone()
        plan = self.plans[residual.shape[0]]
        for layer in model.layers:
            self._layer(layer, plan, residual, positions)
        return model.norm(residual)
