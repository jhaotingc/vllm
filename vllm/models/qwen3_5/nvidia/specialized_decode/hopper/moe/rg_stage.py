# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MoE block in two launches per layer at 32 to 128 tokens a step (`RgMoe`).

Launch 1 is the front (`front.py`'s standalone kernel): s = x + residual, the
Gemma RMSNorm of s, the router GEMM, the shared expert's gate logit, softmax
top-8, the FP8 activation rows (per-token groups of 128 columns, float32
scales) and `moe_align_block_size`'s tables for blocks of 16 rows, with the
shared expert as id 256 in slot 8 of every token and the sigmoid of its gate
logit as its weight. It writes bf16(s), the next residual.

Launch 2, behind one programmatic dependent launch edge, is
`gmm/routed_gmm.py`'s persistent kernel: every routed and shared expert's
gate/up projection, SiLU-mul and FP8 re-quantization (float32 scales), down
projection, and the weighted sum of each token's nine slots in float32 in slot
order, rounded once to bf16. The shared expert's weights are read in place
from its own module. Its output is the whole block: there is no separate expert
sum or shared-expert add.

It serves the token counts in `FORMS` (DFlash with 7 draft tokens at 4, 8 and
16 requests) with float32 activation scales; any other token count or
deployment is refused at startup, with every reason named (`MkMoe`'s checks of
the weights, router and norm, plus the front's and this kernel's device
limits).
"""

from typing import Any

import cuda.bindings.driver as cuda
import torch
from cutlass import Float32, Int32

from ...runtime.stages import Stage
from . import front as fr
from .gmm import routed_gmm as rg
from .stage import MkMoe, _block

# Shared memory the driver reserves per CTA on SM90.
_RESERVED_SMEM_PER_CTA = 1024

# The experts kernel's build at each token count it serves (`rg.config`
# names): a 4-stage ring of 128 x 128 weight tiles, 8 edge warps, the float32
# slot-order sum, L2 evict-first weight loads, the shared expert in place.
FORMS = {
    32: "s4-w8-f32-ef-sx",
    64: "s4-w8-f32-ef-sx",
    128: "s4-w8-f32-ef-sx",
}


def _front_config(tokens: int) -> "fr.WideConfig":
    # The pair input, global tables and the merged fast rank (the form the
    # experts kernel's two-launch path was checked on).
    return fr.WideConfig(
        tokens=tokens, fast_rank=True, merge_rank=True, tables=True, pair=True
    )


class _PairFront(fr.MoEFrontWide):
    """The standalone front writing bf16(x + r) into the caller's tensor.

    The outputs' own `rout` rows are shared by every layer; the next layer's
    mixer may update the residual it is handed in place, and the front reads
    `r` while it writes `rout`, so each call gets a fresh `rout` (as `MkMoe`
    gives its kernel)."""

    def run(self, x: torch.Tensor, r: torch.Tensor, rout: torch.Tensor, config):
        compiled = fr.compile_front(config, x.device)
        stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        compiled(
            fr.to_cute(x),
            *self._head,
            *self._tail,
            Float32(self.eps),
            Int32(0),
            fr.to_cute(r),
            fr.to_cute(rout),
            stream,
        )


class RgMoe(Stage):
    """The MoE block, post-attention norm through the expert sum, as the
    front and one persistent experts kernel per layer and step."""

    # Both kernels' CTAs wait on each other's counters and rows.
    needs_all_sms = True

    @classmethod
    def unsupported(cls, layer):
        # The same weights, router, norm and activation-scale format as `MkMoe`.
        return MkMoe.unsupported(layer)

    def __init__(self, decode, layer, tokens):
        super().__init__(decode, layer, tokens)
        self._fr: _PairFront | None = None
        self._w: tuple[Any, ...] | None = None
        self._nctas: int | None = None

    def _parts(self):
        """The layer's front (on the decode's shared front workspace and
        outputs: one launch at a time) and its experts' operands."""
        if self._fr is None:
            norm = self.layer.post_attention_layernorm
            dev = norm.weight.device
            b = _block(self.layer.mlp)
            ws = self.decode.shared.get(
                ("moe.rg", "front ws"), lambda: fr.WideWorkspace(dev)
            )
            outs = self.decode.shared.get(
                ("moe.rg", "front outs"), lambda: fr.WideOutputs(dev)
            )
            self._fr = _PairFront(
                b.router_w, b.keep[0], norm.weight, norm.variance_epsilon, ws, outs
            )
            # (w13, its scales, w2, its scales), then the shared expert's
            # gate/up, its scales, down, its scales: all read in place.
            self._w = (b.w13, b.w13_s, b.w2, b.w2_s, tuple(b.keep[1:5]))
            self._nctas = torch.cuda.get_device_properties(dev).multi_processor_count
        return self._fr, self._w

    def prepare_kv(self):
        reasons = []
        for tokens in self.tokens:
            if tokens not in FORMS:
                reasons.append(
                    f"{tokens}-token steps (the two-launch MoE serves "
                    f"{', '.join(map(str, FORMS))} tokens a step)"
                )
        norm = self.layer.post_attention_layernorm
        dev = norm.weight.device
        b = _block(self.layer.mlp)
        reasons += fr.MoEFrontWide.unsupported(
            b.router_w,
            b.keep[0],
            norm.weight,
            tokens=[t for t in self.tokens if t in FORMS],
            device=dev,
        )
        p = torch.cuda.get_device_properties(dev)
        for tokens in self.tokens:
            if tokens not in FORMS:
                continue
            cfg = rg.config(FORMS[tokens])
            smem = cfg.smem_bytes()
            optin = getattr(p, "shared_memory_per_block_optin", None)
            if optin is not None and smem > optin:
                reasons.append(
                    f"{tokens} tokens: the experts kernel's {smem} B of shared "
                    f"memory per CTA > the {optin} B opt-in limit"
                )
            per_sm = getattr(p, "shared_memory_per_multiprocessor", None)
            if per_sm is not None and smem + _RESERVED_SMEM_PER_CTA > per_sm:
                reasons.append(
                    f"{tokens} tokens: the experts kernel's {smem} + "
                    f"{_RESERVED_SMEM_PER_CTA} B of shared memory > {per_sm} B "
                    "per SM (one CTA per SM)"
                )
            if p.max_threads_per_multi_processor < cfg.threads():
                reasons.append(
                    f"the experts kernel's {cfg.threads()} threads > "
                    f"{p.max_threads_per_multi_processor} per SM"
                )
        return list(dict.fromkeys(reasons))

    def warmup(self):
        # Compiles both kernels (once per token count, shared by every layer)
        # and runs them once, eagerly, on random rows (distinct router
        # logits, so the top-8 takes its usual path rather than a tie).
        norm = self.layer.post_attention_layernorm
        dev = norm.weight.device
        gen = torch.Generator().manual_seed(0)
        for tokens in self.tokens:
            x, r = (
                torch.randn(tokens, fr.HIDDEN, generator=gen)
                .to(device=dev, dtype=torch.bfloat16)
                for _ in range(2)
            )
            self(x, r, None)
        torch.cuda.synchronize(dev)

    def __call__(self, x, residual, step):
        assert residual is not None, "the MoE stage follows the layer's mixer"
        front, (w13, w13_s, w2, w2_s, shared) = self._parts()
        tokens = x.shape[0]
        for t in (x, residual):
            assert t.is_contiguous() and t.data_ptr() % 16 == 0
        out = torch.empty_like(x)
        rout = torch.empty_like(residual)
        # rout <- bf16(x + residual); the rows, routing and tables -> front.outs.
        front.run(x, residual, rout, _front_config(tokens))
        v = front.outs.views(tokens)
        # out <- the MoE block of x + residual (routed and shared experts).
        rg.routed(
            None,
            w13,
            w13_s,
            w2,
            w2_s,
            v["weights"],
            v["ids"],
            out=out,
            cfg=rg.config(FORMS[tokens]),
            a1=(v["xq"], v["xs"]),
            align=(v["sorted"], v["expert_ids"], v["num_post"]),
            nctas=self._nctas,
            shared=shared,
        )
        return out, rout
