# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A loaded block-FP8 `LinearBase` run on the SM90 decode GEMMs.

The per-op path of the specialized decode (and the PDL-chained comparison
arm) calls a dense projection as `BlockFp8Linear(layer)(x)`: `x` is the bf16
activation or a `QuantizedActivation` the preceding norm already produced.
The layer's weights are read in place, after the engine's own weight
processing, so the GEMM sees exactly the weights and scales the stock linear
does (including any power-of-two rescaling the engine applied); only the
128x128 block scales are copied once, to a contiguous fp32 table.
"""

import dataclasses
from collections.abc import Sequence
from functools import cache

import torch

from vllm.logger import init_logger

from .block_fp8 import BLOCK, GemmConfig, block_fp8_gemm
from .persistent import PersistentConfig, persistent_gemm

logger = init_logger(__name__)

MAX_TOKENS = 1024

# Shared memory one CTA may opt into on SM90.
SMEM_LIMIT = 227 * 1024

# The engine's dense block-FP8 linear (FlashInfer + DeepGEMM) quantizes
# activations by M: below this many rows FlashInfer's swap-AB GEMM quantizes
# them with fp32 scales; from it, DeepGEMM takes UE8M0 scales when the engine
# uses UE8M0 at all.
UE8M0_MIN_TOKENS = 32


def _block_t(tokens: int) -> int:
    """Token tile: the power of two >= tokens, 8..128 (few compiled variants)."""
    return min(128, max(8, 1 << (tokens - 1).bit_length()))


def default_config(tokens: int, n: int, k: int, sms: int):
    """`(kind, config)` for `tokens x k @ (n x k)^T`.

    Up to one token tile per CTA, every SM streams weights: the per-tile grid
    kernel when its tiles (with split-K) cover the SMs in about one wave, the
    persistent stream-K kernel otherwise."""
    bt = _block_t(tokens)
    rows = 2 if bt >= 64 else 1
    row_tiles = -(-n // (64 * rows))
    token_tiles = -(-tokens // bt)
    k_tiles = k // BLOCK
    tiles = row_tiles * token_tiles
    for split in (1, 2, 4, 8):
        if split > k_tiles // 2 and split > 1:
            break
        ctas = tiles * split
        if sms * 0.9 <= ctas <= sms:
            stages = max(2, min(16, k_tiles // split))
            return "grid", GemmConfig(
                row_wgs=rows, block_t=bt, stages=stages, split_k=split
            )
        if ctas > sms:
            break
    per_stage = 64 * rows * BLOCK + bt * BLOCK + 128
    stages = min(16, (216 * 1024 - 4096) // per_stage)
    return "persistent", PersistentConfig(row_wgs=rows, block_t=bt, stages=stages)


def _smem_bytes(kind: str, config, k: int) -> int:
    if kind == "tm":
        return config.smem_bytes(k)
    if kind == "qx":
        return config.smem_bytes_k(k)
    return config.smem_bytes()


@cache
def _resident_clusters(device_index: int, ctas: int) -> int:
    """Clusters of `ctas` CTAs the device runs at once, counted at one CTA an
    SM (conservative for smaller CTAs). 0 when no GPC has `ctas` SMs, as on a
    small MIG slice."""
    import cutlass.utils

    with torch.accelerator.device_index(device_index):
        return cutlass.utils.HardwareInfo(device_index).get_max_active_clusters(ctas)


def cluster_unfit(kind: str, config, k: int, device_index: int) -> str | None:
    """Why `config` cannot launch on the device, or None. The split-K CTAs
    of a tile (and its row peers) form one thread-block cluster, which the
    hardware places inside one GPC; the persistent kernel launches none."""
    if kind == "persistent":
        return None
    ctas = config.split_k * getattr(config, "cluster_r", 1)
    if ctas == 1 or _resident_clusters(device_index, ctas) > 0:
        return None
    return (
        f"a cluster of {ctas} CTAs x {_smem_bytes(kind, config, k) // 1024} KB "
        "of shared memory does not fit this device"
    )


def fit_smem(kind: str, config, k: int):
    """`config`, shortened until it fits `SMEM_LIMIT`.

    The ring loses stages first (down to 2, the wgmma window, and for the
    tokens-as-M kernel the stages its epilogue stages the tile in); then
    split-K halves, and its receive buffer with it. A dispatch table row
    measured with a smaller split-K buffer then runs a stage shorter instead
    of failing at startup. Rows that fit are returned unchanged, and a
    shorter ring computes the same bits."""
    if kind == "grid":
        floor = max(2, config.window)
    elif kind == "tm":
        floor = max(2, config.window, -(-2 * (config.block_n + 8) // BLOCK))
    else:
        return config  # the persistent kernel sizes its ring from the limit
    while _smem_bytes(kind, config, k) > SMEM_LIMIT:
        if config.stages > floor:
            config = dataclasses.replace(config, stages=config.stages - 1)
        elif config.split_k > 1:
            config = dataclasses.replace(config, split_k=config.split_k // 2)
        else:
            break  # the kernel's own validation names the overflow
    return config


def _widths(tokens: list[int]) -> str:
    if len(tokens) == 1:
        return str(tokens[0])
    return f"{tokens[0]}..{tokens[-1]} ({len(tokens)} widths)"


def _block_scale(layer) -> torch.Tensor | None:
    for name in ("weight_scale_inv", "weight_scale"):
        scale = getattr(layer, name, None)
        if isinstance(scale, torch.Tensor) and scale.ndim == 2:
            return scale
    return None


class BlockFp8Linear:
    """`out[M, N] = x[M, K] @ W[N, K]^T` for one loaded block-FP8 linear."""

    def __init__(self, layer, dispatch=None, fp32_scales_only: bool = False):
        reasons = self.unsupported(layer, fp32_scales_only=fp32_scales_only)
        if reasons:
            raise ValueError("; ".join(reasons))
        self.weight = layer.weight
        self.n, self.k = self.weight.shape
        scale = _block_scale(layer)
        assert scale is not None  # checked by unsupported()
        # A few hundred floats: a contiguous fp32 copy whatever the engine's
        # layout for its own kernel.
        self.weight_scale = scale.float().contiguous()
        props = torch.cuda.get_device_properties(self.weight.device)
        self.sms = props.multi_processor_count
        self.dispatch = dispatch or default_config
        from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

        # Whether the engine uses UE8M0 activation scales at all; the format
        # at a given M is `scale_ue8m0(M)`.
        self.ue8m0 = bool(is_deep_gemm_e8m0_used())
        self.fp32_scales_only = fp32_scales_only

    @staticmethod
    def unsupported(
        layer,
        tokens: Sequence[int] = (),
        dispatch=None,
        fp32_scales_only: bool = False,
    ) -> list[str]:
        """Why the layer cannot run on these GEMMs, or []. With `tokens`
        (the captured widths), also every config `dispatch` selects at them
        that is not valid or cannot launch on the layer's device, so startup
        refuses by name instead of the first launch failing.
        `fp32_scales_only` is for callers whose activation quantization is
        fp32-scaled at every M: they refuse while the engine uses UE8M0
        activation scales instead of serving another precision."""
        reasons = []
        if fp32_scales_only:
            from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

            if is_deep_gemm_e8m0_used():
                reasons.append(
                    "the engine uses UE8M0 activation scales "
                    "(VLLM_USE_DEEP_GEMM_E8M0); this path takes fp32 scales only"
                )
        weight = getattr(layer, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.dtype != torch.float8_e4m3fn:
            return reasons + ["weight is not float8_e4m3fn"]
        if weight.ndim != 2 or weight.stride(1) != 1:
            reasons.append("weight is not a K-major [N, K] matrix")
        n, k = weight.shape
        if n % BLOCK or k % BLOCK:
            reasons.append(f"[N, K] = [{n}, {k}] is not a multiple of {BLOCK}")
        if tuple(getattr(layer, "weight_block_size", None) or ()) != (BLOCK, BLOCK):
            reasons.append("not 128x128 block quantized")
        scale = _block_scale(layer)
        if scale is None or not scale.is_floating_point():
            reasons.append("no floating-point block scales")
        elif tuple(scale.shape) != (n // BLOCK, k // BLOCK):
            reasons.append(f"block scales {tuple(scale.shape)} are not [N/128, K/128]")
        if getattr(layer, "bias", None) is not None:
            reasons.append("bias")
        if reasons or not tokens:
            return reasons
        linear = BlockFp8Linear(layer, dispatch, fp32_scales_only)
        failing: dict[str, list[int]] = {}
        for m in sorted(set(tokens)):
            try:
                reason = linear._config_reason(*linear.config(m))
            except ValueError as e:
                reason = str(e)
            if reason:
                failing.setdefault(reason, []).append(m)
        return [
            f"[N, K] = [{n}, {k}] at {_widths(ms)} tokens: {reason}"
            for reason, ms in failing.items()
        ]

    def config(self, tokens: int):
        if not 1 <= tokens <= MAX_TOKENS:
            raise ValueError(f"{tokens} tokens: the decode GEMM takes 1..{MAX_TOKENS}")
        kind, config = self.dispatch(tokens, self.n, self.k, self.sms)
        fitted = fit_smem(kind, config, self.k)
        if fitted != config:
            # Once per dispatch row (the message does not name the token count).
            logger.info_once(
                "Qwen3.5 decode GEMM [N, K] = [%d, %d]: %s config %s does not fit "
                "%d B of shared memory; it runs with stages=%d, split_k=%d.",
                self.n,
                self.k,
                kind,
                repr(config),
                SMEM_LIMIT,
                fitted.stages,
                fitted.split_k,
            )
        return kind, fitted

    def _config_reason(self, kind: str, config) -> str | None:
        """Why a dispatched config cannot run here, or None."""
        try:
            if kind == "tm":
                config.validate(self.k)
            else:
                config.validate()
        except AssertionError as e:
            return f"the {kind} config {config} is not valid ({e})"
        device = self.weight.device.index
        if device is None:
            device = torch.accelerator.current_device_index()
        unfit = cluster_unfit(kind, config, self.k, device)
        if unfit:
            return f"the {kind} config {config}: {unfit}"
        return None

    def check(self, tokens: int) -> None:
        """Raise a ValueError naming the shape, the token count and the
        config if the config `tokens` dispatches to is not valid (e.g. a
        dispatch row that does not fit shared memory even shortened) or its
        cluster cannot launch on this device."""
        reason = self._config_reason(*self.config(tokens))
        if reason:
            raise ValueError(
                f"[N, K] = [{self.n}, {self.k}] at {tokens} tokens: {reason}"
            )

    def prepare(self, tokens: Sequence[int]) -> None:
        """Check, then compile, every variant `tokens` dispatches to (and size
        the persistent workspace) before CUDA graph capture."""
        dev = self.weight.device
        for m in sorted(set(tokens)):
            self.check(m)
        for m in sorted(set(tokens)):
            x = torch.zeros(m, self.k, dtype=torch.bfloat16, device=dev)
            self(x)
        torch.accelerator.synchronize(dev)

    def scale_ue8m0(self, tokens: int) -> bool:
        """The activation scale format the engine's own linear uses at
        `tokens` rows: UE8M0 from `UE8M0_MIN_TOKENS` rows when the engine uses
        UE8M0, fp32 below. Every site that quantizes this layer's input calls
        it, so the specialized path keeps the engine's precision at every M."""
        return self.ue8m0 and tokens >= UE8M0_MIN_TOKENS

    def quantize(self, x: torch.Tensor):
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            per_token_group_quant_fp8,
        )

        return per_token_group_quant_fp8(
            x,
            BLOCK,
            column_major_scales=True,
            tma_aligned_scales=True,
            use_ue8m0=self.scale_ue8m0(x.numel() // x.shape[-1]),
        )

    def __call__(self, x, out: torch.Tensor | None = None) -> torch.Tensor:
        """`x`: bf16 `[M, K]`, or a `QuantizedActivation` with per-token
        128-group scales stored tokens-contiguous (`column_major_scales`)."""
        if isinstance(x, torch.Tensor):
            x_q, x_scale = self.quantize(x)
        else:
            x_q, x_scale = x.data, x.scale
        x_q = x_q.reshape(-1, self.k)
        kind, config = self.config(x_q.shape[0])
        gemm = persistent_gemm if kind == "persistent" else block_fp8_gemm
        return gemm(x_q, x_scale, self.weight, self.weight_scale, config, out=out)
