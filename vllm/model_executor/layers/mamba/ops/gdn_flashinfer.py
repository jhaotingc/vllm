# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer's ReplaySSM verify kernel for Gated DeltaNet speculative decoding.

With `--mamba-backend flashinfer --use-replayssm --mamba-ssm-cache-dtype
float16` and 3 or 7 speculative tokens, the GDN verify step runs FlashInfer's
CuTe DSL kernel `gdn_decode_bf16_wy_ucache_flush.gated_delta_rule_mtp_ucache_flush`,
the one TensorRT-LLM selects, on the `(d, k, g)` rings of the GDN ReplaySSM
page. The kernel reads the ring cursors and leaves the commit to the runner,
which advances them after rejection sampling with the same flush predicate as
the Triton kernel (`gdn_replayssm`). Every other setup falls back to the Triton
backend (`flashinfer_gdn_replay_unsupported_reason`).
"""

import contextlib
import functools
import importlib.util
import os
import sys
from collections.abc import Iterator
from types import ModuleType
from typing import TYPE_CHECKING

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Ring rows of the kernel (RING_SLOTS) and the replay rows it folds at most
# (W_RING).
FLASHINFER_GDN_RING_LEN = 32
FLASHINFER_GDN_MAX_HISTORY = 16
# Speculative tokens per step it verifies natively. Its UMMA backend needs
# contiguous state pools, so vLLM's block-strided pages always run HMMA.
FLASHINFER_GDN_NUM_SPECULATIVE_TOKENS = (3, 7)

_RING_MODULE = "flashinfer.gdn_kernels.gdn_decode_bf16_wy_ucache_flush"


def flashinfer_gdn_replay_unsupported_reason(vllm_config: "VllmConfig") -> str | None:
    """Why FlashInfer cannot verify the GDN draft window, or None.

    Applies to models with Gated DeltaNet layers under `--mamba-backend
    flashinfer`; the config falls back to the Triton backend on a reason.
    """
    cache_config = vllm_config.cache_config
    if not cache_config.use_replayssm:
        return "needs --use-replayssm"
    if cache_config.mamba_ssm_cache_dtype != "float16":
        return (
            "needs --mamba-ssm-cache-dtype float16, "
            f"got {cache_config.mamba_ssm_cache_dtype}"
        )
    num_spec = vllm_config.num_speculative_tokens
    if num_spec not in FLASHINFER_GDN_NUM_SPECULATIVE_TOKENS:
        return (
            "verifies 4 or 8 tokens per step and needs num_speculative_tokens "
            f"3 or 7, got {num_spec}"
        )
    if cache_config.replayssm_buffer_len > FLASHINFER_GDN_MAX_HISTORY:
        return (
            f"replays at most {FLASHINFER_GDN_MAX_HISTORY} rows, got "
            f"--replayssm-buffer-len {cache_config.replayssm_buffer_len}"
        )
    model_config = vllm_config.model_config
    if model_config.dtype != torch.bfloat16:
        return f"needs bfloat16 activations, got {model_config.dtype}"
    hf_config = model_config.hf_text_config
    head_dims = (hf_config.linear_key_head_dim, hf_config.linear_value_head_dim)
    if head_dims != (128, 128):
        return f"needs 128-dim key and value heads, got {head_dims}"
    if not (
        current_platform.is_cuda()
        and (
            current_platform.is_device_capability(90)
            or current_platform.is_device_capability_family(100)
        )
    ):
        return "needs an SM90 or SM100 GPU"
    if importlib.util.find_spec("flashinfer") is None:
        return "needs FlashInfer"
    return None


@contextlib.contextmanager
def _patched_env(env: dict[str, str]) -> Iterator[None]:
    saved = {name: os.environ.get(name) for name in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@functools.cache
def flashinfer_gdn_replay_module(
    state_dtype: torch.dtype, ring_dtype: torch.dtype
) -> ModuleType:
    """FlashInfer's ReplaySSM module compiled for these state and ring dtypes.

    The module fixes its dtypes from GDN_UCACHE_* environment variables when it
    is imported, and `flashinfer.gdn_kernels` imports it eagerly. A module
    loaded with other dtypes is left alone and a private copy is loaded from
    the same file.
    """
    env = {
        "GDN_UCACHE_IO_DTYPE": "bf16",
        "GDN_UCACHE_STATE_DTYPE": "fp16" if state_dtype == torch.float16 else "",
        "GDN_UCACHE_RING_DTYPE": "fp16" if ring_dtype == torch.float16 else "",
    }
    module = sys.modules.get(_RING_MODULE)
    if module is None:
        with _patched_env(env):
            module = importlib.import_module(_RING_MODULE)
    if (
        torch.bfloat16,
        state_dtype,
        ring_dtype,
    ) != (module.IO_TORCH, module.ST_TORCH, module.RING_TORCH):
        name = (
            f"{_RING_MODULE}_vllm_{str(state_dtype).removeprefix('torch.')}"
            f"_{str(ring_dtype).removeprefix('torch.')}"
        )
        spec = importlib.util.spec_from_file_location(name, module.__file__)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        with _patched_env(env):
            spec.loader.exec_module(module)
    if module.RING_SLOTS != FLASHINFER_GDN_RING_LEN:
        raise RuntimeError(
            f"expected a {FLASHINFER_GDN_RING_LEN}-row ring, got {module.RING_SLOTS}"
        )
    # q/k/v are column slices of one packed buffer and the pools are
    # block-strided pages: read both in place. Read on every call.
    setattr(module, "_STRIDED_QKV", True)  # noqa: B010
    return module


def _aligned(t: torch.Tensor, alignment: int = 16) -> torch.Tensor:
    """FlashInfer's CuTe kernels need aligned base addresses."""
    if t.data_ptr() % alignment == 0:
        return t
    return t.clone(memory_format=torch.contiguous_format)


def flashinfer_gdn_replay_verify(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    slots: torch.Tensor,
    hist_len: torch.Tensor,
    ring_start: torch.Tensor,
    out: torch.Tensor,
    *,
    num_k_heads: int,
    head_k_dim: int,
    logical_window: int,
    scale: float,
) -> None:
    """ReplaySSM verify of `T` tokens per row (see `gdn_replayssm_verify`).

    `mixed_qkv` holds the post-conv rows `[rows * T, 2*H*K + HV*V]` and `a`/`b`
    the raw gates `[rows * T, HV]`; FlashInfer applies the gating and the q/k
    L2 norm. `slots`, `hist_len` and `ring_start` are per row (see
    `flashinfer_gdn_replay_cursors`); rows with slot -1 are skipped. The rings
    `d_cache [slots, HV, 32, V]`, `k_cache [slots, H, 32, K]` and
    `g_cache [slots, HV, 32]` follow the tracker contract: rows live at
    `(ring_start + j) % 32`, and a row flushes when `hist_len + T` exceeds
    `logical_window`. `out` is `[rows, T, HV, V]`.
    """
    num_rows, num_tokens, num_v_heads, head_v_dim = out.shape
    module = flashinfer_gdn_replay_module(state.dtype, d_cache.dtype)
    key_dim = num_k_heads * head_k_dim
    rows = (num_rows, num_tokens)
    q = mixed_qkv[:, :key_dim].view(*rows, num_k_heads, head_k_dim)
    k = mixed_qkv[:, key_dim : 2 * key_dim].view(*rows, num_k_heads, head_k_dim)
    v = mixed_qkv[:, 2 * key_dim :].view(*rows, num_v_heads, head_v_dim)
    module.gated_delta_rule_mtp_ucache_flush(
        A_log=A_log,
        a=_aligned(a.view(*rows, num_v_heads)),
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        b=_aligned(b.view(*rows, num_v_heads)),
        initial_state_source=state,
        initial_state_indices=slots,
        use_qk_l2norm_in_kernel=True,
        scale=scale,
        output=out,
        k_cache=k_cache,
        u_cache=d_cache,
        g_cache=g_cache,
        hist_len=hist_len,
        cache_base=ring_start,
        flush_min=logical_window - num_tokens + 1,
        # vLLM's runner commits the cursors after rejection sampling.
        restart_hist_on_flush=False,
    )


@triton.jit
def _replay_cursors_kernel(
    slots,
    stride_slots,
    tracker_start,
    tracker_committed,
    out_slots,
    out_hist_len,
    out_ring_start,
    num_rows,
    NULL_SLOT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < num_rows
    slot = tl.load(slots + rows * stride_slots, mask=mask, other=NULL_SLOT)
    live = mask & (slot != NULL_SLOT)
    tl.store(out_slots + rows, tl.where(live, slot, -1), mask=mask)
    tl.store(
        out_hist_len + rows,
        tl.load(tracker_committed + slot, mask=live, other=0),
        mask=mask,
    )
    tl.store(
        out_ring_start + rows,
        tl.load(tracker_start + slot, mask=live, other=0),
        mask=mask,
    )


_cursor_buffers: dict[int, torch.Tensor] = {}


def flashinfer_gdn_cursor_buffer(
    tracker_start: torch.Tensor, max_rows: int
) -> torch.Tensor:
    """`[3, max_rows]` int32 cursor rows shared by the layers of the cache
    group that owns `tracker_start` (the group's layers share its trackers)."""
    key = tracker_start.data_ptr()
    buf = _cursor_buffers.get(key)
    if buf is None or buf.size(1) < max_rows:
        # A multiple of 8 keeps every row 32-byte aligned for FlashInfer.
        buf = torch.zeros(
            3, -(-max_rows // 8) * 8, dtype=torch.int32, device=tracker_start.device
        )
        _cursor_buffers[key] = buf
    return buf


def flashinfer_gdn_replay_cursors(
    slots: torch.Tensor,
    tracker_start: torch.Tensor,
    tracker_committed: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Gather the per-slot ring trackers into the per-row cursors FlashInfer
    reads: `out[0]` slots, `out[1]` hist_len and `out[2]` ring_start. Padded
    rows get slot -1."""
    num_rows = slots.size(0)
    assert out.size(1) >= num_rows
    out_slots, hist_len, ring_start = out[0], out[1], out[2]
    if num_rows:
        block = 128
        _replay_cursors_kernel[(triton.cdiv(num_rows, block),)](
            slots,
            slots.stride(0),
            tracker_start,
            tracker_committed,
            out_slots,
            hist_len,
            ring_start,
            num_rows,
            NULL_SLOT=NULL_BLOCK_ID,
            BLOCK=block,
        )
