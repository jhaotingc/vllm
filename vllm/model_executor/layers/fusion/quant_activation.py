# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A QuantizedActivation is a pre-quantized activation produced by a fused kernel
and consumed directly by a linear layer, letting the layer skip its own input
quantization. A linear advertises the key (and block-scale layout) its kernel
can consume via expose_input_quant_key; the kernel validates and reads the
activation via as_quantized_activation. Producers query the effective
capability through get_input_quant_key, which hides the key when another
consumer branch needs the original activation, or when the producer does not
write the scale layout the kernel reads.
"""

import math
from dataclasses import dataclass, replace

import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    ScaleLayout,
)


@dataclass(slots=True)
class QuantizedActivation:
    """A quantized activation paired with its scale and original metadata.

    The quant_key describes how data and scale are to be interpreted (dtype,
    scale granularity, value packing); scale_layout how block scales are laid
    out in memory, None meaning the consumer kernel's convention. Details
    neither captures, such as activation padding, must follow the consumer
    kernel's convention.

    TODO(mgoin): Name every block-scale layout (e.g. 128x4 swizzled) so None
    only means "no block scales", and encode padding requirements.
    """

    data: torch.Tensor
    scale: torch.Tensor
    orig_dtype: torch.dtype
    orig_shape: torch.Size
    quant_key: QuantKey
    scale_layout: ScaleLayout | None = None
    # For a consumer with a GroupScaleRule: the producer's unquantized output,
    # valid (and data/scale not) when the token count is below the rule's
    # min_rows; at least min(M, min_rows - 1) rows.
    unquantized: torch.Tensor | None = None

    def flatten(self) -> "QuantizedActivation":
        """Return a view with all leading dimensions collapsed into one.

        Scales with one entry per token (per-token or per-group) are flattened
        with the data; per-tensor and pre-flattened (e.g. swizzled) scales are
        kept as they are.
        """
        data, scale, unquantized = self.data, self.scale, self.unquantized
        if data.ndim > 2:
            if scale.ndim == data.ndim:
                scale = scale.view(-1, scale.shape[-1])
            data = data.view(-1, data.shape[-1])
        if unquantized is not None and unquantized.ndim > 2:
            unquantized = unquantized.view(-1, unquantized.shape[-1])
        *lead, hidden = self.orig_shape
        orig_shape = torch.Size((math.prod(lead), hidden))
        return replace(
            self,
            data=data,
            scale=scale,
            orig_shape=orig_shape,
            unquantized=unquantized,
        )

    def weak_ref(self) -> "QuantizedActivation":
        """Return a copy with non-owning tensor references for CUDA graph replay."""
        from vllm.utils.torch_utils import weak_ref_tensor

        return replace(
            self,
            data=weak_ref_tensor(self.data),
            scale=weak_ref_tensor(self.scale),
            unquantized=None
            if self.unquantized is None
            else weak_ref_tensor(self.unquantized),
        )


def expose_input_quant_key(layer: torch.nn.Module, kernel) -> None:
    """Store the kernel's pre-quantized input key and scale layout on the layer.

    This is the bridge from a kernel's input_quant_key() to the layer capability
    that fusion call sites read through get_input_quant_key. The raw key is left
    unset when the kernel quantizes its own input.

    TODO(mgoin): Producers also need the consumer's quantization scales (e.g.
    static input scale, global scale). Expose those here as well so producers
    do not reach into kernel-specific layer attributes.
    """
    key = kernel.input_quant_key()
    if key is not None:
        layer._input_quant_key = key
        layer._input_scale_layout = kernel.input_scale_layout()
        rule = getattr(kernel, "input_group_scale_rule", None)
        layer._input_group_scale_rule = None if rule is None else rule()


@dataclass(frozen=True)
class GroupScaleRule:
    """What a consumer of dynamic group-128 FP8 input (kFp8Dynamic128Sym)
    needs from a producer, by the step's token count M, so that consuming
    the producer's output is bit-exact with the consumer quantizing its own
    bf16 input.

    From min_rows tokens on, the consumer reads FP8 with
    per_token_group_quant_fp8's scales (rounded up to a power of two when
    `ue8m0`), column-major with the column stride rounded up to 4 rows
    (TMA-aligned). Below min_rows it runs its own route on the unquantized
    activation, so the producer writes that instead, to
    QuantizedActivation.unquantized. Producers choose on the device-side M
    (e.g. their grid), not on a traced shape.
    """

    min_rows: int
    ue8m0: bool

    def unquantized_rows(self, num_tokens):
        """Rows to allocate for QuantizedActivation.unquantized."""
        return torch.sym_min(num_tokens, max(self.min_rows - 1, 0))


def get_input_quant_key(
    layer: torch.nn.Module,
    scale_layout: ScaleLayout | None = None,
    *,
    group_scale_rule_aware: bool = False,
) -> QuantKey | None:
    """Return the pre-quantized input key the complete layer can consume, when
    its kernel reads block scales laid out as `scale_layout`.

    A kernel with a GroupScaleRule (get_input_group_scale_rule) is only
    offered to producers that follow it (`group_scale_rule_aware`)."""
    if getattr(layer, "requires_unquantized_input", False):
        return None
    if get_input_scale_layout(layer) != scale_layout:
        return None
    if not group_scale_rule_aware and get_input_group_scale_rule(layer) is not None:
        return None
    return getattr(layer, "_input_quant_key", None)


def get_input_group_scale_rule(layer: torch.nn.Module) -> GroupScaleRule | None:
    """The scale rule the layer's kernel wants for dynamic group-128 FP8
    input; None: per_token_group_quant_fp8 with fp32 scales."""
    return getattr(layer, "_input_group_scale_rule", None)


def get_input_scale_layout(layer: torch.nn.Module) -> ScaleLayout | None:
    """Return the block-scale layout the layer's kernel reads."""
    return getattr(layer, "_input_scale_layout", None)


def as_quantized_activation(
    x: "torch.Tensor | QuantizedActivation",
    expected_key: QuantKey | None,
    expected_layout: ScaleLayout | None = None,
) -> "QuantizedActivation | None":
    """Validate and narrow a pre-quantized activation for a consumer kernel.

    Returns the QuantizedActivation when x is one whose key and scale layout
    match the kernel's declared ones, and None when x is a plain tensor (the
    caller quantizes in-kernel). Raises on a mismatch so a wrongly routed
    activation fails loudly instead of being silently re-quantized.
    """
    if not isinstance(x, QuantizedActivation):
        return None
    assert x.quant_key == expected_key, (
        f"QuantizedActivation key {x.quant_key} != consumer kernel "
        f"input_quant_key {expected_key}"
    )
    assert x.scale_layout == expected_layout, (
        f"QuantizedActivation scale layout {x.scale_layout} != consumer kernel "
        f"input_scale_layout {expected_layout}"
    )
    return x
