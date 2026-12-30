# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 kernels around the gated full attention of the Qwen3.5/3.6
specialized decode: the front (q/k norm, M-RoPE, query FP8 quantization and
the FP8 KV insert in one PDL launch) and the output gate fused with the
o_proj input quantization (`glue`)."""

from .glue import attention_front, gate_quant

__all__ = ["attention_front", "gate_quant"]
