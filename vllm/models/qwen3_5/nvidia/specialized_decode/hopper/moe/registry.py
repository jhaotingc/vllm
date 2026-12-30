# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The stages a policy can select, read by `runtime/registry.py` (modules
relative to this package)."""

STAGES = {
    "moe": {
        # The MoE block, post-attention norm through the expert sum, as one
        # persistent kernel per layer (the token counts in `stage.FORMS`).
        "mk": (".stage", "MkMoe"),
        # The MoE block in two launches per layer at 32 to 128 tokens: the
        # front, then the routed and shared experts with their weighted sum
        # (the token counts in `rg_stage.FORMS`).
        "rg": (".rg_stage", "RgMoe"),
    },
}
