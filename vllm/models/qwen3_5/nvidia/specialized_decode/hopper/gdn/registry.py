# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GDN stages a policy can select, read by `runtime/registry.py` (modules
relative to this package)."""

STAGES = {
    "gdn": {
        # The persistent verify core writes out_proj's FP8 input for DeepGEMM.
        "cute_q": (".cute_q", "CuteQoutGdn"),
        # The PDL mixer with in_proj_ba and the out_proj quant in the core.
        "pdl_fused": (".pdl_fused", "PdlFusedGdn"),
    },
}
