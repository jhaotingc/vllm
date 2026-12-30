# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stages of this area, by name (read by `runtime/registry.py` from this file;
no imports here). `fused` loads every KV tile after the PDL wait;
`fused_target` loads the tiles of earlier steps before it (target-model layers
only; a drafter's decode turns it off)."""

STAGES = {
    "attention": {
        "fused": (".stage", "FusedAttention"),
        "fused_target": (".stage", "FusedTargetAttention"),
    },
}
