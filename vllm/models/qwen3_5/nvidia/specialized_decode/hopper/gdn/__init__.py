# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 GDN (gated delta net) kernels of the Qwen3.5/3.6 specialized decode:
the verify core under ReplaySSM with an fp16 state (`verify_cute`), and the
`layers`-body stage that runs it (`stage.CuteGdn`)."""

from .verify_cute import gdn_verify_cute, prepare_state_map

__all__ = ["gdn_verify_cute", "prepare_state_map"]
