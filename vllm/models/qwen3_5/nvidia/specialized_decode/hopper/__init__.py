# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 kernels of the Qwen3.5 specialized decode, one package per area (GDN
layer, attention layer, MoE block, head and sampling). Each plugs into the
runtime as a stage or a body (`runtime/registry.py`), selected by the policy
(`runtime/policy.py`)."""
