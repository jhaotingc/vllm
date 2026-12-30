# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5/3.6 MoE specialized decode on Hopper (RFC #60904); see README.md."""

from .runtime import DecodeConfig, specialized_decode_config, unsupported_deployment

__all__ = ["DecodeConfig", "specialized_decode_config", "unsupported_deployment"]
