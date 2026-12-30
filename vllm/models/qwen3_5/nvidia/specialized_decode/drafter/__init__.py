# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode's DFlash drafter (see model.py)."""

from .model import VARIANTS, check_variant, register

__all__ = ["VARIANTS", "check_variant", "register"]
