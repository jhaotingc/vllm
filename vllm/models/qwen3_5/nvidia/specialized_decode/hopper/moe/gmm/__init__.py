# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grouped block-FP8 expert GEMMs for decode on SM90 (CuTe DSL): `routed_gmm`
runs every routed and shared expert's FC1, FC2 and the weighted sum in one
persistent launch; `gmm_dec` and `gmm_kernel` hold the swap-AB tile code and
primitives it is built from."""
