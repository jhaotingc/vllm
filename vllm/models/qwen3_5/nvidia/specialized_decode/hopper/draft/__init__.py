# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 kernels of the DFlash drafter's decode step (BF16 weights).

`warp_gemm` holds the small-M BF16 warp split-K GEMM with a fused RMSNorm
prologue and residual-add / SiLU-and-mul epilogues. Import it directly; this
package imports nothing eagerly so that loading the drafter does not pull in
the CuTe DSL compiler unless a fused GEMM is used.
"""
