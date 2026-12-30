# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Head and sampling of the specialized decode: a fused lm_head GEMM that
keeps each row's exact top-k (CuTe DSL, `lm_head_topk`), an exact row top-k
over bf16 logits for many rows (CuTe DSL, `row_topk`), and sampling and
speculative verification on those top-k (Triton, `sample.head_verify`). The
model state's sampler hooks live in `runner`, the startup refusals in
`checks`. Importing the package imports none of its kernels, so the config
pass can read `checks` cheaply; import the modules themselves."""
