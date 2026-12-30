# DFlash drafter (SM90)

With a DFlash drafter (`--speculative-config '{"method": "dflash", ...}'`),
the specialized decode can serve the draft with
`SpecializedDFlashQwen3ForCausalLM` (`model.py`) in place of the stock
`DFlashQwen3ForCausalLM`. The drafter of Qwen3.6-35B-A3B is six dense BF16
Qwen3 layers (five sliding-window and causal, the last full and non-causal).
Each draft step runs a context pass over the previous step's verify rows
(the `fc` projection of the target's hidden states, then every layer's K/V
into its cache) and a query pass over `k + 1` rows per request. Same weights,
same math; only summation orders change (see Numerics).

`register(variant)` installs the class through `ModelRegistry.register_model`
before the speculator loads the drafter; `qwen3_dflash.py` is unchanged.

## Variants

| Variant | What changes against the stock drafter |
| --- | --- |
| `stock` | nothing: the stock class |
| `glue` | per layer, the q/k RMSNorm, RoPE and KV insert run as the stock fused op on the FLASH_ATTN cache too; every layer's context K/V is stored in one launch (`context_kv.py`) |
| `gemm` | the BF16 linears run on FlashInfer's warp split-K at the row counts in `linears.TACTICS`, cuBLAS otherwise |
| `fused` | `glue` and `gemm` |
| `layer` | `fused`, plus each layer's RMSNorms, residual adds and SiLU*mul inside its GEMMs (`layer.py`): six kernels per layer instead of nine, at up to 8 query rows (`layer.MAX_ROWS`), where it beats `fused`; above that `fused`'s query pass; opt-in |

## Kernels

| Kernel | What it does |
| --- | --- |
| `_context_kv_per_layer_kernel` (`context_kv.py`, Triton) | the stock `ContextKVWriter` kernel with the slot row picked per layer: K RMSNorm, RoPE, FP8 scale and cache insert for all six layers in one launch. The stock one-launch writer needs one slot mapping, and this drafter's sliding-window and full layers sit in different KV cache groups, so the stock model runs the unfused chain (10 launches per step) |
| FlashInfer `dense_bf16_gemm_warp_splitk` (`linears.py`) | the drafter's BF16 linears, a weight stream at decode row counts, with the split-K reduced in-kernel |
| `draft_gemm` (`hopper/draft/warp_gemm.py`, CuTe DSL, adapted from FlashInfer) | the same GEMM with an RMSNorm prologue and a residual-add or SiLU*mul epilogue, for `layer` |

## Hardware and tuning

- SM90 only (H100, H200).
- The tactics in `linears.TACTICS` and `layer.NORM_TACTICS` were measured on
  an H200 (132 SMs). Nothing in the kernels assumes an SM count, so they are
  correct on any SM90 part. On a part with another SM count (an H100 PCIe has
  114) they are untuned, and a measurement there may pick other tactics.
- Row counts the table does not hold run cuBLAS (`gemm`). Above 8 query rows
  (requests x (1 + draft tokens); DFlash with 7 draft tokens reaches 16 at two
  requests) `layer` runs `fused`'s query pass, and its startup log says so.

## Numerics

- `glue`: the query and the cache bytes equal the stock chain's bit for bit
  with the drafter's BF16 RoPE table. A table in another dtype is refused at
  startup.
- Context K/V: bit for bit equal to vLLM's one-launch `ContextKVWriter`.
  Against the unfused chain the stock model runs for this drafter, V is
  identical and a few in ten million K cache bytes differ, by up to a few FP8
  codes: the chain's K RMSNorm sums in another order. The stock one-launch
  writer shows the same bytes.
- `gemm`, `layer`: BF16 operands, FP32 accumulation, and every rounding at the
  stock op's point. Only summation orders differ (the GEMM split, the norms'
  sum of squares).

Tests: `tests/models/qwen3_5/nvidia/specialized_decode/test_dflash_drafter.py`.
