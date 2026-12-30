# SM90 block-FP8 GEMM for the specialized decode

`block_fp8.py`, `block_fp8_quant.py`, `block_fp8_tm.py` and `persistent.py` compute
`out[M, N] = x[M, K] @ w[N, K]^T` for the block-FP8 projections of
Qwen3.5/3.6 (128x128 weight blocks, 1x128 activation groups) at decode token
counts. At these M every projection is far below the FP8 ridge
(about 430 FLOP per weight byte on H200), so the kernel is a weight stream
whose only job is to keep HBM busy.

## Shapes

| Projection | N | K | weight MB |
| --- | --- | --- | --- |
| GDN `in_proj_qkvz` (qkv 8192 + z 4096) | 12288 | 2048 | 25.2 |
| GDN `out_proj` | 2048 | 4096 | 8.4 |
| attention `qkv_proj` (q + gate 8192, k 512, v 512) | 9216 | 2048 | 18.9 |
| attention `o_proj` | 2048 | 4096 | 8.4 |
| shared expert `gate_up_proj` | 1024 | 2048 | 2.1 |
| shared expert `down_proj` | 2048 | 512 | 1.0 |

M (tokens per step) is `requests x (1 + draft tokens)`: 1..512 with MTP3,
up to 1024 with DFlash7.

## Design

- **Swap-AB.** Weight rows are the wgmma M (64 rows per MMA warpgroup), tokens
  the wgmma N (`block_t` = 8..256). Both operands are K-major FP8 in shared
  memory with the 128-byte swizzle; one 128-K stage is four `m64nNk32` wgmmas
  per warpgroup.
- **Weight stream.** One TMA warp feeds a ring of `stages` 128-K stages
  (weight tile, token tile, token scales) through `PipelineTmaAsync`. The
  weight half of the first `stages` stages is issued before
  `griddepcontrol.wait`: under PDL the weights stream while the previous kernel
  drains.
- **Scales.** Each 128-K block accumulates from zero in the MMA accumulator and
  is promoted into an fp32 running sum with `w_scale[row block, k block] *
  x_scale[token, k block]`, the per-block promotion the block-FP8 format needs
  (the FP8 MMA accumulator is narrower than fp32).
- **K loop.** At decode M a 128-K block's wgmma group is short and
  latency-bound, and once the weights are resident the chain of groups after
  the activations land is the kernel's critical path. Two forms, both
  bit-identical to promoting block by block (each element's promotion order is
  unchanged):
    - default: two accumulators; block `k`'s promotion runs while block
    `k + 1`'s group is in flight;
    - `window = W`: the CTA's blocks are unrolled with `W` groups in flight
    (`W` accumulators, `W <= stages`, `W * block_t <= 256`).
- **Split-K.** `split_k` CTAs of one output tile form a cluster. After the
  mainloop every CTA with split `s > 0` pushes its fp32 partial from registers
  into slot `s - 1` of the split-0 CTA's receive buffer (`st.async`, 16 bytes
  per push, completing on that CTA's mbarrier) and exits. The split-0 CTA
  waits for the bytes, adds the slots to its own partial in split order and
  stores the tile. Deterministic, and no cluster barrier after the K loop: a
  CTA that finished its slice frees its SM at once, and the split-0 CTA waits
  only for the last partial to land. The receive buffer is
  `(split_k - 1) x tile x 4` bytes of shared memory (`red_bytes`).
- **Token-stage multicast.** Every row tile reads the whole token tile, so the
  activation bytes through L2 are `M / rows_per_CTA` times the weight bytes.
  With `cluster_r > 1`, `cluster_r` CTAs of neighbouring row tiles (same token
  tile and K slice) form a cluster; each loads `1 / cluster_r` of every token
  stage and multicasts it to the others, and a stage is reused only after
  every peer's MMA warps released it. Same arithmetic: bit-identical to
  `cluster_r = 1`. Measured on H200 it does not pay at any decode M (the
  token traffic is not what bounds M >= 64), so every served config keeps
  `cluster_r = 1`.
- **Launch order.** Token tiles of one weight tile are adjacent on grid x, so
  for M > `block_t` the weights stream from HBM once and the other token tiles
  read them from L2.
- **Dependent launch.** `trigger` places `griddepcontrol.launch_dependents`:
  after the last load is issued (default), after the PDL wait, or right after
  the weight prologue. Only the scheduling of the next kernel changes.
- **Phase timeline (diagnostic).** With `trace_addr` set, thread 0 of every CTA
  records `%globaltimer` at entry, weight prologue issued, PDL wait returned,
  dependents launched, first stage full, K loop done, output stored and exit,
  plus its SM id: the per-phase split of an op inside a PDL chain. Off (0) in
  every served variant.

### bf16 input, quantized in the kernel (`block_fp8_quant.py`)

The engine's dynamic activation quant (`per_token_group_quant_fp8`) is
otherwise a launch of its own in front of every projection. Here the TMA warp
streams only weights, issued before anything waits on the previous kernel;
after `griddepcontrol.wait` the MMA warpgroups read the CTA's token tile of
bf16 `x` (its K slice under split-K) once, 16 threads per (token, 128-K
group), and keep the FP8 codes resident in shared memory in the wgmma B
layout, with one fp32 scale per (token, group). The quantization is the
engine kernel's, operation for operation (`scale = max(amax, 1e-10) / 448`,
optionally rounded up to a power of two; `codes = rn_satfinite(x * (1 /
scale))` with IEEE division), so the output is bit-identical to
`per_token_group_quant_fp8` followed by `block_fp8_gemm` with the same tiling.
Every CTA of a token tile quantizes the same tile: a few KB per CTA at decode
M, which is why this form is for decode only. With `pipe` the quantization is
folded into the K loop: block `j`'s codes are written and published (one
named barrier) right before block `j`'s wgmma group, so quantizing block
`j + 1` overlaps that group, and the loads of `x` run `lookahead` groups
ahead. Bit-identical to the two-phase form.

**Layer-seam norm (`norm`).** At a layer seam whose residual add the
producer folded (`add_out` below), the projection's input is the residual
stream `r` itself and the input RMSNorm moves into this prologue:
`x = bf16((r * rstd) * (1 + w))` with `rstd = rsqrt(mean(r^2) + eps)` in
fp32, then the quantization above. K is not split (every CTA needs the full
rows): each CTA loads its tokens' full rows once (4 KB per token at K =
2048, from L2), keeps them in registers, writes one sum of squares per
(token, 128-K group) to shared memory and adds them in column order. The
order (`row_rstd` in `block_fp8_quant.py`) is fixed and independent of the
variant, so every CTA, and any other kernel that norms the same seam with it
(e.g. a small projection beside this one), gets the same `rstd` bit for bit.
`1 + w` is read before the PDL wait. Against the engine's separate norm
kernel this moves rounding points only (the sum order), with the codes and
scales computed as above.

**Residual add in the epilogue (`add_out`, `GemmConfig`).** The projection
that ends a mixer (`out_proj`, `o_proj`) adds its product into the residual
stream in place, rounded as the engine rounds the residual add:
`r = bf16(float(bf16(acc)) + float(r))`, once per element, by the CTA that
stores the tile (after the split-K reduce). `r` is then bit-equal to the
engine's residual for the same product.

### Tokens as M, for wide decode steps (`block_fp8_tm.py`)

From M ~ 64 the swap-AB K loop stops being a weight stream: every 128-K
block's promotion multiplies by one activation scale per token column (up to
32 per MMA thread at `block_t` = 128), the accumulators of large token tiles
spill, and the MMA warps' issue rate, not HBM, sets the time. This kernel
turns the tile around:

- tokens are the wgmma M (64 per consumer warpgroup, one or two warpgroups),
  weight rows the wgmma N; `block_n` is any multiple of 8 up to 200 (128 with
  two wgmma groups in flight), so the tile count can be fitted to the SM count
  (`in_proj_qkvz`: 12288 / 96 = 128 CTAs);
- one producer warpgroup, whose first warp issues the TMA ring (weights
  before `griddepcontrol.wait`, as above); with two consumer warpgroups the
  producer gives registers to the consumers with `setmaxnreg` (40 / 232);
- promotion: a thread's accumulator covers two token rows, so two activation
  scales per 128-K block; the weight scale of each 8-column group comes from
  a per-tile table in shared memory, filled once before the K loop (a tile
  may straddle two 128-row scale blocks; an 8-column group never does);
- the output tile is staged in shared memory as bf16 (in the idle token
  ring, rows padded against bank conflicts) and written with 16-byte
  coalesced stores, rows past M skipped;
- split-K and the dependent-launch placement are the swap-AB kernel's
  (`split_k`, `trigger`); `window` = 1 or 2 wgmma groups in flight.

Same numerics as the swap-AB kernel: fp32 promotion per 128-K block, the
same per-element promotion order. Whether the tensor core sums a block's
products in the same order in both orientations is not assumed: the
contract is the declared bound, and `window` / `trigger` variants of this
kernel are bit-identical to its default.

### Persistent stream-K form (`persistent.py`)

Same mainloop and numerics; one CTA per SM. The work is the sequence of
`(output tile, 128-K block)` units, tile-major, cut into equal contiguous
ranges, one per CTA, so every SM streams the same weight bytes (+- one 128-K
block) whatever N, K and M are: no wave quantization, no split-K choice.

- A CTA keeps one fp32 running sum per tile segment it owns. A segment that
  covers the whole tile is stored directly. A partial segment goes to the
  CTA's own global fp32 slot (two per CTA: its first and last segment), then
  one thread increments the tile's arrival counter (`atom.add.acq_rel.gpu`).
- The CTA that completes the count sums every contributor's partial in
  contributor order (deterministic, independent of arrival order), stores the
  tile and resets the counter to zero. No CTA ever waits on another.
- The TMA warp walks the same unit sequence and streams across tile
  boundaries without a bubble.
- Workspace: `2 x grid` partial slots and one counter per tile, allocated
  once, zero at allocation. Calls ordered on one stream may share it.

## API

```python
from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gemm import (
    GemmConfig,
    block_fp8_gemm,
)

xq, xs = per_token_group_quant_fp8(
    x, 128, column_major_scales=True, tma_aligned_scales=True, use_ue8m0=False
)
out = block_fp8_gemm(
    xq, xs, w, w_scale, GemmConfig(row_wgs=1, block_t=16, stages=8, split_k=1)
)
```

`w_scale` is the checkpoint's `weight_scale_inv` in fp32 (the checkpoint
stores it as bf16; the upcast is exact). `x_scale` is token-contiguous. The
kernel's TMA reads it with a row stride that is a multiple of 4 (16-byte
rows); any other row stride (`[K/128, M].t()` from a fused norm + quant at
M = 6, say) is copied into a padded buffer first. M is a runtime shape: one
compiled kernel per `(GemmConfig, N, K)`.

`BlockFp8Linear` (`linear.py`) wraps a loaded layer. Its activation scales
follow the engine's own linear at each M: fp32 below 32 rows, UE8M0 from 32
rows when the engine uses UE8M0 (`BlockFp8Linear.scale_ue8m0(M)`; every site
that quantizes a GEMM input for it calls this rule).

`block_fp8_gemm_tm(xq, xs, w, w_scale, TmConfig(wgs, block_n, stages,
split_k))` has the same contract with tokens on the wgmma M side (N a
multiple of 8, bf16 output); one compiled kernel per `(TmConfig, N, K)`.

`persistent_gemm(xq, xs, w, w_scale, PersistentConfig(row_wgs, block_t,
stages))` has the same contract; one compiled kernel per
`(PersistentConfig, grid, N, K)`.

`block_fp8_gemm_quant_x(x, w, w_scale, QuantXConfig(row_wgs, block_t,
stages, split_k))` takes bf16 `x` `[M, K]` directly; one compiled kernel per
`(QuantXConfig, N, K)`. The resident codes bound the K slice per CTA
(`QuantXConfig.validate_k`). With `QuantXConfig(..., norm=True, eps=eps)`
and `norm_weight=w` it takes the residual stream and applies the Gemma
RMSNorm first.

`GemmConfig(..., add_out=True)` (and the same field of `QuantXConfig`) makes
`out` the bf16 residual, updated in place.

## How it composes into the persistent decode kernels

The kernel is three separable pieces; the persistent per-layer and per-step
kernels reuse them with a different scheduler around them.

1. **Weight-tile stream (producer).** Input: a sequence of work units, each
   `(weight tensor map, row tile, k range)`. Output: filled ring stages. It
   never waits on activations, so in a persistent kernel it runs ahead into
   the next op's weights while the current op waits for its inputs; that is
   the cross-op prefetch. The ring stage (`64 x row_wgs` rows x 128 K, 8 KB per
   warpgroup) is the unit of prefetch.
2. **Activation source.** Today: TMA of FP8 tokens and their scales from
   global memory after `griddepcontrol.wait`, or bf16 tokens quantized into a
   resident buffer (`block_fp8_quant.py`). In the persistent kernel the
   same TMA issues after a per-tile flag (the producing op's tile counter)
   instead of the grid-level wait; or the tokens are already in shared memory
   when the same CTA produced them (norm + quant prologue).
3. **Mainloop step + epilogue hook.** `consume one 128-K stage` = four wgmmas +
   promotion. Epilogues the decode needs:
   - bf16 store (today);
   - residual add (`add_out`: `o_proj`, `out_proj`; shared/routed `down`
     belong to the MoE combine);
   - SiLU-mul for `gate_up`: permute the merged weight rows at load time so a
     CTA's rows hold matching gate and up rows (scales repacked per 64 rows),
     then the epilogue writes `silu(gate) * up` directly;
   - fused next-op quant (FP8 + per-128 scale): needs all 128 outputs of a
     quant group in one CTA, i.e. `row_wgs >= 2`, or a cross-CTA amax;
   - flag signal: store, `fence.acq_rel.gpu`, then a release increment of the
     tile's counter that the consumer op polls.

Split-K inside a persistent kernel is the stream-K protocol of
`persistent.py`: global fp32 partials, a per-tile arrival counter, the last
arriver reduces in contributor order. Two ops of one persistent kernel that
can be in flight together need their own counters.

## Tests

`tests/models/qwen3_5/nvidia/specialized_decode/test_numerics_block_fp8_gemm.py`:
the shared T2 numerics contract (`DecodeNumerics`) for the grid, tokens-as-M
and persistent kernels at every shape above and every MTP3 decode width, against the
declared bound of `numerics.block_fp8_linear` plus the split-K reduction;
CUDA-graph replays against eager; the bf16-input kernel bit-identical to the
engine quant followed by the grid kernel; the static K loop bit-identical to
the serial loop; multicast and trigger variants bit-identical to the default;
the tokens-as-M kernel's window and trigger variants bit-identical to its
default.
