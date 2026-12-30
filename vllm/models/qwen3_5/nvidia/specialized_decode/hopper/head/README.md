# Head and sampling (SM90)

The lm_head of Qwen3.6-35B-A3B is a bf16 `[248320, 2048]` matrix (1.02 GB).
With MTP it is read once for the target's verification rows and once per
draft step, and at small batch every read is a pure weight stream. This
package reads it once per call at close to the HBM rate and never writes the
`[rows, 248320]` logits.

## Kernels

| Kernel | What it does |
| --- | --- |
| `Sm90LmHeadTopK` (`lm_head_topk.py`, CuTe DSL) | swap-AB wgmma GEMM over the vocab, fp32 accumulation over the whole hidden size; after each vocab tile the logits are rounded to bf16 in shared memory and every warp folds its rows into a running top-k list (one key per lane). A row's tile is skipped when no value reaches its admission threshold; a few winners are inserted by ballot, many are sorted and merged in one step. The threshold is the larger of the list's k-th key and the best k-th value any CTA has published for the row (a lower bound on the row's k-th value). Persistent: CTA `g` owns a contiguous vocab range; the weight stages of the prologue are issued before the PDL wait. |
| `Sm90TopKMerge` (`lm_head_topk.py`, CuTe DSL) | per row, the exact top-k of the CTAs' lists, sorted, as 64-bit keys `ord16(value) << 32 \| (0xFFFFFFFF - id)`; lane 0's id is the row's argmax |
| `Sm90RowTopK` (`row_topk.py`, CuTe DSL) | for many rows, after the stock GEMM's bf16 logits: one CTA per row reads the row once for per-group maxima, takes the `(k + stops)`-th largest group maximum as a threshold, re-reads only the groups that reach it and ranks their candidates; the same keys as `Sm90TopKMerge`. An exact counting fallback handles heavy ties |
| `_head_verify_kernel` (`sample.py`, Triton) | per request: temperature, top-k, top-p on the kept logits, then standard speculative verification of greedy (one-hot) or probabilistic drafts and the Gumbel-max draw of the first rejected or the bonus token; `_draft_stats_kernel` gives probabilistic drafts their normalizer |

The draft step uses the first two with `k = 1`: the merged argmax is the
draft token.

The CuTe DSL kernels are compiled for TVM FFI (`--enable-tvm-ffi`, fake
tensors with a runtime row count) and called with torch tensors on the
current stream, which keeps the host cost per launch to a few microseconds.
A variant that does not compile that way launches with DLPack arguments and
is listed in `lm_head_topk.FFI_ERRORS` (the runner logs it at startup).

## Numerics

- Logits: bf16 products accumulated in fp32, rounded to bf16, as the stock
  `F.linear` output. The order of the fp32 accumulation may differ from
  cuBLAS (accumulation order only); on the shapes tested the logits were
  bit-identical to cuBLAS's.
- The accumulator registers are pinned on both sides of the wgmma chain
  (as CUTLASS's `warpgroup_fence_operand`), so the bf16 rounding is never
  scheduled before `wgmma.wait_group` completes.
- Selection is exact on those bf16 logits: exactly `k` kept, ties to the
  lowest vocab id (stock top-k), NaN as `-inf` (stock `greedy_argmax`), the
  `min_tokens` stop ids excluded before top-k (stock logit-bias mask).
- Sampling uses the stock math and the stock random streams
  (`tl_rand32(seed, pos)` for acceptance, `murmur3_uniform32(seed, pos,
  token)` Gumbel noise), so on the same kept set it draws the stock tokens.
  Sums over the kept set (top-p mass, log-sum-exp) may round differently from
  stock's blockwise fp32 sums.
- Probabilistic drafts: `q = softmax(draft / T)` over the draft vocabulary
  from the drafter's cached logits, with stock's normalizer (same blocks,
  same combine); acceptance `log p(d) > log u + log q(d)`, and the residual
  `log p + log1p(-q / p)` where `q < p`, as stock.

## Lossless lm_head encoding (`encode.py`, opt-in)

At small batch every lm_head pass is a weight stream, so its time is the
bytes read. `encode.encode` stores the bf16 weight in 12 bits per value,
losslessly: per value its sign and 7 mantissa bits (one byte) and a 4-bit
exponent offset below a base exponent shared by the 64 values of one (vocab
row, 64-wide K slice); an offset above 15 is listed beside the slice (at
most 8 per 64 x 64 chunk, else the encoding is refused). The chunk layout
is the A-operand register fragment of an SM90 `wgmma` with A in registers,
so the fused kernel copies chunks into shared memory with plain bulk copies
and decodes them into its A registers with a few integer instructions per
value pair; the MMA sees the same bf16 operands in the same order, so the
logits and every top-k are bit-identical to the bf16 weight's.

- Bytes: 6,240 per 64 x 64 chunk against 8,192 (0.762). For this lm_head,
  0.775 GB read per pass instead of 1.017 GB.
- Memory: the encoding is stored beside the bf16 weight (the stock path, the
  row top-k path and the drafter's stock fallback read the bf16 weight), so
  it costs 0.775 GB of HBM: about 75,700 tokens of FP8 KV cache (10 full
  attention layers x 2 x 2 KV heads x 256 x 1 byte = 10 KiB per token).
- Opt-in: the policy's `head` entry picks `lossless` (the fused kernel on
  the encoding) by logits rows, as it picks `fused`; the encoding is built
  only when some row count picks it.
- Load-time check: the head then decodes the whole encoding and compares it
  with the weight bit for bit, and refuses to start if they differ. A weight
  the encoding cannot hold is refused with the deployment's other reasons
  (below).
- Where to read it: on an H200 (CUDA-graph replay) it saves 35 µs per pass
  at 1-8 rows (204 µs against 239 µs) and 14-31 µs at 32 rows; at 64 rows
  the decode no longer hides behind the weight stream and the bf16 weight is
  faster (k = 20: 287 µs against 326 µs). So a policy picks `lossless` up to
  32 logits rows and `fused` above, e.g. `1-32:lossless,33-64:fused`.
- Limits: a 2-D bf16 weight with the vocab a multiple of 128 and the hidden
  size a multiple of 64 (an even number of 64-wide stages).

## The planes head (`planes_head.py`, `planes8.py`)

For 1-8 logits rows the head can rank the vocab from an 8-bit code of the
lm_head and read the bf16 weight only for the candidates:

- Code: per vocab row a power-of-2 scale and one e4m3 byte per weight
  (round to nearest even), 0.509 GB against the bf16 weight's 1.017 GB, plus
  per-row bound tables (`planes8.py`).
- Phase 1: one persistent kernel streams the code (f16 wgmma on the decoded
  values, float32 accumulation) and bounds each logit rigorously: the bf16
  logit the bf16 head computes lies within B of the code's z, for any
  float32 accumulation order whose error per add is at most 4u (u = 2^-24;
  the bound's model: g = (K + 2) 2^-22). The lower bounds feed a top-k list
  per row.
- Edge: the CTAs exchange their top-32 lower bounds per row through global
  memory and a grid counter, and each takes the row's exact k-th largest
  lower bound over the whole grid (tau).
- Phase 2: a vocab row is a candidate when its upper bound reaches tau for
  some token row. The kernel gathers the candidates' bf16 rows and computes
  their logits with the bf16 head's own wgmma (same operands, same K order),
  so the keys, ties included, are the `fused` keys bit for bit. The bf16
  head's merge (`HeadConfig.interleave`) then reduces the partial lists.
- Memory: the code and tables cost 0.52 GB of HBM beside the bf16 weight.
  They are built at startup and checked against the weight (`check8`); a
  mismatch refuses to start.
- Where to read it: on an H200 (CUDA-graph replay, k = 20) a pass takes
  146.9, 154.3 and 156.0 µs at 1, 4 and 8 rows, against 206.9, 208.1 and
  209.5 µs for `lossless` and 241.5, 240.5 and 242.4 µs for `fused` (one
  process). A policy picks it with e.g. `1-8:planes,9-64:fused`.
- Limits: at most 8 logits rows (the kernel's row tile), hidden size 2048,
  the vocab a multiple of 128. The edge needs every CTA resident at once
  (one per SM), so `planes` is refused at startup where other clients'
  blocks may share the SMs (an MPS client). A CTA still waiting at the edge
  after 100 ms traps (an arrival is missing): the step fails with a CUDA
  error rather than return keys that may differ from the `fused` keys. The
  runner logs the edge counter with the calls it covers (`Qwen3.5 fused
  head planes edge: calls=<n> arrivals=<n x CTAs>`).

## Which steps it serves

The head serves a step only when, for every request in the batch, it
computes what the stock path computes. The runner decides on the host, once
per step and before any head kernel runs (`FusedHead.choice`), from flags
set when each request is added (`unsupported_reason`); it reads no device
state. A step it does not serve runs the stock path unchanged (the stock
lm_head GEMM, sampler and rejection sampler), so its tokens are the stock
tokens. One ineligible request sends every step it is part of to the stock
path. The runner counts the steps it did not serve by reason
(`FusedHead.fallback_by_reason`; the reason is the first ineligible
request's, e.g. `logprobs`), and logs the cumulative counts at most every
10 s, from host counters only: `Qwen3.5 fused head stats: served=<steps>
fallback=<steps> rows={"fused":<rows>,"lossless":<rows>,"planes":<rows>,
"split":<rows>}
fallback_by_reason={...}`.

Served: temperature > 0 with `top_k` in 1..32, with or without `top_p`
(applied inside the top-k, as stock); temperature 0 (greedy, `k = 1`: vLLM
stores `top_k` as the vocabulary size for greedy requests, and stock greedy
ignores it); per-request seeds; and up to 8 `min_tokens` stop ids per
request (excluded before the top-k, as the stock logit-bias mask).

| A request or step with | Why the head does not serve it |
| --- | --- |
| logprobs or prompt logprobs | they need the full-vocabulary log-softmax normalizer; the head keeps only `k` logits per row |
| `top_k` disabled (including `top_p` or `min_p` alone) or above 32, at temperature > 0 | the support set is no longer the row's top `k` (at most 32 per row) |
| `min_p` | stock applies it to the full-vocabulary probabilities |
| penalties, logit bias, allowed token ids, bad words, structured outputs, a thinking budget, custom logits processors | they edit logits before the top-k |
| more than 8 `min_tokens` stop ids | the kernels mask at most 8 ids per row |
| no draft tokens in the step | the plain sampler's steps keep the stock path |
| more logits rows than the policy serves | the policy's `head` entry is `stock` there |

Refused at startup: when the policy's `head` entry selects the head at any
row count, a deployment it cannot serve does not start, and the error names
every reason. The head never falls back silently.
The reasons (TP or PP above 1 is the specialized decode's own refusal):
batch-sharded sampling, watermarking, trace replay, sampling masks, fp64 Gumbel noise, masked token ids, NaN counting,
no speculative decoding, a draft sample method other than greedy or
probabilistic, a rejection sampling method other than standard, adaptive
verification, draft early exit, a draft temperature scale, an lm_head that
is not a bf16 matrix, scaled or soft-capped logits, and, when the policy
picks `lossless`, an lm_head the encoding cannot hold, and, when it picks
`planes`, SMs that other clients may share (an MPS client). They are split
by what they need (`checks.py`): `unsupported_config(vllm_config, choices)` reads
only the configuration and `unsupported_model(model, choices)` the loaded
lm_head and logits processor, and for `planes` the device's SM sharing
(`choices`: the policy's `head` entries; all
`stock` refuses nothing), so the specialized decode can gather each with its
other refusals, in its config pass and its weights pass. `checks.py` imports
no kernels, and neither does importing the package. `install_fused_head`
checks both again, with the sampler's own NaN counting
(`startup_unsupported`).

Two choices are made per step, on the host, inside the specialized path:
whether the step's requests let the head serve it (above; otherwise the
stock lm_head and sampler run it), and which of the head's implementations
runs it (the policy's `head` entry by logits rows, below). Both are dispatch
between implementations that return the same tokens; neither is a fallback
from a refused deployment.

## Serving (`runner.py`)

The model runner samples outside the decode CUDA graph. The model state
wraps the stock samplers (`custom_sampler` returns `install_fused_head`'s
`HeadSampler` and `HeadRejectionSampler`, which share the stock samplers'
state). On a step the head serves, `select_sample_hidden_states` hands it the
batch, `compute_sample_logits` computes each row's exact top-k
(`FusedHead.serve`) and returns an empty logits tensor, and the rejection
sampler verifies on those keys (`FusedHead.finish`). Every other step takes
the stock path unchanged.

`serve` and `finish` are host decisions around two device halves,
`FusedHead.compute_keys` (row metadata and the top-k keys) and
`FusedHead.verify` (verification and the recovered or bonus draw). Neither
syncs with the host or writes outside the head's persistent buffers and its
outputs, so a caller can record them
in a CUDA graph per step shape, after one eager call at that shape (the
Triton kernels compile on first launch); `FusedHead.choice` stays host-only
and decides between the recorded graph and the stock path.

The specialized decode's policy entry `head` (a batch table in
`additional_config["policy"]`, read through `Policy`) picks the
implementation by the step's logits rows: `fused` (`lm_head_topk` on the
bf16 weight), `lossless` (`lm_head_topk` on the lossless encoding), `planes`
(`planes_topk`, up to 8 rows), `split`
(the stock GEMM, then `row_topk`) or `stock`, at most 1024 logits rows;
which steps it serves is above ("Which steps it serves").
