# Qwen3.5/3.6 MoE specialized decode on Hopper

An opt-in decode path for Qwen3.6-35B-A3B (block FP8) on one H100/H200 (SM90),
per RFC #60904. It runs the pure-decode and uniform-verify steps of the target
model, captured into Model Runner V2's FULL decode CUDA graphs, through a
specialized executor over the stock backbone. Everything else runs the stock
forward.

```bash
vllm serve Qwen/Qwen3.6-35B-A3B-FP8 \
  --additional-config '{"decode_backend": "latency_specialized"}' \
  --kv-cache-dtype fp8 --mamba-ssm-cache-dtype float16 --use-replayssm \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
```

`--monokernel` is the same switch. Without it nothing here is built and the model
runs exactly as before.

## When it runs

| | Served |
| --- | --- |
| GPU | NVIDIA SM90 (H100, H200), with CuTe DSL installed |
| Parallelism | TP1; no PP, DP, EP, EPLB, SP, DBO, context parallelism |
| GPU sharing | a whole GPU or a MIG instance. No user-configured green contexts (`VLLM_USE_LOCALITY_DOMAINS`): the kernels size their grids to the whole device. No MPS client when a selected stage or body needs every CTA of a grid resident (`needs_all_sms`), whatever the client's SM limit. Time-sliced sharing is not tested |
| Checkpoint | Qwen3.6-35B-A3B geometry (`runtime.GEOMETRY`); block FP8 128x128 weights with dynamic activation quantization; BF16 activations |
| Caches | FP8 KV cache; GDN state with ReplaySSM (`--use-replayssm`), BF16 conv state, FP16 recurrent state |
| Speculation | none, MTP or DFlash, at most 7 draft tokens; no adaptive verification |
| Execution | Model Runner V2 with FULL decode CUDA graphs (`FULL_AND_PIECEWISE` or `FULL_DECODE_ONLY`); no model `torch.compile` |
| Features | no LoRA, sleep mode, batch invariance, KV connectors, CPU weight offload, routed-expert or hidden-state capture |
| Policy | `additional_config["policy"]` when given: a developer tuning table for experiments, applied over the stock defaults (`{}` keeps them all). Without one, DFlash with 7 draft tokens takes its measured defaults (`runtime/policy.py`, `MEASURED`): the `layers` body at every width; the GDN `pdl_fused` stages up to 64 tokens (8 requests) and the `cute_q` verify core above; the fused head up to 64 tokens and `split` above; the `layer` DFlash drafter. Every other setup, and decoding without speculation, runs the stock body |
| Steps | pure decodes (q = 1) and uniform verifies (every request verifies 1 + draft tokens) at the captured decode graph sizes the policy gives a body; prefill, mixed and PIECEWISE steps run the stock forward |
| MTP drafter | at the token counts the policy's `mtp` entry gives: its FULL draft-prefill graphs (q tokens per request) and draft-decode graphs (one token per request); every other drafter forward, and the draft logits and sampling, run the stock path |
| DFlash drafter | every drafter forward runs the one variant (`drafter/README.md`) the policy's `dflash` entry names for every row count; a table naming two is refused, and `stock` keeps the stock draft model. `layer` fuses each layer's norms, residual adds and SiLU*mul into its GEMMs at up to 8 query rows (requests x (1 + draft tokens)); above 8 its query pass runs `fused`'s kernels, and the startup log says so |

A deployment outside this envelope is refused at startup with every failing
reason, in three passes, each run only once the one before it has passed and
all before any CUDA graph is captured: `runtime.unsupported_deployment` and,
when the policy selects the fused head, its configuration checks
(`hopper/head/checks.py`); once the weights load, `decode.check_model` (the
layers, against each selected stage's `unsupported`, the SMs the stages need,
and the fused head's lm_head); once the caches are bound, `decode.bind_kv` (the
cache layout, and the token counts each stage's kernels can launch at). Each
pass names every reason it finds, for the target, its MTP drafter and the head,
and raises once; when no policy was given and the stages are a setup's measured
defaults, it says so, and where a reason names one of those stages,
`{"policy": {}}` keeps the backend on the stock body. It never falls back
silently. A DFlash drafter variant that
fuses the drafter's attention glue (`glue`, `fused`, `layer`) checks the
drafter once its weights load, and refuses with every layer's reason, apart
from the target's passes. At the end of CUDA graph capture the server logs
which captured graphs run which body and why any others run the stock forward.

## How it is wired

- `model.py`: `Qwen3_5Model` builds `specialized_decode_config` (or None) and,
  in `forward`, asks `plan()` for a step and returns `run()`'s output when there
  is one. The causal LM and the VL wrappers select `model_state.Qwen3_5ModelState`
  only when the switch is on.
- `model_state.py`: the hybrid model state, unchanged (ReplaySSM planners,
  prefix-cache state copies, tracker commits), plus building the executor after
  load and binding it to the caches, for the target and for an MTP drafter.
- `mtp.py`: `Qwen3_5MultiTokenPredictor` registers itself when the switch is
  on (`runtime.register_draft`; the speculator loads it before the model state
  exists) and, in `forward`, asks its executor (`runtime/draft.py`) for a plan
  as the target does.
- `runtime/decode.py`: `SpecializedDecode.plan()` (host metadata only, runs at
  capture) and `run()`, which hands the step to a body.
- `runtime/policy.py`: which body and which per-layer stages run at each token
  count. `runtime/registry.py` names every implementation.
- `hopper/`: the SM90 kernels, one package per area.

## Bodies and stages

| Body | What a planned step runs |
| --- | --- |
| `stock` | the stock decoder layers in a loop: the plumbing reference, functionally identical to the generic path |
| `layers` | each layer as its whole-layer stage (`gdn_layer` or `attention_layer`) at the token counts the policy gives one, otherwise as its mixer stage (`gdn` or `attention`) then its `moe` stage, each picked per token count |

The MTP drafter's one decoder layer runs as the same `attention` and `moe`
stages, by the drafter step's token count, between the stock embedding,
pre-fc norms, `fc` and final norm (`runtime/draft.py`).

Stages split a layer where the stock layer splits: the mixer owns the layer's
input norm (residual add, RMSNorm, the in-projection's block-FP8 quantization),
the `moe` stage owns the post-attention norm, router, routed and shared experts.
Each takes and returns `(hidden, residual)`. A whole-layer stage owns all of a
layer (e.g. one persistent kernel for the mixer and the MoE block) and takes
and returns the same; the MTP drafter's layer always runs its two stages.

## PDL ordering

Stage kernels chain by programmatic dependent launch (PDL): a kernel may start
once its predecessor calls `griddepcontrol.launch_dependents`, and it sees the
predecessor's output only after its own `griddepcontrol.wait`. What it reads
before that wait follows one rule:

- Before its wait, a kernel reads only data written before the step's graph
  launched: parameters, the state its own layer owns, and the inputs and
  attention metadata that Model Runner V2 stages on the stream that replays the
  graph. The runner's other streams only copy results to the host, after
  waiting on that stream.
- A kernel that writes such data inside the graph sits behind a waited edge:
  some kernel after the writer and before the reader either is launched without
  PDL or calls its wait before its trigger.

A kernel that triggers before it waits is not a waited edge: the kernel after
it may start while the one before it still runs. Two do:

- the GDN verify core (`hopper/gdn/verify_cute.py`) triggers as it starts; the
  `out_proj` after it reads only its weights before its wait;
- the `qx` GEMM kind (`hopper/gemm/block_fp8_quant.py`): its producer warp
  triggers once its weight loads are issued, before the consumers wait when a
  CTA's K range fits its stages, as a GEMM with `trigger="prologue"` does. No
  served projection uses either
  (`test_attention_glue.py::test_projections_wait_before_they_trigger`).

The MTP draft-decode graph recomputes positions and slot mappings in-graph for
each draft step after the first. The attention front reads both before its
wait. The drafter's pre-fc norms (`fused_pre_fc_norms`), launched without PDL,
run between those writes and the front
(`test_attention_glue.py::test_the_drafter_pre_fc_norms_are_a_waited_edge`).
