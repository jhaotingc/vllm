# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End to end on the real checkpoint, against the stock decode.

- The `stock` and `layers` bodies run the same kernels as the generic path,
  captured into the same FULL decode graphs, so their greedy outputs are
  compared for equality. Requests stop at different lengths, so the batch
  steps down through several captured widths.
- Stages with their own kernels (`pdl`) change accumulation orders and
  activation scales, so their greedy outputs are compared by logprobs: where
  the tokens first differ, each side's token must be among the other's top
  logprobs.
- The MTP drafter's specialized decode (policy `mtp`) changes only the drafts.
  Under greedy verification the output is the target's alone; the drafts show
  in the acceptance counters, which a drafter with the stock stages must
  reproduce exactly.

Needs one H100/H200 and the checkpoint (`QWEN3_5_SD_MODEL`, default
`Qwen/Qwen3.6-35B-A3B-FP8`)."""

import os

import pytest
import torch

from vllm import SamplingParams
from vllm.platforms import current_platform
from vllm.v1.metrics.reader import Counter

from ....utils import check_logprobs_close

if not current_platform.is_cuda() or not current_platform.is_device_capability_family(
    90
):
    pytest.skip("the Qwen3.5 specialized decode runs on SM90", allow_module_level=True)

MODEL = os.environ.get("QWEN3_5_SD_MODEL", "Qwen/Qwen3.6-35B-A3B-FP8")

PROMPTS = [
    "Sort these words alphabetically: pear, apple, fig, banana, cherry, kiwi, date.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "List the first twenty prime numbers separated by commas.",
    "Complete the code:\ndef quicksort(xs):\n    if len(xs) <= 1:\n        return xs\n",
    "Explain in two sentences what a hash map is.",
    "Count from one to thirty in words.",
    "Translate 'good morning, how are you today?' into French and Spanish.",
    "Write a SQL query selecting the ten most recent orders per customer.",
]
# Different lengths, so finished requests leave narrower batches behind.
MAX_TOKENS = [24, 48, 64, 96, 128, 160, 192, 256]

ARMS = {
    "stock decode": {},
    "specialized, stock body": {"decode_backend": "latency_specialized"},
    "specialized, layers body": {
        "decode_backend": "latency_specialized",
        "policy": {"body": "1-1024:layers"},
    },
    "specialized, layers body and drafter": {
        "decode_backend": "latency_specialized",
        "policy": {"body": "1-1024:layers", "mtp": "1-1024:layers"},
    },
}


def _planned(model):
    """The specialized decode's planned (requests, q) graphs and each drafter's,
    or None when off."""
    language_model = getattr(model, "language_model", model)
    decode = language_model.model.specialized_decode
    if decode is None:
        return None
    return sorted(decode.planned), [sorted(d.planned) for d in decode.drafts]


def _acceptance(llm) -> tuple[int, int]:
    """(drafts, accepted draft tokens) so far."""
    totals = {}
    for metric in llm.llm.get_metrics():
        if isinstance(metric, Counter) and metric.name in (
            "vllm:spec_decode_num_drafts",
            "vllm:spec_decode_num_accepted_tokens",
        ):
            totals[metric.name] = totals.get(metric.name, 0) + metric.value
    return (
        totals.get("vllm:spec_decode_num_drafts", 0),
        totals.get("vllm:spec_decode_num_accepted_tokens", 0),
    )


# The per-op PDL stages where their GEMM tables are tuned (up to 8 requests
# at q = 4); wider steps run the stock stages in the same body.
PDL_POLICIES = {
    # The projections and norms as PDL kernels around the stock mixers.
    "pdl": {"body": "1-1024:layers", "gdn": "1-32:pdl", "attention": "1-32:pdl"},
    # Plus the persistent GDN verify core and the attention glue kernels.
    "pdl_kernels": {
        "body": "1-1024:layers",
        "gdn": "1-32:pdl_cute",
        "attention": "1-32:pdl_glue",
    },
    # The GDN core and attention kernels (stock MoE, which measured faster
    # than the fused block at every width), with the MTP drafter's layer
    # through the same stages.
    "pdl_kernels_draft": {
        "body": "1-1024:layers",
        "gdn": "1-32:pdl_cute",
        "attention": "1-32:pdl_glue",
        "mtp": "1-1024:layers",
    },
}

needs_80gb = pytest.mark.skipif(
    torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).total_memory < 75 * 2**30,
    reason="needs an 80 GB GPU",
)


def _runner(vllm_runner, additional_config):
    return vllm_runner(
        MODEL,
        max_model_len=4096,
        max_num_seqs=16,
        block_size=None,  # the hybrid page size picks it
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.85,
        kv_cache_dtype="fp8",
        mamba_ssm_cache_dtype="float16",
        use_replayssm=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        compilation_config={
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64],
        },
        additional_config=additional_config,
        enable_prefix_caching=False,
        disable_log_stats=False,
    )


def _generate(vllm_runner, additional_config):
    params = [SamplingParams(temperature=0.0, max_tokens=n) for n in MAX_TOKENS]
    with _runner(vllm_runner, additional_config) as llm:
        outputs = llm.llm.generate(PROMPTS, params)
        (planned,) = llm.llm.apply_model(_planned)
        acceptance = _acceptance(llm)
    tokens = [list(output.outputs[0].token_ids) for output in outputs]
    return tokens, planned, acceptance


@needs_80gb
def test_stock_bodies_match_the_stock_decode(vllm_runner, monkeypatch):
    # apply_model ships `_planned` to the engine process.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    results = {name: _generate(vllm_runner, config) for name, config in ARMS.items()}
    reference, planned, reference_acceptance = results.pop("stock decode")
    assert planned is None
    print(f"stock decode: (drafts, accepted) {reference_acceptance}")
    for name, (tokens, planned, acceptance) in results.items():
        # The decode graphs were captured through the specialized decode, so
        # the comparison is not of the stock path with itself.
        target, drafts = planned
        assert target and all(q == 4 for _, q in target), (name, target)
        print(f"{name}: planned (requests, q) {target}, drafter {drafts}")
        print(f"{name}: (drafts, accepted) {acceptance}")
        mismatched = [
            (i, next((j for j, (a, b) in enumerate(zip(r, t)) if a != b), None))
            for i, (r, t) in enumerate(zip(reference, tokens))
            if r != t
        ]
        assert not mismatched, f"{name}: (request, first differing token) {mismatched}"
        if "mtp" in ARMS[name].get("policy", {}):
            # Draft prefills (q = 4) and draft decodes (q = 1) were captured
            # through the drafter's specialized decode.
            (draft,) = drafts
            assert {q for _, q in draft} == {1, 4}, (name, draft)
            assert acceptance == reference_acceptance, name


@needs_80gb
@pytest.mark.parametrize("policy", list(PDL_POLICIES))
def test_pdl_stages_stay_close_to_the_stock_decode(vllm_runner, monkeypatch, policy):
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    arms = {
        "stock decode": {},
        "pdl stages": {
            "decode_backend": "latency_specialized",
            "policy": PDL_POLICIES[policy],
        },
    }
    outputs, acceptance = {}, {}
    for name, config in arms.items():
        with _runner(vllm_runner, config) as llm:
            outputs[name] = llm.generate_greedy_logprobs(
                PROMPTS, max_tokens=128, num_logprobs=5
            )
            (planned,) = llm.llm.apply_model(_planned)
            acceptance[name] = _acceptance(llm)
        print(f"{name}: planned (requests, q) {planned}")
        drafts, accepted = acceptance[name]
        al = 1 + accepted / drafts
        print(f"{name}: (drafts, accepted) {acceptance[name]}, AL {al:.3f}")
    reference, candidate = outputs["stock decode"], outputs["pdl stages"]
    first_differences = [
        next((j for j, (a, b) in enumerate(zip(r[0], c[0])) if a != b), None)
        for r, c in zip(reference, candidate)
    ]
    print(f"first differing token per prompt: {first_differences}")
    check_logprobs_close(
        outputs_0_lst=reference,
        outputs_1_lst=candidate,
        name_0="stock decode",
        name_1="pdl stages",
    )
    # A sanity bound on the drafts (a broken drafter shows as AL near 1); a
    # tight AL comparison needs far more prompts than these.
    (d0, a0), (d1, a1) = acceptance["stock decode"], acceptance["pdl stages"]
    assert abs((1 + a1 / d1) - (1 + a0 / d0)) <= 0.1 * (1 + a0 / d0), acceptance
