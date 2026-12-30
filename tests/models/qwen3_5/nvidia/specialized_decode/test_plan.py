# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which steps the Qwen3.5 specialized decode plans. CPU only: `plan()` reads
host metadata and the forward context, which are stood in for here."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import decode as D
from vllm.models.qwen3_5.nvidia.specialized_decode.runtime.metadata import classify
from vllm.models.qwen3_5.nvidia.specialized_decode.runtime.policy import Policy
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

pytestmark = pytest.mark.cpu_test

Q = 4  # MTP with 3 draft tokens


def _gdn(requests=8, q=Q, prefills=0, decodes=0, rows=None):
    """GDN metadata of a step with `requests` verify rows of `q` tokens (q > 1)
    or single-token decode rows (q = 1), plus `prefills` prompt rows."""
    spec = requests if q > 1 else 0
    return GDNAttentionMetadata(
        num_prefills=prefills,
        num_prefill_tokens=prefills * 16,
        num_decodes=decodes + (requests if q == 1 else 0),
        num_decode_tokens=decodes + (requests if q == 1 else 0),
        num_spec_decodes=spec,
        num_spec_decode_tokens=spec * q,
        num_actual_tokens=requests * q + decodes + prefills * 16,
        spec_state_indices_tensor=torch.zeros(rows if rows is not None else spec, q - 1)
        if spec
        else None,
    )


def _attention(max_query_len=Q):
    return SimpleNamespace(max_query_len=max_query_len)


def _step(gdn=None, attention=None):
    return {
        "layers.0.linear_attn": gdn or _gdn(),
        "layers.3.self_attn": attention or _attention(),
    }


# ------------------------------------------------------------------ classify
def test_a_uniform_verify_step():
    assert classify(_step(), 32, Q) == (8, Q)


def test_a_single_token_decode_in_a_speculative_deployment():
    step = _step(_gdn(requests=8, q=1), _attention(1))
    assert classify(step, 8, Q) == (8, 1)


@pytest.mark.parametrize(
    "step, tokens, reason",
    [
        ({}, 32, "no per-layer attention metadata"),
        ({"layers.3.self_attn": _attention()}, 32, "no GDN metadata"),
        (_step(), 30, "not a whole number"),
        (_step(_gdn(prefills=1)), 32, "prefill rows"),
        (_step(_gdn(decodes=1)), 32, "non-uniform verify"),
        (_step(_gdn(rows=4)), 32, "non-uniform verify"),
        (_step(attention=_attention(16)), 32, "max_query_len 16"),
    ],
)
def test_other_steps_are_left_to_the_stock_forward(step, tokens, reason):
    result = classify(step, tokens, Q)
    assert isinstance(result, str) and reason in result, result


# ---------------------------------------------------------------------- plan
@pytest.fixture
def decode():
    """A SpecializedDecode without a model: `plan()` reads only the policy,
    q and whether the caches are bound."""
    decode = D.SpecializedDecode.__new__(D.SpecializedDecode)
    decode.q = Q
    decode.policy = Policy()
    decode.kv_bound = True
    decode.planned = {}
    decode.skipped = {}
    return decode


@pytest.fixture
def capture(monkeypatch):
    """Stand in for a FULL decode graph capture with `context`."""
    state = SimpleNamespace(
        capturing=True,
        context=SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.FULL,
            attn_metadata=_step(),
            slot_mapping={},
        ),
    )
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: state.capturing
    )
    monkeypatch.setattr(
        D, "is_forward_context_available", lambda: state.context is not None
    )
    monkeypatch.setattr(D, "get_forward_context", lambda: state.context)
    return state


def _positions(tokens):
    return torch.zeros(3, tokens, dtype=torch.long)


def test_a_full_decode_capture_is_planned(decode, capture):
    step = decode.plan(_positions(32), None)
    assert step is not None
    assert (step.tokens, step.requests, step.q, step.body) == (32, 8, Q, "stock")
    assert decode.planned == {(8, Q): "stock"}


def test_steps_outside_a_capture_run_the_stock_forward(decode, capture):
    capture.capturing = False  # eager steps, warmup, profiling, replays
    assert decode.plan(_positions(32), None) is None
    assert decode.planned == {}


def test_without_a_forward_context(decode, capture):
    capture.context = None
    assert decode.plan(_positions(32), None) is None


@pytest.mark.parametrize("mode", [CUDAGraphMode.PIECEWISE, CUDAGraphMode.NONE])
def test_piecewise_captures_are_not_planned(decode, capture, mode):
    # A PIECEWISE graph is keyed by token count alone: mixed steps replay it.
    capture.context.cudagraph_runtime_mode = mode
    assert decode.plan(_positions(32), None) is None


def test_captures_before_the_caches_are_bound(decode, capture):
    decode.kv_bound = False
    assert decode.plan(_positions(32), None) is None
    assert decode.skipped == {32: "KV cache not bound yet"}


def test_mixed_and_ragged_steps(decode, capture):
    capture.context.attn_metadata = _step(_gdn(prefills=1))
    assert decode.plan(_positions(48), None) is None
    assert "prefill rows" in decode.skipped[48]


def test_widths_the_policy_gives_no_body(decode, capture):
    decode.policy = Policy({"body": "1-16:stock"})
    assert decode.plan(_positions(32), None) is None
    assert decode.skipped[32] == "no body at this token count (policy)"
    capture.context.attn_metadata = _step(_gdn(requests=4))
    assert decode.plan(_positions(16), None).requests == 4


def test_pipeline_stage_inputs(decode, capture):
    assert decode.plan(_positions(32), object()) is None


def test_coverage_names_planned_and_skipped_widths(decode, capture):
    for requests in (1, 2, 3, 8):
        capture.context.attn_metadata = _step(_gdn(requests=requests))
        decode.plan(_positions(requests * Q), None)
    decode.kv_bound = False
    decode.plan(_positions(512), None)
    line = decode.coverage()
    assert "stock q=4: 1-3,8" in line and "512: KV cache not bound yet" in line, line
