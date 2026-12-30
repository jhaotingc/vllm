# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exactness of the planes head (`hopper/head/planes_head.py`).

The planes head ranks the vocab with an 8-bit e4m3 code of the lm_head and a
rigorous bound on the code's error, takes an exact grid-wide threshold, then
recomputes the candidates' logits from the bf16 weight with the bf16 head's
own arithmetic. Its keys are therefore held to equality with the bf16 fused
head's (`lm_head_topk`): the same top-k, ties to the lowest vocab id, stop ids
excluded. The weights and inputs are `test_head.py`'s: synthetic at the real
lm_head shape, with a run of tied rows at the top-k boundary that crosses two
CTAs' vocab tiles, and stop ids inside the tie. A missing arrival at the
grid-wide exchange traps, and the head is refused where other clients may
share the SMs.
"""

import subprocess
import sys

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda() or not current_platform.is_device_capability_family(
    90
):
    pytest.skip("SM90 WGMMA", allow_module_level=True)

from tests.models.qwen3_5.nvidia.specialized_decode.test_head import (  # noqa: E402
    HIDDEN,
    VOCAB,
    _hidden,
    _num_sms,
    _row_meta,
    _weight,
)
from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.lm_head_topk import (  # noqa: E402
    EMPTY,
    HeadWorkspace,
    lm_head_topk,
)
from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.planes8 import (  # noqa: E402
    check8,
    encode8,
)
from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.planes_head import (  # noqa: E402
    pick_planes_config,
    planes_topk,
)

MAX_ROWS = 8  # the planes head's row tile
_CACHE: dict = {}


def _planes():
    if "p" not in _CACHE:
        _CACHE["p"] = encode8(_weight(), 1)
    return _CACHE["p"]


def _inputs(width: int, seed: int):
    x = _hidden(width, seed=seed)
    row_k, stops = _row_meta(width, seed=seed)
    return x, row_k, stops


def _planes_keys(x, row_k, stops, workspace):
    config = pick_planes_config(MAX_ROWS, _num_sms())
    keys, tok = planes_topk(x, _planes(), row_k, stops, config, workspace)
    return keys.clone(), tok.clone()


def test_planes_code_checks_against_the_weight():
    """The stored code against a fresh encode, the kernel's decode against
    the encoder's values, and the bound tables against the decode."""
    check = check8(_weight(), _planes())
    assert check["ok"], check


@pytest.mark.parametrize("width", range(1, MAX_ROWS + 1))
def test_planes_keys_are_the_bf16_heads(width: int):
    x, row_k, stops = _inputs(width, seed=100 + width)
    workspace = HeadWorkspace(MAX_ROWS, _num_sms(), x.device)
    keys, tok = _planes_keys(x, row_k, stops, workspace)
    want_keys, want_tok = lm_head_topk(x, _weight(), row_k, stops)
    assert torch.equal(keys, want_keys)
    assert torch.equal(tok, want_tok)
    # One call: every CTA arrived once at the edge.
    assert workspace.edge.tolist() == [workspace.part.shape[1]]


@pytest.mark.parametrize("width", [1, MAX_ROWS])
def test_planes_cuda_graph_replay_matches_eager(width: int):
    """Replays reuse the edge counter, which grows by the CTA count per call."""
    x, row_k, stops = _inputs(width, seed=200 + width)
    workspace = HeadWorkspace(MAX_ROWS, _num_sms(), x.device)
    eager, _ = _planes_keys(x, row_k, stops, workspace)
    torch.accelerator.synchronize()
    config = pick_planes_config(MAX_ROWS, _num_sms())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        planes_topk(x, _planes(), row_k, stops, config, workspace)
    for _ in range(3):
        workspace.keys.fill_(EMPTY)
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(workspace.keys[:width], eager)
    assert workspace.edge.tolist() == [4 * workspace.part.shape[1]]


# One planes pass after a warm one, with the edge counter one past a multiple
# of the CTA count: the CTA that takes the last ticket waits for arrivals of a
# call that never comes. Synthetic weight and input at the given shape.
_WITHHELD_ARRIVAL = """
import sys

import torch

from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.lm_head_topk import (
    MAX_STOP,
    HeadWorkspace,
)
from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.planes8 import encode8
from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.planes_head import (
    pick_planes_config,
    planes_topk,
)

vocab, hidden, max_rows = (int(a) for a in sys.argv[1:])
device = torch.accelerator.current_device_index()
sms = torch.cuda.get_device_properties(device).multi_processor_count
generator = torch.Generator().manual_seed(0)
w = (torch.randn(vocab, hidden, generator=generator) * 0.02).bfloat16().cuda()
x = torch.randn(1, hidden, generator=generator).bfloat16().cuda()
row_k = torch.full((1,), 20, dtype=torch.int32, device="cuda")
stops = torch.full((1, MAX_STOP), -1, dtype=torch.int32, device="cuda")
planes = encode8(w, 1)
config = pick_planes_config(max_rows, sms)
workspace = HeadWorkspace(max_rows, sms, x.device)
planes_topk(x, planes, row_k, stops, config, workspace)
torch.accelerator.synchronize()
workspace.edge += 1
planes_topk(x, planes, row_k, stops, config, workspace)
print("launched", flush=True)
torch.accelerator.synchronize()
print("returned", flush=True)
"""


def test_planes_withheld_arrival_traps():
    """A missing arrival at the edge ends the launch in a trap: no hang, and
    no keys that may differ. The child prints `launched` once the pass is
    issued, so a failure to build or compile cannot pass for the trap."""
    done = subprocess.run(
        [sys.executable, "-c", _WITHHELD_ARRIVAL, str(VOCAB), str(HIDDEN), "8"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert "launched" in done.stdout.split(), (
        "the pass was never issued:\n" + done.stderr[-2000:]
    )
    assert done.returncode != 0 and "returned" not in done.stdout.split(), (
        "a pass with a withheld arrival completed"
    )


def test_planes_is_refused_where_the_sms_may_be_shared(monkeypatch):
    """The edge waits for every CTA of the grid, so where other clients'
    blocks may share the SMs (an MPS client) the weights pass refuses
    `planes`, naming the reason; the other choices are not refused."""
    from types import SimpleNamespace as NS

    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.checks import (
        unsupported_model,
    )
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import decode

    model = NS(
        lm_head=NS(weight=torch.empty((128, 64), dtype=torch.bfloat16)),
        logits_processor=NS(scale=1.0, soft_cap=None),
    )
    shared = "an MPS client (other clients' blocks share its SMs)"
    monkeypatch.setattr(decode, "sm_sharing_reasons", lambda: [shared])
    assert unsupported_model(model, {"planes", "fused"}) == [
        f"planes: {shared}; its edge needs all its CTAs resident at once"
    ]
    assert unsupported_model(model, {"fused", "split"}) == []
    monkeypatch.setattr(decode, "sm_sharing_reasons", lambda: [])
    assert unsupported_model(model, {"planes"}) == []
