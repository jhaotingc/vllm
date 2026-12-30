# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerics of the specialized decode's head (`hopper/head`).

The head's arithmetic is the stock path's, so its results are held to
equality, which is more than the T2 contract asks:

- the fused kernel's logits (the values its top-k reads, written back
  through `dump`) are the bits of `F.linear(x, w)`: bf16 operands, float32
  accumulation, one bf16 rounding;
- each row's top-k is the exact top-k of those bf16 logits with ties to the
  lowest vocab id (the stock top-k's order), stop ids excluded (the
  `min_tokens` mask), NaN ordered as -inf; the row top-k kernel (many rows,
  after the stock GEMM) returns the same keys;
- sampling and verification on the top-k draw the stock sampler's tokens,
  draw for draw, from the same random streams (one known boundary
  difference: `test_verify_draws_the_stock_tokens`);
- the lossless 12-bit weight encoding decodes to the same bits, and the fused
  kernel on it returns the same logits and keys.

`TestHeadLogits` also runs the shared T2 suite on the fused kernel's logits,
with the bound of a bf16 GEMM accumulated in float32 and stored to bf16, so
the head reports in the same table as the decode's other kernels. The
runner's policy table and its startup refusal are tested at the end of the
logits section.

Weights are synthetic at the real lm_head shape (`[248320, 2048]` bf16), with
duplicated rows so that the top-k boundary falls inside a tie. Inputs are
drawn on the CPU: CUDA draws depend on the GPU's SM count, so a slice of the
GPU would test other values.
"""

import dataclasses
from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

from tests.models.common.specialized_decode import bounds as B
from tests.models.common.specialized_decode.numerics import DecodeNumerics
from tests.models.qwen3_5.nvidia.specialized_decode.numerics import (
    BF16_ROUNDOFF,
    Qwen35Spec,
)
from vllm.platforms import current_platform

if not current_platform.is_cuda() or not current_platform.is_device_capability_family(
    90
):
    pytest.skip("SM90 WGMMA", allow_module_level=True)

from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head import (  # noqa: E402
    encode as E,
)
from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head import (  # noqa: E402
    lm_head_topk as head,
)
from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.lm_head_topk import (  # noqa: E402
    EMPTY,
    LIST,
    MAX_STOP,
    HeadWorkspace,
    decode_keys,
    lm_head_topk,
    pick_config,
    reference_keys,
)
from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.row_topk import (  # noqa: E402
    row_topk,
)
from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.sample import (  # noqa: E402
    head_verify,
)

VOCAB, HIDDEN = 248320, 2048
MAX_ROWS = 1024  # the runner's largest logits batch
TOP_K = 20
# Rows 1000..1063 repeat row 999: a row aligned with it has 65 tied top
# logits, so its top-k boundary falls inside the tie.
TIE_ROW, TIE_COPIES = 999, 64

# Vocab rows per slice of the head, as it is drawn and as `HeadLogits.declare`
# converts it to float64.
_SLICE = 16384

_CACHE: dict = {}


def _num_sms() -> int:
    """The device's SM count, as the runner reads it: CI may run on a slice
    of the GPU."""
    device = torch.accelerator.current_device_index()
    return torch.cuda.get_device_properties(device).multi_processor_count


def _cpu(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _weight() -> torch.Tensor:
    if "w" not in _CACHE:
        generator = _cpu(0)
        w = torch.empty((VOCAB, HIDDEN), dtype=torch.bfloat16, device="cuda")
        for start in range(0, VOCAB, _SLICE):
            rows = min(_SLICE, VOCAB - start)
            part = torch.randn(rows, HIDDEN, generator=generator) * 0.02
            w[start : start + rows] = part.bfloat16().to("cuda")
        w[TIE_ROW + 1 : TIE_ROW + 1 + TIE_COPIES] = w[TIE_ROW]
        _CACHE["w"] = w
    return _CACHE["w"]


def _hidden(width: int, seed: int) -> torch.Tensor:
    """Rows whose logits look like an LM's: a Gaussian bulk (largest logit
    about 15) with one token raised by ~24 on most rows; every fourth row is
    raised by 48 along the tied rows instead, so that the tie is its top by a
    wide margin, and a few channels carry outliers."""
    generator = _cpu(seed)
    x = torch.randn(width, HIDDEN, generator=generator) * 3.3
    x[:, :: HIDDEN // 8] *= 8.0
    tokens = torch.randint(0, VOCAB, (width,), generator=generator)
    tokens[::4] = TIE_ROW
    lift = torch.full((width, 1), 24.0, dtype=torch.float64)
    lift[::4] = 48.0
    # float64 on the CPU, so the result does not depend on the GPU.
    wt = _weight()[tokens.to("cuda")].cpu().double()
    x = x.double() + lift * wt / wt.pow(2).sum(dim=1, keepdim=True)
    return x.bfloat16().to("cuda").contiguous()


def _row_meta(width: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row: k in 1..32 (20 on most rows, the checkpoint's top_k) and up
    to MAX_STOP excluded ids (stop tokens under min_tokens), -1 padded."""
    generator = _cpu(seed + 1)
    row_k = torch.full((width,), TOP_K, dtype=torch.int32, device="cuda")
    n = len(range(1, width, 3))
    row_k[1::3] = torch.randint(1, LIST + 1, (n,), generator=generator).to("cuda")
    stops = torch.full((width, MAX_STOP), -1, dtype=torch.int32, device="cuda")
    n = len(range(0, width, 2))
    stops[::2, 0] = TIE_ROW  # the tie's lowest id, on aligned rows
    stops[::2, 1] = torch.randint(0, VOCAB, (n,), generator=generator).to("cuda")
    return row_k, stops


def _fused(x, w, row_k, stops, config=None, dump=None):
    keys, tok = lm_head_topk(x, w, row_k, stops, config, dump=dump)
    return keys.clone(), tok.clone()


def _ids(keys: torch.Tensor) -> torch.Tensor:
    return decode_keys(keys)[1]


# ------------------------------------------------------------------ T2
@dataclass
class HeadLogits(Qwen35Spec):
    """The fused kernel's logits under the T2 suite. Its widths are the row
    tiles it pads to (`pick_config`): powers of two from 8 to 128, then
    128-row tiles up to the runner's 1024 rows."""

    @property
    def widths(self) -> tuple[int, ...]:
        return (8, 16, 32, 64, 128, 256, 512, MAX_ROWS)

    @property
    def max_width(self) -> int:
        return MAX_ROWS

    def supports(self, width: int) -> bool:
        return 1 <= width <= MAX_ROWS

    def build(self, width: int, seed: int):
        return _hidden(width, seed)

    def declare(self, inputs):
        """`x w^T`: exact bf16 products, a float32 accumulation chain over
        K (each addition off by up to one float32 ulp, which also covers
        truncating adders), one bf16 rounding of the store."""
        w = _weight()
        x64 = inputs.double()
        x_abs = x64.abs()
        value = x64.new_empty((x64.shape[0], VOCAB))
        error = torch.empty_like(value)
        # A float64 copy of the whole head is 4 GB: convert a slice at a time.
        for start in range(0, VOCAB, _SLICE):
            w64 = w[start : start + _SLICE].double()
            value[:, start : start + w64.shape[0]] = x64 @ w64.T
            error[:, start : start + w64.shape[0]] = x_abs @ w64.abs_().T
        error *= HIDDEN * 2 * B.F32_ROUNDOFF
        return B.rounded(B.Bounded(value, error), relative=BF16_ROUNDOFF)

    def run(self, inputs):
        width = inputs.shape[0]
        row_k = torch.full((width,), TOP_K, dtype=torch.int32, device="cuda")
        stops = torch.full((width, MAX_STOP), -1, dtype=torch.int32, device="cuda")
        dump = torch.empty((width, VOCAB), dtype=torch.bfloat16, device="cuda")
        _fused(inputs, _weight(), row_k, stops, dump=dump)
        return dump


class TestHeadLogits(DecodeNumerics):
    package = "vllm/models/qwen3_5/nvidia/specialized_decode"

    @pytest.fixture
    def spec(self):
        return HeadLogits()


# ------------------------------------------------------ logits and top-k
WIDTHS = [1, 3, 4, 13, 64, 65, 128, 200]


@pytest.mark.parametrize("width", WIDTHS)
def test_fused_logits_are_the_bits_of_f_linear(width: int):
    x = _hidden(width, seed=width)
    row_k, stops = _row_meta(width, seed=width)
    dump = torch.empty((width, VOCAB), dtype=torch.bfloat16, device="cuda")
    _fused(x, _weight(), row_k, stops, dump=dump)
    differ = dump.view(torch.int16) != F.linear(x, _weight()).view(torch.int16)
    assert not differ.any(), (
        f"{int(differ.sum())} logits differ from F.linear, first at "
        f"{differ.nonzero()[:4].tolist()}"
    )


@pytest.mark.parametrize("width", WIDTHS)
def test_fused_keys_are_the_exact_top_k(width: int):
    x = _hidden(width, seed=width)
    row_k, stops = _row_meta(width, seed=width)
    keys, tok = _fused(x, _weight(), row_k, stops)
    expected = reference_keys(F.linear(x, _weight()), row_k, stops)
    bad = (keys != expected).any(dim=1)
    assert not bad.any(), f"rows {bad.nonzero().flatten()[:8].tolist()} differ"
    assert torch.equal(tok, _ids(expected)[:, 0])
    # Aligned rows: the tie fills the top-k, lowest ids first, stop id skipped.
    aligned = torch.arange(0, width, 4, device="cuda")
    excluded = stops[aligned, 0] == TIE_ROW
    first = torch.where(excluded, TIE_ROW + 1, TIE_ROW)
    assert torch.equal(_ids(keys[aligned])[:, 0], first.to(torch.int64))


def test_fused_keys_order_nan_as_negative_infinity():
    width = 8
    x = _hidden(width, seed=7)
    x[3] = float("nan")  # every logit of row 3 is NaN: the lowest ids, in order
    row_k = torch.full((width,), TOP_K, dtype=torch.int32, device="cuda")
    stops = torch.full((width, MAX_STOP), -1, dtype=torch.int32, device="cuda")
    keys, _ = _fused(x, _weight(), row_k, stops)
    assert torch.equal(keys, reference_keys(F.linear(x, _weight()), row_k, stops))
    assert torch.equal(_ids(keys[3:4])[0, :TOP_K], torch.arange(TOP_K, device="cuda"))


@pytest.mark.parametrize("rows", [1, 17, 130])
def test_fused_handles_a_partial_vocab_tile(rows: int):
    """A vocab that is not a multiple of the 128-row tile (not this model's
    lm_head, but the kernel takes it)."""
    vocab = 32768 + 3 * 64
    generator = _cpu(11)
    w = (torch.randn(vocab, 512, generator=generator) * 0.05).bfloat16().to("cuda")
    x = torch.randn(rows, 512, generator=generator).bfloat16().to("cuda")
    row_k = torch.full((rows,), TOP_K, dtype=torch.int32, device="cuda")
    stops = torch.full((rows, MAX_STOP), -1, dtype=torch.int32, device="cuda")
    stops[:, 0] = vocab - 1
    config = dataclasses.replace(pick_config(rows, num_sms=16), num_ctas=16)
    dump = torch.empty((rows, vocab), dtype=torch.bfloat16, device="cuda")
    keys, _ = _fused(x, w, row_k, stops, config, dump=dump)
    assert torch.equal(keys, reference_keys(dump, row_k, stops))
    assert torch.equal(dump.view(torch.int16), F.linear(x, w).view(torch.int16))


@pytest.mark.parametrize("width", [1, 64, 65, 200, 512, MAX_ROWS])
def test_row_top_k_keys_are_the_exact_top_k(width: int):
    x = _hidden(width, seed=width)
    row_k, stops = _row_meta(width, seed=width)
    logits = F.linear(x, _weight())
    keys, tok = row_topk(logits, row_k, stops)
    expected = reference_keys(logits, row_k, stops)
    bad = (keys != expected).any(dim=1)
    assert not bad.any(), f"rows {bad.nonzero().flatten()[:8].tolist()} differ"
    assert torch.equal(tok, _ids(expected)[:, 0])


def test_row_top_k_empties_padded_rows():
    width = 16
    x = _hidden(width, seed=3)
    row_k, stops = _row_meta(width, seed=3)
    row_k[8:] = 0
    logits = F.linear(x, _weight())
    keys = torch.full((width, LIST), 7, dtype=torch.int64, device="cuda")
    tok = torch.full((width,), 7, dtype=torch.int64, device="cuda")
    row_topk(logits, row_k, stops, keys, tok)
    assert torch.equal(keys[:8], reference_keys(logits[:8], row_k[:8], stops[:8]))
    # A row with row_k 0 gets no top-k: an empty key list and token 0.
    assert (keys[8:] == EMPTY).all(), "a padded row's keys are not empty"
    assert (tok[8:] == 0).all(), "a padded row's token is not 0"


def test_reference_order_is_the_stock_samplers():
    """`reference_keys` (what every head path is held to) keeps the ids the
    stock sampler keeps on rows whose top logits are tied (65 copies of one
    weight row: a tie at rank 1 that straddles rank 20): `greedy_argmax`
    takes the lowest tied id, `apply_top_k_top_p` keeps exactly k, ties to
    the lowest ids."""
    from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
    from vllm.v1.worker.gpu.sample.topk_topp_sampler import apply_top_k_top_p

    width = 16
    x = _hidden(width, seed=5)
    logits = F.linear(x, _weight())
    no_stops = torch.full((width, MAX_STOP), -1, dtype=torch.int32, device="cuda")
    for k in (1, TOP_K):
        row_k = torch.full((width,), k, dtype=torch.int32, device="cuda")
        got = [
            sorted(r)
            for r in _ids(reference_keys(logits, row_k, no_stops))[:, :k].tolist()
        ]
        if k == 1:
            want = [[int(v)] for v in greedy_argmax(logits.float()).flatten().tolist()]
        else:
            kept = torch.isfinite(apply_top_k_top_p(logits.float(), row_k, None))
            want = [r.nonzero().flatten().tolist() for r in kept]
        assert got == want, f"k = {k}"


def test_row_meta_takes_k_1_at_temperature_0():
    """Greedy requests carry top_k = vocab size in the sampler's state (vLLM
    sets top_k = 0 at temperature 0); `row_meta` gives their rows k = 1."""
    from types import SimpleNamespace
    from typing import Any, cast

    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.runner import (
        row_meta,
    )

    def i32(values) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    bias = SimpleNamespace(
        stop_token_ids=SimpleNamespace(gpu=i32([[-1] * MAX_STOP] * 3)),
        min_lens=SimpleNamespace(gpu=i32([0, 0, 0])),
        num_stop_token_ids=SimpleNamespace(gpu=i32([0, 0, 0])),
    )
    row_k = i32([0] * 5)
    stops = i32([[0] * MAX_STOP] * 5)
    row_meta(
        row_k,
        stops,
        i32([0, 0, 1, 1, 2]),  # logits row -> request
        i32([0] * 5),
        i32([TOP_K, VOCAB, 5]),  # top_k per request
        torch.tensor([1.0, 0.0, 0.7], device="cuda"),  # temperature per request
        cast(Any, bias),
    )
    assert row_k.tolist() == [TOP_K, TOP_K, 1, 1, 5]
    assert (stops == -1).all()


# ------------------------------------------------------ policy and refusal
def _policy(spec: str):
    """A policy whose `head` entry is the batch table `spec` (stock where it
    leaves a row count out)."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime.policy import (
        batch_table,
    )

    table = batch_table(spec)
    return lambda entry, rows: table.get(rows, "stock") if entry == "head" else None


def test_the_policy_lists_the_head_choices():
    """The policy keeps its own copy of the head's choices (its startup check
    imports no kernels); they must agree."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.runner import (
        CHOICES,
    )
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import policy

    assert set(policy.CHOICES["head"]) == set(CHOICES)


def test_head_table_reads_the_policy():
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.runner import (
        head_table,
    )

    table = head_table(_policy("1-32:lossless,33-64:fused,65-1024:split"))
    assert len(table) == MAX_ROWS
    assert table[1] == table[32] == "lossless"
    assert table[33] == table[64] == "fused"
    assert table[65] == table[MAX_ROWS] == "split"
    assert head_table(None) == {}
    with pytest.raises(ValueError, match="unknown choices"):
        head_table(lambda entry, rows: "unknown")


def test_a_requested_head_refuses_an_unsupported_deployment():
    """With the policy selecting the head, a deployment it cannot serve does
    not start, and the error names every reason; with the head entry stock
    nothing is installed and nothing is refused."""
    from types import SimpleNamespace as NS
    from typing import Any, cast

    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.runner import (
        install_fused_head,
    )

    vllm_config = NS(
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
        model_config=NS(masked_token_ids=[7]),
        speculative_config=None,
    )
    model = NS(
        lm_head=NS(weight=torch.empty((8, 4), dtype=torch.float8_e4m3fn)),
        logits_processor=NS(scale=1.0, soft_cap=None),
    )
    sampler = cast(Any, NS())
    with pytest.raises(ValueError) as refused:
        install_fused_head(vllm_config, model, "cuda", sampler, _policy("1-64:fused"))
    for reason in (
        "masked token ids",
        "no speculative decoding",
        "the lm_head is not an unquantized bf16 matrix",
    ):
        assert reason in str(refused.value)
    stock = _policy("1-1024:stock")
    assert install_fused_head(vllm_config, model, "cuda", sampler, stock) is None

    # The lossless encoding's own limit is named with the others.
    model.lm_head = NS(weight=torch.empty((100, 64), dtype=torch.bfloat16))
    lossless = _policy("1-32:lossless,33-64:fused")
    with pytest.raises(ValueError) as refused:
        install_fused_head(vllm_config, model, "cuda", sampler, lossless)
    assert "masked token ids" in str(refused.value)
    assert "no lossless lm_head: " in str(refused.value)


def test_head_refusals_split_into_config_and_model_reasons():
    """The configuration's reasons need no weights; the model's include the
    lossless encoding's only when the policy picks `lossless`. A model state
    gathers each with its own refusals; all-stock choices refuse nothing."""
    from types import SimpleNamespace as NS

    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.checks import (
        unsupported_config,
        unsupported_model,
    )

    # TP2: the specialized decode's own refusal, not repeated by the head.
    vllm_config = NS(
        parallel_config=NS(tensor_parallel_size=2, pipeline_parallel_size=1),
        model_config=NS(masked_token_ids=[7]),
        speculative_config=None,
    )
    assert unsupported_config(vllm_config, {"stock"}) == []
    reasons = unsupported_config(vllm_config, {"stock", "fused"})
    assert "masked token ids" in reasons
    assert not any("parallel" in r for r in reasons)
    # 100 vocab rows: not a multiple of the encoding's 128.
    model = NS(
        lm_head=NS(weight=torch.empty((100, 64), dtype=torch.bfloat16)),
        logits_processor=NS(scale=1.0, soft_cap=None),
    )
    reasons = unsupported_model(model, {"lossless", "split"})
    assert len(reasons) == 1
    assert reasons[0].startswith("no lossless lm_head: ")
    assert unsupported_model(model, {"fused", "split"}) == []
    assert unsupported_model(model, {"stock"}) == []


def test_the_draft_step_declines_sampled_drafts():
    """The head's draft step returns argmax tokens, so when the drafts are
    sampled from the draft distribution it leaves the step to the stock path
    (before touching the weights or a workspace)."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.head.runner import (
        FusedHead,
    )

    head = FusedHead.__new__(FusedHead)
    head.table = {4: "fused"}
    head.greedy_drafts = False
    x = torch.zeros((4, HIDDEN), dtype=torch.bfloat16, device="cuda")
    assert head.draft_top_tokens(x) is None


@pytest.mark.parametrize("width", [1, 13, 64, 200])
def test_fused_cuda_graph_replay_matches_eager(width: int):
    x = _hidden(width, seed=width)
    row_k, stops = _row_meta(width, seed=width)
    eager, _ = _fused(x, _weight(), row_k, stops)
    config = pick_config(width, _num_sms())
    workspace = HeadWorkspace(width, config.num_ctas, x.device)
    lm_head_topk(x, _weight(), row_k, stops, config, workspace)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        lm_head_topk(x, _weight(), row_k, stops, config, workspace)
    for _ in range(2):
        workspace.keys.fill_(EMPTY)
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(workspace.keys[:width], eager)


@pytest.mark.parametrize("width", [4, 200])
def test_tvm_ffi_launches_match_dlpack_launches(width: int):
    """The kernels launch through TVM FFI (cheap on the host); the DLPack
    fallback computes the same keys."""
    x = _hidden(width, seed=width)
    row_k, stops = _row_meta(width, seed=width)
    logits = F.linear(x, _weight())
    keys = {}
    try:
        for ffi in (True, False):
            head.USE_TVM_FFI = ffi
            fused, _ = _fused(x, _weight(), row_k, stops)
            split, _ = row_topk(logits, row_k, stops)
            keys[ffi] = (fused.clone(), split.clone())
    finally:
        head.USE_TVM_FFI = True
    assert not head.FFI_ERRORS, head.FFI_ERRORS
    assert torch.equal(keys[True][0], keys[False][0])
    assert torch.equal(keys[True][1], keys[False][1])


# ------------------------------------------------------------- sampling
def _stock_and_head(x, temp: float, seed: int, min_tokens: bool, q: int = 4):
    """One verification step of `x.shape[0] // q` requests with `q - 1`
    greedy drafts each, through the stock path (bf16 logits, fp32 copy,
    min_tokens mask, temperature, top-k/top-p, rejection sampling) and the
    head (top-k keys, `head_verify`), on the same seeds."""
    from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
    from vllm.v1.worker.gpu.sample.topk_topp_sampler import apply_top_k_top_p
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
        rejection_sample,
    )

    n = x.shape[0]
    reqs = n // q
    dev = x.device
    w = _weight()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    logits = F.linear(x, w)
    # Drafts: the target's argmax of the previous row (accepted) or a random id.
    top = logits.float().argmax(-1)
    rnd = torch.randint(0, VOCAB, (n,), generator=generator).to(dev)
    accept = (torch.rand(n, generator=generator) < 0.7).to(dev)
    draft = torch.where(accept, torch.roll(top, 1), rnd).to(torch.int64)
    req = torch.arange(reqs, device=dev, dtype=torch.int32).repeat_interleave(q)
    local = torch.arange(q, device=dev, dtype=torch.int32).repeat(reqs)
    pos = (2000 + local).to(torch.int64)
    cu = torch.arange(0, n + 1, q, device=dev, dtype=torch.int32)
    idx_map = torch.arange(reqs, device=dev, dtype=torch.int32)
    temperature = torch.full((reqs,), temp, device=dev)
    seeds = torch.randint(-(2**62), 2**62, (reqs,), generator=generator).to(dev)
    top_k = torch.full((reqs,), TOP_K, dtype=torch.int32, device=dev)
    top_p = torch.full((reqs,), 0.95, device=dev)
    # min_tokens: on even requests, the two most likely tokens of each row are
    # stop ids that may not be sampled yet.
    stops = torch.full((n, MAX_STOP), -1, dtype=torch.int32, device=dev)
    if min_tokens:
        masked = (req % 2 == 0)[:, None]
        two = logits.float().topk(2, dim=-1).indices.int()
        stops[:, :2] = torch.where(masked, two, -1)

    proc = logits.float()
    rows = (stops >= 0).nonzero()
    proc[rows[:, 0], stops[rows[:, 0], rows[:, 1]].long()] = float("-inf")
    apply_temperature(proc, req, temperature)
    proc = apply_top_k_top_p(proc, top_k[req.long()], top_p[req.long()])
    stock = rejection_sample(
        proc, None, draft, cu, pos, idx_map, req, local, temperature, seeds, q - 1,
        None, use_fp64=False, skip_masked_vocab_blocks=True,
        draft_temperature=temperature,
    )  # fmt: skip
    row_k = top_k[req.long()]
    keys, _ = lm_head_topk(x, w, row_k, stops)
    head = head_verify(
        keys, draft, cu, idx_map, temperature, top_k, top_p, seeds, pos, q - 1
    )
    return stock, head


@pytest.mark.parametrize("q", [4, 8])  # MTP3 and DFlash7: 3 and 7 drafts
@pytest.mark.parametrize("min_tokens", [False, True])
@pytest.mark.parametrize("temp", [1.0, 0.7, 0.0])
def test_verify_draws_the_stock_tokens(temp: float, min_tokens: bool, q: int):
    """The head's verification draws the stock rejection sampler's tokens,
    draw for draw, on the same kept set and seeds, at q - 1 drafts per request.

    Two float32 effects can make a draw differ; neither is exercised here.
    The head sums the kept set (top-p mass, log-sum-exp) over at most 32
    terms in list order, where stock sums the masked full vocabulary
    blockwise, so a row whose top-p mass lies within a few ulps of `top_p`
    can keep a different set, and an acceptance whose uniform lies that
    close to its threshold can be decided the other way. And the head breaks
    an exact tie between two Gumbel scores by list order (larger logit
    first), where stock takes the lower token id. Over 7.2 million plain
    draws on an H200, 2 differed; no verification or acceptance decision
    did. The inputs are drawn on the CPU and the seeds are fixed, so the
    result does not depend on the GPU's SM count. A mismatch on other seeds
    is to be checked against both (by recomputing stock's scores, kept set
    and uniforms) before anything else is concluded."""
    x = _hidden(64, seed=3)
    mismatched = []
    for seed in range(8):
        (s_s, s_n), (h_s, h_n) = _stock_and_head(x, temp, seed, min_tokens, q)
        for r in range(s_n.shape[0]):
            n = int(s_n[r])
            if int(h_n[r]) != n or not torch.equal(s_s[r, :n], h_s[r, :n]):
                mismatched.append((seed, r))
    assert not mismatched, f"requests drawn differently: {mismatched[:8]}"


# ------------------------------------------------------ lossless encoding
def _encodable() -> torch.Tensor:
    """A weight with zeros, -0.0, subnormals, tiny and huge values, all-zero
    rows (padding) and one chunk at the escape limit."""
    generator = torch.Generator(device="cpu").manual_seed(5)
    w = (torch.randn(4096, HIDDEN, generator=generator) * 0.02).bfloat16()
    pick = torch.randperm(w.numel(), generator=generator)
    flat = w.view(-1)
    flat[pick[:100]] = 0.0
    flat[pick[100:200]] = -0.0
    flat.view(torch.int16)[pick[200:300]] = torch.randint(
        1, 0x7F, (100,), generator=generator, dtype=torch.int16
    )
    flat[pick[300:400]] *= 1e-6
    flat[pick[400:500]] *= 300.0
    # Chunk (stage 2, group 1): magnitudes in [0.01, 0.04), so that only the
    # planted values leave the exponent window.
    mag = torch.rand(64 * 64, generator=generator) * 0.03 + 0.01
    sign = torch.where(torch.rand(64 * 64, generator=generator) < 0.5, -1.0, 1.0)
    chunk = (mag * sign).bfloat16()
    chunk[torch.randperm(chunk.numel(), generator=generator)[: E.MAX_ESC]] = 1e-9
    w[64:128, 128:192] = chunk.view(64, 64)
    w[192:256] = 0.0
    return w.cuda()


def test_encoding_round_trips_bit_for_bit():
    w = _encodable()
    enc = E.encode(w)
    assert E.check(w, enc)
    chunks = (w.shape[0] // E.ROWS) * (w.shape[1] // E.STAGE_K)
    assert enc.nbytes == chunks * E.CHUNK_BYTES
    escapes = enc.chunks[:, :, E.ESC_OFFSET :].contiguous().view(torch.int32)
    per_chunk = (escapes != -1).sum(dim=-1)  # [stage, group]
    assert int(per_chunk[2, 1]) == E.MAX_ESC
    assert int(per_chunk[:, 3].sum()) == 0, "all-zero rows need no escapes"


def test_encoding_keeps_inf_and_nan():
    w = (torch.randn(128, 128, generator=_cpu(13)) * 0.02).bfloat16().to("cuda")
    w[5, :64] = 3e38
    w[5, 7] = float("inf")
    w[9, 64:] = -3e38
    w[9, 70] = float("-inf")
    w[13, :64] = float("nan")
    enc = E.encode(w)
    assert torch.equal(E.decode(enc).view(torch.int16), w.view(torch.int16))


def test_encoding_refuses_a_chunk_past_the_escape_limit():
    w = _encodable()
    w[0, : E.MAX_ESC + 1] = 1e-12  # rows 0..63, K 0..63: one escape too many
    with pytest.raises(ValueError):
        E.encode(w)


@pytest.mark.parametrize("width", [1, 4, 8, 13, 64])
@pytest.mark.parametrize("real_shape", [False, True])
def test_encoded_head_equals_the_bf16_head(width: int, real_shape: bool):
    w = _weight() if real_shape else _encodable()
    key = ("enc", real_shape)
    if key not in _CACHE:
        _CACHE[key] = E.encode(w)
    enc = _CACHE[key]
    if real_shape:
        x = _hidden(width, seed=width)
    else:
        x = torch.randn(width, HIDDEN, generator=_cpu(width)).bfloat16().to("cuda")
    vocab = w.shape[0]
    row_k = torch.full((width,), TOP_K, dtype=torch.int32, device="cuda")
    stops = torch.full((width, MAX_STOP), -1, dtype=torch.int32, device="cuda")
    config = pick_config(width, _num_sms())
    tiles = vocab // (64 * config.row_wgs)
    if config.num_ctas > tiles:  # the small weight: every CTA owns a tile
        config = dataclasses.replace(config, num_ctas=tiles)
    plain = torch.empty((width, vocab), dtype=torch.bfloat16, device="cuda")
    coded = torch.empty_like(plain)
    keys_plain, _ = _fused(x, w, row_k, stops, config, dump=plain)
    keys_coded, _ = _fused(x, enc, row_k, stops, config, dump=coded)
    assert torch.equal(coded.view(torch.int16), plain.view(torch.int16))
    assert torch.equal(keys_coded, keys_plain)
    if real_shape:
        assert torch.equal(coded.view(torch.int16), F.linear(x, w).view(torch.int16))
