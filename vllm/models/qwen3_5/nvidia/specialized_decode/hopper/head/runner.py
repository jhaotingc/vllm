# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serving glue of the fused head: the model state's sampler hooks.

The model runner computes logits and samples outside the decode CUDA graph.
On a step the fused head serves:

1. `select_sample_hidden_states` hands the step's batch to `FusedHead.begin`;
2. `compute_sample_logits` calls `FusedHead.serve`, which runs `row_meta`
   (per logits row: its request's `top_k`, and its `min_tokens` stop ids while
   the row's position is below the request's minimum length, as the stock
   logit-bias kernel masks them) and then each row's exact top-k of the bf16
   logits: `lm_head_topk` (`fused`: one GEMM kernel with a top-k epilogue) or
   the stock GEMM plus `row_topk` (`split`), as the policy's `head` entry
   chooses by the step's logits rows. It returns an empty logits tensor;
3. `HeadRejectionSampler` (called with the drafter's `draft_logits` cache)
   runs `head_verify` on those keys: temperature, top-k, top-p, verification
   of greedy or probabilistic drafts and the recovered or bonus draw, with the
   stock random streams.

Greedy drafts can take the same kernel: `FusedHead.draft_top_tokens` is the
exact argmax of the bf16 draft logits (`k = 1`, ties to the first index, NaN
as `-inf`, as `greedy_argmax`), without writing the logits.

The `lossless` choice is the fused kernel reading the lm_head in the 12-bit
lossless encoding of `encode.py` (0.76x the bytes, decoded in the kernel to
the same bf16 operands): an extra copy of about 0.77 GB beside the bf16
weight, which the other paths keep using. It is built only when the policy
picks `lossless` at some row count, and checked bit for bit against the
weight at startup; a mismatch refuses to start. On H200 it is faster than the
bf16 weight up to 32 logits rows; above that the in-kernel decode no longer
hides behind the weight stream.

`serve` and `finish` are host decisions around two device halves,
`compute_keys` and `verify`, which a caller can record in a CUDA graph per
step shape (`choice` is host-only).

`HeadSampler` and `HeadRejectionSampler` share the stock samplers' state;
every step the head does not serve takes the stock path unchanged. This is the
pattern of the DSv4.1 ROCm fused LM head on main.

A request is served when the fused path computes exactly what the stock
sampler would: no logprobs, structured outputs, `min_p`, penalties, bad
words, logit bias, allowed token ids or thinking budget; `top_k` in `1..32`,
or temperature 0 (greedy: `k = 1`); at most `MAX_STOP` `min_tokens` stop ids.
"""

import dataclasses
import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    gather_draft_sampled,
)

from . import encode as head_encode
from .checks import (
    language_model,
    requested,
    unsupported_config,
    unsupported_model,
)
from .lm_head_topk import (
    FFI_ERRORS,
    LIST,
    MAX_STOP,
    HeadConfig,
    HeadWorkspace,
    lm_head_topk,
    pick_config,
)
from .planes8 import check8, encode8
from .planes_head import pick_planes_config, planes_topk
from .row_topk import row_topk
from .sample import head_verify

logger = init_logger(__name__)

# Logits rows per step the fused head can serve: 128 requests x 8 tokens.
MAX_ROWS = 1024
# What the policy's `head` entry can select per logits-row count: the fused
# kernel on the bf16 weight or on the lossless encoding (H200: the encoding is
# faster at 1-32 rows for k = 20 and k = 1, slower at 64), the stock GEMM then
# the row top-k, or the stock lm_head and samplers. `planes` computes the
# keys with the planes head (`planes_head.py`): an 8-bit e4m3 code of the
# lm_head with a rigorous error bound, an exact grid-wide k-th threshold,
# then the exact bf16 logits of the candidates, so the keys are the `fused`
# keys bit for bit (H200: faster than `lossless` at 1-8 rows); verification
# is unchanged.
CHOICES = ("fused", "lossless", "planes", "split", "stock")
# The choices that run the fused kernel.
FUSED = ("fused", "lossless")
# Logits rows per step `planes` can serve (the planes head's block_t).
PLANES_MAX_ROWS = 8
# Seconds between two cumulative stats lines in the log (`FusedHead.serve`).
STATS_INTERVAL_S = 10.0


@dataclass
class Pending:
    """A step whose top-k keys are computed, waiting for verification."""

    keys: torch.Tensor  # [rows, LIST] int64
    draft_sampled: torch.Tensor  # [rows] int64
    pos: torch.Tensor  # [rows] int64
    input_batch: Any


def _state(sampler: Sampler, cls):
    return next(p for p in sampler.logits_processors if isinstance(p, cls))


def custom_processors(sampler: Sampler) -> bool:
    """Whether the sampler has logits processors other than vLLM's own."""
    return any(
        not isinstance(p, (LogitBiasState, PenaltiesState, BadWordsState))
        for p in sampler.logits_processors
    )


def unsupported_reason(sampler: Sampler, req_idx: int, sampling_params) -> str | None:
    """Why the fused head cannot serve a request, or None (step-level checks
    are in `FusedHead.ineligible`)."""
    states = sampler.sampling_states
    if sampling_params.logprobs is not None:
        return "logprobs"
    if getattr(sampling_params, "prompt_logprobs", None) is not None:
        return "prompt logprobs"
    if getattr(sampling_params, "structured_outputs", None) is not None:
        return "structured outputs"
    if states.min_p.np[req_idx] != 0.0:
        return "min_p"
    # Greedy requests (temperature 0) carry top_k = vocab size; they take k = 1.
    if states.temperature.np[req_idx] != 0.0:
        top_k = int(states.top_k.np[req_idx])
        if not 1 <= top_k <= LIST:
            return f"top_k outside 1..{LIST}"
    bias = _state(sampler, LogitBiasState)
    if (
        bias.num_allowed_token_ids.np[req_idx]
        or bias.num_logit_bias.np[req_idx]
        or bias.restore_when_all_masked.np[req_idx]
    ):
        return "logit bias or allowed token ids"
    if bias.num_stop_token_ids.np[req_idx] > MAX_STOP:
        return f"more than {MAX_STOP} min_tokens stop ids"
    if _state(sampler, PenaltiesState).use_penalty[req_idx]:
        return "penalties"
    if _state(sampler, BadWordsState).num_bad_words.np[req_idx]:
        return "bad words"
    thinking = sampler.thinking_budget_state
    if thinking.enabled and thinking.use_thinking_budget[req_idx]:
        return "a thinking budget"
    return None


def startup_unsupported(vllm_config, model, sampler: Sampler, choices) -> list[str]:
    """Every reason the fused head cannot be used in this deployment: the
    configuration's and the model's (`checks`; the specialized decode gathers
    them earlier, with its other refusals) and the sampler's own."""
    reasons = unsupported_config(vllm_config, choices)
    reasons += unsupported_model(model, choices)
    if (
        requested(choices)
        and getattr(sampler, "compute_nans", False)
        and "NaN counting" not in reasons
    ):
        reasons.append("NaN counting")
    return reasons


@triton.jit
def _row_meta_kernel(
    row_k_ptr,
    stops_ptr,
    expanded_idx_mapping_ptr,
    pos_ptr,
    top_k_ptr,
    temperature_ptr,
    min_lens_ptr,
    num_stop_ptr,
    stop_ids_ptr,
    stop_ids_stride,
    MAX_STOP: tl.constexpr,
):
    row = tl.program_id(0)
    req = tl.load(expanded_idx_mapping_ptr + row)
    greedy = tl.load(temperature_ptr + req) == 0.0
    tl.store(row_k_ptr + row, tl.where(greedy, 1, tl.load(top_k_ptr + req)))
    num_stop = tl.load(num_stop_ptr + req)
    pos = tl.load(pos_ptr + row)
    min_len = tl.load(min_lens_ptr + req)
    lanes = tl.arange(0, MAX_STOP)
    live = (lanes < num_stop) & (pos + 1 < min_len)
    ids = tl.load(stop_ids_ptr + req * stop_ids_stride + lanes, mask=live, other=-1)
    tl.store(stops_ptr + row * MAX_STOP + lanes, tl.where(live, ids, -1))


def row_meta(
    row_k, stops, expanded_idx_mapping, pos, top_k, temperature, bias: LogitBiasState
):
    """Per logits row: its request's top_k (1 at temperature 0), and its
    min_tokens stop ids (-1 pads)."""
    rows = row_k.shape[0]
    if rows == 0:
        return
    stop_ids = bias.stop_token_ids.gpu
    _row_meta_kernel[(rows,)](
        row_k,
        stops,
        expanded_idx_mapping,
        pos,
        top_k,
        temperature,
        bias.min_lens.gpu,
        bias.num_stop_token_ids.gpu,
        stop_ids,
        stop_ids.stride(0),
        MAX_STOP=MAX_STOP,
        num_warps=1,
    )


class FusedHead:
    """Runs the fused head on eligible steps; see the module docstring."""

    def __init__(
        self,
        vllm_config,
        model,
        device,
        sampler: Sampler,
        table: dict[int, str],
    ) -> None:
        lm = language_model(model)
        head = lm.lm_head
        self.vocab = int(getattr(head, "org_vocab_size", head.weight.shape[0]))
        self.weight = head.weight[: self.vocab]
        # The lossless encoding, read at the row counts the policy gives
        # `lossless`; `unsupported_model` refuses an lm_head it cannot encode
        # before this point, so the raise below is a backstop.
        self.encoded = None
        if "lossless" in table.values():
            reason = head_encode.unsupported_reason(self.weight)
            if reason:
                raise ValueError(f"Qwen3.5 fused head: no lossless lm_head: {reason}")
            self.encoded = head_encode.encode(self.weight.contiguous())
            if not head_encode.check(self.weight, self.encoded):
                raise RuntimeError(
                    "Qwen3.5 fused head: the lossless lm_head does not decode to "
                    "the weight"
                )
        self.device = device
        self.sampler = sampler
        self.table = table
        spec = vllm_config.speculative_config
        self.num_spec = spec.num_speculative_tokens
        self.probabilistic = spec.draft_sample_method == "probabilistic"
        # Draft tokens drawn from the draft distribution need its logits; the
        # head's draft step serves only argmax drafts.
        self.greedy_drafts = spec.draft_sample_method == "greedy"
        self.num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.planes = None
        if "planes" in table.values():
            self._init_planes(device)
        self.req_ok = np.zeros(sampler.sampling_states.max_num_reqs, dtype=bool)
        self.req_reason: list[str | None] = [None] * len(self.req_ok)
        self.row_k = torch.zeros(MAX_ROWS, dtype=torch.int32, device=device)
        self.stops = torch.full(
            (MAX_ROWS, MAX_STOP), -1, dtype=torch.int32, device=device
        )
        self.keys = torch.empty((MAX_ROWS, LIST), dtype=torch.int64, device=device)
        self.tok = torch.empty((MAX_ROWS,), dtype=torch.int64, device=device)
        self.configs: dict[int, HeadConfig] = {}
        self.workspaces: dict[int, HeadWorkspace] = {}
        self.draft_workspaces: dict[int, HeadWorkspace] = {}
        self.ones = torch.ones(MAX_ROWS, dtype=torch.int32, device=device)
        self.no_stops = torch.full(
            (MAX_ROWS, MAX_STOP), -1, dtype=torch.int32, device=device
        )
        self.num_draft_served = 0
        self.input_batch = None
        self.pending: Pending | None = None
        self.num_served = 0
        self.num_fallback = 0
        self.served_rows = {c: 0 for c in CHOICES if c != "stock"}
        self.fallback_by_reason: dict[str, int] = {}
        self.last_stats = -STATS_INTERVAL_S

    def _init_planes(self, device) -> None:
        """The planes code of the lm_head (checked against the weight at
        startup: a mismatch refuses to start), its compiled config and its
        workspace (one, shared by every planes row count)."""
        rows = [m for m, c in self.table.items() if c == "planes"]
        if max(rows) > PLANES_MAX_ROWS:
            raise ValueError(
                f"Qwen3.5 fused head: planes serves at most {PLANES_MAX_ROWS} "
                f"logits rows, the policy asks {max(rows)}"
            )
        weight = self.weight.contiguous()
        t0 = time.monotonic()
        self.planes = encode8(weight, 1)
        check = check8(weight, self.planes)
        if not check.get("ok"):
            raise RuntimeError(
                f"Qwen3.5 fused head: the planes code fails its check: {check}"
            )
        self.planes_config = pick_planes_config(PLANES_MAX_ROWS, self.num_sms)
        self.planes_ws = HeadWorkspace(PLANES_MAX_ROWS, self.num_sms, device)
        # The edge counter (arrivals) and the planes calls issued before it,
        # copied to the host without a sync at each stats line.
        self.planes_calls = 0
        self.planes_calls_copied = 0
        self.planes_edge_host = torch.zeros(1, dtype=torch.int64, pin_memory=True)
        self.planes_edge_copied = torch.cuda.Event()
        self.planes_edge_copied.record()
        logger.info(
            "Qwen3.5 fused head: planes code at %s rows: +%.2f GiB, built and "
            "checked in %.1f s.",
            _ranges(rows),
            self.planes.extra_bytes / 2**30,
            time.monotonic() - t0,
        )

    def _workspace(self, rows: int, draft: bool = False):
        config = self.configs.get(rows)
        if config is None:
            config = pick_config(rows, self.num_sms)
            if self.table.get(rows) == "lossless":
                assert self.encoded is not None
                config = dataclasses.replace(config, encoded=True)
            self.configs[rows] = config
        pool = self.draft_workspaces if draft else self.workspaces
        ws = pool.get(config.num_ctas)
        if ws is None:
            fused = [m for m, c in self.table.items() if c in (*FUSED, "planes")]
            ws = HeadWorkspace(max(fused, default=rows), config.num_ctas, self.device)
            pool[config.num_ctas] = ws
        return config, ws

    def _source(self, config: HeadConfig) -> torch.Tensor | head_encode.EncodedHead:
        """What the fused kernel reads for this config: the lossless encoding
        or the bf16 weight."""
        if config.encoded:
            assert self.encoded is not None
            return self.encoded
        return self.weight

    def warm_up(self) -> None:
        """Compile and allocate what a served step can take: the fused GEMM
        variants of the policy's row counts and the split path's top-k (the
        Triton kernels compile on first use)."""
        hidden = self.weight.shape[1]
        seen = set()
        for rows, choice in sorted(self.table.items()):
            key = (choice, self._workspace(rows)[0] if choice in FUSED else rows)
            if choice == "stock" or key in seen:
                continue
            seen.add(key)
            x = torch.zeros((rows, hidden), dtype=self.weight.dtype, device=self.device)
            row_k = self.row_k[:rows].fill_(1)
            stops = self.stops[:rows].fill_(-1)
            if choice in FUSED:
                config, ws = self._workspace(rows)
                lm_head_topk(x, self._source(config), row_k, stops, config, ws)
                self._workspace(rows, draft=True)
            elif choice == "planes":
                self._planes_keys(x, row_k, stops)
                # Greedy drafts at this row count take the bf16 fused kernel.
                config, ws = self._workspace(rows, draft=True)
                lm_head_topk(x, self.weight, row_k, stops, config, ws)
            else:
                logits = torch.nn.functional.linear(x, self.weight)
                row_topk(logits, row_k, stops, self.keys[:rows], self.tok[:rows])
        torch.accelerator.synchronize(self.device)

    def draft_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """The greedy draft tokens (argmax of the bf16 logits) of a draft
        step, or None to take the stock path: always None when the drafts are
        sampled rather than greedy. Capturable: no host syncs."""
        rows = hidden_states.shape[0]
        if (
            not self.greedy_drafts
            or rows == 0
            or self.table.get(rows, "stock") not in (*FUSED, "planes")
        ):
            return None
        config, ws = self._workspace(rows, draft=True)
        _, tok = lm_head_topk(
            hidden_states.contiguous(),
            self._source(config),
            self.ones[:rows],
            self.no_stops[:rows],
            config,
            ws,
        )
        self.num_draft_served += 1
        return tok.clone()

    # -- requests ---------------------------------------------------------
    def add_request(self, req_idx: int, sampling_params) -> None:
        reason = unsupported_reason(self.sampler, req_idx, sampling_params)
        if reason is not None:
            logger.info_once("Qwen3.5 fused head: a request is not served: %s.", reason)
        self.req_ok[req_idx] = reason is None
        self.req_reason[req_idx] = reason

    # -- per step ---------------------------------------------------------
    def begin(self, input_batch) -> None:
        self.input_batch = input_batch
        self.pending = None

    def choice(self, rows: int) -> str:
        """The step's implementation (`fused`, `lossless`, `planes` or
        `split`), or why it is not served. Host-only: it reads no device
        state, so a caller can use it to pick between a recorded graph and
        the eager path."""
        ib = self.input_batch
        if ib is None:
            return "no batch"
        if ib.num_reqs == 0:
            return "empty batch"
        if ib.num_draft_tokens == 0:
            # The plain sampler's steps (no drafts) keep the stock path.
            return "no drafts"
        if ib.has_structured_output_reqs:
            return "structured output"
        if rows != ib.logits_indices.shape[0]:
            return "hidden states are not the step's logits rows"
        if rows > MAX_ROWS:
            return f"more than {MAX_ROWS} logits rows"
        choice = self.table.get(rows, "stock")
        if choice == "stock":
            return "policy: stock at this row count"
        if custom_processors(self.sampler):
            return "custom logits processors"
        idx = ib.idx_mapping_np[: ib.num_reqs]
        ok = self.req_ok[idx]
        if not ok.all():
            # The first unsupported request's reason (e.g. "logprobs").
            return self.req_reason[int(idx[np.argmin(ok)])] or "an unsupported request"
        if self.sampler.get_logprobs_dims(idx) is not None:
            return "logprobs"
        return choice

    def log_stats(self) -> None:
        """The cumulative counts as one log line, at most every
        `STATS_INTERVAL_S` (host counters only: no device reads)."""
        now = time.monotonic()
        if now - self.last_stats < STATS_INTERVAL_S:
            return
        self.last_stats = now
        logger.info(
            "Qwen3.5 fused head stats: served=%d fallback=%d rows=%s "
            "fallback_by_reason=%s",
            self.num_served,
            self.num_fallback,
            json.dumps(self.served_rows, separators=(",", ":")),
            json.dumps(self.fallback_by_reason, separators=(",", ":")),
        )
        if self.planes is not None and self.planes_edge_copied.query():
            # The counter of the copy made at an earlier stats line, which
            # covers the first `calls` planes calls (arrivals = calls x CTAs;
            # no sync: the copy is printed once it has landed).
            (arrivals,) = self.planes_edge_host.tolist()
            logger.info(
                "Qwen3.5 fused head planes edge: calls=%d arrivals=%d",
                self.planes_calls_copied,
                arrivals,
            )
            self.planes_edge_host.copy_(self.planes_ws.edge, non_blocking=True)
            self.planes_edge_copied.record()
            self.planes_calls_copied = self.planes_calls

    def serve(self, hidden_states: torch.Tensor) -> bool:
        """Compute the step's top-k keys; True when the head serves the step
        (the caller then returns empty logits)."""
        self.log_stats()
        rows = hidden_states.shape[0]
        choice = self.choice(rows)
        if choice not in ("fused", "lossless", "planes", "split"):
            logger.info_once("Qwen3.5 fused head: step not served: %s.", choice)
            self.input_batch = None
            self.num_fallback += 1
            self.fallback_by_reason[choice] = self.fallback_by_reason.get(choice, 0) + 1
            return False
        ib = self.input_batch
        assert ib is not None  # choice() serves a step only with a batch
        self.pending = self.compute_keys(ib, hidden_states, choice)
        self.input_batch = None
        self.num_served += 1
        self.served_rows[choice] += rows
        return True

    def compute_keys(self, ib, x: torch.Tensor, choice: str) -> Pending:
        """The device half of `serve`: each logits row's exact top-k keys.

        `ib` provides the step's device tensors (`input_ids`, `positions`,
        `logits_indices`, `expanded_idx_mapping`, `expanded_local_pos`); the
        sampler states are read in place. No host syncs, and it writes only
        the head's persistent buffers (a row count's workspace is created on
        its first call), so it can be recorded in a CUDA graph per step shape
        after one eager call at that shape (Triton compiles on first launch)."""
        rows = x.shape[0]
        sampler = self.sampler
        draft_sampled, pos = gather_draft_sampled(
            ib.input_ids,
            ib.positions,
            ib.logits_indices,
            ib.expanded_idx_mapping,
            ib.expanded_local_pos,
            sampler.req_states.prefill_len.gpu,
        )
        row_k, stops = self.row_k[:rows], self.stops[:rows]
        row_meta(
            row_k,
            stops,
            ib.expanded_idx_mapping,
            pos,
            sampler.sampling_states.top_k.gpu,
            sampler.sampling_states.temperature.gpu,
            _state(sampler, LogitBiasState),
        )
        x = x.contiguous()
        if choice in FUSED:
            config, ws = self._workspace(rows)
            keys, _ = lm_head_topk(x, self._source(config), row_k, stops, config, ws)
        elif choice == "planes":
            keys = self._planes_keys(x, row_k, stops)
        elif choice == "split":
            # The stock GEMM (bf16 logits, as compute_logits), then the top-k.
            logits = torch.nn.functional.linear(x, self.weight)
            keys, _ = row_topk(logits, row_k, stops, self.keys[:rows], self.tok[:rows])
        else:
            raise ValueError(f"Qwen3.5 fused head: no keys for choice {choice!r}")
        return Pending(keys, draft_sampled, pos, ib)

    def _planes_keys(self, x, row_k, stops) -> torch.Tensor:
        """The planes head's keys ([rows, LIST] int64, the `fused` keys bit
        for bit). No host syncs."""
        self.planes_calls += 1
        keys, _ = planes_topk(
            x, self.planes, row_k, stops, self.planes_config, self.planes_ws
        )
        return keys

    def finish(self, input_batch, draft_logits) -> SamplerOutput | None:
        """Verify the pending step; None when this batch was not served."""
        p, self.pending = self.pending, None
        if p is None or p.input_batch is not input_batch:
            return None
        values = None
        if self.probabilistic:
            if draft_logits is None or draft_logits.row_mapping is not None:
                raise RuntimeError(
                    "Qwen3.5 fused head: probabilistic drafts need the "
                    "replicated draft logits cache"
                )
            values = draft_logits.values
        return self.verify(p, input_batch, values)

    def verify(
        self, p: Pending, ib, draft_values: torch.Tensor | None = None
    ) -> SamplerOutput:
        """The device half of `finish`: verification and the recovered or
        bonus draw on `p`'s keys.

        `ib` provides `cu_num_logits`, `idx_mapping`, `expanded_idx_mapping`,
        `expanded_local_pos` and `seq_lens`; `draft_values` is the drafter's
        replicated logits cache (probabilistic drafts only). No host syncs;
        recordable as `compute_keys`."""
        if self.probabilistic and draft_values is None:
            raise ValueError(
                "Qwen3.5 fused head: probabilistic drafts need the draft logits"
            )
        sampler = self.sampler
        states = sampler.sampling_states
        sampled, num_sampled = head_verify(
            p.keys,
            p.draft_sampled,
            ib.cu_num_logits,
            ib.idx_mapping,
            states.temperature.gpu,
            states.top_k.gpu,
            states.top_p.gpu,
            states.seeds.gpu,
            p.pos,
            self.num_spec,
            draft_logits=draft_values,
            draft_temperature=states.draft_temperature.gpu,
            expanded_idx_mapping=ib.expanded_idx_mapping,
            expanded_local_pos=ib.expanded_local_pos,
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            ib.seq_lens,
            ib.cu_num_logits,
            ib.idx_mapping,
            sampler.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )


class HeadSampler(Sampler):
    """The stock sampler (same object state) that registers requests with the
    fused head. Steps without drafts are never served by the head."""

    def __init__(self, base: Sampler) -> None:
        self.__dict__ = base.__dict__
        self.fused_head: FusedHead | None = None

    def add_request(self, req_idx, sampling_params) -> None:
        super().add_request(req_idx, sampling_params)
        if self.fused_head is not None:
            self.fused_head.add_request(req_idx, sampling_params)

    def __call__(self, logits, input_batch):
        head = self.fused_head
        if head is not None and head.pending is not None:
            raise RuntimeError("Qwen3.5 fused head: a served step reached the sampler")
        return super().__call__(logits, input_batch)


class HeadRejectionSampler(RejectionSampler):
    """The stock rejection sampler (same object state) that verifies the steps
    the fused head served."""

    def __init__(self, base: RejectionSampler) -> None:
        self.__dict__ = base.__dict__
        self.fused_head: FusedHead | None = None

    def __call__(self, logits, input_batch, draft_logits=None, num_drafts=None):
        head = self.fused_head
        out = head.finish(input_batch, draft_logits) if head is not None else None
        if out is None:
            return super().__call__(logits, input_batch, draft_logits, num_drafts)
        return out


def head_table(policy) -> dict[int, str]:
    """The head's implementation by logits rows, as the specialized decode's
    policy selects it (`policy("head", rows)`); empty without a policy."""
    if policy is None:
        return {}
    table = {}
    for rows in range(1, MAX_ROWS + 1):
        choice = policy("head", rows)
        if choice is not None:
            table[rows] = choice
    bad = set(table.values()) - set(CHOICES)
    if bad:
        raise ValueError(f"head: unknown choices {sorted(bad)} (known: {CHOICES})")
    return table


def install_fused_head(vllm_config, model, device, sampler: Sampler, policy=None):
    """`(HeadSampler, HeadRejectionSampler)` for `custom_sampler`, or None
    when the policy's `head` entry is `stock` at every row count. A deployment
    the head cannot serve is refused, naming every reason: a requested head
    never falls back silently."""
    table = head_table(policy)
    if all(c == "stock" for c in table.values()):
        logger.info("Qwen3.5 fused head: off (the policy's head entry is stock).")
        return None
    reasons = startup_unsupported(vllm_config, model, sampler, table.values())
    if reasons:
        raise ValueError(
            "The Qwen3.5 fused head (the specialized decode's policy entry "
            "`head`) does not support this deployment:\n  - "
            + "\n  - ".join(reasons)
            + "\nSet the policy's `head` entry to `stock` to run the stock "
            "lm_head and sampler."
        )
    spec = vllm_config.speculative_config
    head = FusedHead(vllm_config, model, device, sampler, table)
    head_sampler = HeadSampler(sampler)
    head_sampler.fused_head = head
    rejection = HeadRejectionSampler(RejectionSampler(sampler, spec, device))
    rejection.fused_head = head
    head.warm_up()
    if FFI_ERRORS:
        logger.warning(
            "Qwen3.5 fused head: %d kernel variants launch with DLPack "
            "arguments (slower on the host): %s",
            len(FFI_ERRORS),
            "; ".join(f"{k[0]}: {v}" for k, v in FFI_ERRORS.items()),
        )
    served = sorted({c for c in table.values() if c != "stock"})
    logger.info(
        "Qwen3.5 fused head: on (%s; %s drafts; lm_head %s).",
        ", ".join(
            f"{c} at {_ranges([m for m, x in table.items() if x == c])} rows"
            for c in served
        ),
        spec.draft_sample_method,
        (
            f"lossless 12-bit (+{head.encoded.nbytes / 2**30:.2f} GiB)"
            if head.encoded is not None
            else "bf16"
        )
        + (
            f" + planes code (+{head.planes.extra_bytes / 2**30:.2f} GiB)"
            if head.planes is not None
            else ""
        ),
    )
    return head_sampler, rejection


def _ranges(values: list[int]) -> str:
    values = sorted(values)
    out, lo = [], None
    for i, v in enumerate(values):
        if lo is None:
            lo = v
        if i + 1 == len(values) or values[i + 1] != v + 1:
            out.append(str(lo) if lo == v else f"{lo}-{v}")
            lo = None
    return ",".join(out)
