# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sampling and speculative verification on the fused head's top-k keys.

One program per request, in place of the stock `apply_sampling_params`
(temperature, top-k, top-p) plus `rejection_sample` (one-hot drafts,
standard verification) over full `[rows, V]` fp32 logits. The stock path
keeps exactly `k` logits (ties to the lowest index), so the processed
target distribution of a row is a function of its top-k `(value, id)`
pairs alone; this kernel applies the same math to those pairs:

- temperature: `logits / T` in fp32, skipped at T = 0 or 1 (as stock);
- top-p on the kept set: `w = exp(v - v_max)`, a logit stays while the mass
  strictly before it is below `p * sum(w)` (as stock's top-k/top-p);
- verification: accept draft `d` iff `logit(d) - lse(kept) > log(u)`,
  `u = tl_rand32(seed, pos)`; at T = 0, iff `d` is the argmax; a `-1`
  draft ends verification;
- the first rejected (or the bonus) row draws by Gumbel-max over the kept set
  without the rejected draft (the kept set itself for the bonus row, an
  invalid draft or an empty residual), with stock's noise
  `murmur3_uniform32(seed, pos, token)`, an exact float32 tie going to the
  lowest token id (as stock). At T = 0 it is the argmax.

The random streams are the stock ones, so with the same kept set the outputs
match the stock sampler's draw for draw; sums over the kept set may round
differently from stock's blockwise sums (fp32 accumulation order only).

Probabilistic drafts (`draft_logits`, the drafter's cache of
pre-temperature logits) follow the stock formulas: accept iff
`log p(d) > log(u) + log q(d)` with `q = softmax(draft / draft_T)` over the
draft vocabulary; the first rejected row draws from
`log p + log1p(-q / p)` where `q < p` (the residual `max(p - q, 0)`), from
`p` when that is empty or the draft's normalizer is NaN. `p` is zero outside
the kept set, so the residual lives on it. The draft normalizer is computed
as stock computes it (8192-wide blocks, then the same combine), so it is
bit-identical.

Not handled here (the caller refuses such requests): per-request logits
processors that change values (penalties, bad words, logit bias or allowed
ids, min_p, thinking budget), top-k disabled or above 32, logprobs, block or
adaptive verification, watermarking, batch-sharded draft logits.
"""

import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _log1p_neg_stable,
    murmur3_uniform32,
    tl_rand32,
)

from .lm_head_topk import LIST


@triton.jit
def _row_distribution(keys_ptr, lanes, k, p, temp, L: tl.constexpr):
    """Kept logits of one row (after temperature, top-k, top-p) and their ids."""
    keys = tl.load(keys_ptr + lanes)
    o = (keys >> 32).to(tl.int32)
    bits = tl.where(o >= 0, o, o ^ 0x7FFF)
    values = (bits << 16).to(tl.float32, bitcast=True)
    ids = (0xFFFFFFFF - (keys & 0xFFFFFFFF)).to(tl.int32)
    keep = lanes < k
    values = tl.where(keep, values, float("-inf"))
    if (temp != 0.0) & (temp != 1.0):
        values = values / temp
    if p < 1.0:
        best = tl.max(values, axis=0)
        weight = tl.where(keep, tl.exp(values - best), 0.0)
        total = tl.sum(weight, axis=0)
        keep = keep & (tl.cumsum(weight, 0) - weight < p * total)
        values = tl.where(keep, values, float("-inf"))
    return values, ids, keep


# The stock rejection sampler's vocabulary block (rejection_sampler_utils).
VOCAB_BLOCK = 8192


@triton.jit
def _block_max_and_sumexp(logits):
    """Max and summed exponentials of one block, NaN-propagating (as stock)."""
    m = tl.max(logits, axis=0)
    has_nan = tl.sum((logits != logits).to(tl.int32), axis=0) > 0
    s = tl.where(
        has_nan,
        float("nan"),
        tl.where(m > float("-inf"), tl.sum(tl.exp(logits - m)), 0.0),
    )
    return m, s


@triton.jit(do_not_specialize=["num_logits"])
def _draft_stats_kernel(
    # [num_logits, num_blocks]
    local_max_ptr,
    local_sumexp_ptr,
    stats_stride,
    # [max_num_reqs, num_speculative_steps, V_draft]
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    draft_vocab_size,
    # [num_logits]
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    # [max_num_reqs]
    temp_ptr,
    draft_temp_ptr,
    num_logits,
    BLOCK_SIZE: tl.constexpr,
):
    """Per draft row and vocabulary block: max and summed exponentials of the
    draft logits over the draft temperature (stock's draft statistics)."""
    logit_idx = tl.program_id(0).to(tl.int64)
    next_pos = tl.load(
        expanded_local_pos_ptr + logit_idx + 1,
        mask=logit_idx + 1 < num_logits,
        other=0,
    )
    if next_pos == 0:
        return  # a bonus row: no draft
    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
    if tl.load(temp_ptr + req_state_idx) == 0.0:
        return  # greedy: verification compares argmaxes
    step = tl.load(expanded_local_pos_ptr + logit_idx)
    draft_temp = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)
    block_idx = tl.program_id(1)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    logits = (
        tl.load(
            draft_logits_ptr
            + req_state_idx * draft_stride_0
            + step * draft_stride_1
            + offsets,
            mask=offsets < draft_vocab_size,
            other=float("-inf"),
        ).to(tl.float32)
        / draft_temp
    )
    m, s = _block_max_and_sumexp(logits)
    tl.store(local_max_ptr + logit_idx * stats_stride + block_idx, m)
    tl.store(local_sumexp_ptr + logit_idx * stats_stride + block_idx, s)


@triton.jit
def _draft_lse(
    local_max_ptr,
    local_sumexp_ptr,
    stats_stride,
    logit_idx,
    num_blocks,
    PADDED_BLOCKS: tl.constexpr,
):
    blocks = tl.arange(0, PADDED_BLOCKS)
    mask = blocks < num_blocks
    maxes = tl.load(
        local_max_ptr + logit_idx * stats_stride + blocks,
        mask=mask,
        other=float("-inf"),
    )
    sumexps = tl.load(
        local_sumexp_ptr + logit_idx * stats_stride + blocks, mask=mask, other=0.0
    )
    best = tl.max(maxes, axis=0)
    return best + tl.log(tl.sum(sumexps * tl.exp(maxes - best)))


@triton.jit
def _head_verify_kernel(
    # [num_reqs, num_speculative_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    num_sampled_ptr,
    # [num_logits, L]
    keys_ptr,
    keys_stride,
    # [num_logits]: the draft of row i is at i + 1 (stock layout)
    draft_sampled_ptr,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_reqs]
    idx_mapping_ptr,
    # [max_num_reqs]
    temp_ptr,
    top_k_ptr,
    top_p_ptr,
    seed_ptr,
    # [num_logits]
    pos_ptr,
    # [max_num_reqs, num_speculative_steps, V_draft] (probabilistic drafts)
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    draft_vocab_size,
    draft_temp_ptr,
    # [num_logits, num_blocks]
    draft_max_ptr,
    draft_sumexp_ptr,
    draft_stats_stride,
    num_blocks,
    L: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_draft_tokens = end_idx - start_idx - 1
    seed = tl.load(seed_ptr + req_state_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    k = tl.load(top_k_ptr + req_state_idx)
    p = tl.load(top_p_ptr + req_state_idx).to(tl.float32)
    is_greedy = temp == 0.0
    draft_temp = 1.0
    if HAS_DRAFT_LOGITS:
        draft_temp = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)
    draft_row = draft_logits_ptr + req_state_idx * draft_stride_0
    lanes = tl.arange(0, L)

    accepted_length = tl.zeros((), tl.int64)
    # The draft normalizer of the last verified row (stock keeps it for the
    # residual of the first rejected row).
    draft_lse = 0.0
    verifying = True
    for i in range(num_draft_tokens):
        logit_idx = start_idx + i
        draft = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        is_valid_draft = draft >= 0
        draft = tl.maximum(0, draft)
        if not is_greedy:
            verifying &= is_valid_draft
        if verifying:
            pos = tl.load(pos_ptr + logit_idx)
            u = tl_rand32(seed, pos, includes_zero=False)
            values, ids, keep = _row_distribution(
                keys_ptr + logit_idx * keys_stride, lanes, k, p, temp, L
            )
            target_argmax = tl.sum(tl.where(lanes == 0, ids, 0), axis=0).to(tl.int64)
            if is_greedy:
                accepted = (target_argmax == draft) & is_valid_draft
            else:
                best = tl.max(values, axis=0)
                lse = best + tl.log(tl.sum(tl.where(keep, tl.exp(values - best), 0.0)))
                hit = keep & (ids == draft)
                logit = tl.max(tl.where(hit, values, float("-inf")), axis=0)
                draft_logprob = 0.0  # one-hot drafts: q(d) = 1
                if HAS_DRAFT_LOGITS:
                    draft_lse = _draft_lse(
                        draft_max_ptr,
                        draft_sumexp_ptr,
                        draft_stats_stride,
                        logit_idx,
                        num_blocks,
                        PADDED_BLOCKS,
                    )
                    draft_logit = (
                        tl.load(
                            draft_row + i * draft_stride_1 + draft,
                            mask=is_valid_draft & (draft < draft_vocab_size),
                            other=float("-inf"),
                        ).to(tl.float32)
                        / draft_temp
                    )
                    draft_logprob = draft_logit - draft_lse
                accepted = logit - lse > tl.log(u) + draft_logprob
            verifying = accepted
            accepted_length += accepted
            tl.store(
                sampled_ptr + req_idx * sampled_stride + i,
                tl.where(is_greedy & ~accepted, target_argmax, draft),
            )

    resample_idx = start_idx + accepted_length
    is_bonus = accepted_length == num_draft_tokens
    if (not is_greedy) or is_bonus:
        values, ids, keep = _row_distribution(
            keys_ptr + resample_idx * keys_stride, lanes, k, p, temp, L
        )
        rejected = tl.load(
            draft_sampled_ptr + resample_idx + 1, mask=not is_bonus, other=-1
        ).to(tl.int64)
        if is_greedy:
            token = tl.sum(tl.where(lanes == 0, ids, 0), axis=0)
        else:
            scores = values
            if HAS_DRAFT_LOGITS:
                residual = keep & (rejected >= 0) & (draft_lse == draft_lse)
                if (rejected >= 0) & (draft_lse == draft_lse):
                    best = tl.max(values, axis=0)
                    target_lse = best + tl.log(
                        tl.sum(tl.where(keep, tl.exp(values - best), 0.0))
                    )
                    target_logprobs = values - target_lse
                    draft_logprobs = (
                        tl.load(
                            draft_row + accepted_length * draft_stride_1 + ids,
                            mask=keep & (ids < draft_vocab_size),
                            other=float("-inf"),
                        ).to(tl.float32)
                        / draft_temp
                        - draft_lse
                    )
                    ratio = tl.exp(draft_logprobs - target_logprobs)
                    scores = tl.where(
                        ratio < 1.0,
                        target_logprobs + tldevice.log1p(-ratio),
                        float("-inf"),
                    )
                    residual = keep & (scores > float("-inf"))
                    scores = tl.where(residual, scores, values)
            else:
                residual = keep & ~((rejected >= 0) & (ids == rejected))
            empty = tl.sum(residual.to(tl.int32), axis=0) == 0
            scores = tl.where(empty, values, scores)
            residual = tl.where(empty, keep, residual)
            pos = tl.load(pos_ptr + resample_idx)
            u = murmur3_uniform32(seed, pos, ids)
            noise = -tl.log(-_log1p_neg_stable(u))
            score = tl.where(residual, scores + noise, float("-inf"))
            # An exact float32 tie goes to the lowest token id, as the stock
            # sampler's argmax over the vocabulary (the lanes are in logit order).
            top_score = tl.max(score, axis=0)
            token = tl.min(
                tl.where(residual & (score == top_score), ids, 0x7FFFFFFF), axis=0
            )
        tl.store(sampled_ptr + req_idx * sampled_stride + accepted_length, token)
    tl.store(num_sampled_ptr + req_idx, (accepted_length + 1).to(tl.int32))


def head_verify(
    keys: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    num_speculative_steps: int,
    sampled: torch.Tensor | None = None,
    num_sampled: torch.Tensor | None = None,
    draft_logits: torch.Tensor | None = None,
    draft_temperature: torch.Tensor | None = None,
    expanded_idx_mapping: torch.Tensor | None = None,
    expanded_local_pos: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(sampled [num_reqs, S + 1] int64, num_sampled [num_reqs] int32)` as
    stock `rejection_sample` returns them, from the fused head's keys.

    `draft_logits`: the drafter's `[max_num_reqs, S, V_draft]` cache of
    pre-temperature logits (probabilistic drafts; indexed by request state),
    with `draft_temperature`, `expanded_idx_mapping` and `expanded_local_pos`.
    None: one-hot (greedy) drafts. Non-speculative sampling is the same call
    with one row per request."""
    num_reqs = cu_num_logits.shape[0] - 1
    num_logits = keys.shape[0]
    if sampled is None:
        sampled = keys.new_empty((num_reqs, num_speculative_steps + 1))
    if num_sampled is None:
        num_sampled = keys.new_empty((num_reqs,), dtype=torch.int32)
    has_draft_logits = draft_logits is not None
    if has_draft_logits:
        assert draft_temperature is not None
        assert expanded_idx_mapping is not None and expanded_local_pos is not None
        assert draft_logits.stride(-1) == 1
        draft_vocab = draft_logits.shape[-1]
        num_blocks = triton.cdiv(draft_vocab, VOCAB_BLOCK)
        draft_max = keys.new_empty((num_logits, num_blocks), dtype=torch.float32)
        draft_sumexp = torch.empty_like(draft_max)
        _draft_stats_kernel[(num_logits, num_blocks)](
            draft_max,
            draft_sumexp,
            draft_max.stride(0),
            draft_logits,
            draft_logits.stride(0),
            draft_logits.stride(1),
            draft_vocab,
            expanded_idx_mapping,
            expanded_local_pos,
            temperature,
            draft_temperature,
            num_logits,
            BLOCK_SIZE=VOCAB_BLOCK,
        )
        draft_args = (
            draft_logits,
            draft_logits.stride(0),
            draft_logits.stride(1),
            draft_vocab,
            draft_temperature,
            draft_max,
            draft_sumexp,
            draft_max.stride(0),
            num_blocks,
        )
    else:
        num_blocks = 1
        # Unused pointers (HAS_DRAFT_LOGITS is off).
        draft_args = (keys, 0, 0, 0, temperature, keys, keys, 0, 1)
    _head_verify_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        keys,
        keys.stride(0),
        draft_sampled,
        cu_num_logits,
        idx_mapping,
        temperature,
        top_k,
        top_p,
        seed,
        pos,
        *draft_args,
        L=LIST,
        HAS_DRAFT_LOGITS=has_draft_logits,
        PADDED_BLOCKS=triton.next_power_of_2(num_blocks),
        num_warps=1,
    )
    return sampled, num_sampled
