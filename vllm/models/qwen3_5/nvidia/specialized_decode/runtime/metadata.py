# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whether a step is one the specialized decode plans: from host-visible
metadata only (nothing is read back from the GPU)."""

from typing import Any


def classify(by_layer: Any, tokens: int, q: int) -> tuple[int, int] | str:
    """`(requests, tokens per request)` of a pure decode (q = 1) or a uniform
    verify step (every request verifies `q` tokens) of `tokens` rows, else why
    the step is neither.

    The GDN metadata carries the step's shape: FULL decode graphs pad whole
    requests, so a verify step's state rows times q is its token count. The full
    attention layers' metadata only has to agree on the query length.
    """
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    if not isinstance(by_layer, dict) or not by_layer:
        return "no per-layer attention metadata"
    gdn = [md for md in by_layer.values() if isinstance(md, GDNAttentionMetadata)]
    if not gdn:
        return "no GDN metadata"
    step_q = q if any(md.num_spec_decodes for md in gdn) else 1
    if tokens % step_q:
        return f"{tokens} tokens is not a whole number of {step_q}-token requests"
    requests = tokens // step_q
    for md in gdn:
        if md.num_prefills:
            return f"{md.num_prefills} prefill rows"
        if step_q == 1:
            if md.num_spec_decodes:
                return "verify rows in a single-token decode"
            continue
        rows = md.spec_state_indices_tensor
        if (
            md.num_decodes
            or rows is None
            or rows.shape[0] != requests
            or md.num_spec_decode_tokens != md.num_spec_decodes * step_q
        ):
            return (
                f"a non-uniform verify (decodes={md.num_decodes}, "
                f"spec_decodes={md.num_spec_decodes}, "
                f"spec_tokens={md.num_spec_decode_tokens}, rows="
                f"{None if rows is None else tuple(rows.shape)}, q={step_q})"
            )
    for md in by_layer.values():
        if isinstance(md, GDNAttentionMetadata):
            continue
        max_query_len = getattr(md, "max_query_len", None)
        if max_query_len is not None and max_query_len > step_q:
            return f"{type(md).__name__} with max_query_len {max_query_len} > {step_q}"
    return requests, step_q


def classify_draft(
    by_layer: Any, layer_name: str, tokens: int, q: int
) -> tuple[int, int] | str:
    """`(requests, tokens per request)` of a drafter step of `tokens` rows,
    else why it is not one the drafter plans.

    The speculator captures two kinds of FULL drafter graph, both uniform: the
    draft prefill over the target's verify batch (`q` tokens per request; it
    reuses the target's metadata, GDN layers included) and the draft decodes
    (one token per request; metadata for the drafter's layers only). The
    drafter layer's attention metadata gives the query length.
    """
    if not isinstance(by_layer, dict) or layer_name not in by_layer:
        return "no attention metadata for the drafter layer"
    step_q = getattr(by_layer[layer_name], "max_query_len", None)
    if step_q not in (1, q):
        return f"a drafter step with max_query_len {step_q} (plans 1 or {q})"
    if tokens % step_q:
        return f"{tokens} tokens is not a whole number of {step_q}-token requests"
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    if any(isinstance(md, GDNAttentionMetadata) for md in by_layer.values()):
        # The target's verify metadata: the target's checks hold as well.
        shape = classify(by_layer, tokens, q)
        if isinstance(shape, str) or shape[1] == step_q:
            return shape
        return f"drafter query length {step_q}, the target's {shape[1]}"
    return tokens // step_q, step_q
