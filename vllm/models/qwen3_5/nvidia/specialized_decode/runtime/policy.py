# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which implementation each part of a planned step runs, by the step's token
count (requests x tokens per request).

Every entry is a batch table, `"<tokens>:<choice>,..."`, where `<tokens>` is
one count or an inclusive range, e.g. `"1-64:layers,68-512:stock"`. Token
counts an entry leaves out take the entry's fallback (`FALLBACK`).
A measured speculative decoding setup replaces entries of `DEFAULT` with its
own (`MEASURED`). `additional_config["policy"]` replaces entries of `DEFAULT`
by name instead, e.g. `{"body": "1-512:layers", "moe": "4-64:<kernel>"}`, so an
experiment names every entry it changes from the stock defaults (`{}` keeps
them all); it is a developer tuning table for experiments and A/B runs, not a
user-facing knob.

- `body`: how `run()` walks a planned step (`registry.BODIES`). A token count
  without a body is not planned: it runs the stock forward, so this entry is
  also the set of widths the specialized decode serves.
- `gdn`, `attention`, `moe`: the per-layer stages of the `layers` body
  (`registry.STAGES`). `stock` runs the stock submodules.
- `gdn_layer`, `attention_layer`: a stage for the whole decoder layer (mixer
  and MoE block) of that mixer, in place of its two stages above, at the token
  counts it lists; `split` (the fallback) runs the two stages. Whole-layer
  stages serve the target's layers; the MTP drafter's layer runs its stages.
- `mtp`: the MTP drafter's FULL graphs (`draft.DraftDecode`): the draft
  prefill over the verify batch (requests x q tokens) and the draft decodes
  (one token per request). `layers` runs its decoder layer as the `attention`
  and `moe` stages above, by the same token counts; a token count without an
  entry runs the stock drafter.
- `head`: lm_head, top-k and sampling/verification of the step's logits rows
  (`hopper/head`), by row count, which is the token count on pure-decode
  steps: `fused` (the fused kernel on the bf16 weight), `lossless` (the same
  kernel on the 12-bit lossless encoding, built only when a row count picks
  it), `planes` (the planes head: an 8-bit code of the lm_head ranks the
  vocab, then the candidates' exact bf16 logits give the same keys; up to
  8 rows), `split` (the stock GEMM, then the row top-k). `stock` keeps the
  stock lm_head and samplers.
- `dflash`: the DFlash draft model's variant (`drafter`), one for every row
  count; a table naming two variants is refused. `stock` keeps the stock
  draft model.
"""

from collections.abc import Mapping

from . import MAX_Q
from .registry import BODIES, LAYER_KINDS, SPLIT, STAGES

# The widest step that can be planned: 128 requests x 8 tokens.
MAX_TOKENS = 128 * MAX_Q

DEFAULT = {
    # The stock decoder layers, captured into the FULL decode graph: the
    # plumbing reference, functionally identical to the generic path.
    "body": f"1-{MAX_TOKENS}:stock",
    "gdn": "",
    "attention": "",
    "moe": "",
    "gdn_layer": "",
    "attention_layer": "",
    # The stock MTP drafter.
    "mtp": "",
    "head": "",
    # The stock DFlash draft model.
    "dflash": "",
}

# What a token count an entry leaves out runs. None: not planned (stock forward).
FALLBACK: dict[str, str | None] = {
    "body": None,
    "gdn": "stock",
    "attention": "stock",
    "moe": "stock",
    "gdn_layer": SPLIT,
    "attention_layer": SPLIT,
    "mtp": None,
    "head": "stock",
    "dflash": "stock",
}

CHOICES: dict[str, tuple[str, ...]] = {
    "body": tuple(BODIES),
    "mtp": ("layers",),
    **{stage: tuple(choices) for stage, choices in STAGES.items()},
    **{kind: (SPLIT, *STAGES[kind]) for kind in LAYER_KINDS.values()},
    # The head package's own list (a test checks they agree), kept here so
    # that the startup check imports no kernels.
    "head": ("stock", "fused", "lossless", "planes", "split"),
    # The drafter package's VARIANTS, kept here so that the startup check
    # imports no kernels.
    "dflash": ("stock", "glue", "gemm", "fused", "layer"),
}

# The entries that replace `DEFAULT` for each speculative decoding setup
# measured on H200, keyed by (method, draft tokens). Each range names the
# implementation that served the decode step fastest, with the acceptance
# length unchanged, in same-GPU A/B runs at the request counts inside it
# (DFlash-7: 1, 8, 32 and 128 requests). Token counts are per setup (8 tokens
# is two MTP-3 requests but one DFlash-7 request), so one table cannot serve
# both. A setup without an entry, and decoding without speculation, run
# `DEFAULT`: the stock body at every token count.
MEASURED: dict[tuple[str, int], dict[str, str]] = {
    ("dflash", 7): {
        "body": "1-1024:layers",
        "gdn": "1-64:pdl_fused,65-1024:cute_q",
        "head": "1-64:fused,65-1024:split",
        "dflash": "1-1024:layer",
    },
}


def measured_entries(method: str | None, num_draft_tokens: int) -> dict[str, str]:
    """The entries `MEASURED` gives a speculative decoding setup (`method`
    None: no speculation), or none."""
    if method is None:
        return {}
    return dict(MEASURED.get((method, num_draft_tokens), {}))


def batch_table(spec: str) -> dict[int, str]:
    """`"1-4:a,8:b"` -> `{1: "a", 2: "a", 3: "a", 4: "a", 8: "b"}`."""
    table: dict[int, str] = {}
    for item in (s.strip() for s in spec.split(",")):
        if not item:
            continue
        tokens, sep, choice = item.partition(":")
        if not sep or not choice:
            raise ValueError(f"{item!r}: expected <tokens>:<choice>")
        low, _, high = tokens.partition("-")
        try:
            lo, hi = int(low), int(high or low)
        except ValueError:
            raise ValueError(f"{item!r}: token counts must be integers") from None
        if not 1 <= lo <= hi <= MAX_TOKENS:
            raise ValueError(f"{item!r}: token counts must be within 1-{MAX_TOKENS}")
        for tokens_ in range(lo, hi + 1):
            table[tokens_] = choice
    return table


class Policy:
    def __init__(self, overrides: Mapping[str, str] | None = None):
        overrides = dict(overrides or {})
        unknown = overrides.keys() - DEFAULT.keys()
        if unknown:
            raise ValueError(
                f"unknown entries {sorted(unknown)} (known: {sorted(DEFAULT)})"
            )
        self.tables: dict[str, dict[int, str]] = {}
        for entry, spec in (DEFAULT | overrides).items():
            table = batch_table(spec)
            bad = set(table.values()) - set(CHOICES[entry])
            if bad:
                raise ValueError(
                    f"{entry}: unknown choices {sorted(bad)} "
                    f"(known: {list(CHOICES[entry])})"
                )
            self.tables[entry] = table

    def __call__(self, entry: str, tokens: int) -> str | None:
        """The implementation `entry` runs at `tokens`; None: not planned."""
        return self.tables[entry].get(tokens, FALLBACK[entry])

    def choices(self, entry: str) -> set[str]:
        """Every implementation `entry` can select (its fallback included)."""
        fallback = FALLBACK[entry]
        return set(self.tables[entry].values()) | ({fallback} if fallback else set())

    def tokens(self, entry: str, choice: str) -> tuple[int, ...]:
        """The token counts at which `entry` runs `choice`; for the fallback,
        every token count a body serves that the table leaves out."""
        table = self.tables[entry]
        if choice == FALLBACK[entry]:
            served = self.tables["body"]
            return tuple(m for m in sorted(served) if table.get(m, choice) == choice)
        return tuple(m for m in sorted(table) if table[m] == choice)
