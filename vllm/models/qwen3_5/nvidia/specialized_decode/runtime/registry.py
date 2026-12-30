# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The implementations a policy can select, by name: `(module, class)`, with the
module relative to this package and imported only when selected.

A kernel area plugs in by listing its classes in `hopper/<area>/registry.py`
(every such file is read, in area name order): a module with no imports that
defines `STAGES = {kind: {name: (module, class)}}`, with each module relative
to the area's package, e.g. `{"gdn": {"cute": (".stage", "CuteGdn")}}`, and
may define `BODIES = {name: (module, class)}` the same way. It is read from
its file, so the area's `__init__` (and its kernels) load only when a policy
selects one of its stages or bodies. A name may not be registered twice with
different targets.

What a policy selects:

- a body (`decode.Body`) walks a whole planned step: the stock decoder layers,
  per-layer stages, a PDL-chained per-op chain, a cross-layer persistent kernel;
- a stage (`stages.Stage`) runs one part of one decoder layer in the `layers`
  body. `gdn` and `attention` are the token mixers with the layer's input norm
  (residual add, RMSNorm, the in-projection's block-FP8 quantization); `moe` is
  the post-attention norm, router, routed and shared experts;
- a whole-layer stage (`LAYER_KINDS`) runs a whole decoder layer, its mixer
  and its MoE block (e.g. one persistent kernel per layer), in place of those
  two stages, by the layer's mixer: `gdn_layer` or `attention_layer`. Their
  fallback, `split`, is not a stage: the layer runs its mixer stage, then its
  `moe` stage.
"""

import importlib.util
from pathlib import Path

BODIES: dict[str, tuple[str, str]] = {
    "stock": (".decode", "StockBody"),
    "layers": (".decode", "LayersBody"),
}

STAGES: dict[str, dict[str, tuple[str, str]]] = {
    "gdn": {
        "stock": (".stages", "StockGdn"),
        # The stock projections around the persistent verify core.
        "cute": ("..hopper.gdn.stage", "CuteGdn"),
        # Per-op kernels chained with PDL (the comparison arm), around the
        # stock core or the persistent verify core.
        "pdl": ("..hopper.pdl", "PdlGdn"),
        "pdl_cute": ("..hopper.pdl", "PdlCuteGdn"),
    },
    "attention": {
        "stock": (".stages", "StockAttention"),
        "pdl": ("..hopper.pdl", "PdlAttention"),
        # Plus the front and output-gate kernels of `hopper/attention`.
        "pdl_glue": ("..hopper.pdl", "PdlGlueAttention"),
    },
    "moe": {
        "stock": (".stages", "StockMoe"),
    },
    # Whole decoder layers by mixer; the kernel areas register them.
    "gdn_layer": {},
    "attention_layer": {},
}

# The whole-layer stage kind of each mixer kind, and the choice that runs the
# layer as its mixer and `moe` stages instead.
LAYER_KINDS = {"gdn": "gdn_layer", "attention": "attention_layer"}
SPLIT = "split"


def _register(where: str, what: str, table: dict, entries: dict) -> None:
    for name, (module, cls) in entries.items():
        target = (f"..hopper.{where}{module}", cls)
        if name == SPLIT:
            raise ValueError(
                f"hopper/{where}/registry.py: {what} {name!r} is reserved "
                "(a layer runs as its mixer and moe stages)"
            )
        if table.setdefault(name, target) != target:
            raise ValueError(
                f"hopper/{where}/registry.py: {what} {name!r} is already "
                f"registered as {table[name]}"
            )


_HOPPER = Path(__file__).resolve().parent.parent / "hopper"


def _register_areas(hopper: Path = _HOPPER) -> None:
    for path in sorted(hopper.glob("*/registry.py")):
        area = path.parent.name
        spec = importlib.util.spec_from_file_location(f"{__name__}._{area}", path)
        assert spec is not None and spec.loader is not None
        manifest = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(manifest)
        stages = getattr(manifest, "STAGES", {})
        unknown = set(stages) - set(STAGES)
        if unknown:
            raise ValueError(
                f"hopper/{area}/registry.py: unknown stage kinds {sorted(unknown)} "
                f"(known: {sorted(STAGES)})"
            )
        for kind, entries in stages.items():
            _register(area, f"{kind} stage", STAGES[kind], entries)
        _register(area, "body", BODIES, getattr(manifest, "BODIES", {}))


_register_areas()
