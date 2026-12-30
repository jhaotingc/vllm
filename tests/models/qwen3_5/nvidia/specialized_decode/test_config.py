# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The switch, the startup refusal and the policy table of the Qwen3.5
specialized decode. CPU only: the configs are stand-ins with exactly the
attributes the checks read."""

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.config import CompilationMode, CUDAGraphMode
from vllm.models.qwen3_5.nvidia.specialized_decode import runtime as sd
from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import policy as P

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _hopper(monkeypatch):
    """Run the checks as on an H200 with CuTe DSL installed."""
    import vllm.platforms
    import vllm.utils.import_utils

    platform = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda family: family == 90,
    )
    monkeypatch.setattr(vllm.platforms, "current_platform", platform)
    monkeypatch.setattr(vllm.utils.import_utils, "has_cutedsl", lambda: True)


def _config(**changes):
    """The supported deployment (the #69180 recipe with MTP3), with `changes`
    applied as `"section.attribute": value`."""
    text = SimpleNamespace(
        **sd.GEOMETRY, layer_types=list(sd.LAYER_TYPES), layer_scale=False
    )
    config = SimpleNamespace(
        additional_config={"decode_backend": sd.DECODE_BACKEND},
        kernel_config=SimpleNamespace(monokernel=False),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            quantization="fp8",
            hf_text_config=text,
            enable_sleep_mode=False,
            masked_token_ids=None,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            use_sequence_parallel_moe=False,
            use_ubatching=False,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        cache_config=SimpleNamespace(
            cache_dtype="fp8",
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="float16",
            use_replayssm=True,
        ),
        speculative_config=SimpleNamespace(
            method="mtp", num_speculative_tokens=3, enable_adaptive_verification=False
        ),
        quant_config=SimpleNamespace(
            is_checkpoint_fp8_serialized=True,
            weight_block_size=[128, 128],
            activation_scheme="dynamic",
            online_quantization_config=None,
        ),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        ),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0),
            prefetch=SimpleNamespace(offload_group_size=0),
        ),
        aux_output_config=SimpleNamespace(
            enable_return_routed_experts=False, enable_return_hidden_states=False
        ),
        lora_config=None,
        kv_transfer_config=None,
        weight_transfer_config=None,
    )
    for path, value in changes.items():
        *parents, name = path.split(".")
        target = config
        for parent in parents:
            target = getattr(target, parent)
        setattr(target, name, value)
    return config


def _drafter_stand_in(monkeypatch) -> list[tuple[str, str]]:
    """Stand in for the drafter package, whose model registers custom ops on
    import; returns the (variant, measured setup) pairs registered with it."""
    registered: list[tuple[str, str]] = []

    def register(variant: str, measured: str = "") -> None:
        registered.append((variant, measured))

    monkeypatch.setitem(
        sys.modules,
        "vllm.models.qwen3_5.nvidia.specialized_decode.drafter",
        SimpleNamespace(register=register),
    )
    return registered


def test_the_recipe_is_supported():
    assert sd.unsupported_deployment(_config()) == []
    assert sd.specialized_decode_config(_config()) == sd.DecodeConfig(q=4)


@pytest.mark.parametrize(
    "spec, q",
    [
        (None, 1),
        (SimpleNamespace(method="mtp", num_speculative_tokens=1), 2),
        (SimpleNamespace(method="dflash", num_speculative_tokens=7), 8),
    ],
)
def test_q_is_one_plus_the_draft_length(spec, q, monkeypatch):
    _drafter_stand_in(monkeypatch)
    assert sd.specialized_decode_config(_config(speculative_config=spec)).q == q


@pytest.mark.parametrize("backend", [None, "auto", "stock"])
def test_the_stock_decode_builds_and_checks_nothing(backend):
    # Off by default: even an unsupported deployment is left alone.
    config = _config(**{"parallel_config.tensor_parallel_size": 2})
    config.additional_config = {} if backend is None else {"decode_backend": backend}
    assert not sd.requested(config)
    assert sd.specialized_decode_config(config) is None


def test_the_kernel_config_switch_is_the_same_switch():
    config = _config(**{"kernel_config.monokernel": True})
    config.additional_config = {}
    assert sd.requested(config)
    assert sd.specialized_decode_config(config) == sd.DecodeConfig(q=4)


def test_an_unknown_backend_is_an_error():
    with pytest.raises(ValueError, match="decode_backend='fast'"):
        sd.requested(_config(additional_config={"decode_backend": "fast"}))


# Each change and the reason it must produce.
REFUSALS = {
    "parallel_config.tensor_parallel_size": (2, "tensor parallelism"),
    "parallel_config.pipeline_parallel_size": (2, "pipeline parallelism"),
    "parallel_config.data_parallel_size": (2, "data parallelism"),
    "parallel_config.enable_expert_parallel": (True, "expert parallelism"),
    "parallel_config.enable_eplb": (True, "EPLB"),
    "parallel_config.use_sequence_parallel_moe": (True, "sequence-parallel MoE"),
    "parallel_config.use_ubatching": (True, "DBO"),
    "parallel_config.decode_context_parallel_size": (2, "decode context parallelism"),
    "parallel_config.prefill_context_parallel_size": (2, "prefill context parallelism"),
    # (The conv state follows the model dtype unless pinned, so pin it.)
    "model_config.dtype": (torch.float16, "activation dtypes other than BF16"),
    "quant_config.weight_block_size": ([1, 128], "native block-FP8"),
    "quant_config.online_quantization_config": (object(), "online quantization"),
    "model_config.hf_text_config.num_experts": (128, "num_experts=128"),
    "model_config.hf_text_config.layer_scale": (True, "layer_scale"),
    "cache_config.cache_dtype": ("auto", "KV cache dtype 'auto'"),
    "cache_config.use_replayssm": (False, "without ReplaySSM"),
    "cache_config.mamba_ssm_cache_dtype": ("float32", "FP16 recurrent state"),
    "speculative_config.method": ("eagle3", "speculative method 'eagle3'"),
    "speculative_config.num_speculative_tokens": (8, "more than 7 speculative tokens"),
    "speculative_config.enable_adaptive_verification": (True, "adaptive verification"),
    "compilation_config.mode": (CompilationMode.STOCK_TORCH_COMPILE, "torch.compile"),
    "compilation_config.cudagraph_mode": (
        CUDAGraphMode.PIECEWISE,
        "FULL decode CUDA graphs",
    ),
    "lora_config": (object(), "LoRA"),
    "model_config.enable_sleep_mode": (True, "sleep mode"),
    "kv_transfer_config": (object(), "KV connectors"),
    "weight_transfer_config": (object(), "weight updates"),
    "offload_config.uva.cpu_offload_gb": (4, "CPU weight offload"),
    "aux_output_config.enable_return_routed_experts": (True, "routed-expert capture"),
    "aux_output_config.enable_return_hidden_states": (True, "hidden-state capture"),
}


PINNED = {"cache_config.mamba_cache_dtype": "bfloat16"}


@pytest.mark.parametrize("path", REFUSALS)
def test_each_unsupported_setting_is_named(path):
    value, reason = REFUSALS[path]
    reasons = sd.unsupported_deployment(_config(**PINNED, **{path: value}))
    assert len(reasons) == 1 and reason in reasons[0], reasons


def test_green_contexts_refuse_the_backend(monkeypatch):
    import vllm.envs

    monkeypatch.setattr(vllm.envs, "VLLM_USE_LOCALITY_DOMAINS", True, raising=False)
    reasons = sd.unsupported_deployment(_config(**PINNED))
    assert len(reasons) == 1 and "VLLM_USE_LOCALITY_DOMAINS" in reasons[0], reasons


def test_rope_settings_may_live_under_rope_parameters():
    # transformers moves partial_rotary_factor into rope_parameters.
    config = _config()
    text = config.model_config.hf_text_config
    del text.partial_rotary_factor
    text.rope_parameters = {"partial_rotary_factor": 0.25, "rope_type": "default"}
    assert sd.unsupported_deployment(config) == []
    text.rope_parameters["partial_rotary_factor"] = 0.5
    assert sd.unsupported_deployment(config) == [
        "this model geometry: partial_rotary_factor=0.5 (expects 0.25)"
    ]


def test_layer_types_are_checked():
    types = list(sd.LAYER_TYPES)
    types[0] = "full_attention"
    reasons = sd.unsupported_deployment(
        _config(**{"model_config.hf_text_config.layer_types": types})
    )
    assert reasons == ["layer types other than gated full attention every 4th layer"]


def test_the_refusal_names_every_reason_at_once(monkeypatch):
    import vllm.platforms

    monkeypatch.setattr(
        vllm.platforms,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True, is_device_capability_family=lambda f: False
        ),
    )
    changes = {path: value for path, (value, _) in REFUSALS.items()}
    config = _config(**PINNED, **changes)
    config.additional_config["policy"] = {"body": "1-4:megakernel"}
    with pytest.raises(ValueError) as error:
        sd.specialized_decode_config(config)
    message = str(error.value)
    expected = [reason for path, (_, reason) in REFUSALS.items() if path in changes]
    expected += ["requires NVIDIA SM90", "policy overrides: body: unknown choices"]
    missing = [reason for reason in expected if reason not in message]
    assert not missing, f"not named: {missing}\n{message}"
    assert message.count("\n  - ") == len(expected), message


# ------------------------------------------------------------------- policy
DFLASH_7 = SimpleNamespace(
    method="dflash", num_speculative_tokens=7, enable_adaptive_verification=False
)


def test_the_measured_defaults():
    # The setups measured on H200 and the implementation that won each of
    # their token counts; changing one is a change of this test too.
    assert P.MEASURED == {
        ("dflash", 7): {
            "body": "1-1024:layers",
            "gdn": "1-64:pdl_fused,65-1024:cute_q",
            "head": "1-64:fused,65-1024:split",
            "dflash": "1-1024:layer",
        },
    }


@pytest.mark.parametrize("setup", list(P.MEASURED))
def test_each_measured_choice_is_registered(setup):
    """A measured default names only implementations registered when the
    policy module is imported, so one that has not landed fails here and not
    at a user's startup."""
    for entry, spec in P.MEASURED[setup].items():
        unknown = set(P.batch_table(spec).values()) - set(P.CHOICES[entry])
        assert not unknown, f"{setup} {entry}: not registered: {sorted(unknown)}"


@pytest.mark.parametrize("setup", list(P.MEASURED))
def test_each_measured_default_serves_every_width_of_its_setup(setup):
    """A valid policy, whose body serves every decode width of its setup (1 to
    128 requests of 1 + draft tokens) and none wider."""
    method, drafts = setup
    policy = P.Policy(P.measured_entries(method, drafts))
    q = 1 + drafts
    served = {t for t in range(1, P.MAX_TOKENS + 1) if policy("body", t) is not None}
    assert served >= {n * q for n in range(1, 129)}
    assert max(served) == 128 * q


def test_the_dflash_7_row_runs_the_stock_attention_stage():
    """The DFlash-7 row names no attention entry, so every width it serves
    runs the stock attention stage and splits each attention layer into its
    two stages (the fallbacks), whatever attention implementations other
    areas register: those reach the served step only through a row that
    names them."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import registry as R

    policy = P.Policy(P.MEASURED["dflash", 7])
    widths = policy.tokens("body", "layers")
    assert widths == tuple(range(1, P.MAX_TOKENS + 1))
    assert {policy("attention", t) for t in widths} == {"stock"}
    assert {policy("attention_layer", t) for t in widths} == {R.SPLIT}
    assert policy.choices("attention") == {"stock"}
    assert policy.choices("attention_layer") == {R.SPLIT}


def test_a_measured_setup_gets_its_row_and_its_drafter(monkeypatch):
    """Without a policy, DFlash-7 takes its measured row, and the row's
    drafter variant is registered before the draft model loads."""
    registered = _drafter_stand_in(monkeypatch)
    config = sd.specialized_decode_config(_config(speculative_config=DFLASH_7))
    assert config == sd.DecodeConfig(
        q=8,
        policy=tuple(sorted(P.MEASURED["dflash", 7].items())),
        measured="dflash with 7 draft tokens",
    )
    assert registered == [("layer", "dflash with 7 draft tokens")]


def test_a_refusal_of_the_measured_defaults_names_them(monkeypatch):
    """DFlash-7 without a policy, where the measured row's fused head cannot
    serve: the refusal names the measured defaults and the `{}` opt-out. The
    same row given as a policy is refused without that note."""
    registered = _drafter_stand_in(monkeypatch)
    config = _config(
        speculative_config=DFLASH_7, **{"model_config.masked_token_ids": [3]}
    )
    with pytest.raises(ValueError) as refusal:
        sd.specialized_decode_config(config)
    message = str(refusal.value)
    assert "head: masked token ids" in message
    assert "measured defaults for dflash with 7 draft tokens" in message
    assert '{"policy": {}}' in message
    config.additional_config["policy"] = dict(P.MEASURED["dflash", 7])
    with pytest.raises(ValueError) as refusal:
        sd.specialized_decode_config(config)
    assert "head: masked token ids" in str(refusal.value)
    assert "measured defaults" not in str(refusal.value)
    assert registered == []


@pytest.mark.parametrize("measured", ["dflash with 7 draft tokens", ""])
def test_a_weights_refusal_names_the_measured_defaults(measured, monkeypatch):
    """The refusal once the weights load names the measured defaults only
    when the stages are them."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import decode as D

    layers = "layers 0-20 (expects all 40 on this rank)"
    monkeypatch.setattr(D, "unsupported_model", lambda backbone: [layers])
    backbone = SimpleNamespace(layers=[], start_layer=0, end_layer=0)
    config = sd.DecodeConfig(q=8, measured=measured)
    with pytest.raises(ValueError) as refusal:
        D.check_model(backbone, config, [], object())
    message = str(refusal.value)
    assert layers in message
    named = "measured defaults for dflash with 7 draft tokens" in message
    assert named == bool(measured)


@pytest.mark.parametrize(
    "spec",
    [
        None,
        SimpleNamespace(method="mtp", num_speculative_tokens=1),
        SimpleNamespace(method="mtp", num_speculative_tokens=3),
        SimpleNamespace(method="dflash", num_speculative_tokens=5),
    ],
)
def test_an_unmeasured_setup_runs_the_stock_body(spec, monkeypatch):
    registered = _drafter_stand_in(monkeypatch)
    config = sd.specialized_decode_config(_config(speculative_config=spec))
    assert config.policy == ()
    policy = P.Policy(dict(config.policy))
    assert policy.choices("body") == {"stock"}
    assert registered == []


@pytest.mark.parametrize("table", [{}, {"head": "1-1024:split"}])
def test_a_given_policy_replaces_the_measured_table(table, monkeypatch):
    """An experiment's table is applied over the stock defaults, not over the
    measured entries: what it does not name stays stock."""
    registered = _drafter_stand_in(monkeypatch)
    config = _config(speculative_config=DFLASH_7)
    config.additional_config["policy"] = table
    assert sd.specialized_decode_config(config) == sd.DecodeConfig(
        q=8, policy=tuple(sorted(table.items()))
    )
    assert registered == []


def test_the_default_policy_serves_every_width_with_the_stock_body():
    policy = P.Policy()
    assert all(policy("body", t) == "stock" for t in range(1, P.MAX_TOKENS + 1))
    assert policy("body", P.MAX_TOKENS + 1) is None
    assert policy.choices("body") == {"stock"}
    assert policy("moe", 4) == "stock"


def test_a_batch_table_selects_by_token_count():
    policy = P.Policy({"body": "1-64:layers,68-512:stock"})
    assert policy("body", 1) == policy("body", 64) == "layers"
    assert policy("body", 65) is None  # not planned: the stock forward
    assert policy("body", 128) == "stock"
    assert policy.tokens("body", "layers") == tuple(range(1, 65))
    # A stage entry's fallback covers every served width the table leaves out.
    assert policy.tokens("moe", "stock") == (*range(1, 65), *range(68, 513))


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"lm_head": "1-4:stock"}, "unknown entries"),
        ({"body": "1-4:megakernel"}, "unknown choices"),
        ({"body": "0-4:stock"}, "within 1-1024"),
        ({"body": "1-4096:stock"}, "within 1-1024"),
        ({"body": "4-1:stock"}, "within 1-1024"),
        ({"body": "a-b:stock"}, "integers"),
        ({"body": "1-4"}, "expected <tokens>:<choice>"),
    ],
)
def test_bad_policy_tables_are_refused(overrides, error):
    with pytest.raises(ValueError, match=error):
        P.Policy(overrides)


def test_a_layer_splits_into_its_stages_unless_a_whole_layer_stage_is_chosen():
    policy = P.Policy({"body": "1-8:layers"})
    for kind in ("gdn_layer", "attention_layer"):
        assert P.CHOICES[kind][0] == "split"
        assert policy(kind, 4) == "split"
        assert policy.choices(kind) == {"split"}
        assert policy.tokens(kind, "split") == tuple(range(1, 9))
    with pytest.raises(ValueError, match="unknown choices"):
        P.Policy({"gdn_layer": "1-4:nonesuch"})


def test_an_area_may_register_bodies_but_not_the_split():
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import registry as R

    bodies: dict = {}
    R._register("mk", "body", bodies, {"step": (".step", "StepBody")})
    assert bodies == {"step": ("..hopper.mk.step", "StepBody")}
    R._register("mk", "body", bodies, {"step": (".step", "StepBody")})  # again
    with pytest.raises(ValueError, match="already registered"):
        R._register("mk", "body", bodies, {"step": (".other", "StepBody")})
    with pytest.raises(ValueError, match="reserved"):
        R._register("mk", "gdn_layer stage", {}, {"split": (".layer", "Layer")})


def test_every_area_registry_is_read(monkeypatch, tmp_path):
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import registry as R

    (tmp_path / "zz").mkdir()
    (tmp_path / "zz" / "registry.py").write_text(
        'STAGES = {"gdn_layer": {"whole": (".layer", "Layer")}}\n'
        'BODIES = {"step": (".step", "StepBody")}\n'
    )
    (tmp_path / "plain").mkdir()  # an area without a registry adds nothing
    monkeypatch.setattr(R, "STAGES", {"gdn_layer": {}})
    monkeypatch.setattr(R, "BODIES", {})
    R._register_areas(tmp_path)
    assert R.STAGES == {"gdn_layer": {"whole": ("..hopper.zz.layer", "Layer")}}
    assert R.BODIES == {"step": ("..hopper.zz.step", "StepBody")}
    (tmp_path / "zz" / "registry.py").write_text('STAGES = {"nonesuch": {}}\n')
    with pytest.raises(ValueError, match="unknown stage kinds"):
        R._register_areas(tmp_path)


def test_a_whole_layer_stage_runs_in_place_of_the_layer_s_two_stages(monkeypatch):
    """At the token counts the policy gives a whole-layer stage, a layer of
    that mixer runs it alone; elsewhere it runs its mixer, then MoE, stage.
    The split stages are built only for the token counts the layer splits at."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import decode as D

    calls = []

    class _Stage(D.Stage):
        def __init__(self, kind, choice, decode, layer, tokens):
            super().__init__(decode, layer, tokens)
            self.name = (layer.name, kind, choice)

        def __call__(self, x, residual, step):
            calls.append(self.name)
            return x, residual

    monkeypatch.setitem(P.CHOICES, "gdn_layer", ("split", "whole"))
    layers = [
        SimpleNamespace(name="L0", layer_type="linear_attention"),
        SimpleNamespace(name="L1", layer_type="full_attention"),
    ]
    policy = P.Policy({"body": "1-8:layers", "gdn_layer": "1-4:whole"})
    backbone = SimpleNamespace(
        _maybe_add_hidden_state=lambda aux, index, x, residual: aux,
        norm=lambda x, residual: (x, None),
    )
    decode = SimpleNamespace(
        policy=policy,
        layers=layers,
        backbone=backbone,
        stage_class=lambda kind, choice: lambda *args: _Stage(kind, choice, *args),
    )
    body = D.LayersBody(decode, policy.tokens("body", "layers"))

    def run(tokens):
        calls.clear()
        body(SimpleNamespace(tokens=tokens), torch.zeros(1))
        return list(calls)

    assert run(4) == [
        ("L0", "gdn_layer", "whole"),
        ("L1", "attention", "stock"),
        ("L1", "moe", "stock"),
    ]
    assert run(8) == [
        ("L0", "gdn", "stock"),
        ("L0", "moe", "stock"),
        ("L1", "attention", "stock"),
        ("L1", "moe", "stock"),
    ]
    l0, l1 = body.stages
    assert l0["gdn_layer"]["whole"].tokens == (1, 2, 3, 4)
    assert l0["gdn"]["stock"].tokens == l0["moe"]["stock"].tokens == (5, 6, 7, 8)
    assert l1["attention_layer"] == {}
    assert l1["moe"]["stock"].tokens == tuple(range(1, 9))


def test_a_stage_with_an_input_buffer_gets_its_input_there():
    """A stage that has an input buffer gets its incoming hidden states there:
    the stage before it stores them into it if it overrides `write_into`, and
    otherwise the buffer's stage copies them in (`store_input`), as it does
    the embeddings entering the first stage. Each layer's aux hidden states
    are taken after its last stage."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import decode as D

    tokens, hidden = 3, 4
    # Input buffers sized for a wider graph than this step's.
    buffers = {
        ("L0", "gdn"): torch.full((8, hidden), -1.0),
        ("L0", "moe"): torch.full((8, hidden), -1.0),
        ("L1", "attention"): torch.full((8, hidden), -1.0),
    }
    seen, direct, stored, aux_calls = {}, [], [], []

    class _Stage(D.Stage):
        def __init__(self, kind, choice, decode, layer, tokens):
            super().__init__(decode, layer, tokens)
            self.key = (layer.name, kind)

        def input_buffer(self, step):
            buffer = buffers.get(self.key)
            return None if buffer is None else buffer[: step.tokens]

        def store_input(self, out, hidden, residual):
            stored.append(self.key)
            out.copy_(hidden)

        def __call__(self, x, residual, step):
            seen[self.key] = (x.data_ptr(), x.clone())
            return x + 1, x if residual is None else residual + x

    class _Writer(_Stage):
        def write_into(self, out, x, residual, step, store):
            direct.append(self.key)
            hidden_states, residual = self(x, residual, step)
            torch.add(hidden_states, 0, out=out)
            return out, residual

    def stage_class(kind, choice):
        cls = _Writer if kind == "moe" else _Stage
        return lambda *args: cls(kind, choice, *args)

    layers = [
        SimpleNamespace(name="L0", layer_type="linear_attention"),
        SimpleNamespace(name="L1", layer_type="full_attention"),
    ]
    policy = P.Policy({"body": "1-8:layers"})
    backbone = SimpleNamespace(
        _maybe_add_hidden_state=lambda aux, index, x, residual: (
            aux_calls.append((index, x.data_ptr())) or aux
        ),
        norm=lambda x, residual: (x, None),
    )
    decode = SimpleNamespace(
        policy=policy, layers=layers, backbone=backbone, stage_class=stage_class
    )
    body = D.LayersBody(decode, policy.tokens("body", "layers"))
    embeddings = torch.arange(tokens * hidden, dtype=torch.float32).view(tokens, -1)
    out = body(SimpleNamespace(tokens=tokens), embeddings)

    for key, (pointer, _) in seen.items():
        if key in buffers:
            assert pointer == buffers[key].data_ptr(), key
    assert seen[("L1", "moe")][0] not in {b.data_ptr() for b in buffers.values()}
    torch.testing.assert_close(seen[("L0", "gdn")][1], embeddings)
    torch.testing.assert_close(seen[("L0", "moe")][1], embeddings + 1)  # a copy
    torch.testing.assert_close(seen[("L1", "attention")][1], embeddings + 2)
    assert direct == [("L0", "moe")]  # L1's moe has no stage after it
    assert stored == [("L0", "gdn"), ("L0", "moe")]  # embeddings; L0 gdn's copy
    torch.testing.assert_close(out, embeddings + 4)
    # Rows past the step's width are untouched.
    assert all((b[tokens:] == -1).all() for b in buffers.values())
    assert aux_calls == [
        (0, embeddings.data_ptr()),
        (1, buffers[("L1", "attention")].data_ptr()),
        (2, out.data_ptr()),
    ]
    assert [stage.key for stage in body.stages_at(tokens)] == [
        ("L0", "gdn"),
        ("L0", "moe"),
        ("L1", "attention"),
        ("L1", "moe"),
    ]


def test_stages_that_both_take_the_residual_sum_hand_it_on(monkeypatch):
    """Where a stage and the next both list the residual-sum form, the
    boundary between them carries the sum through one of the decode's two
    buffers, used in turn; every other boundary is the `(hidden, residual)`
    pair, the step's input and output included. A sum boundary that ends a
    layer the drafter collects carries a tap, which takes the place of that
    layer's aux hidden state. Each stage gets its boundaries before its
    warmup, and the step computes what the pair form computes."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import decode as D
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import stages as S

    hidden, events, bound = 4, [], {}

    class _Pair(S.Stage):
        """A stage in the stock form: y = s / 2 + c of the incoming sum s."""

        def __init__(self, kind, choice, decode, layer, tokens):
            super().__init__(decode, layer, tokens)
            self.key, self.c = (layer.name, kind), float(len(events) + 1)
            events.append(("built", self.key, choice))

        def warmup(self):
            events.append(("warmup", self.key))

        def __call__(self, x, residual, step):
            s = x if residual is None else x + residual
            return s / 2 + self.c, s

    class _Sum(_Pair):
        in_forms = out_forms = (S.PAIR, S.SUM)

        def bind_boundaries(self, tokens, inp, out):
            events.append(("bind", self.key, tokens))
            bound[(self.key, tokens)] = (inp, out)

        def run_boundaries(self, x, residual, step, inp, out):
            assert (inp, out) == bound[(self.key, step.tokens)]
            if inp.form == S.SUM:
                assert x is None and residual is None
                y, s = self(inp.s, torch.zeros_like(inp.s), step)
            else:
                y, s = self(x, residual, step)
            if out.form == S.PAIR:
                return y, s
            out.s.copy_(s + y)
            if out.tap is not None:
                out.tap.copy_(s + y)
            return None, None

    for kind in ("gdn", "attention", "moe"):
        monkeypatch.setitem(P.CHOICES, kind, ("stock", "sum"))
    layers = [
        SimpleNamespace(name="L0", layer_type="linear_attention"),
        SimpleNamespace(name="L1", layer_type="full_attention"),
        SimpleNamespace(name="L2", layer_type="linear_attention"),
    ]
    policy = P.Policy(
        {"body": "1-8:layers", "gdn": "4-8:sum", "attention": "8:sum", "moe": "4-8:sum"}
    )
    aux_calls = []

    def collect(aux, index, x, residual):
        if index == 2:
            aux_calls.append(index)
            aux.append(x + residual)
        return aux

    backbone = SimpleNamespace(
        _maybe_add_hidden_state=collect,
        norm=lambda x, residual: (x + residual, None),
        embed_tokens=SimpleNamespace(weight=torch.zeros(16, hidden)),
        aux_hidden_state_layers=(2,),
        _aux_first_local_layer=0,
    )
    decode = SimpleNamespace(
        policy=policy,
        layers=layers,
        backbone=backbone,
        shared=S.Shared(),
        stage_class=lambda kind, choice: (
            lambda *args: (_Sum if choice == "sum" else _Pair)(kind, choice, *args)
        ),
    )
    body = D.LayersBody(decode, policy.tokens("body", "layers"))
    events.clear()
    body.warmup()
    binds = [e for e in events if e[0] == "bind"]
    assert events[: len(binds)] == binds  # every bind before any warmup
    assert {e[2] for e in binds} == {4, 5, 6, 7, 8} == set(body.bounds)

    pair, total = S.PAIR, S.SUM
    assert [b.form for b in body.bounds[8]] == [pair, *[total] * 5, pair]
    assert [b.form for b in body.bounds[4]] == [
        pair, total, pair, pair, total, total, pair,
    ]  # fmt: skip
    # No stage takes the sum below 4 tokens: those steps run the pair form.
    sums = decode.shared.get(("boundary sums", 8), lambda: None)
    assert sums.shape == (2, 8, hidden) and sums.dtype == torch.float32
    for tokens, bounds in body.bounds.items():
        for k, b in enumerate(bounds):
            if b.form == total:
                assert b.s.data_ptr() == sums[k % 2].data_ptr()
                assert b.s.shape == (tokens, hidden)
                # Boundary 4 ends L1; the drafter collects layer 2's input.
                assert (b.tap is not None) == (k == 4)

    def reference(tokens, x):
        s = x.clone()
        for _, stage in body._chain(tokens):
            assert isinstance(stage, _Pair)
            s = s + (s / 2 + stage.c)
        return s

    for tokens in (2, 4, 8):
        aux_calls.clear()
        x = torch.arange(tokens * hidden, dtype=torch.float32).view(tokens, -1)
        out, aux = body(SimpleNamespace(tokens=tokens), x)
        torch.testing.assert_close(out, reference(tokens, x))
        (tap,) = aux
        if tokens == 2:
            assert aux_calls == [2]
        else:
            assert aux_calls == []  # the tap stands in for it
            assert tap.data_ptr() == body.bounds[tokens][4].tap.data_ptr()
        chain = body._chain(tokens)
        first_two_layers = [stage for index, stage in chain if index < 2]
        s = x.clone()
        for stage in first_two_layers:
            assert isinstance(stage, _Pair)
            s = s + (s / 2 + stage.c)
        torch.testing.assert_close(tap, s)

    graphs = "runs in the captured graphs of requests"
    assert body.stage_lines([(1, 4), (2, 4)]) == [
        f"stage attention=stock (_Pair) on 1 layer {graphs} 1 at q=4 (4 tokens)",
        f"stage attention=sum (_Sum) on 1 layer {graphs} 2 at q=4 (8 tokens)",
        f"stage gdn=sum (_Sum) on 2 layers {graphs} 1-2 at q=4 (4,8 tokens)",
        f"stage moe=sum (_Sum) on 3 layers {graphs} 1-2 at q=4 (4,8 tokens)",
    ]


def test_a_boundary_form_a_neighbour_cannot_take_is_refused():
    """A boundary is the residual sum only where both neighbours list it, else
    the pair; a stage that writes only the sum before one that reads only the
    pair leaves a boundary neither form serves. Named with both stages and the
    form; once the reader takes the sum too, the boundary is the sum and the
    chain runs. The step's input and output are always the pair."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import stages as S

    sum_out = type("SumOut", (S.Stage,), {"out_forms": (S.SUM,)})
    sum_in = type("SumIn", (S.Stage,), {"in_forms": (S.SUM,)})
    both_in = type("BothIn", (S.Stage,), {"in_forms": (S.PAIR, S.SUM)})

    assert S.boundary_reasons([sum_out, S.Stage], ["gdn=a", "moe=b"]) == [
        "gdn=a -> moe=b: the boundary needs the pair, gdn=a writes only sum"
    ]
    assert S.boundary_reasons([S.Stage, sum_in], ["gdn=a", "moe=b"]) == [
        "gdn=a -> moe=b: the boundary needs the pair, moe=b reads only sum"
    ]
    assert S.boundary_forms([sum_out, both_in]) == [S.PAIR, S.SUM, S.PAIR]
    assert S.boundary_reasons([sum_out, both_in], ["gdn=a", "moe=c"]) == []
    assert S.boundary_reasons([sum_in, both_in], ["gdn=d", "moe=c"]) == [
        "the step's input is the pair, gdn=d reads only sum"
    ]
    assert S.boundary_reasons([both_in, sum_out], ["gdn=c", "moe=e"]) == [
        "the step's output is the pair, moe=e writes only sum"
    ]
    assert S.boundary_reasons([], []) == []


def test_the_weights_stage_refuses_a_chain_with_a_boundary_it_cannot_hand_on(
    monkeypatch,
):
    """The policy's layer chain at each token count is checked once the
    weights load: a mixer stage that writes only the sum before the stock MoE
    stage is refused once, with the token counts it runs at, however many
    layers repeat it; an MoE stage that also reads the sum clears it."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import decode as D
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import stages as S

    sum_out = type("SumOut", (S.Stage,), {"out_forms": (S.SUM,)})
    both_in = type("BothIn", (S.Stage,), {"in_forms": (S.PAIR, S.SUM)})
    monkeypatch.setattr(D, "unsupported_model", lambda backbone: [])
    layers = [
        SimpleNamespace(name="L0", layer_type="linear_attention"),
        SimpleNamespace(name="L1", layer_type="full_attention"),
        SimpleNamespace(name="L2", layer_type="linear_attention"),
    ]
    backbone = SimpleNamespace(layers=layers, start_layer=0, end_layer=3)
    policy = P.Policy({"body": "1-16:layers", "gdn": "4-8:pdl"})

    def chain_with(moe):
        monkeypatch.setattr(
            D.SpecializedDecode,
            "stage_class",
            staticmethod(
                lambda kind, choice: (
                    sum_out if choice == "pdl" else moe if kind == "moe" else S.Stage
                )
            ),
        )
        return D.model_reasons(backbone, policy)[0]

    assert chain_with(S.Stage) == [
        (
            "gdn=pdl -> moe=stock: the boundary needs the pair, gdn=pdl writes "
            "only sum (at 4-8 tokens)"
        )
    ]
    assert chain_with(both_in) == []


def test_a_drafter_stage_that_does_not_take_the_pair_is_refused():
    """The drafter hands its stages the pair at every boundary, so a drafter
    stage that does not read or write it is refused, by name and side."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import draft as R
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import stages as S

    sum_only = type(
        "SumOnly", (S.Stage,), {"in_forms": (S.SUM,), "out_forms": (S.SUM,)}
    )
    reasons, selected = R.drafter_reasons(
        SimpleNamespace(layers=[object(), object()]),
        P.Policy({"body": "1-32:layers", "mtp": "1-32:layers"}),
        lambda kind, choice: sum_only if kind == "moe" else S.Stage,
    )
    assert reasons == [
        "MTP with 2 layers (expects 1)",
        (
            "drafter moe=stock: the drafter's boundaries are the pair, which "
            "this stage does not read or write"
        ),
    ]
    assert set(selected) == {"drafter attention=stock", "drafter moe=stock"}


def test_shared_state_is_built_once_and_reset_after_the_warmup():
    """Stages of one decode share an object by key, built on first use. Once
    every stage has warmed up, the decode resets each shared object that has a
    `reset()`, so what the eager warmup launches advanced (counters, epochs)
    starts the first replay from its initial state."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import decode as D
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime.stages import Shared

    events = []

    class _Arena:
        def reset(self):
            events.append("reset")

    shared = Shared()
    arena = shared.get(("arena", 1, 4), _Arena)
    assert shared.get(("arena", 1, 4), lambda: None) is arena
    assert shared.get(("arena", 2, 4), _Arena) is not arena
    shared.get("no reset", object)

    decode = object.__new__(D.SpecializedDecode)
    decode.bodies = {"layers": SimpleNamespace(warmup=lambda: events.append("warm"))}
    decode.shared = shared
    decode.warmup()
    assert events == ["warm", "reset", "reset"]
    assert decode.kv_bound


def test_the_dflash_choices_are_the_drafter_variants(monkeypatch):
    # The policy keeps its own copy so that the startup check imports no
    # kernels; the drafter package's list is the one it registers from. Its
    # model registers custom ops on import, which reads the real platform:
    # undo `_hopper`'s stand-in first.
    monkeypatch.undo()
    from vllm.models.qwen3_5.nvidia.specialized_decode import drafter

    assert P.CHOICES["dflash"] == drafter.VARIANTS


def test_a_dflash_policy_registers_its_one_variant(monkeypatch):
    """The policy's drafter variant is registered before the speculator loads
    the draft model; a table naming two variants is refused at startup and
    registers nothing. The drafter package is a stand-in: its model registers
    custom ops on import."""
    registered = _drafter_stand_in(monkeypatch)
    spec = SimpleNamespace(
        method="dflash", num_speculative_tokens=7, enable_adaptive_verification=False
    )
    config = _config(speculative_config=spec)
    config.additional_config["policy"] = {"dflash": "1-1024:fused"}
    assert sd.specialized_decode_config(config).q == 8
    assert registered == [("fused", "")]
    config.additional_config["policy"] = {"dflash": "1-8:fused,9-1024:glue"}
    with pytest.raises(ValueError, match="one drafter variant for every row count"):
        sd.specialized_decode_config(config)
    assert registered == [("fused", "")]


class _Bound:
    """A stage at the cache stage: `reasons` it cannot serve, and whether it
    compiled."""

    def __init__(self, *reasons):
        self.reasons = list(reasons)
        self.warmed = False

    def prepare_kv(self):
        return list(self.reasons)

    def warmup(self):
        self.warmed = True


def test_the_cache_stage_refuses_once_for_target_and_drafter(monkeypatch):
    """Two stages that cannot launch at one of their token counts, one in the
    target and one in the MTP drafter: one refusal names both and the
    measured defaults they come from, and nothing compiles until every check
    has passed. Each decode's shared state is reset once, after its stages
    warm up."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import decode as D
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import draft as R
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime.stages import Shared

    target_gdn = _Bound("in_proj_qkvz: no launchable grid at 64 tokens")
    drafter_attention = _Bound("qkv_proj: no launchable grid at 32 tokens")
    others = [_Bound(), _Bound()]
    body = object.__new__(D.LayersBody)
    body.stages = [{"gdn": {"pdl_cute": target_gdn}, "moe": {"stock": others[0]}}]
    body.tokens = ()  # no token count binds boundaries (its warmup's first step)
    target = object.__new__(D.SpecializedDecode)
    target.config = sd.DecodeConfig(q=4, measured="dflash with 7 draft tokens")
    target.bodies = {"layers": body}
    target.kv_bound = False
    monkeypatch.setattr(target, "_check_caches", lambda: [])
    drafter = object.__new__(R.DraftDecode)
    drafter.stages = {
        "attention": {"pdl_glue": drafter_attention},
        "moe": {"stock": others[1]},
    }
    drafter.kv_bound = False
    resets: list[str] = []
    for name, decode in (("target", target), ("drafter", drafter)):
        decode.shared = Shared()
        arena = SimpleNamespace(reset=lambda name=name: resets.append(name))
        decode.shared.get("arena", lambda arena=arena: arena)

    with pytest.raises(ValueError) as refusal:
        D.bind_kv(target, [drafter])
    message = str(refusal.value)
    assert message.count("cannot serve") == 1
    assert "measured defaults for dflash with 7 draft tokens" in message
    assert "gdn=pdl_cute: in_proj_qkvz: no launchable grid at 64 tokens" in message
    assert (
        "drafter attention=pdl_glue: qkv_proj: no launchable grid at 32 tokens"
        in message
    )
    stages = [target_gdn, drafter_attention, *others]
    assert not any(stage.warmed for stage in stages)
    assert not target.kv_bound and not drafter.kv_bound
    assert resets == []

    target_gdn.reasons.clear()
    drafter_attention.reasons.clear()
    D.bind_kv(target, [drafter])
    assert all(stage.warmed for stage in stages)
    assert target.kv_bound and drafter.kv_bound
    assert resets == ["target", "drafter"]


def test_the_weights_stage_refuses_once_for_target_and_drafter(monkeypatch):
    """A target layer and the MTP drafter's layer that the selected stages
    cannot serve, and stages that need every SM on a shared device: one
    refusal names them all, with one residency reason for both."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import decode as D
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import draft as R
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import stages as S

    class _Refusing(S.Stage):
        needs_all_sms = True

        @classmethod
        def unsupported(cls, layer):
            return [f"cannot read {layer.name}"]

    layer = SimpleNamespace(name="layer 0", layer_type="linear_attention")
    backbone = SimpleNamespace(layers=[layer], start_layer=0, end_layer=1)
    drafter = SimpleNamespace(layers=[SimpleNamespace(name="the MTP layer")])
    monkeypatch.setattr(D, "unsupported_model", lambda backbone: [])
    monkeypatch.setattr(R, "unsupported_draft", lambda predictor: [])
    monkeypatch.setattr(
        D.SpecializedDecode,
        "stage_class",
        staticmethod(lambda kind, choice: _Refusing),
    )
    monkeypatch.setattr(D, "sm_sharing_reasons", lambda: ["a shared device"])
    config = sd.DecodeConfig(
        q=4,
        policy=(("body", "1-32:layers"), ("gdn", "1-32:pdl"), ("mtp", "1-32:layers")),
    )

    with pytest.raises(ValueError) as refusal:
        D.check_model(backbone, config, [drafter], object())
    message = str(refusal.value)
    assert message.count("cannot serve this model") == 1
    assert "gdn=pdl: cannot read layer 0" in message
    assert "drafter attention=stock: cannot read the MTP layer" in message
    (residency,) = [line for line in message.splitlines() if "a shared device" in line]
    assert "gdn=pdl" in residency
    assert "drafter moe=stock" in residency


def test_a_stock_head_checks_nothing(monkeypatch):
    # NaN counting refuses only the fused head; the default policy keeps the
    # stock lm_head and samplers.
    monkeypatch.setenv("VLLM_COMPUTE_NANS_IN_LOGITS", "1")
    assert sd.specialized_decode_config(_config()) == sd.DecodeConfig(q=4)


def test_the_head_config_reasons_join_the_config_refusal(monkeypatch):
    """A deployment reason and a fused-head reason, both visible before the
    weights load: one refusal names both, the head's marked as such."""
    monkeypatch.setenv("VLLM_COMPUTE_NANS_IN_LOGITS", "1")
    config = _config(
        **{
            "parallel_config.data_parallel_size": 2,
            "model_config.masked_token_ids": None,
        }
    )
    config.additional_config["policy"] = {"head": "1-4:fused"}
    with pytest.raises(ValueError) as refusal:
        sd.specialized_decode_config(config)
    message = str(refusal.value)
    assert message.count("does not support this deployment") == 1
    assert "data parallelism" in message
    assert "head: NaN counting" in message


def test_the_head_model_reasons_join_the_weights_refusal(monkeypatch):
    """A target reason and a fused-head reason, both visible once the weights
    load: one refusal names both."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import decode as D

    layers = "layers 0-20 (expects all 40 on this rank)"
    monkeypatch.setattr(D, "unsupported_model", lambda backbone: [layers])
    backbone = SimpleNamespace(layers=[], start_layer=0, end_layer=0)
    model = SimpleNamespace(
        lm_head=SimpleNamespace(weight=torch.zeros(4, 2, dtype=torch.float16)),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    config = sd.DecodeConfig(q=4, policy=(("head", "1-4:fused"),))
    with pytest.raises(ValueError) as refusal:
        D.check_model(backbone, config, [], model)
    message = str(refusal.value)
    assert message.count("cannot serve this model") == 1
    assert layers in message
    assert "head: the lm_head is not an unquantized bf16 matrix" in message
