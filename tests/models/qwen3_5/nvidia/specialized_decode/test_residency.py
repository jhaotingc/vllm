# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stages whose kernels need every CTA of a grid resident are refused where that
cannot be guaranteed: an MPS client. (Green contexts refuse the whole backend:
test_config.)"""

import time
from types import SimpleNamespace

import pytest
import torch

from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import decode as D
from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import draft, stages
from vllm.models.qwen3_5.nvidia.specialized_decode.runtime.policy import Policy

MPS = "an MPS client (other clients' blocks share its SMs)"


class _Spinning(stages.Stage):
    """A stage that does not declare: counts as needing every SM."""


class _Plain(stages.Stage):
    needs_all_sms = False


def test_undeclared_stages_and_bodies_need_every_sm():
    assert stages.Stage.needs_all_sms
    assert D.Body.needs_all_sms
    assert _Spinning.needs_all_sms


@pytest.mark.parametrize(
    "cls",
    [
        stages.StockGdn,
        stages.StockAttention,
        stages.StockMoe,
        D.StockBody,
        D.LayersBody,
    ],
)
def test_the_stock_stages_and_bodies_do_not(cls):
    assert cls.needs_all_sms is False


@pytest.mark.parametrize("name", ["PdlGdn", "PdlAttention", "PdlGlueAttention"])
def test_the_pdl_stages_do_not(name):
    # Their kernels wait on no CTA outside their own cluster, so an MPS client
    # can serve them.
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper import pdl

    assert getattr(pdl, name).needs_all_sms is False


def _verify_core_stages():
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper import pdl
    from vllm.models.qwen3_5.nvidia.specialized_decode.hopper.gdn import pdl_fused

    return {"gdn=pdl_cute": pdl.PdlCuteGdn, "gdn=pdl_fused": pdl_fused.PdlFusedGdn}


def test_the_verify_core_stages_need_every_sm():
    # The core's vsplit form has each even item wait on its odd partner.
    for cls in _verify_core_stages().values():
        assert cls.needs_all_sms is True


@pytest.mark.parametrize("name", ["gdn=pdl_cute", "gdn=pdl_fused"])
def test_the_verify_core_stages_are_refused_where_sms_are_shared(monkeypatch, name):
    monkeypatch.setattr(D, "sm_sharing_reasons", lambda: [MPS])
    (reason,) = D.residency_reasons({name: _verify_core_stages()[name]})
    assert reason.startswith(f"{name}: {MPS}")
    monkeypatch.setattr(D, "sm_sharing_reasons", lambda: [])
    assert D.residency_reasons({name: _verify_core_stages()[name]}) == []


def test_stages_that_need_every_sm_are_named_where_sms_are_shared(monkeypatch):
    monkeypatch.setattr(D, "sm_sharing_reasons", lambda: [MPS])
    reasons = D.residency_reasons(
        {"body=layers": D.LayersBody, "moe=spin": _Spinning, "gdn=plain": _Plain}
    )
    assert len(reasons) == 1
    assert reasons[0].startswith(f"moe=spin: {MPS}")


def test_shared_sms_alone_refuse_nothing(monkeypatch):
    monkeypatch.setattr(D, "sm_sharing_reasons", lambda: [MPS])
    assert D.residency_reasons({"body=layers": D.LayersBody, "gdn=x": _Plain}) == []


@pytest.fixture
def device(monkeypatch):
    """A device without MPS; each test changes it."""
    monkeypatch.setattr(D, "_mps_client", lambda: False)
    return monkeypatch


def test_an_unshared_device(device):
    assert D.sm_sharing_reasons() == []


def test_an_mps_client_is_refused_whatever_its_limit(device):
    # The device's multiprocessor count follows the client's SM limit, so the
    # grid fits; other clients' blocks may still hold those SMs.
    device.setattr(D, "_mps_client", lambda: True)
    assert D.sm_sharing_reasons() == [MPS]


def test_an_unreadable_mps_state_refuses(device):
    device.setattr(D, "_mps_client", lambda: "CUDA_ERROR_INVALID_CONTEXT")
    (reason,) = D.sm_sharing_reasons()
    assert "CUDA_ERROR_INVALID_CONTEXT" in reason


@pytest.fixture
def driver(monkeypatch):
    """The driver API with torch's current device 5 stubbed as driver device
    3 (read by ordinal: no context needed)."""
    driver = pytest.importorskip("cuda.bindings.driver")

    def device(ordinal):
        assert ordinal == 5
        return driver.CUresult.CUDA_SUCCESS, 3

    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 5)
    monkeypatch.setattr(driver, "cuDeviceGet", device)
    return driver


@pytest.mark.parametrize("enabled", [0, 1])
def test_the_mps_attribute_of_the_current_device_is_read(driver, monkeypatch, enabled):
    def attribute(kind, device):
        assert kind == driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MPS_ENABLED
        assert device == 3
        return driver.CUresult.CUDA_SUCCESS, enabled

    monkeypatch.setattr(driver, "cuDeviceGetAttribute", attribute)
    assert D._mps_client() is bool(enabled)


def test_a_failed_attribute_query_is_an_error(driver, monkeypatch):
    monkeypatch.setattr(
        driver,
        "cuDeviceGetAttribute",
        lambda kind, device: (driver.CUresult.CUDA_ERROR_INVALID_DEVICE, 0),
    )
    assert D._mps_client() == "CUDA_ERROR_INVALID_DEVICE"


def test_a_failed_device_lookup_is_an_error(driver, monkeypatch):
    monkeypatch.setattr(
        driver,
        "cuDeviceGet",
        lambda ordinal: (driver.CUresult.CUDA_ERROR_NOT_INITIALIZED, 0),
    )
    assert D._mps_client() == "CUDA_ERROR_NOT_INITIALIZED"


def test_a_drafter_refusal_names_its_layer_and_sm_reasons(device):
    """An unservable drafter layer and an MPS client are both named; the
    stages' own checks are skipped, since they would read the invalid layer."""

    class _LayerReader(stages.Stage):
        @classmethod
        def unsupported(cls, layer):
            raise AssertionError("read an invalid drafter layer")

    device.setattr(D, "_mps_client", lambda: True)
    reasons, selected = draft.drafter_reasons(
        SimpleNamespace(layers=[object(), object()]),
        Policy({"body": "1-32:layers", "mtp": "1-32:layers"}),
        lambda kind, choice: _LayerReader,
    )
    assert reasons == ["MTP with 2 layers (expects 1)"]
    (residency,) = D.residency_reasons(selected)
    assert residency.startswith("drafter attention=")
    assert MPS in residency


def test_the_drafter_executor_refuses_on_its_own(device):
    """A backstop: built without `decode.check_model`, the drafter's executor
    still refuses, naming the same reasons."""
    device.setattr(D, "_mps_client", lambda: True)
    target = SimpleNamespace(
        q=4,
        policy=Policy({"body": "1-32:layers", "mtp": "1-32:layers"}),
        stage_class=lambda kind, choice: stages.Stage,
        drafts=[],
    )
    with pytest.raises(ValueError) as e:
        draft.DraftDecode(target, SimpleNamespace(layers=[object(), object()]))
    assert "MTP with 2 layers (expects 1)" in str(e.value)
    assert MPS in str(e.value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_mps_state_can_be_read():
    torch.zeros(1, device="cuda")  # CUDA is initialized
    assert isinstance(D._mps_client(), bool)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_fault_record_written_by_the_device_is_logged_once():
    """A kernel that gives up on a wait writes its record through the UVA view
    of pinned host memory; the host reads it without a CUDA call, and the
    watch thread logs it once. A record still there at `reset()` fails
    startup, and is kept for the log (`test_fault.py`)."""
    from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import fault as F

    record = F.FaultRecord(period=0.001)
    assert record.read() is None
    assert record.record.is_cuda and record.claim.is_cuda
    values = torch.arange(1, len(F.FIELDS) + 1, dtype=torch.int64, device="cuda")
    record.record[1:].copy_(values)
    record.record[:1].fill_(F.COMPLETE)
    record.claim.fill_(1)
    torch.accelerator.synchronize()
    expected = dict(zip(F.FIELDS, range(1, len(F.FIELDS) + 1)))
    assert record.read() == expected
    deadline = time.monotonic() + 10
    while record.logged is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert record.logged == expected
    with pytest.raises(F.SpecializedDecodeFault):
        record.reset()
    assert record.read() == expected
