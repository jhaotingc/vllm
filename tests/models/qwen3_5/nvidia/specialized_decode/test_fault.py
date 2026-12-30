# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fault record a persistent kernel writes when it gives up a wait
(`runtime/fault.py`): one per process, its poison and inject words, the host
check the model state runs once per step, and the warmup check.

The device writes below play the kernel that gives up: claim, fields through
the record's UVA view, then the state word, in stream order.
"""

import pytest
import torch

from vllm.models.qwen3_5.nvidia.model_state import Qwen3_5ModelState
from vllm.models.qwen3_5.nvidia.specialized_decode.runtime import fault as F
from vllm.models.qwen3_5.nvidia.specialized_decode.runtime.stages import Shared
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="pinned host memory and a device"
)

FIELDS = {
    "kernel": F.KERNELS["attention core"],
    "layer": 3,
    "edge": 0,
    "row": 1,
    "word": 2,
    "value": 7,
    "cta": 5,
    "epoch": 9,
}


@pytest.fixture
def record(monkeypatch):
    """A fresh process record for each test."""
    monkeypatch.setattr(F.FaultRecord, "_process", None)
    return F.FaultRecord.process()


def give_up(fault: F.FaultRecord, *, complete: bool = True) -> None:
    fault.claim.fill_(1)
    fields = torch.tensor([FIELDS[name] for name in F.FIELDS], dtype=torch.int64)
    fault.record[1:].copy_(fields.to(fault.record.device))
    if complete:
        fault.record[:1].fill_(F.COMPLETE)
    torch.accelerator.synchronize()


def test_every_decode_of_the_process_shares_one_record(record):
    target, drafter = Shared(), Shared()
    a = F.fault_addresses(target, "attention core")
    b = F.fault_addresses(drafter, "gdn layer megakernel")
    assert a.record == b.record == record.record_address
    assert a.claim == a.poison == b.poison == record.claim_address
    assert a.inject == b.inject == record.inject_address != record.claim_address
    assert (a.kernel, b.kernel) == (
        F.KERNELS["attention core"],
        F.KERNELS["gdn layer megakernel"],
    )
    with pytest.raises(ValueError, match="KERNELS"):
        F.fault_addresses(target, "no such kernel")


def test_a_complete_record_raises_naming_the_kernel(record):
    record.check()
    give_up(record)
    assert record.read() == FIELDS
    with pytest.raises(F.SpecializedDecodeFault, match=r"\(attention core\)"):
        record.check()
    with pytest.raises(F.SpecializedDecodeFault):
        F.check()


def test_a_record_without_its_state_word_does_not_raise(record):
    give_up(record, complete=False)
    assert record.read() is None
    record.check()


def test_no_record_no_check(monkeypatch):
    monkeypatch.setattr(F.FaultRecord, "_process", None)
    F.check()
    assert F.FaultRecord._process is None


def test_a_warmup_that_gave_up_fails_startup(record):
    give_up(record)
    with pytest.raises(F.SpecializedDecodeFault):
        record.reset()
    # Not cleared: the record stays for the log.
    assert record.read() == FIELDS


def test_reset_empties_the_poison_and_inject_words(record):
    assert int(record.inject.item()) == 0
    record.claim.fill_(1)
    record.inject.fill_(1)
    record.reset()
    assert int(record.claim.item()) == int(record.inject.item()) == 0
    assert record.read() is None


def test_the_model_state_checks_the_record(record):
    state = Qwen3_5ModelState.__new__(Qwen3_5ModelState)
    state.check_fault()
    give_up(record)
    with pytest.raises(F.SpecializedDecodeFault):
        state.check_fault()
