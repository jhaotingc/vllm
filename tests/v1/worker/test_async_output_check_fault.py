# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`AsyncOutput` calls `check_fault` once the step's output copy has
synchronized, and before it returns any token (`ModelState.check_fault`).

The fault here is a word in pinned host memory that a kernel on the main stream
sets after a long chain of work, as a kernel that gives up a bounded wait
writes its fault record: a check that ran before the copy synchronized would
read it unset and let the step's tokens through. A kernel that gave up may
then trap, so the copy's synchronize raises the CUDA error instead: the record
is checked before that error is re-raised.
"""

import dataclasses

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.sample.output import SamplerOutput

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Requires CUDA streams"
)


def _sampler_output(sampled, num_sampled):
    fields = {f.name for f in dataclasses.fields(SamplerOutput)}
    kw: dict = {name: None for name in fields}
    kw["sampled_token_ids"] = sampled
    if "num_sampled" in fields:
        kw["num_sampled"] = num_sampled
    if "num_rejected" in fields:
        kw["num_rejected"] = torch.zeros_like(num_sampled)
    return SamplerOutput(**kw)


class PinnedFault:
    """A fault word in pinned host memory, set from the device."""

    def __init__(self):
        self.host = torch.zeros(1, dtype=torch.int64, pin_memory=True)
        self.device = get_accelerator_view_from_cpu_tensor(self.host)
        self.calls = 0

    def check(self) -> None:
        self.calls += 1
        if int(self.host[0]):
            raise RuntimeError("a kernel of this step gave up a wait")


def _step_output(fault: PinnedFault, *, fails: bool) -> AsyncOutput:
    x = torch.randn(4096, 4096, device="cuda")
    y = x
    for _ in range(16):
        y = y @ x * 1e-3
    if fails:
        # Ordered after the chain on the main stream.
        fault.device.fill_(1)
    sampled = torch.tensor([[5], [7]], dtype=torch.int64, device="cuda")
    num_sampled = torch.tensor([1, 1], dtype=torch.int32, device="cuda")
    return AsyncOutput(
        ModelRunnerOutput(req_ids=["a", "b"]),
        _sampler_output(sampled, num_sampled),
        num_sampled,
        main_stream=torch.cuda.current_stream(),
        copy_stream=torch.cuda.Stream(),
        check_ep_fault=False,
        pending_aux_output=None,
        check_fault=fault.check,
    )


def test_a_clean_step_returns_its_tokens():
    fault = PinnedFault()
    output = _step_output(fault, fails=False).get_output()
    assert output.sampled_token_ids == [[5], [7]]
    assert fault.calls == 1


def test_a_failed_step_raises_before_returning_any_token():
    fault = PinnedFault()
    step = _step_output(fault, fails=True)
    with pytest.raises(RuntimeError, match="gave up a wait"):
        step.get_output()
    assert fault.calls == 1
    assert step.model_runner_output.sampled_token_ids == []


class TrappedCopy:
    """The step's copy event once a kernel has trapped: the sticky CUDA error."""

    def synchronize(self) -> None:
        raise RuntimeError("CUDA error: an illegal instruction was encountered")


@pytest.mark.parametrize("recorded", [True, False])
def test_a_copy_that_raises_checks_the_record_first(recorded):
    fault = PinnedFault()
    step = _step_output(fault, fails=False)
    torch.accelerator.synchronize()
    step.copy_event = TrappedCopy()
    if recorded:
        fault.host[0] = 1
    with pytest.raises(RuntimeError) as raised:
        step.get_output()
    assert fault.calls == 1
    if recorded:
        assert "gave up a wait" in str(raised.value)
        assert "illegal instruction" in str(raised.value.__context__)
    else:
        assert "illegal instruction" in str(raised.value)
    assert step.model_runner_output.sampled_token_ids == []
