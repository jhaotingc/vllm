# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How a persistent kernel gives up a wait: a record, a poison flag, an exit.

A kernel whose CTAs wait on flags or counters bounds each wait. A bare `trap`
names nothing: its sticky error surfaces later, possibly on another thread,
after which the process may exit without unwinding. And a `trap` anywhere in a
kernel that issues wgmma makes ptxas serialize every wgmma in it. Instead:

1. On each timeout-check interval of a bounded wait (where it reads the
   clock), the kernel reads the poison word (`FaultAddresses.poison`, device
   memory). Nonzero means another kernel gave up: leave the wait and exit,
   writing nothing.
2. When its own wait expires, it claims the record by a compare-and-swap of
   `FaultAddresses.claim` (the same word) from 0 to 1. Only the winner
   writes: `FIELDS` to `record` words 1.. (pinned host memory, through its
   UVA view), a system-scope fence, then `COMPLETE` to word 0.
3. Every warp of the CTA then exits, and none is left in a wait that cannot
   complete. A named barrier with a thread count (`bar.sync id, n`) may wait
   forever for a warp that has exited (only barrier 0 is sure to discount
   it), so a warp gives up only where no peer is or will be waiting for it
   at such a barrier. Its peers' other waits are bounded, or check the poison
   word, as in 1. A kernel that issues no wgmma may `trap` instead, once word
   0 is `COMPLETE`: the record names the wait.

The host reads word 0 once per step, after the step's outputs have been
copied (`FaultRecord.check`, through the model state's `check_fault`), and
raises before any token of that step is returned: the engine stops instead of
emitting tokens computed past a wait that never completed. If the kernel
trapped, the output copy's synchronize raises the CUDA error, and the record
is checked before that error is re-raised. A daemon thread also logs the
record when it appears, for a fault outside the step loop or a trap whose
error surfaced elsewhere.
"""

import threading
import time
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

if TYPE_CHECKING:
    from .stages import Shared

logger = init_logger(__name__)

#: The record's fields, int64 words 1.. (word 0 is the state).
FIELDS = ("kernel", "layer", "edge", "row", "word", "value", "cta", "epoch")
#: Word 0 once the fields are complete.
COMPLETE = 2
#: The `kernel` field: which kernel gave up. A kernel with bounded waits adds
#: its name here and passes it to `fault_addresses`.
KERNELS = {
    "attention core": 1,
    "gdn verify core": 2,
    "gdn layer megakernel": 3,
    "attention layer megakernel": 4,
}


class SpecializedDecodeFault(RuntimeError):
    """A specialized decode kernel gave up a wait (`FaultRecord.check`)."""


@dataclass(frozen=True, slots=True)
class FaultAddresses:
    """What a kernel with bounded waits takes at build time: device addresses
    of the step's one fault record, and its own `KERNELS` id."""

    #: `FaultRecord.record`: int64 words, state then `FIELDS` (pinned host
    #: memory, through its UVA view).
    record: int
    #: An int64 device word: compare-and-swap 0 -> 1 by the kernel that gives
    #: up; only the winner writes `record`.
    claim: int
    #: The same word as `claim`: nonzero once any kernel has given up. Read
    #: it on each timeout-check interval, not on every spin.
    poison: int
    #: An int64 device word, zero unless a test sets it (`FaultRecord.inject`).
    #: A kernel built to inject a fault gives up its first bounded wait at the
    #: first check while it is nonzero; any other build never reads it.
    inject: int
    #: This kernel's `KERNELS` id, the record's "kernel" field.
    kernel: int


def fault_addresses(shared: "Shared", kernel: str) -> FaultAddresses:
    """The fault record of `shared`'s decode (one per process, so the target
    and its drafters share it) for `kernel`, a `KERNELS` name."""
    if kernel not in KERNELS:
        raise ValueError(f"unknown kernel {kernel!r}: add it to KERNELS")
    fault = shared.get("fault_record", FaultRecord.process)
    return FaultAddresses(
        record=fault.record_address,
        claim=fault.claim_address,
        poison=fault.claim_address,
        inject=fault.inject_address,
        kernel=KERNELS[kernel],
    )


class FaultRecord:
    """One record per process, shared by every persistent kernel of the
    target's and the drafters' decodes (`fault_addresses`)."""

    _process: "FaultRecord | None" = None

    def __init__(self, period: float = 0.02):
        self.host = torch.zeros(1 + len(FIELDS), dtype=torch.int64, pin_memory=True)
        # The same memory as a NumPy array: the per-step `check` reads one
        # word without a tensor op.
        self.words = self.host.numpy()
        self.record = get_accelerator_view_from_cpu_tensor(self.host)
        self.claim = torch.zeros(1, dtype=torch.int64, device=self.record.device)
        # Set only by a test, after startup, for a kernel built to inject a
        # fault (`FaultAddresses.inject`).
        self.inject = torch.zeros_like(self.claim)
        self.logged: dict[str, int] | None = None
        threading.Thread(
            target=_watch,
            args=(weakref.ref(self), period),
            name="qwen3_5-sd-fault-record",
            daemon=True,
        ).start()

    @classmethod
    def process(cls) -> "FaultRecord":
        """This process's record, built on first use."""
        if cls._process is None:
            cls._process = cls()
        return cls._process

    @property
    def record_address(self) -> int:
        return self.record.data_ptr()

    @property
    def claim_address(self) -> int:
        return self.claim.data_ptr()

    @property
    def inject_address(self) -> int:
        return self.inject.data_ptr()

    def read(self) -> dict[str, int] | None:
        """The complete record, or None."""
        if int(self.words[0]) != COMPLETE:
            return None
        return dict(zip(FIELDS, self.words[1:].tolist()))

    def check(self) -> None:
        """Raise `SpecializedDecodeFault` if a kernel has given up a wait.
        Call it only once the work it covers has finished (a step's output
        copy has synchronized): the winner's writes are then visible here."""
        if (record := self.read()) is None:
            return
        names = {v: k for k, v in KERNELS.items()}
        kernel = names.get(record["kernel"], f"kernel {record['kernel']}")
        raise SpecializedDecodeFault(
            f"A Qwen3.5 specialized decode kernel ({kernel}) gave up a wait, so "
            f"this step's outputs are not valid: {record}"
        )

    def reset(self) -> None:
        """Empty, before any capture (`Shared.reset`, once a decode's stages
        have warmed up). A warmup launch that gave up a wait fails startup
        here, with its record, instead of being cleared."""
        torch.accelerator.synchronize()
        self.check()
        self.claim.zero_()
        self.inject.zero_()
        self.host.zero_()
        self.logged = None


def check() -> None:
    """`FaultRecord.check` on this process's record; nothing to check before
    any kernel has taken one (`fault_addresses`). The model state's
    `check_fault` calls it once per step."""
    if (fault := FaultRecord._process) is not None:
        fault.check()


def _watch(ref: "weakref.ref[FaultRecord]", period: float) -> None:
    while (fault := ref()) is not None:
        if fault.logged is None and (record := fault.read()) is not None:
            fault.logged = record
            logger.error(
                "A Qwen3.5 specialized decode kernel gave up waiting: %s", record
            )
        del fault
        time.sleep(period)
