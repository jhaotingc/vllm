# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode tests need an SM90 GPU (H100/H200), and the engine
tests a whole 80 GB one. They run in their own H200 steps, which pass
`specialized_decode` (or a path inside it) to pytest explicitly, e.g.
`pytest tests/models/qwen3_5/nvidia/specialized_decode`. A run over
`tests/models/qwen3_5` skips them, including the CPU-only ones."""

from pathlib import Path

import pytest

_SPECIALIZED_DECODE = Path(__file__).parent / "specialized_decode"


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    if collection_path != _SPECIALIZED_DECODE:
        return None
    root = config.invocation_params.dir
    for arg in config.args:
        target = (root / arg.split("::")[0]).resolve()
        if target == _SPECIALIZED_DECODE or _SPECIALIZED_DECODE in target.parents:
            return None
    return True
