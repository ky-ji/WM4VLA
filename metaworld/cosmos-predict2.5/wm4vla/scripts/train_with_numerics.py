#!/usr/bin/env python3
"""Apply the paper numerical-backend contract, then run ``scripts.train``.

This module is the distributed worker entrypoint used by the MetaWorld
launchers.  The settings are applied before the Cosmos trainer and model are
constructed.  A separate callback re-checks and records the effective runtime
state immediately before the first training step.
"""

from __future__ import annotations

import os
import runpy


def _required_bool(name: str) -> bool:
    value = os.environ.get(name)
    if value not in {"true", "false"}:
        raise RuntimeError(f"{name} must be explicitly set to true or false, got {value!r}")
    return value == "true"


def main() -> None:
    cublas_workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if cublas_workspace != ":4096:8":
        raise RuntimeError(
            "Paper training requires CUBLAS_WORKSPACE_CONFIG=:4096:8 before Python starts"
        )

    tf32 = _required_bool("WM4VLA_NUMERICS_TF32")
    cudnn_deterministic = _required_bool("WM4VLA_NUMERICS_CUDNN_DETERMINISTIC")
    cudnn_benchmark = _required_bool("WM4VLA_NUMERICS_CUDNN_BENCHMARK")
    deterministic_algorithms = _required_bool(
        "WM4VLA_NUMERICS_DETERMINISTIC_ALGORITHMS"
    )
    float32_matmul_precision = os.environ.get("WM4VLA_FLOAT32_MATMUL_PRECISION")
    if float32_matmul_precision not in {"highest", "high", "medium"}:
        raise RuntimeError(
            "WM4VLA_FLOAT32_MATMUL_PRECISION must be highest, high, or medium"
        )

    import torch

    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.deterministic = cudnn_deterministic
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.set_float32_matmul_precision(float32_matmul_precision)
    torch.use_deterministic_algorithms(deterministic_algorithms, warn_only=False)

    runpy.run_module("scripts.train", run_name="__main__")


if __name__ == "__main__":
    main()
