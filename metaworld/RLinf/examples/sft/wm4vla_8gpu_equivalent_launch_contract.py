#!/usr/bin/env python3
"""Fail-closed launcher contract for the eight-GPU sample-equivalent SFT run."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping, Sequence


class LaunchContractError(ValueError):
    """Raised when the eight-GPU launch is not the sealed vector."""


SEALED_ENVIRONMENT = {
    "WM4VLA_TRAINER": "rlinf-sft-fsdp-ray",
    "WM4VLA_OPTIMIZER_STEPS": "15000",
    "WM4VLA_WORLD_SIZE": "8",
    "WM4VLA_PER_DEVICE_BATCH": "8",
    "WM4VLA_GRADIENT_ACCUMULATION": "1",
    "WM4VLA_GLOBAL_BATCH": "64",
    "WM4VLA_DATA_LOADER_WORKERS": "0",
    "WM4VLA_CHECKPOINT_INTERVAL": "250",
    "WM4VLA_REFERENCE_SAMPLE_PRESENTATIONS": "960000",
    "WM4VLA_SAMPLE_PRESENTATIONS": "960000",
    "NVIDIA_TF32_OVERRIDE": "0",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}

REQUIRED_SHA256_ENVIRONMENT = frozenset(
    {
        "WM4VLA_DATASET_SHA256",
        "WM4VLA_BASE_POLICY_SHA256",
        "WM4VLA_OFFLINE_MANIFEST_INDEX_SHA256",
        "WM4VLA_LIGHTVAE_SHA256",
        "WM4VLA_TEACHER_SHA256",
        "WM4VLA_DMD2_SHA256",
        "WM4VLA_OPENPI_OVERLAY_TREE_SHA256",
        "WM4VLA_OPENPI_OVERLAY_PI0_SOURCE_SHA256",
    }
)


def validate_launch(
    arguments: Sequence[str], environment: Mapping[str, str]
) -> None:
    """Validate environment, topology, sample budget, and override closure."""

    for name, expected in SEALED_ENVIRONMENT.items():
        actual = environment.get(name)
        if actual != expected:
            raise LaunchContractError(
                f"eight-GPU environment requires {name}={expected!r}, "
                f"got {actual!r}"
            )
    for name in REQUIRED_SHA256_ENVIRONMENT:
        value = environment.get(name)
        if value is None or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise LaunchContractError(f"missing or invalid sealed SHA-256 {name}")

    seed = environment.get("WM4VLA_SEED")
    if seed is None or re.fullmatch(r"(?:0|[1-9][0-9]*)", seed) is None:
        raise LaunchContractError(
            f"WM4VLA_SEED must be a non-negative integer, got {seed!r}"
        )
    if environment.get("PYTHONHASHSEED") != seed:
        raise LaunchContractError(
            "PYTHONHASHSEED must equal the sealed WM4VLA_SEED"
        )
    training_commit = environment.get("WM4VLA_TRAINING_CODE_GIT_COMMIT")
    if training_commit is None or re.fullmatch(
        r"[0-9a-f]{40}", training_commit
    ) is None:
        raise LaunchContractError(
            "WM4VLA_TRAINING_CODE_GIT_COMMIT must be a full Git commit"
        )

    devices = [
        component.strip()
        for component in environment.get("CUDA_VISIBLE_DEVICES", "").split(",")
    ]
    if devices != [str(index) for index in range(8)]:
        raise LaunchContractError(
            "CUDA_VISIBLE_DEVICES must be exactly 0,1,2,3,4,5,6,7"
        )
    if environment.get("WM4VLA_ACTOR_PLACEMENT") != "0-7":
        raise LaunchContractError("WM4VLA_ACTOR_PLACEMENT must be exactly 0-7")

    if list(arguments) != ["+runner.resume_dir=null"]:
        raise LaunchContractError(
            "The sealed eight-GPU launch permits only "
            "'+runner.resume_dir=null'; scientific values live in the committed "
            "configuration and are validated after Hydra resolution."
        )


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        validate_launch(arguments, os.environ)
    except LaunchContractError as exc:
        print(f"eight-GPU WM4VLA launch contract error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
