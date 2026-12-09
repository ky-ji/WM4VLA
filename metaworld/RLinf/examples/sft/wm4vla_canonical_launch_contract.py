#!/usr/bin/env python3
"""Validate the closed Hydra override vector for formal WM4VLA SFT.

The formal root orchestrator is the only producer of this vector.  Keeping an
exact key set here prevents the otherwise generic ``run_vla_sft.sh`` wrapper
from becoming an untracked scientific-configuration escape hatch.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path


class LaunchContractError(ValueError):
    """Raised when a canonical launch is not the sealed formal vector."""


REQUIRED_OVERRIDE_KEYS = frozenset(
    {
        "runner.resume_dir",
        "runner.optimizer_steps",
        "runner.save_interval",
        "runner.checkpoint_policy.schema_version",
        "runner.checkpoint_policy.contract",
        "runner.checkpoint_policy.experiment_status",
        "runner.checkpoint_policy.paper_registry_eligible",
        "runner.checkpoint_policy.keep_last_resume",
        "runner.checkpoint_policy.full_weights_steps",
        "runner.checkpoint_policy.paper_eval_step",
        "runner.checkpoint_policy.atomic_directory_commit",
        "runner.checkpoint_policy.fsync_before_commit",
        "actor.micro_batch_size",
        "actor.global_batch_size",
        "actor.seed",
        "actor.optim.lr",
        "actor.optim.weight_decay",
        "actor.optim.adam_beta1",
        "actor.optim.adam_beta2",
        "actor.optim.adam_eps",
        "actor.optim.clip_grad",
        "actor.optim.lr_warmup_steps",
        "actor.optim.total_training_steps",
        "actor.optim.lr_scheduler",
        "actor.optim.min_lr",
        "actor.fsdp_config.sharding_strategy",
        "actor.fsdp_config.use_orig_params",
        "actor.model.precision",
        "actor.fsdp_config.mixed_precision.param_dtype",
        "actor.fsdp_config.mixed_precision.reduce_dtype",
        "actor.fsdp_config.mixed_precision.buffer_dtype",
        "actor.fsdp_config.amp_autocast.enabled",
        "actor.fsdp_config.grad_scaler.enabled",
        "actor.model.wm4vla_train.openpi_num_workers",
        "actor.model.wm4vla_train.strict_data_resume",
        "actor.model.wm4vla_train.expected_world_size",
        "actor.model.wm4vla_train.expected_gradient_accumulation",
        "actor.model.wm4vla_train.precision_contract.model_precision",
        "actor.model.wm4vla_train.precision_contract.source",
        "actor.model.wm4vla_train.precision_contract.checkpoint_file",
        "actor.model.wm4vla_train.precision_contract.tensor_count",
        "actor.model.wm4vla_train.precision_contract.dtype_inventory.BF16.tensors",
        "actor.model.wm4vla_train.precision_contract.dtype_inventory.BF16.elements",
        "actor.model.wm4vla_train.precision_contract.dtype_inventory.F32.tensors",
        "actor.model.wm4vla_train.precision_contract.dtype_inventory.F32.elements",
        "actor.model.wm4vla_train.precision_contract.fsdp_mixed_precision.param_dtype",
        "actor.model.wm4vla_train.precision_contract.fsdp_mixed_precision.reduce_dtype",
        "actor.model.wm4vla_train.precision_contract.fsdp_mixed_precision.buffer_dtype",
        "actor.model.wm4vla_train.precision_contract.amp_autocast_enabled",
        "actor.model.wm4vla_train.precision_contract.grad_scaler_enabled",
        "actor.model.wm4vla_train.precision_contract.cuda_matmul_tf32",
        "actor.model.wm4vla_train.precision_contract.cudnn_tf32",
        "actor.model.wm4vla_train.numerics_contract.deterministic_algorithms",
        "actor.model.wm4vla_train.numerics_contract.deterministic_algorithms_warn_only",
        "actor.model.wm4vla_train.numerics_contract.cudnn_benchmark",
        "actor.model.wm4vla_train.numerics_contract.cudnn_deterministic",
        "actor.model.wm4vla_train.numerics_contract.cublas_workspace_config",
    }
)

CANONICAL_ENVIRONMENT = {
    "WM4VLA_TRAINER": "rlinf-sft-fsdp-ray",
    "WM4VLA_OPTIMIZER_STEPS": "30000",
    "WM4VLA_WORLD_SIZE": "4",
    "WM4VLA_PER_DEVICE_BATCH": "8",
    "WM4VLA_GRADIENT_ACCUMULATION": "1",
    "WM4VLA_GLOBAL_BATCH": "32",
    "WM4VLA_DATA_LOADER_WORKERS": "0",
    "WM4VLA_CHECKPOINT_INTERVAL": "500",
    "NVIDIA_TF32_OVERRIDE": "0",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}

MIRRORED_OVERRIDE_ENVIRONMENT = {
    "runner.optimizer_steps": "WM4VLA_OPTIMIZER_STEPS",
    "runner.save_interval": "WM4VLA_CHECKPOINT_INTERVAL",
    "actor.micro_batch_size": "WM4VLA_PER_DEVICE_BATCH",
    "actor.global_batch_size": "WM4VLA_GLOBAL_BATCH",
    "actor.seed": "WM4VLA_SEED",
    "actor.optim.total_training_steps": "WM4VLA_OPTIMIZER_STEPS",
    "actor.model.wm4vla_train.openpi_num_workers": "WM4VLA_DATA_LOADER_WORKERS",
    "actor.model.wm4vla_train.expected_world_size": "WM4VLA_WORLD_SIZE",
    "actor.model.wm4vla_train.expected_gradient_accumulation": (
        "WM4VLA_GRADIENT_ACCUMULATION"
    ),
}

FIXED_OVERRIDE_VALUES = {
    "runner.optimizer_steps": "30000",
    "runner.save_interval": "500",
    "runner.checkpoint_policy.schema_version": "1",
    "runner.checkpoint_policy.contract": "wm4vla-pi05-sft-tiered-v1",
    "runner.checkpoint_policy.experiment_status": "paper",
    "runner.checkpoint_policy.paper_registry_eligible": "true",
    "runner.checkpoint_policy.keep_last_resume": "2",
    "runner.checkpoint_policy.full_weights_steps": "[30000]",
    "runner.checkpoint_policy.paper_eval_step": "30000",
    "runner.checkpoint_policy.atomic_directory_commit": "true",
    "runner.checkpoint_policy.fsync_before_commit": "true",
    "actor.micro_batch_size": "8",
    "actor.global_batch_size": "32",
    "actor.optim.lr": "2.5e-05",
    "actor.optim.weight_decay": "1e-10",
    "actor.optim.adam_beta1": "0.9",
    "actor.optim.adam_beta2": "0.95",
    "actor.optim.adam_eps": "1e-08",
    "actor.optim.clip_grad": "1.0",
    "actor.optim.lr_warmup_steps": "1000",
    "actor.optim.total_training_steps": "30000",
    "actor.optim.lr_scheduler": "cosine",
    "actor.optim.min_lr": "2.5e-06",
    "actor.fsdp_config.sharding_strategy": "full_shard",
    "actor.fsdp_config.use_orig_params": "false",
    "actor.model.precision": "null",
    "actor.fsdp_config.mixed_precision.param_dtype": "null",
    "actor.fsdp_config.mixed_precision.reduce_dtype": "null",
    "actor.fsdp_config.mixed_precision.buffer_dtype": "null",
    "actor.fsdp_config.amp_autocast.enabled": "false",
    "actor.fsdp_config.grad_scaler.enabled": "false",
    "actor.model.wm4vla_train.openpi_num_workers": "0",
    "actor.model.wm4vla_train.strict_data_resume": "true",
    "actor.model.wm4vla_train.expected_world_size": "4",
    "actor.model.wm4vla_train.expected_gradient_accumulation": "1",
    "actor.model.wm4vla_train.precision_contract.model_precision": "null",
    "actor.model.wm4vla_train.precision_contract.source": (
        "pinned_pi05_base_native_parameter_dtypes"
    ),
    "actor.model.wm4vla_train.precision_contract.checkpoint_file": (
        "model.safetensors"
    ),
    "actor.model.wm4vla_train.precision_contract.tensor_count": "812",
    "actor.model.wm4vla_train.precision_contract.dtype_inventory.BF16.tensors": (
        "690"
    ),
    "actor.model.wm4vla_train.precision_contract.dtype_inventory.BF16.elements": (
        "3497036912"
    ),
    "actor.model.wm4vla_train.precision_contract.dtype_inventory.F32.tensors": (
        "122"
    ),
    "actor.model.wm4vla_train.precision_contract.dtype_inventory.F32.elements": (
        "119720608"
    ),
    "actor.model.wm4vla_train.precision_contract.fsdp_mixed_precision.param_dtype": (
        "null"
    ),
    "actor.model.wm4vla_train.precision_contract.fsdp_mixed_precision.reduce_dtype": (
        "null"
    ),
    "actor.model.wm4vla_train.precision_contract.fsdp_mixed_precision.buffer_dtype": (
        "null"
    ),
    "actor.model.wm4vla_train.precision_contract.amp_autocast_enabled": "false",
    "actor.model.wm4vla_train.precision_contract.grad_scaler_enabled": "false",
    "actor.model.wm4vla_train.precision_contract.cuda_matmul_tf32": "false",
    "actor.model.wm4vla_train.precision_contract.cudnn_tf32": "false",
    "actor.model.wm4vla_train.numerics_contract.deterministic_algorithms": "true",
    "actor.model.wm4vla_train.numerics_contract.deterministic_algorithms_warn_only": (
        "false"
    ),
    "actor.model.wm4vla_train.numerics_contract.cudnn_benchmark": "false",
    "actor.model.wm4vla_train.numerics_contract.cudnn_deterministic": "true",
    "actor.model.wm4vla_train.numerics_contract.cublas_workspace_config": ":4096:8",
}

_DYNAMIC_OVERRIDE_KEYS = {"runner.resume_dir", "actor.seed"}
if set(FIXED_OVERRIDE_VALUES) | _DYNAMIC_OVERRIDE_KEYS != REQUIRED_OVERRIDE_KEYS:
    raise RuntimeError(
        "canonical fixed/dynamic override partition does not cover the exact key set"
    )


def _parse_override(argument: str) -> tuple[str, str]:
    if "=" not in argument:
        raise LaunchContractError(
            f"canonical Hydra override must be KEY=VALUE, got {argument!r}"
        )
    raw_key, value = argument.split("=", 1)
    if raw_key.startswith("+"):
        if raw_key != "+runner.resume_dir":
            raise LaunchContractError(
                f"canonical Hydra add override is forbidden: {raw_key!r}"
            )
        key = raw_key[1:]
    else:
        key = raw_key
    if key not in REQUIRED_OVERRIDE_KEYS:
        raise LaunchContractError(f"unapproved canonical Hydra override: {key!r}")
    return key, value


def validate_overrides(
    arguments: Sequence[str], environment: Mapping[str, str]
) -> dict[str, str]:
    """Return the normalized override map or fail closed."""

    for name, expected in CANONICAL_ENVIRONMENT.items():
        actual = environment.get(name)
        if actual != expected:
            raise LaunchContractError(
                f"canonical environment requires {name}={expected!r}, got {actual!r}"
            )

    seed = environment.get("WM4VLA_SEED")
    if seed is None or re.fullmatch(r"(?:0|[1-9][0-9]*)", seed) is None:
        raise LaunchContractError(
            f"WM4VLA_SEED must be an explicit non-negative integer, got {seed!r}"
        )
    if environment.get("PYTHONHASHSEED") != seed:
        raise LaunchContractError(
            "PYTHONHASHSEED must already equal the sealed WM4VLA_SEED; "
            "the canonical wrapper will not rewrite it"
        )

    visible_devices = [
        component.strip()
        for component in environment.get("CUDA_VISIBLE_DEVICES", "").split(",")
    ]
    if (
        len(visible_devices) != 4
        or len(set(visible_devices)) != 4
        or any(re.fullmatch(r"[0-9]+", component) is None for component in visible_devices)
    ):
        raise LaunchContractError(
            "canonical CUDA_VISIBLE_DEVICES must contain four distinct numeric indices"
        )

    parsed: dict[str, str] = {}
    for argument in arguments:
        key, value = _parse_override(argument)
        if key in parsed:
            raise LaunchContractError(f"duplicate canonical Hydra override: {key!r}")
        parsed[key] = value

    missing = sorted(REQUIRED_OVERRIDE_KEYS - parsed.keys())
    if missing:
        raise LaunchContractError(
            f"canonical Hydra override vector is incomplete; missing={missing}"
        )

    for key, environment_name in MIRRORED_OVERRIDE_ENVIRONMENT.items():
        expected = environment.get(environment_name)
        if parsed[key] != expected:
            raise LaunchContractError(
                f"{key}={parsed[key]!r} does not match sealed "
                f"{environment_name}={expected!r}"
            )

    for key, expected in FIXED_OVERRIDE_VALUES.items():
        if parsed[key] != expected:
            raise LaunchContractError(
                f"canonical scientific override {key} must be {expected!r}, "
                f"got {parsed[key]!r}"
            )

    resume_dir = parsed["runner.resume_dir"]
    if resume_dir != "null":
        resume_path = Path(resume_dir)
        run_dir_raw = environment.get("WM4VLA_RUN_DIR")
        if not resume_path.is_absolute() or not run_dir_raw:
            raise LaunchContractError(
                "non-null runner.resume_dir requires an absolute path and "
                "WM4VLA_RUN_DIR"
            )
        run_dir = Path(run_dir_raw).expanduser().resolve()
        resolved_resume = resume_path.expanduser().resolve()
        try:
            resolved_resume.relative_to(run_dir)
        except ValueError as exc:
            raise LaunchContractError(
                "runner.resume_dir must remain inside the sealed WM4VLA_RUN_DIR"
            ) from exc
        if not resolved_resume.is_dir() or resume_path.expanduser().is_symlink():
            raise LaunchContractError(
                "runner.resume_dir must identify a non-symlink checkpoint directory"
            )
        for name in (
            "WM4VLA_RESUME_INTENT_SHA256",
            "WM4VLA_RESUME_CHECKPOINT_SHA256",
            "WM4VLA_RESUME_MANIFEST_SHA256",
            "WM4VLA_RESUME_CHECKPOINT_TREE_SHA256",
        ):
            value = environment.get(name)
            if value is None or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise LaunchContractError(
                    f"non-null runner.resume_dir requires sealed {name}"
                )
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        validate_overrides(arguments, os.environ)
    except LaunchContractError as exc:
        print(f"canonical WM4VLA launch contract error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
