# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fail-closed provenance checks for canonical MetaWorld WM4VLA SFT."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.models.embodiment.openpi.wm4vla_image_dataset import (
    _resolve_manifest_paths,
    load_wm4vla_manifest,
)
from rlinf.utils.wm4vla_artifact_hash import (
    sha256_artifact,
    validate_sha256_artifact,
)
from rlinf.utils.wm4vla_runtime_contract import (
    validate_wm4vla_seed_contract,
    validate_wm4vla_worker_topology,
)

__all__ = [
    "configure_wm4vla_precision_runtime",
    "sha256_artifact",
    "validate_wm4vla_seed_contract",
    "validate_wm4vla_sft_launch",
    "validate_wm4vla_worker_topology",
]


def configure_wm4vla_precision_runtime(cfg: DictConfig) -> None:
    """Apply the fail-closed WM4VLA precision/numerics contract."""

    wm_cfg = OmegaConf.select(cfg, "actor.model.wm4vla_train")
    if (
        wm_cfg is None
        or not wm_cfg.get("enabled", False)
        or not wm_cfg.get("canonical_mode", False)
    ):
        return
    precision_cfg = wm_cfg.get("precision_contract")
    if precision_cfg is None:
        raise ValueError("Canonical WM4VLA SFT requires precision_contract.")
    if precision_cfg.get("cuda_matmul_tf32") is not False:
        raise ValueError("Canonical WM4VLA SFT requires cuda_matmul_tf32=false.")
    if precision_cfg.get("cudnn_tf32") is not False:
        raise ValueError("Canonical WM4VLA SFT requires cudnn_tf32=false.")
    numerics_cfg = wm_cfg.get("numerics_contract")
    expected_numerics = {
        "deterministic_algorithms": True,
        "deterministic_algorithms_warn_only": False,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "cublas_workspace_config": ":4096:8",
    }
    actual_numerics = (
        OmegaConf.to_container(numerics_cfg, resolve=True)
        if numerics_cfg is not None
        else None
    )
    if actual_numerics != expected_numerics:
        raise ValueError(
            "Canonical WM4VLA SFT numerics contract changed: "
            f"actual={actual_numerics}, expected={expected_numerics}."
        )
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError(
            "Canonical WM4VLA SFT requires "
            "CUBLAS_WORKSPACE_CONFIG=:4096:8 before Python starts."
        )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)


def validate_wm4vla_sft_launch(cfg: DictConfig) -> None:
    """Validate the canonical WM4VLA SFT contract before Ray workers launch."""

    wm_cfg = OmegaConf.select(cfg, "actor.model.wm4vla_train")
    if wm_cfg is None or not wm_cfg.get("enabled", False):
        return

    raw = OmegaConf.to_container(wm_cfg, resolve=True)
    if not isinstance(raw, dict) or not raw.get("canonical_mode", False):
        return

    from rlinf.runners.sft_checkpoint_policy import WM4VLASFTCheckpointPolicy

    policy = WM4VLASFTCheckpointPolicy.from_config(cfg, required=True)
    if policy is None:  # pragma: no cover - required=True fails first
        raise RuntimeError("WM4VLA checkpoint policy was not initialized.")
    if raw.get("experiment_status") != policy.experiment_status:
        raise ValueError(
            "WM4VLA data/training experiment_status does not match the "
            "checkpoint policy."
        )
    validate_wm4vla_seed_contract(cfg)
    _validate_optimizer_contract(cfg, raw, policy.optimizer_steps)
    _validate_precision_contract(cfg, raw)
    _validate_data_contract(cfg, raw)

    offline_commit = str(
        (raw.get("expected_provenance") or {}).get("code_git_commit", "")
    ).lower()
    expected_commit = str(
        raw.get("training_code_git_commit", offline_commit)
    ).lower()
    repository_root = Path(__file__).resolve().parents[5]
    actual_commit = _git_output(repository_root, "rev-parse", "HEAD").lower()
    if actual_commit != expected_commit:
        raise ValueError(
            "Training code commit does not match the sealed launch contract: "
            f"actual={actual_commit}, expected={expected_commit}."
        )
    if bool(raw.get("require_clean_git", True)):
        dirty = _git_output(
            repository_root,
            "status",
            "--porcelain",
            "--untracked-files=all",
        )
        if dirty:
            raise ValueError(
                "Canonical WM4VLA SFT requires a clean Git worktree. Commit or "
                "remove all tracked/untracked experiment-code changes first."
            )

    wm_image_root = Path(str(raw.get("wm_image_root", ""))).expanduser()
    if not wm_image_root.is_dir():
        raise FileNotFoundError(
            f"Canonical WM4VLA image root does not exist: {wm_image_root}"
        )
    manifest_paths = _resolve_manifest_paths(
        wm_image_root,
        raw.get("manifest_path"),
    )
    if manifest_paths is None:
        raise ValueError("Canonical WM4VLA SFT requires manifest_path.")
    _validate_manifest_index(
        wm_image_root,
        manifest_paths,
        raw.get("manifest_index_path"),
        raw.get("manifest_index_sha256"),
    )
    manifest = load_wm4vla_manifest(
        manifest_paths,
        wm_image_root,
        canonical=True,
        expected_provenance=raw.get("expected_provenance"),
        validate_images=bool(raw.get("preflight_validate_images", False)),
    )

    expected_generation = raw.get("expected_generation")
    if not isinstance(expected_generation, Mapping):
        raise ValueError("Canonical WM4VLA SFT requires expected_generation settings.")
    delay_protocol = (
        int(expected_generation.get("delay_min", -1)),
        int(expected_generation.get("delay_max", -1)),
    )
    if delay_protocol not in {(1, 6), (5, 8), (8, 8)}:
        raise ValueError(
            "Canonical WM4VLA delay protocol must be DreamDojo 1..6, "
            "robustness 5..8, or AAAI alignment 8..8; "
            f"got {delay_protocol}."
        )
    for key, expected in expected_generation.items():
        actual = (manifest.generation or {}).get(key)
        if actual != expected:
            raise ValueError(
                f"Canonical manifest generation mismatch for {key}: "
                f"manifest={actual!r}, expected={expected!r}."
            )

    dataset_path = Path(str(raw.get("dataset_path", ""))).expanduser()
    validate_sha256_artifact(
        dataset_path,
        str((raw.get("expected_provenance") or {}).get("dataset_snapshot_sha256", "")),
        label="dataset_snapshot_sha256",
    )
    model_path = Path(str(cfg.actor.model.model_path)).expanduser()
    validate_sha256_artifact(
        model_path,
        str(raw.get("base_policy_checkpoint_sha256", "")),
        label="base_policy_checkpoint_sha256",
    )

    logging.info(
        "Canonical WM4VLA SFT preflight passed: optimizer_steps=%s, "
        "global_batch=%s, manifest_records=%s, manifest_shards=%s, commit=%s",
        cfg.runner.optimizer_steps,
        cfg.actor.global_batch_size,
        len(manifest.records),
        (manifest.generation or {}).get("num_shards"),
        actual_commit,
    )


def _validate_optimizer_contract(
    cfg: DictConfig, wm_cfg: Mapping[str, Any], expected_optimizer_steps: int
) -> None:
    optimizer_steps = int(cfg.runner.get("optimizer_steps", -1))
    scheduler_steps = int(cfg.actor.optim.get("total_training_steps", -1))
    if (
        optimizer_steps != expected_optimizer_steps
        or scheduler_steps != optimizer_steps
    ):
        raise ValueError(
            "WM4VLA optimizer/scheduler horizon differs from the selected sealed "
            f"contract; expected={expected_optimizer_steps}, runner={optimizer_steps}, "
            f"scheduler={scheduler_steps}."
        )

    expected_optim = {
        "lr": 2.5e-5,
        "value_lr": 1.55e-4,
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "adam_eps": 1.0e-8,
        "weight_decay": 1.0e-10,
        "clip_grad": 1.0,
        "lr_warmup_steps": (
            500
            if wm_cfg.get("experiment_status") == "sample_equivalent_8gpu"
            else 1000
        ),
        "total_training_steps": expected_optimizer_steps,
        "lr_scheduler": "cosine",
        "num_cycles": 0.5,
        "min_lr": 2.5e-6,
    }
    actual_optim = {key: cfg.actor.optim.get(key) for key in expected_optim}
    if actual_optim != expected_optim:
        raise ValueError(
            "WM4VLA AdamW/cosine scheduler contract changed: "
            f"actual={actual_optim}, expected={expected_optim}."
        )

    experiment_status = wm_cfg.get("experiment_status")
    micro_batch = int(cfg.actor.micro_batch_size)
    global_batch = int(cfg.actor.global_batch_size)
    world_size = int(wm_cfg.get("expected_world_size", -1))
    accumulation = int(wm_cfg.get("expected_gradient_accumulation", -1))
    expected_batch_contract = (
        (8, 64, 8, 1)
        if experiment_status == "sample_equivalent_8gpu"
        else (8, 32, 4, 1)
    )
    if (
        micro_batch,
        global_batch,
        world_size,
        accumulation,
    ) != expected_batch_contract:
        raise ValueError(
            "WM4VLA SFT batch/topology contract changed; expected "
            f"{expected_batch_contract}, got "
            f"{micro_batch}, {global_batch}, {world_size}, {accumulation}."
        )
    if global_batch != micro_batch * world_size * accumulation:
        raise ValueError("Canonical WM4VLA global-batch equation is inconsistent.")
    if experiment_status == "sample_equivalent_8gpu":
        expected_equivalence = {
            "reference_world_size": 4,
            "reference_per_device_batch": 8,
            "reference_optimizer_steps": 30_000,
            "reference_sample_presentations": 960_000,
            "world_size": 8,
            "per_device_batch": 8,
            "optimizer_steps": 15_000,
            "sample_presentations": 960_000,
        }
        actual_equivalence = wm_cfg.get("sample_equivalence_contract")
        if actual_equivalence != expected_equivalence:
            raise ValueError(
                "Eight-GPU sample-equivalence declaration changed: "
                f"actual={actual_equivalence}, expected={expected_equivalence}."
            )
        if optimizer_steps * global_batch != 960_000:
            raise ValueError(
                "Eight-GPU run no longer presents the paper-equivalent "
                "960,000 training samples."
            )
    if str(cfg.actor.training_backend) != "fsdp":
        raise ValueError("Canonical WM4VLA SFT requires the FSDP trainer.")
    if str(cfg.actor.fsdp_config.sharding_strategy) != "full_shard":
        raise ValueError("Canonical WM4VLA SFT requires FSDP full_shard.")


def _validate_precision_contract(cfg: DictConfig, wm_cfg: Mapping[str, Any]) -> None:
    precision = wm_cfg.get("precision_contract")
    if not isinstance(precision, Mapping):
        raise ValueError("Canonical WM4VLA SFT requires precision_contract.")
    checkpoint_file = precision.get("checkpoint_file")
    is_full_weights_checkpoint = (
        checkpoint_file == "actor/model_state_dict/full_weights.pt"
    )
    expected_flags = {
        "source": (
            "pinned_metaworld_sft_pi05_step30000_native_parameter_dtypes"
            if is_full_weights_checkpoint
            else "pinned_pi05_base_native_parameter_dtypes"
        ),
        "checkpoint_file": (
            "actor/model_state_dict/full_weights.pt"
            if is_full_weights_checkpoint
            else "model.safetensors"
        ),
        "tensor_count": 813 if is_full_weights_checkpoint else 812,
        "model_precision": None,
        "amp_autocast_enabled": False,
        "grad_scaler_enabled": False,
        "cuda_matmul_tf32": False,
        "cudnn_tf32": False,
    }
    for key, expected in expected_flags.items():
        if precision.get(key) != expected:
            raise ValueError(
                f"Canonical WM4VLA precision mismatch for {key}: "
                f"{precision.get(key)!r} != {expected!r}."
            )
    if cfg.actor.model.get("precision") is not None:
        raise ValueError("Canonical Pi0.5 must preserve native checkpoint dtypes.")
    mixed_precision = OmegaConf.to_container(
        cfg.actor.fsdp_config.mixed_precision, resolve=True
    )
    expected_mixed = {"param_dtype": None, "reduce_dtype": None, "buffer_dtype": None}
    if (
        mixed_precision != expected_mixed
        or precision.get("fsdp_mixed_precision") != expected_mixed
    ):
        raise ValueError("Canonical Pi0.5 forbids FSDP mixed-precision casting.")
    if bool(cfg.actor.fsdp_config.amp_autocast.enabled) or bool(
        precision.get("amp_autocast_enabled")
    ):
        raise ValueError("Canonical Pi0.5 disables AMP autocast.")
    if bool(cfg.actor.fsdp_config.grad_scaler.enabled) or bool(
        precision.get("grad_scaler_enabled")
    ):
        raise ValueError("Canonical Pi0.5 disables GradScaler.")
    if torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Canonical Pi0.5 requires CUDA matmul TF32 disabled.")
    if torch.backends.cudnn.allow_tf32:
        raise ValueError("Canonical Pi0.5 requires cuDNN TF32 disabled.")
    expected_numerics = {
        "deterministic_algorithms": True,
        "deterministic_algorithms_warn_only": False,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "cublas_workspace_config": ":4096:8",
    }
    if wm_cfg.get("numerics_contract") != expected_numerics:
        raise ValueError("Canonical Pi0.5 numerics contract declaration changed.")
    if torch.backends.cudnn.benchmark:
        raise ValueError("Canonical Pi0.5 requires cuDNN benchmark disabled.")
    if not torch.backends.cudnn.deterministic:
        raise ValueError("Canonical Pi0.5 requires cuDNN deterministic enabled.")
    if not torch.are_deterministic_algorithms_enabled():
        raise ValueError("Canonical Pi0.5 requires deterministic algorithms enabled.")
    if torch.is_deterministic_algorithms_warn_only_enabled():
        raise ValueError(
            "Canonical Pi0.5 deterministic algorithms must fail, not warn."
        )
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Canonical Pi0.5 CUBLAS workspace contract changed.")

    model_root = Path(str(cfg.actor.model.model_path)).expanduser().resolve()
    checkpoint_path = model_root / str(precision["checkpoint_file"])
    if checkpoint_path.is_symlink() or not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Pinned Pi0.5 safetensors file is missing: {checkpoint_path}"
        )
    expected_inventory = (
        {
            "BF16": {"tensors": 691, "elements": 4_023_684_208},
            "F32": {"tensors": 122, "elements": 119_720_608},
        }
        if is_full_weights_checkpoint
        else {
            "BF16": {"tensors": 690, "elements": 3_497_036_912},
            "F32": {"tensors": 122, "elements": 119_720_608},
        }
    )
    if precision.get("dtype_inventory") != expected_inventory:
        raise ValueError("Canonical Pi0.5 dtype inventory declaration changed.")
    if is_full_weights_checkpoint:
        expected_weights_sha256 = (
            "d6c2e90d2ec5aaba0675935e8597778442c183e578a444f0eb7bc7e7262e4a42"
        )
        if precision.get("checkpoint_sha256") != expected_weights_sha256:
            raise ValueError("Pinned MetaWorld-SFT Pi0.5 weight SHA changed.")
        validate_sha256_artifact(
            checkpoint_path,
            expected_weights_sha256,
            label="base_policy_weights_sha256",
        )
        _validate_pytorch_checkpoint_provenance(
            model_root,
            checkpoint_path,
            expected_inventory,
            int(precision["tensor_count"]),
        )
    else:
        tensor_count, actual_inventory = _safetensors_dtype_inventory(
            checkpoint_path
        )
        if tensor_count != int(precision["tensor_count"]):
            raise ValueError(
                f"Pi0.5 tensor count mismatch: {tensor_count} != "
                f"{precision['tensor_count']}."
            )
        if actual_inventory != expected_inventory:
            raise ValueError(
                "Pi0.5 native checkpoint dtype inventory mismatch: "
                f"actual={actual_inventory}, expected={expected_inventory}."
            )


def _validate_pytorch_checkpoint_provenance(
    model_root: Path,
    checkpoint_path: Path,
    expected_inventory: Mapping[str, Mapping[str, int]],
    expected_tensor_count: int,
) -> None:
    """Validate the sealed metadata accompanying the exact PyTorch weights."""

    provenance_path = model_root / "source-provenance.json"
    if provenance_path.is_symlink() or not provenance_path.is_file():
        raise FileNotFoundError(
            f"Pinned MetaWorld-SFT source provenance is missing: {provenance_path}"
        )
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid MetaWorld-SFT source provenance JSON: {provenance_path}"
        ) from exc
    weights = provenance.get("weights")
    state_dict = weights.get("state_dict") if isinstance(weights, Mapping) else None
    expected_numel = sum(
        int(entry["elements"]) for entry in expected_inventory.values()
    )
    expected = {
        "relative_path": checkpoint_path.relative_to(model_root).as_posix(),
        "size_bytes": checkpoint_path.stat().st_size,
        "sha256": (
            "d6c2e90d2ec5aaba0675935e8597778442c183e578a444f0eb7bc7e7262e4a42"
        ),
        "tensor_count": expected_tensor_count,
        "parameter_numel": expected_numel,
        "float32_tensor_count": int(expected_inventory["F32"]["tensors"]),
        "bfloat16_tensor_count": int(expected_inventory["BF16"]["tensors"]),
    }
    actual = {
        "relative_path": weights.get("relative_path")
        if isinstance(weights, Mapping)
        else None,
        "size_bytes": weights.get("size_bytes")
        if isinstance(weights, Mapping)
        else None,
        "sha256": weights.get("sha256") if isinstance(weights, Mapping) else None,
        "tensor_count": state_dict.get("tensor_count")
        if isinstance(state_dict, Mapping)
        else None,
        "parameter_numel": state_dict.get("parameter_numel")
        if isinstance(state_dict, Mapping)
        else None,
        "float32_tensor_count": state_dict.get("float32_tensor_count")
        if isinstance(state_dict, Mapping)
        else None,
        "bfloat16_tensor_count": state_dict.get("bfloat16_tensor_count")
        if isinstance(state_dict, Mapping)
        else None,
    }
    if actual != expected:
        raise ValueError(
            "Pinned MetaWorld-SFT Pi0.5 source provenance changed: "
            f"actual={actual}, expected={expected}."
        )


def _safetensors_dtype_inventory(path: Path) -> tuple[int, dict[str, dict[str, int]]]:
    """Read dtype/shape inventory directly from a safetensors header."""

    with path.open("rb") as file:
        header_size_raw = file.read(8)
        if len(header_size_raw) != 8:
            raise ValueError(f"Invalid safetensors header: {path}")
        header_size = int.from_bytes(header_size_raw, byteorder="little")
        if header_size <= 0 or header_size > 64 * 1024 * 1024:
            raise ValueError(f"Unsafe safetensors header size {header_size} in {path}.")
        header_raw = file.read(header_size)
    if len(header_raw) != header_size:
        raise ValueError(f"Truncated safetensors header: {path}")
    try:
        header = json.loads(header_raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid safetensors header JSON: {path}") from exc
    inventory: dict[str, dict[str, int]] = {}
    tensor_count = 0
    for name, metadata in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(metadata, Mapping):
            raise ValueError(f"Invalid tensor metadata for {name!r} in {path}")
        dtype = metadata.get("dtype")
        shape = metadata.get("shape")
        if not isinstance(dtype, str) or not isinstance(shape, list):
            raise ValueError(f"Invalid tensor dtype/shape for {name!r} in {path}")
        elements = 1
        for dimension in shape:
            if not isinstance(dimension, int) or dimension < 0:
                raise ValueError(f"Invalid tensor shape for {name!r} in {path}")
            elements *= dimension
        entry = inventory.setdefault(dtype, {"tensors": 0, "elements": 0})
        entry["tensors"] += 1
        entry["elements"] += elements
        tensor_count += 1
    return tensor_count, inventory


def _validate_data_contract(cfg: DictConfig, wm_cfg: Mapping[str, Any]) -> None:
    if str(cfg.actor.model.openpi.config_name) != "pi05_metaworld":
        raise ValueError("Canonical WM4VLA SFT requires OpenPI pi05_metaworld.")
    if bool(wm_cfg.get("fallback_to_real_for_missing", False)):
        raise ValueError("Canonical WM4VLA SFT forbids missing-image fallback.")
    expected_generation = wm_cfg.get("expected_generation")
    if not isinstance(expected_generation, Mapping):
        raise ValueError("Canonical WM4VLA SFT requires expected_generation settings.")
    delay_max = int(expected_generation.get("delay_max", -1))
    expected_history_frames = int(expected_generation.get("history_frames", -1))
    history_frames = int(wm_cfg.get("history_frames", -1))
    if (
        history_frames not in {6, 8}
        or history_frames != expected_history_frames
        or history_frames != delay_max
    ):
        raise ValueError(
            "Canonical WM4VLA SFT history_frames must equal the sealed maximum "
            "delay (6 for DreamDojo or 8 for the legacy protocol); "
            f"history_frames={history_frames}, expected_generation="
            f"{expected_history_frames}, delay_max={delay_max}."
        )
    if not bool(wm_cfg.get("allow_real_history_frames", False)):
        raise ValueError(
            "Canonical WM4VLA SFT must explicitly allow the insufficient-history "
            "real frames."
        )
    if not bool(wm_cfg.get("strict_data_resume", False)):
        raise ValueError("Canonical WM4VLA SFT requires strict_data_resume=true.")
    if int(wm_cfg.get("openpi_num_workers", -1)) != 0:
        raise ValueError(
            "Canonical WM4VLA exact resume currently requires openpi_num_workers=0."
        )

    dataset_path = Path(str(wm_cfg.get("dataset_path", ""))).expanduser()
    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Canonical MetaWorld dataset snapshot does not exist: {dataset_path}"
        )

    data_root = Path(str(cfg.data.train_data_paths)).expanduser()
    if not data_root.is_dir():
        raise FileNotFoundError(
            f"Canonical OpenPI data/cache root does not exist: {data_root}"
        )


def _validate_manifest_index(
    wm_image_root: Path,
    manifest_paths: list[Path],
    index_path_raw: Any,
    index_sha256_raw: Any,
) -> None:
    """Bind the consumed shard files to the root-registered immutable index."""

    if not index_path_raw or not index_sha256_raw:
        raise ValueError(
            "Canonical WM4VLA SFT requires manifest_index_path and "
            "manifest_index_sha256."
        )
    index_path = Path(str(index_path_raw)).expanduser()
    if not index_path.is_absolute():
        index_path = wm_image_root / index_path
    if index_path.is_symlink() or not index_path.is_file():
        raise FileNotFoundError(
            f"Canonical offline manifest index is not a regular file: {index_path}"
        )
    root = wm_image_root.resolve()
    resolved_index = index_path.resolve()
    if root not in resolved_index.parents:
        raise ValueError(
            f"Canonical offline manifest index escapes wm_image_root: {resolved_index}"
        )
    validate_sha256_artifact(
        resolved_index,
        str(index_sha256_raw),
        label="offline_manifest_index_sha256",
    )
    try:
        index = json.loads(resolved_index.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid offline manifest index JSON: {resolved_index}"
        ) from exc
    if not isinstance(index, dict) or index.get("schema_version") != 1:
        raise ValueError("Unsupported offline manifest index schema")
    if index.get("contract") != "wm4vla-offline-manifest-index-v1":
        raise ValueError("Unsupported offline manifest index contract")
    shards = index.get("shards")
    num_shards = index.get("num_shards")
    if (
        not isinstance(num_shards, int)
        or num_shards <= 0
        or not isinstance(shards, list)
        or len(shards) != num_shards
    ):
        raise ValueError("Offline manifest index shard count is inconsistent")

    expected_paths: list[Path] = []
    seen_indices: set[int] = set()
    for shard in shards:
        if not isinstance(shard, dict):
            raise ValueError("Offline manifest index shard must be an object")
        shard_index = shard.get("shard_index")
        relative = shard.get("manifest")
        expected_sha256 = shard.get("manifest_sha256")
        if not isinstance(shard_index, int) or shard_index in seen_indices:
            raise ValueError("Offline manifest index has duplicate/invalid shard_index")
        if (
            not isinstance(relative, str)
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            raise ValueError("Offline manifest index has an unsafe manifest path")
        path = resolved_index.parent / relative
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(
                f"Indexed offline manifest is not a regular file: {path}"
            )
        validate_sha256_artifact(
            path,
            str(expected_sha256),
            label=f"offline_manifest_shard_{shard_index}_sha256",
        )
        expected_paths.append(path.resolve())
        seen_indices.add(shard_index)
    if seen_indices != set(range(num_shards)):
        raise ValueError("Offline manifest index shard indices are incomplete")
    consumed_paths = sorted(path.resolve() for path in manifest_paths)
    if consumed_paths != sorted(expected_paths):
        raise ValueError(
            "Consumed offline manifests do not exactly match the registered index"
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_output(repository_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository_root), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()
