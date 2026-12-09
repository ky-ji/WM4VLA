"""Audit one DreamDojo WM4VLA full-resume checkpoint without mutating it."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from numbers import Real
from pathlib import Path
from typing import Any

import torch
from torch.distributed.checkpoint import FileSystemReader

from cosmos_predict2._src.imaginaire.utils.rank_local_resume import (
    STATE_FILE_PREFIX,
    RankLocalResumeError,
    rank_state_filename,
    validate_rank_local_manifest,
    validate_rank_local_state,
)


class DreamDojoCheckpointAuditError(RuntimeError):
    """Raised when a milestone checkpoint is incomplete or inconsistent."""


_CHECKPOINT_ROLES = ("model", "optim", "scheduler", "trainer")
_RESUME_POLICY = "phase_local_sampler_reset"
_PHASE_START_STEP = 0
_TOPOLOGY_CONTRACTS = {
    "l20_3_l20_4_l20_5_default": {
        "world_size": 18,
        "nodes": ["L20-3", "L20-4", "L20-5"],
        "gpus_per_node": 6,
        "gpu_assignments": [
            "0,1,2,3,4,5",
            "1,2,3,4,5,6",
            "0,1,2,3,4,5",
        ],
        "fsdp_shard_size": 6,
        "master_host": "L20-3",
        "default_master_addr": "177.177.134.147",
    },
    "l20_1_l20_3_l20_5_3x6": {
        "world_size": 18,
        "nodes": ["L20-1", "L20-3", "L20-5"],
        "gpus_per_node": 6,
        "gpu_assignments": [
            "0,1,2,3,4,5",
            "0,1,2,3,4,5",
            "0,1,2,3,4,5",
        ],
        "fsdp_shard_size": 6,
        "master_host": "L20-1",
        "default_master_addr": None,
    },
}
_EXPECTED_CONDITIONING_SHAPES = {
    "action_position_embedding": (1, 6, 512),
    "action_slot_embedder.fc1.weight": (4096, 5),
    "action_slot_embedder.fc1.bias": (4096,),
    "action_slot_embedder.fc2.weight": (512, 4096),
    "action_slot_embedder.fc2.bias": (512,),
    "action_context_proj.fc1.weight": (4096, 512),
    "action_context_proj.fc1.bias": (4096,),
    "action_context_proj.fc2.weight": (1024, 4096),
    "action_context_proj.fc2.bias": (1024,),
    "action_context_norm.weight": (1024,),
    "action_context_norm.bias": (1024,),
    "action_context_type_embedding": (1, 1, 1024),
    "action_context_pad_token": (1, 1, 1024),
    "delay_embedder_B_D.fc1.weight": (8192, 1),
    "delay_embedder_B_D.fc1.bias": (8192,),
    "delay_embedder_B_D.fc2.weight": (2048, 8192),
    "delay_embedder_B_D.fc2.bias": (2048,),
    "delay_embedder_B_3D.fc1.weight": (8192, 1),
    "delay_embedder_B_3D.fc1.bias": (8192,),
    "delay_embedder_B_3D.fc2.weight": (6144, 8192),
    "delay_embedder_B_3D.fc2.bias": (6144,),
}


def _require_regular_file(path: Path, *, role: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise DreamDojoCheckpointAuditError(f"{role} is missing or unsafe: {path}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_storage_path(directory: Path, relative_path: Any, *, role: str) -> Path:
    relative_text = str(relative_path)
    relative = Path(relative_text)
    if (
        relative.is_absolute()
        or relative.parts != (relative_text,)
        or relative_text in {"", ".", ".."}
        or "/" in relative_text
        or "\\" in relative_text
        or relative.suffix != ".distcp"
    ):
        raise DreamDojoCheckpointAuditError(
            f"{role} DCP has unsafe storage path {relative_text!r}"
        )
    payload = directory / relative
    _require_regular_file(payload, role=f"{role} DCP payload")
    if payload.resolve(strict=True).parent != directory.resolve(strict=True):
        raise DreamDojoCheckpointAuditError(
            f"{role} DCP payload escapes its component directory: {relative_text!r}"
        )
    return payload


def _validate_storage_range(
    directory: Path,
    storage: Any,
    *,
    role: str,
    payload_cache: dict[str, tuple[Path, int]] | None = None,
) -> Path:
    relative_text = str(storage.relative_path)
    cached = None if payload_cache is None else payload_cache.get(relative_text)
    if cached is None:
        payload_path = _safe_storage_path(directory, storage.relative_path, role=role)
        payload_size = payload_path.stat().st_size
        if payload_cache is not None:
            payload_cache[relative_text] = (payload_path, payload_size)
    else:
        payload_path, payload_size = cached
    if storage.offset < 0 or storage.length <= 0:
        raise DreamDojoCheckpointAuditError(
            f"{role} DCP has invalid storage range in {storage.relative_path}"
        )
    if storage.offset + storage.length > payload_size:
        raise DreamDojoCheckpointAuditError(
            f"{role} DCP storage range exceeds {storage.relative_path}"
        )
    return payload_path


def _read_storage_bytes(
    directory: Path,
    storage: Any,
    *,
    role: str,
    payload_cache: dict[str, tuple[Path, int]] | None = None,
) -> bytes:
    payload_path = _validate_storage_range(
        directory,
        storage,
        role=role,
        payload_cache=payload_cache,
    )
    with payload_path.open("rb") as stream:
        stream.seek(storage.offset)
        payload = stream.read(storage.length)
    if len(payload) != storage.length:
        raise DreamDojoCheckpointAuditError(
            f"{role} DCP storage read was truncated in {storage.relative_path}"
        )
    return payload


def _validate_dcp_directory(
    directory: Path,
    *,
    role: str,
    verify_all_storage: bool,
) -> tuple[Any, dict[str, Any]]:
    if not directory.is_dir() or directory.is_symlink():
        raise DreamDojoCheckpointAuditError(
            f"{role} DCP component directory is missing or unsafe: {directory}"
        )
    _require_regular_file(directory / ".metadata", role=f"{role} DCP metadata")
    try:
        metadata = FileSystemReader(str(directory)).read_metadata()
    except Exception as exc:
        raise DreamDojoCheckpointAuditError(
            f"{role} DCP metadata cannot be decoded"
        ) from exc
    if not metadata.state_dict_metadata:
        raise DreamDojoCheckpointAuditError(f"{role} DCP has no state entries")
    if not metadata.storage_data:
        raise DreamDojoCheckpointAuditError(f"{role} DCP has no storage entries")

    state_keys = set(metadata.state_dict_metadata)
    storage_keys = {index.fqn for index in metadata.storage_data}
    if state_keys != storage_keys:
        raise DreamDojoCheckpointAuditError(
            f"{role} DCP state/storage key coverage differs"
        )

    indexes_by_fqn: dict[str, list[Any]] = defaultdict(list)
    for index in metadata.storage_data:
        indexes_by_fqn[index.fqn].append(index)
    for fqn, state_metadata in metadata.state_dict_metadata.items():
        indexes = indexes_by_fqn[fqn]
        chunks = getattr(state_metadata, "chunks", None)
        if chunks is None:
            if len(indexes) != 1 or indexes[0].offset is not None:
                raise DreamDojoCheckpointAuditError(
                    f"{role} DCP bytes entry {fqn!r} has invalid storage indexes"
                )
            continue
        chunk_offsets = Counter(tuple(chunk.offsets) for chunk in chunks)
        index_offsets = Counter(
            None if index.offset is None else tuple(index.offset)
            for index in indexes
        )
        if len(chunks) != len(indexes) or chunk_offsets != index_offsets:
            raise DreamDojoCheckpointAuditError(
                f"{role} DCP tensor chunk coverage differs for {fqn!r}"
            )

    payload_cache: dict[str, tuple[Path, int]] = {}
    ranges_by_payload: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    referenced_bytes = 0
    decoded_entries = 0
    for index, storage in metadata.storage_data.items():
        _validate_storage_range(
            directory,
            storage,
            role=role,
            payload_cache=payload_cache,
        )
        referenced_bytes += storage.length
        ranges_by_payload[str(storage.relative_path)].append(
            (storage.offset, storage.offset + storage.length, index.fqn)
        )
        if verify_all_storage:
            payload = _read_storage_bytes(
                directory,
                storage,
                role=role,
                payload_cache=payload_cache,
            )
            try:
                decoded = torch.load(
                    io.BytesIO(payload), map_location="cpu", weights_only=False
                )
            except Exception as exc:
                raise DreamDojoCheckpointAuditError(
                    f"{role} DCP storage cannot be decoded from {storage.relative_path}"
                ) from exc
            state_metadata = metadata.state_dict_metadata[index.fqn]
            chunks = getattr(state_metadata, "chunks", None)
            if chunks is not None:
                matches = [
                    chunk
                    for chunk in chunks
                    if tuple(chunk.offsets) == tuple(index.offset)
                ]
                expected_dtype = getattr(state_metadata.properties, "dtype", None)
                if (
                    len(matches) != 1
                    or not isinstance(decoded, torch.Tensor)
                    or tuple(decoded.shape) != tuple(matches[0].sizes)
                    or decoded.dtype != expected_dtype
                ):
                    raise DreamDojoCheckpointAuditError(
                        f"{role} DCP decoded tensor metadata differs for {index.fqn!r}"
                    )
            decoded_entries += 1
    for relative_path, ranges in ranges_by_payload.items():
        previous_end = -1
        for start, end, fqn in sorted(ranges):
            if start < previous_end:
                raise DreamDojoCheckpointAuditError(
                    f"{role} DCP storage ranges overlap in {relative_path!r} at {fqn!r}"
                )
            previous_end = end
    return metadata, {
        "state_entries": len(state_keys),
        "storage_entries": len(metadata.storage_data),
        "referenced_bytes": referenced_bytes,
        "decoded_storage_entries": decoded_entries,
    }


def _read_dcp_value(directory: Path, metadata: Any, fqn: str) -> Any:
    matches = [
        storage
        for index, storage in metadata.storage_data.items()
        if index.fqn == fqn
    ]
    if len(matches) != 1:
        raise DreamDojoCheckpointAuditError(
            f"DCP key {fqn!r} must have exactly one storage entry, got {len(matches)}"
        )
    storage = matches[0]
    payload = _read_storage_bytes(directory, storage, role=f"key {fqn!r}")
    try:
        return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    except Exception as exc:
        raise DreamDojoCheckpointAuditError(f"cannot decode DCP value {fqn!r}") from exc


def _scalar_int(value: Any, *, fqn: str) -> int:
    if not isinstance(value, torch.Tensor) or value.dtype != torch.int64 or value.ndim != 0:
        raise DreamDojoCheckpointAuditError(
            f"DCP key {fqn!r} must be a scalar int64 tensor, got {value!r}"
        )
    return int(value.item())


def _find_launch_contract(job_dir: Path) -> Path:
    for candidate_root in (job_dir, *job_dir.parents):
        protocol_dir = candidate_root / "protocol"
        candidate = protocol_dir / "launch_contract.json"
        if (
            protocol_dir.is_dir()
            and not protocol_dir.is_symlink()
            and candidate.is_file()
            and not candidate.is_symlink()
        ):
            return candidate
    raise DreamDojoCheckpointAuditError(
        f"cannot find protocol/launch_contract.json above {job_dir}"
    )


def _metadata_signature(value: Any) -> tuple[Any, ...]:
    size = getattr(value, "size", None)
    properties = getattr(value, "properties", None)
    return (
        type(value).__name__,
        None if size is None else tuple(size),
        getattr(properties, "layout", None),
    )


def _validate_component_structure(metadata_by_role: dict[str, Any]) -> None:
    trainer_keys = set(metadata_by_role["trainer"].state_dict_metadata)
    if trainer_keys != {"iteration"}:
        raise DreamDojoCheckpointAuditError(
            f"trainer DCP keys are {sorted(trainer_keys)!r}, expected ['iteration']"
        )

    scheduler_keys = set(metadata_by_role["scheduler"].state_dict_metadata)
    expected_scheduler_keys = {
        "base_lrs",
        "last_epoch",
        "_step_count",
        "_get_lr_called_within_step",
        "_last_lr",
    }
    if scheduler_keys != expected_scheduler_keys:
        raise DreamDojoCheckpointAuditError(
            f"scheduler DCP keys are {sorted(scheduler_keys)!r}, "
            f"expected {sorted(expected_scheduler_keys)!r}"
        )
    for key in scheduler_keys:
        if getattr(
            metadata_by_role["scheduler"].state_dict_metadata[key],
            "chunks",
            None,
        ) is not None:
            raise DreamDojoCheckpointAuditError(
                f"scheduler DCP entry {key!r} must use bytes storage"
            )
    if getattr(
        metadata_by_role["trainer"].state_dict_metadata["iteration"],
        "chunks",
        None,
    ) is not None:
        raise DreamDojoCheckpointAuditError(
            "trainer DCP iteration must use bytes storage"
        )

    optim_keys = set(metadata_by_role["optim"].state_dict_metadata)
    if not any(key == "state" or key.startswith("state.") for key in optim_keys):
        raise DreamDojoCheckpointAuditError("optimizer DCP has no state entries")
    if not any(
        key == "param_groups" or key.startswith("param_groups.")
        for key in optim_keys
    ):
        raise DreamDojoCheckpointAuditError("optimizer DCP has no param_groups entries")
    if any(
        not (
            key == "state"
            or key.startswith("state.")
            or key == "param_groups"
            or key.startswith("param_groups.")
        )
        for key in optim_keys
    ):
        raise DreamDojoCheckpointAuditError(
            "optimizer DCP contains entries outside state and param_groups"
        )

    model_state = metadata_by_role["model"].state_dict_metadata
    model_keys = set(model_state)
    net_suffixes = {
        key.removeprefix("net.") for key in model_keys if key.startswith("net.")
    }
    ema_suffixes = {
        key.removeprefix("net_ema.")
        for key in model_keys
        if key.startswith("net_ema.")
    }
    if not net_suffixes or net_suffixes != ema_suffixes:
        raise DreamDojoCheckpointAuditError(
            "model DCP net and net_ema key sets do not match"
        )
    if len(model_keys) != len(net_suffixes) + len(ema_suffixes):
        raise DreamDojoCheckpointAuditError(
            "model DCP contains entries outside net and net_ema"
        )
    for suffix in net_suffixes:
        if _metadata_signature(model_state[f"net.{suffix}"]) != _metadata_signature(
            model_state[f"net_ema.{suffix}"]
        ):
            raise DreamDojoCheckpointAuditError(
                f"model/EMA metadata differs for {suffix!r}"
            )

    conditioning_suffixes = {
        suffix
        for suffix in net_suffixes
        if suffix.startswith("action")
        or suffix.startswith("delay_embedder_")
        or suffix.startswith("structured_action_conditioner")
    }
    if conditioning_suffixes != set(_EXPECTED_CONDITIONING_SHAPES):
        missing = sorted(set(_EXPECTED_CONDITIONING_SHAPES) - conditioning_suffixes)
        unexpected = sorted(conditioning_suffixes - set(_EXPECTED_CONDITIONING_SHAPES))
        raise DreamDojoCheckpointAuditError(
            "model DCP conditioning key contract differs: "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}"
        )
    for suffix, expected_shape in _EXPECTED_CONDITIONING_SHAPES.items():
        actual_shape = tuple(model_state[f"net.{suffix}"].size)
        if actual_shape != expected_shape:
            raise DreamDojoCheckpointAuditError(
                f"model DCP conditioning tensor {suffix!r} has shape "
                f"{actual_shape}, expected {expected_shape}"
            )


def _read_exact_pointer(pointer: Path, expected_name: str) -> bytes:
    _require_regular_file(pointer, role="latest checkpoint pointer")
    expected = f"{expected_name}\n".encode()
    value = pointer.read_bytes()
    if value != expected:
        raise DreamDojoCheckpointAuditError(
            f"latest checkpoint pointer is {value!r}, expected {expected!r}"
        )
    return value


def audit_checkpoint(
    job_dir: Path,
    *,
    expected_step: int,
    expected_world_size: int,
    expected_global_batch_size: int,
    expected_phase_id: str,
    expected_commit: str,
    expected_total_steps: int = 10_000,
    expected_run_mode: str = "full",
    expected_initialization_checkpoint: str | None = None,
    expected_initialization_model_metadata_sha256: str | None = None,
    expected_learning_rate: float = 1.0e-5,
    expected_warmup_steps: int = 100,
    expected_topology_profile: str | None = None,
    expected_master_addr: str | None = None,
    expected_self_attention_mode: str | None = None,
    expected_sac_checkpoint_mode: str | None = None,
    verify_all_storage: bool = False,
) -> dict[str, Any]:
    if expected_step <= 0:
        raise ValueError("expected_step must be positive")
    if expected_world_size <= 0 or expected_global_batch_size <= 0:
        raise ValueError("world size and global batch size must be positive")
    if expected_total_steps <= 0 or expected_step > expected_total_steps:
        raise ValueError("expected step must not exceed positive expected total steps")
    if expected_run_mode not in {"smoke", "full", "final-tune"}:
        raise ValueError("expected run mode must be smoke, full, or final-tune")
    if not re.fullmatch(r"[0-9a-f]{40}", expected_commit):
        raise ValueError("expected commit must be a lowercase 40-character Git SHA")
    topology_contract = None
    if expected_topology_profile is not None:
        topology_contract = _TOPOLOGY_CONTRACTS.get(expected_topology_profile)
        if topology_contract is None:
            raise ValueError(f"unsupported topology profile: {expected_topology_profile}")
        if expected_world_size != topology_contract["world_size"]:
            raise ValueError(
                f"topology profile {expected_topology_profile} requires world size "
                f"{topology_contract['world_size']}"
            )
        if expected_master_addr is None:
            expected_master_addr = topology_contract["default_master_addr"]
        if not expected_master_addr:
            raise ValueError(
                f"topology profile {expected_topology_profile} requires an explicit master address"
            )
    if expected_run_mode == "final-tune":
        if not expected_initialization_checkpoint:
            raise ValueError("final-tune audit requires expected initialization checkpoint")
        if not expected_initialization_model_metadata_sha256 or not re.fullmatch(
            r"[0-9a-f]{64}",
            expected_initialization_model_metadata_sha256,
        ):
            raise ValueError(
                "final-tune audit requires initialization model metadata SHA256"
            )
        if expected_learning_rate <= 0 or expected_warmup_steps <= 0:
            raise ValueError("final-tune learning rate and warmup must be positive")

    job_dir = job_dir.resolve(strict=True)
    checkpoint_root = job_dir / "checkpoints"
    pointer = checkpoint_root / "latest_checkpoint.txt"
    expected_name = f"iter_{expected_step:09d}"
    initial_pointer = _read_exact_pointer(pointer, expected_name)

    iteration_dir = checkpoint_root / expected_name
    if not iteration_dir.is_dir() or iteration_dir.is_symlink():
        raise DreamDojoCheckpointAuditError(
            f"checkpoint iteration directory is missing or unsafe: {iteration_dir}"
        )

    metadata_by_role: dict[str, Any] = {}
    storage_reports: dict[str, dict[str, Any]] = {}
    for role in _CHECKPOINT_ROLES:
        metadata, storage_report = _validate_dcp_directory(
            iteration_dir / role,
            role=role,
            verify_all_storage=verify_all_storage,
        )
        metadata_by_role[role] = metadata
        storage_reports[role] = storage_report
    _validate_component_structure(metadata_by_role)

    trainer_iteration = _read_dcp_value(
        iteration_dir / "trainer", metadata_by_role["trainer"], "iteration"
    )
    if type(trainer_iteration) is not int or trainer_iteration != expected_step:
        raise DreamDojoCheckpointAuditError(
            f"trainer DCP iteration is {trainer_iteration!r}, expected {expected_step}"
        )
    scheduler_last_epoch = _read_dcp_value(
        iteration_dir / "scheduler",
        metadata_by_role["scheduler"],
        "last_epoch",
    )
    scheduler_step_count = _read_dcp_value(
        iteration_dir / "scheduler",
        metadata_by_role["scheduler"],
        "_step_count",
    )
    scheduler_base_lrs = _read_dcp_value(
        iteration_dir / "scheduler",
        metadata_by_role["scheduler"],
        "base_lrs",
    )
    scheduler_last_lrs = _read_dcp_value(
        iteration_dir / "scheduler",
        metadata_by_role["scheduler"],
        "_last_lr",
    )
    scheduler_get_lr_called = _read_dcp_value(
        iteration_dir / "scheduler",
        metadata_by_role["scheduler"],
        "_get_lr_called_within_step",
    )
    if (
        type(scheduler_last_epoch) is not int
        or type(scheduler_step_count) is not int
        or scheduler_last_epoch != expected_step
        or scheduler_step_count != expected_step + 1
    ):
        raise DreamDojoCheckpointAuditError(
            "scheduler DCP position does not match the checkpoint step: "
            f"last_epoch={scheduler_last_epoch!r}, _step_count={scheduler_step_count!r}"
        )
    if type(scheduler_get_lr_called) is not bool:
        raise DreamDojoCheckpointAuditError(
            "scheduler _get_lr_called_within_step must be a bool"
        )
    if (
        not isinstance(scheduler_base_lrs, list)
        or not scheduler_base_lrs
        or not isinstance(scheduler_last_lrs, list)
        or len(scheduler_last_lrs) != len(scheduler_base_lrs)
        or any(
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            for value in (*scheduler_base_lrs, *scheduler_last_lrs)
        )
    ):
        raise DreamDojoCheckpointAuditError(
            "scheduler base_lrs/_last_lr must be matching finite numeric lists"
        )

    trainer_dir = iteration_dir / "trainer"
    try:
        manifest = validate_rank_local_manifest(
            trainer_dir,
            expected_iteration=expected_step,
            expected_world_size=expected_world_size,
        )
    except RankLocalResumeError as exc:
        raise DreamDojoCheckpointAuditError(str(exc)) from exc
    expected_sidecars = {
        rank_state_filename(rank) for rank in range(expected_world_size)
    }
    actual_sidecars = {
        path.name
        for path in trainer_dir.glob(f"{STATE_FILE_PREFIX}*.pt")
        if path.is_file() and not path.is_symlink()
    }
    if actual_sidecars != expected_sidecars:
        raise DreamDojoCheckpointAuditError(
            "rank-local sidecar file set does not exactly match the world size"
        )
    cursors: list[dict[str, Any]] = []
    for rank in range(expected_world_size):
        sidecar = trainer_dir / rank_state_filename(rank)
        state = torch.load(sidecar, map_location="cpu", weights_only=False)
        try:
            validated = validate_rank_local_state(
                state,
                expected_iteration=expected_step,
                expected_rank=rank,
                expected_world_size=expected_world_size,
            )
        except RankLocalResumeError as exc:
            raise DreamDojoCheckpointAuditError(str(exc)) from exc
        if validated["torch_cuda_rng_state"] is None:
            raise DreamDojoCheckpointAuditError(
                f"rank {rank} checkpoint has no CUDA RNG state"
            )
        cursor = validated["data_cursor"]
        if cursor["phase_id"] != expected_phase_id:
            raise DreamDojoCheckpointAuditError(
                f"rank {rank} phase_id is {cursor['phase_id']!r}, expected {expected_phase_id!r}"
            )
        if cursor["grad_accum_steps"] != 1:
            raise DreamDojoCheckpointAuditError(
                f"rank {rank} grad_accum_steps is not one"
            )
        if cursor["resume_policy"] != _RESUME_POLICY:
            raise DreamDojoCheckpointAuditError(
                f"rank {rank} resume policy is not {_RESUME_POLICY}"
            )
        if cursor["phase_start_step"] != _PHASE_START_STEP:
            raise DreamDojoCheckpointAuditError(
                f"rank {rank} phase_start_step is not {_PHASE_START_STEP}"
            )
        if cursor["optimizer_step"] != expected_step:
            raise DreamDojoCheckpointAuditError(
                f"rank {rank} cursor optimizer step is not {expected_step}"
            )
        cursors.append(cursor)
    if any(cursor != cursors[0] for cursor in cursors[1:]):
        raise DreamDojoCheckpointAuditError("rank-local data cursors differ across ranks")

    model_dir = iteration_dir / "model"
    model_metadata = metadata_by_role["model"]
    expected_presentations = expected_step * expected_global_batch_size
    counter_expectations = {
        "net.accum_video_sample_counter": expected_presentations,
        "net.accum_image_sample_counter": 0,
        "net.accum_iteration": 0,
        "net_ema.accum_video_sample_counter": 0,
        "net_ema.accum_image_sample_counter": 0,
        "net_ema.accum_iteration": 0,
    }
    counters: dict[str, int] = {}
    for fqn, expected in counter_expectations.items():
        value = _scalar_int(
            _read_dcp_value(model_dir, model_metadata, fqn),
            fqn=fqn,
        )
        counters[fqn] = value
        if value != expected:
            raise DreamDojoCheckpointAuditError(
                f"DCP counter {fqn!r} is {value}, expected {expected}"
            )

    launch_contract_path = _find_launch_contract(job_dir)
    try:
        launch_contract = json.loads(launch_contract_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DreamDojoCheckpointAuditError("launch contract is not valid JSON") from exc
    base_batch, remainder = divmod(
        expected_global_batch_size,
        expected_world_size,
    )
    expected_rank_batches = [
        base_batch + int(rank < remainder)
        for rank in range(expected_world_size)
    ]
    contract_expectations = {
        "schema_version": 2,
        "run_mode": expected_run_mode,
        "world_size": expected_world_size,
        "global_batch_size": expected_global_batch_size,
        "rank_local_batch_sizes": expected_rank_batches,
        "gradient_accumulation_steps": 1,
        "sampler_resume_policy": _RESUME_POLICY,
        "sampler_phase_id": expected_phase_id,
        "sampler_phase_start_step": _PHASE_START_STEP,
        "optimizer_steps": expected_total_steps,
        "sample_presentations": expected_total_steps * expected_global_batch_size,
        "wm4vla_commit": expected_commit,
        "action_adapter": (
            "wm4vla [6,5] -> DreamDojo union action [4,384] reserved[169:179]"
        ),
        "action_conditioning": (
            "six per-slot context tokens concatenated to projected CR1"
        ),
        "action_context_tokens": 6,
        "delay_conditioning": (
            "explicit normalized scalar -> timestep embedding and AdaLN-LoRA"
        ),
        "delay_range": [1, 6],
    }
    if topology_contract is not None:
        contract_expectations.update(
            {
                "topology_profile": expected_topology_profile,
                "nodes": topology_contract["nodes"],
                "gpus_per_node": topology_contract["gpus_per_node"],
                "gpu_assignments": topology_contract["gpu_assignments"],
                "fsdp_shard_size": topology_contract["fsdp_shard_size"],
                "master_host": topology_contract["master_host"],
                "master_addr": expected_master_addr,
            }
        )
    if expected_self_attention_mode is not None:
        contract_expectations["self_attention_mode"] = expected_self_attention_mode
    if expected_sac_checkpoint_mode is not None:
        contract_expectations["sac_checkpoint_mode"] = expected_sac_checkpoint_mode
    if expected_run_mode == "final-tune":
        contract_expectations.update(
            {
                "initialization_checkpoint": expected_initialization_checkpoint,
                "initialization_model_metadata_sha256": (
                    expected_initialization_model_metadata_sha256
                ),
                "initialization_target_network": (
                    "DreamDojoActionConditionedMinimalV1LVGDiT(action_dim=5,slots=6)"
                ),
                "load_training_state": False,
                "learning_rate": expected_learning_rate,
                "warmup_steps": expected_warmup_steps,
                "trial_weights_reused": False,
            }
        )
    for key, expected in contract_expectations.items():
        if launch_contract.get(key) != expected:
            raise DreamDojoCheckpointAuditError(
                f"launch contract {key} is {launch_contract.get(key)!r}, expected {expected!r}"
            )

    if expected_run_mode == "final-tune":
        migration_path = launch_contract_path.parent / "checkpoint_migration_audit.json"
        if launch_contract.get("checkpoint_migration_audit") != str(migration_path):
            raise DreamDojoCheckpointAuditError(
                "launch contract migration-audit path is not the run-local protocol file"
            )
        _require_regular_file(migration_path, role="checkpoint migration audit")
        if launch_contract.get("checkpoint_migration_audit_sha256") != _sha256(
            migration_path
        ):
            raise DreamDojoCheckpointAuditError(
                "checkpoint migration audit SHA256 differs from launch contract"
            )
        try:
            migration = json.loads(migration_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DreamDojoCheckpointAuditError(
                "checkpoint migration audit is not valid JSON"
            ) from exc
        migration_expectations = {
            "status": "validated",
            "source_checkpoint": expected_initialization_checkpoint,
            "source_metadata_sha256": expected_initialization_model_metadata_sha256,
            "target_network": (
                "DreamDojoActionConditionedMinimalV1LVGDiT(action_dim=5,slots=6)"
            ),
            "regular_ema_contract_identical": True,
        }
        for key, expected in migration_expectations.items():
            if migration.get(key) != expected:
                raise DreamDojoCheckpointAuditError(
                    f"checkpoint migration audit {key} is {migration.get(key)!r}, "
                    f"expected {expected!r}"
                )
        if migration.get("source_mode") not in {
            "exact_legacy_actionchunk",
            "exact_crossattn",
        }:
            raise DreamDojoCheckpointAuditError(
                "checkpoint migration audit has an invalid source_mode"
            )

    final_pointer = _read_exact_pointer(pointer, expected_name)
    if final_pointer != initial_pointer:
        raise DreamDojoCheckpointAuditError(
            "latest checkpoint pointer changed during the audit"
        )

    return {
        "schema_version": 1,
        "checkpoint": str(iteration_dir),
        "step": expected_step,
        "world_size": expected_world_size,
        "global_batch_size": expected_global_batch_size,
        "sample_presentations": expected_presentations,
        "total_optimizer_steps": expected_total_steps,
        "run_mode": expected_run_mode,
        "topology_profile": launch_contract.get("topology_profile"),
        "latest_checkpoint": expected_name,
        "rank_local_sidecars": len(manifest["files"]),
        "rank_local_manifest_sha256": _sha256(
            trainer_dir / "rank_local_state_manifest.json"
        ),
        "data_cursor": cursors[0],
        "counters": counters,
        "scheduler": {
            "last_epoch": scheduler_last_epoch,
            "step_count": scheduler_step_count,
            "base_lrs": scheduler_base_lrs,
            "last_lrs": scheduler_last_lrs,
            "get_lr_called_within_step": scheduler_get_lr_called,
        },
        "storage_validation": (
            "all-referenced-entries-decoded-and-metadata-matched"
            if verify_all_storage
            else "metadata-key-coverage-and-byte-ranges"
        ),
        "dcp_components": storage_reports,
        "launch_contract": str(launch_contract_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--expected-step", type=int, required=True)
    parser.add_argument("--world-size", type=int, default=18)
    parser.add_argument("--global-batch-size", type=int, default=128)
    parser.add_argument(
        "--topology-profile",
        choices=tuple(_TOPOLOGY_CONTRACTS),
        default="l20_3_l20_4_l20_5_default",
    )
    parser.add_argument(
        "--expected-master-addr",
        help="Required for profiles whose master address is not sealed in source.",
    )
    parser.add_argument("--self-attention-mode", default="full")
    parser.add_argument("--sac-checkpoint-mode", default="mm_only")
    parser.add_argument(
        "--phase-id",
        default="dreamdojo_2b_metaworld_delay_1_6_crossattn_start_0",
    )
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-total-steps", type=int, default=10_000)
    parser.add_argument(
        "--run-mode",
        choices=("smoke", "full", "final-tune"),
        default="full",
    )
    parser.add_argument("--expected-initialization-checkpoint")
    parser.add_argument("--expected-initialization-model-metadata-sha256")
    parser.add_argument("--expected-learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--expected-warmup-steps", type=int, default=100)
    parser.add_argument("--verify-all-storage", action="store_true")
    args = parser.parse_args()
    report = audit_checkpoint(
        args.job_dir,
        expected_step=args.expected_step,
        expected_world_size=args.world_size,
        expected_global_batch_size=args.global_batch_size,
        expected_phase_id=args.phase_id,
        expected_commit=args.expected_commit,
        expected_total_steps=args.expected_total_steps,
        expected_run_mode=args.run_mode,
        expected_initialization_checkpoint=args.expected_initialization_checkpoint,
        expected_initialization_model_metadata_sha256=(
            args.expected_initialization_model_metadata_sha256
        ),
        expected_learning_rate=args.expected_learning_rate,
        expected_warmup_steps=args.expected_warmup_steps,
        expected_topology_profile=args.topology_profile,
        expected_master_addr=args.expected_master_addr,
        expected_self_attention_mode=args.self_attention_mode,
        expected_sac_checkpoint_mode=args.sac_checkpoint_mode,
        verify_all_storage=args.verify_all_storage,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
