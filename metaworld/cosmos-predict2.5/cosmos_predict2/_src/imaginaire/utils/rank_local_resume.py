"""Rank-local RNG and dataloader cursor state for exact DCP resume."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

SCHEMA_VERSION = 1
STATE_FILE_PREFIX = "rank_local_state_rank_"
MANIFEST_FILENAME = "rank_local_state_manifest.json"
MANIFEST_HASH_FILENAME = "rank_local_state_manifest.sha256"
ORCHESTRATOR_CONTRACT_ENV = "WM4VLA_ORCHESTRATOR_CHECKPOINT_CONTRACT_JSON"
ORCHESTRATOR_CONTRACT_NAME = "wm4vla-cosmos-orchestrator-checkpoint-v1"


class RankLocalResumeError(RuntimeError):
    """Raised when a full-resume checkpoint lacks exact local state."""


def _orchestrator_contract_from_env() -> dict[str, Any] | None:
    """Read the optional root-orchestrator identity sealed into every rank.

    Cosmos can still be used outside the repository orchestrator.  Such
    checkpoints deliberately carry ``None`` and are therefore ineligible for
    the root orchestrator's canonical resume path.
    """

    raw = os.environ.get(ORCHESTRATOR_CONTRACT_ENV)
    if raw is None or raw == "":
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RankLocalResumeError(
            f"{ORCHESTRATOR_CONTRACT_ENV} is not valid JSON"
        ) from exc
    return validate_orchestrator_contract(value)


def validate_orchestrator_contract(value: Any) -> dict[str, Any]:
    required = {
        "schema_version",
        "contract",
        "stage",
        "run_id",
        "run_seal_identity_sha256",
        "protocol_sha256",
        "hardware_profile_sha256",
        "stage_config_sha256",
        "git_commit",
        "parent_artifacts",
    }
    if not isinstance(value, dict) or set(value) != required:
        keys = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise RankLocalResumeError(
            f"orchestrator checkpoint contract keys are invalid: {keys}"
        )
    if value["schema_version"] != 1 or value["contract"] != ORCHESTRATOR_CONTRACT_NAME:
        raise RankLocalResumeError("unsupported orchestrator checkpoint contract")
    if value["stage"] not in {"teacher_world_model", "dmd2_world_model"}:
        raise RankLocalResumeError("orchestrator checkpoint stage is invalid")
    if not isinstance(value["run_id"], str) or not value["run_id"]:
        raise RankLocalResumeError("orchestrator checkpoint run_id is invalid")
    for key in (
        "run_seal_identity_sha256",
        "protocol_sha256",
        "hardware_profile_sha256",
        "stage_config_sha256",
    ):
        if not isinstance(value[key], str) or not re.fullmatch(
            r"[0-9a-f]{64}", value[key]
        ):
            raise RankLocalResumeError(f"orchestrator checkpoint {key} is invalid")
    if not isinstance(value["git_commit"], str) or not re.fullmatch(
        r"[0-9a-f]{40}", value["git_commit"]
    ):
        raise RankLocalResumeError("orchestrator checkpoint git_commit is invalid")
    parents = value["parent_artifacts"]
    if not isinstance(parents, dict) or not parents:
        raise RankLocalResumeError("orchestrator checkpoint parents are invalid")
    for name, digest in parents.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise RankLocalResumeError(
                f"orchestrator checkpoint parent identity is invalid: {name!r}"
            )
    return dict(value)


def rank_state_filename(rank: int) -> str:
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 0:
        raise RankLocalResumeError(f"rank must be a non-negative integer, got {rank!r}")
    return f"{STATE_FILE_PREFIX}{rank:05d}.pt"


def _rank_and_world_size() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1


def validate_data_cursor(cursor: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "resume_policy",
        "phase_id",
        "phase_start_step",
        "optimizer_step",
        "grad_accum_steps",
        "batches_per_epoch",
        "sampler_epoch",
        "microbatch_offset",
    }
    if set(cursor) != required:
        raise RankLocalResumeError(
            f"data cursor keys must be exactly {sorted(required)}, got {sorted(cursor)}"
        )
    normalized = dict(cursor)
    if normalized["resume_policy"] != "phase_local_sampler_reset":
        raise RankLocalResumeError(
            "data cursor resume_policy must be phase_local_sampler_reset"
        )
    if not isinstance(normalized["phase_id"], str) or not normalized["phase_id"]:
        raise RankLocalResumeError("data cursor phase_id must be a non-empty string")
    integer_keys = required - {"resume_policy", "phase_id"}
    for key in integer_keys:
        value = normalized[key]
        if not isinstance(value, int) or isinstance(value, bool):
            raise RankLocalResumeError(f"data cursor {key} must be an integer")
    if normalized["phase_start_step"] < 0:
        raise RankLocalResumeError("data cursor phase_start_step must be non-negative")
    if normalized["optimizer_step"] < normalized["phase_start_step"]:
        raise RankLocalResumeError("data cursor optimizer_step precedes phase_start_step")
    if normalized["grad_accum_steps"] <= 0 or normalized["batches_per_epoch"] <= 0:
        raise RankLocalResumeError(
            "data cursor grad_accum_steps and batches_per_epoch must be positive"
        )
    phase_local_microbatches = (
        (normalized["optimizer_step"] - normalized["phase_start_step"])
        * normalized["grad_accum_steps"]
    )
    expected_epoch, expected_offset = divmod(
        phase_local_microbatches,
        normalized["batches_per_epoch"],
    )
    if (
        normalized["sampler_epoch"] != expected_epoch
        or normalized["microbatch_offset"] != expected_offset
    ):
        raise RankLocalResumeError(
            "data cursor epoch/offset does not match its phase-local optimizer position"
        )
    return normalized


def capture_rank_local_state(
    *,
    iteration: int,
    data_cursor: Mapping[str, Any],
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    detected_rank, detected_world_size = _rank_and_world_size()
    rank = detected_rank if rank is None else rank
    world_size = detected_world_size if world_size is None else world_size
    if not isinstance(iteration, int) or iteration < 0:
        raise RankLocalResumeError("iteration must be a non-negative integer")
    if (
        not isinstance(rank, int)
        or isinstance(rank, bool)
        or not isinstance(world_size, int)
        or isinstance(world_size, bool)
        or world_size <= 0
        or not 0 <= rank < world_size
    ):
        raise RankLocalResumeError(
            f"invalid rank/world_size pair: rank={rank!r}, world_size={world_size!r}"
        )
    cursor = validate_data_cursor(data_cursor)
    if cursor["optimizer_step"] != iteration:
        raise RankLocalResumeError(
            f"cursor optimizer_step={cursor['optimizer_step']} does not equal iteration={iteration}"
        )

    cuda_rng_state = None
    cuda_device_index = None
    if torch.cuda.is_available():
        cuda_device_index = int(torch.cuda.current_device())
        cuda_rng_state = torch.cuda.get_rng_state(cuda_device_index).cpu().clone()
    return {
        "schema_version": SCHEMA_VERSION,
        "state_kind": "wm4vla_rank_local_full_resume",
        "iteration": iteration,
        "rank": rank,
        "world_size": world_size,
        "data_cursor": cursor,
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.get_rng_state().cpu().clone(),
        "torch_cuda_rng_state": cuda_rng_state,
        "cuda_device_index": cuda_device_index,
        "orchestrator_contract": _orchestrator_contract_from_env(),
    }


def _validate_rng_tensor(name: str, value: Any, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, torch.Tensor) or value.dtype != torch.uint8 or value.ndim != 1:
        raise RankLocalResumeError(f"{name} must be a one-dimensional uint8 tensor")


def validate_rank_local_state(
    state: Any,
    *,
    expected_iteration: int,
    expected_rank: int,
    expected_world_size: int,
) -> dict[str, Any]:
    if not isinstance(state, dict):
        raise RankLocalResumeError("rank-local resume state must be a dictionary")
    required_keys = {
        "schema_version",
        "state_kind",
        "iteration",
        "rank",
        "world_size",
        "data_cursor",
        "python_random_state",
        "numpy_random_state",
        "torch_cpu_rng_state",
        "torch_cuda_rng_state",
        "cuda_device_index",
        "orchestrator_contract",
    }
    if set(state) != required_keys:
        raise RankLocalResumeError(
            "rank-local resume state keys must be exactly "
            f"{sorted(required_keys)}, got {sorted(state)}"
        )
    expected_scalars = {
        "schema_version": SCHEMA_VERSION,
        "state_kind": "wm4vla_rank_local_full_resume",
        "iteration": expected_iteration,
        "rank": expected_rank,
        "world_size": expected_world_size,
    }
    for key, expected in expected_scalars.items():
        if state.get(key) != expected:
            raise RankLocalResumeError(
                f"rank-local resume mismatch for {key}: got {state.get(key)!r}, expected {expected!r}"
            )
    try:
        random.Random().setstate(state["python_random_state"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RankLocalResumeError("invalid Python random state") from exc
    numpy_state = state.get("numpy_random_state")
    if not isinstance(numpy_state, tuple) or len(numpy_state) != 5:
        raise RankLocalResumeError("invalid NumPy random state")
    try:
        np.random.RandomState().set_state(numpy_state)
    except (TypeError, ValueError) as exc:
        raise RankLocalResumeError("invalid NumPy random state") from exc
    _validate_rng_tensor("torch_cpu_rng_state", state.get("torch_cpu_rng_state"))
    _validate_rng_tensor(
        "torch_cuda_rng_state",
        state.get("torch_cuda_rng_state"),
        optional=True,
    )
    cuda_state = state.get("torch_cuda_rng_state")
    cuda_device_index = state.get("cuda_device_index")
    if cuda_state is None:
        if cuda_device_index is not None:
            raise RankLocalResumeError(
                "cuda_device_index must be null when no CUDA RNG state was saved"
            )
    elif (
        not isinstance(cuda_device_index, int)
        or isinstance(cuda_device_index, bool)
        or cuda_device_index < 0
    ):
        raise RankLocalResumeError(
            "cuda_device_index must identify the CUDA device used when RNG was captured"
        )
    cursor = validate_data_cursor(state.get("data_cursor", {}))
    if cursor["optimizer_step"] != expected_iteration:
        raise RankLocalResumeError("rank-local cursor iteration mismatch")
    normalized = dict(state)
    normalized["data_cursor"] = cursor
    orchestrator_contract = state.get("orchestrator_contract")
    normalized["orchestrator_contract"] = (
        None
        if orchestrator_contract is None
        else validate_orchestrator_contract(orchestrator_contract)
    )
    return normalized


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise RankLocalResumeError(f"refusing to overwrite resume metadata: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_save_rank_local_state(directory: str | os.PathLike[str], state: Mapping[str, Any]) -> Path:
    trainer_directory = Path(directory)
    trainer_directory.mkdir(parents=True, exist_ok=True)
    rank = state.get("rank")
    output = trainer_directory / rank_state_filename(rank)
    if output.exists() or output.is_symlink():
        raise RankLocalResumeError(f"refusing to overwrite rank-local resume state: {output}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=trainer_directory
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(dict(state), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
        _fsync_directory(trainer_directory)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def write_rank_local_manifest(
    directory: str | os.PathLike[str],
    *,
    iteration: int,
    world_size: int,
) -> tuple[Path, Path]:
    """Publish an immutable, checksummed manifest after all ranks saved."""

    trainer_directory = Path(directory)
    expected_names = [rank_state_filename(rank) for rank in range(world_size)]
    files: dict[str, dict[str, Any]] = {}
    for name in expected_names:
        path = trainer_directory / name
        if not path.is_file() or path.is_symlink():
            raise RankLocalResumeError(f"rank-local sidecar is missing or unsafe: {path}")
        files[name] = {"sha256": _sha256(path), "size_bytes": path.stat().st_size}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "state_kind": "wm4vla_rank_local_manifest",
        "iteration": iteration,
        "world_size": world_size,
        "files": files,
    }
    manifest_bytes = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
    manifest_path = trainer_directory / MANIFEST_FILENAME
    manifest_hash_path = trainer_directory / MANIFEST_HASH_FILENAME
    _atomic_write_bytes(manifest_path, manifest_bytes)
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    _atomic_write_bytes(
        manifest_hash_path,
        f"{manifest_hash}  {MANIFEST_FILENAME}\n".encode(),
    )
    return manifest_path, manifest_hash_path


def validate_rank_local_manifest(
    directory: str | os.PathLike[str],
    *,
    expected_iteration: int,
    expected_world_size: int,
) -> dict[str, Any]:
    trainer_directory = Path(directory)
    manifest_path = trainer_directory / MANIFEST_FILENAME
    hash_path = trainer_directory / MANIFEST_HASH_FILENAME
    for path in (manifest_path, hash_path):
        if not path.is_file() or path.is_symlink():
            raise RankLocalResumeError(f"rank-local manifest artifact is missing or unsafe: {path}")
    manifest_bytes = manifest_path.read_bytes()
    expected_hash_line = f"{hashlib.sha256(manifest_bytes).hexdigest()}  {MANIFEST_FILENAME}\n"
    if hash_path.read_text() != expected_hash_line:
        raise RankLocalResumeError("rank-local manifest SHA-256 does not match")
    try:
        manifest = json.loads(manifest_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RankLocalResumeError("rank-local manifest is not valid JSON") from exc
    expected_scalars = {
        "schema_version": SCHEMA_VERSION,
        "state_kind": "wm4vla_rank_local_manifest",
        "iteration": expected_iteration,
        "world_size": expected_world_size,
    }
    if set(manifest) != {*expected_scalars, "files"}:
        raise RankLocalResumeError("rank-local manifest has unexpected fields")
    for key, expected in expected_scalars.items():
        if manifest.get(key) != expected:
            raise RankLocalResumeError(
                f"rank-local manifest mismatch for {key}: got {manifest.get(key)!r}, expected {expected!r}"
            )
    expected_names = {rank_state_filename(rank) for rank in range(expected_world_size)}
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != expected_names:
        raise RankLocalResumeError("rank-local manifest file set does not match world size")
    for name in sorted(expected_names):
        entry = files[name]
        if not isinstance(entry, dict) or set(entry) != {"sha256", "size_bytes"}:
            raise RankLocalResumeError(f"invalid manifest entry for {name}")
        path = trainer_directory / name
        if not path.is_file() or path.is_symlink():
            raise RankLocalResumeError(f"rank-local sidecar is missing or unsafe: {path}")
        if entry["size_bytes"] != path.stat().st_size or entry["sha256"] != _sha256(path):
            raise RankLocalResumeError(f"rank-local sidecar hash/size mismatch: {name}")
    return manifest


def load_rank_local_state(
    directory: str | os.PathLike[str],
    *,
    expected_iteration: int,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    detected_rank, detected_world_size = _rank_and_world_size()
    rank = detected_rank if rank is None else rank
    world_size = detected_world_size if world_size is None else world_size
    trainer_directory = Path(directory)
    validate_rank_local_manifest(
        trainer_directory,
        expected_iteration=expected_iteration,
        expected_world_size=world_size,
    )
    expected_names = {rank_state_filename(index) for index in range(world_size)}
    actual_names = {
        path.name
        for path in trainer_directory.glob(f"{STATE_FILE_PREFIX}*.pt")
        if path.is_file() and not path.is_symlink()
    }
    if actual_names != expected_names:
        raise RankLocalResumeError(
            "rank-local resume file set mismatch: "
            f"actual={sorted(actual_names)}, expected={sorted(expected_names)}"
        )
    path = trainer_directory / rank_state_filename(rank)
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    validated = validate_rank_local_state(
        state,
        expected_iteration=expected_iteration,
        expected_rank=rank,
        expected_world_size=world_size,
    )
    current_orchestrator_contract = _orchestrator_contract_from_env()
    if (
        current_orchestrator_contract is not None
        and validated["orchestrator_contract"] != current_orchestrator_contract
    ):
        raise RankLocalResumeError(
            "rank-local checkpoint belongs to a different orchestrator run/config/lineage"
        )
    return validated


def restore_rank_local_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python_random_state"])
    np.random.set_state(state["numpy_random_state"])
    torch.set_rng_state(state["torch_cpu_rng_state"])
    cuda_state = state.get("torch_cuda_rng_state")
    if cuda_state is not None:
        if not torch.cuda.is_available():
            raise RankLocalResumeError(
                "checkpoint contains CUDA RNG state but CUDA is unavailable"
            )
        # CUDA RNG byte streams are portable across equivalent CUDA devices.
        # Restore onto this process's current device (the current rank's local
        # device), not the numeric device index recorded on the save host.
        current_rank_device = torch.cuda.current_device()
        torch.cuda.set_rng_state(cuda_state, device=current_rank_device)
