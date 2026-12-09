#!/usr/bin/env python3
"""Strict lineage gates for MetaWorld Teacher and DMD2 training.

Every stage consumes cryptographically identified parents and writes a JSON
sidecar.  Paths are recorded for auditability, but compatibility is decided by
domain and SHA-256 values so the same setup works on L20 and A100 machines with
different mount points.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


SCHEMA_VERSION = 1
DOMAIN = "metaworld_mt50"
EXTERNAL_LIGHTVAE_ORIGIN = "external_pretrained"
EXTERNAL_LIGHTVAE_LINEAGE_KEYS = (
    "lightvae_artifact_origin",
    "lightvae_external_source",
    "lightvae_source_manifest",
    "lightvae_adoption",
)
EXTERNAL_LIGHTVAE_SIDECAR_KEYS = frozenset(
    {
        "schema_version",
        "artifact_type",
        "domain",
        "artifact_origin",
        "artifact_path",
        "artifact_basename",
        "artifact_sha256",
        "optimizer_step",
        "source_manifest",
        "source",
        "adoption",
    }
)
EXTERNAL_LIGHTVAE_SOURCE_MANIFEST_KEYS = frozenset({"path", "sha256"})
EXTERNAL_LIGHTVAE_SOURCE_KEYS = frozenset(
    {
        "host",
        "path",
        "artifact_sha256",
        "checkpoint_step",
        "git_sha",
        "dataset_manifest_sha256",
        "provenance_limitations",
    }
)
EXTERNAL_LIGHTVAE_ADOPTION_KEYS = frozenset(
    {"git_commit", "git_dirty", "dataset_manifest_sha256", "adopted_at"}
)
EXPECTED_NUMERICS = {
    "tf32": True,
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    "deterministic_algorithms": True,
    "float32_matmul_precision": "high",
    "cublas_workspace_config": ":4096:8",
}
GIB = 1024**3
HEAVY_STATE_KEYS = ("model", "optim", "scheduler", "trainer")
RANK_LOCAL_MANIFEST = "rank_local_state_manifest.json"
RANK_LOCAL_MANIFEST_HASH = "rank_local_state_manifest.sha256"
EXPECTED_STORAGE = {
    "teacher": {
        "full_resume_interval": 2000,
        "full_checkpoint_estimate_gib": 44,
        "ema_export_estimate_gib": 5,
        "storage_reserve_gib": 20,
        "measured_full_checkpoint_evidence_gib": 43.17,
    },
    "dmd2": {
        "full_resume_interval": 5000,
        "full_checkpoint_estimate_gib": 50,
        "ema_export_estimate_gib": 5,
        "storage_reserve_gib": 20,
        "measured_full_checkpoint_evidence_gib": 49.23,
    },
}
PROFILE_FINAL_STEPS = {
    "aaai_alignment_v1": {"teacher": 16000, "dmd2": 6000},
    "paper_v1": {"teacher": 30000, "dmd2": 30000},
    "engineering_probe_v1": {"teacher": 100, "dmd2": 100},
}
PROFILE_FULL_RESUME_INTERVALS = {
    "aaai_alignment_v1": {"teacher": 2000, "dmd2": 5000},
    "paper_v1": {"teacher": 2000, "dmd2": 5000},
    "engineering_probe_v1": {"teacher": 20, "dmd2": 20},
}
COMPLETION_PROFILES = frozenset({"aaai_alignment_v1", "paper_v1"})


class LineageError(RuntimeError):
    """Raised when an artifact cannot enter the canonical lineage."""


def sha256_file(path: str | os.PathLike[str]) -> str:
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise LineageError(f"Required file does not exist: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    json_path = Path(path).expanduser().resolve()
    if not json_path.is_file():
        raise LineageError(f"Required lineage sidecar does not exist: {json_path}")
    try:
        value = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LineageError(f"Could not read JSON sidecar {json_path}: {exc}") from exc
    if not isinstance(value, dict):
        raise LineageError(f"Lineage sidecar must contain a JSON object: {json_path}")
    return value


def atomic_write_json(path: str | os.PathLike[str], payload: dict[str, Any]) -> None:
    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output_path.parent, prefix=f".{output_path.name}.", delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary_path = Path(handle.name)
    temporary_path.replace(output_path)


def _git(root: Path, *arguments: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *arguments],
            stderr=subprocess.STDOUT,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "output", "")
        raise LineageError(f"Could not inspect git repository {root}: {detail or exc}") from exc


def git_identity(root: str | os.PathLike[str], allow_dirty: bool) -> dict[str, Any]:
    repo_root = Path(_git(Path(root).expanduser().resolve(), "rev-parse", "--show-toplevel"))
    commit = _git(repo_root, "rev-parse", "HEAD")
    status = _git(repo_root, "status", "--porcelain=v1", "--untracked-files=all")
    dirty = bool(status)
    if dirty and not allow_dirty:
        raise LineageError(
            f"Git worktree is dirty at {repo_root}; commit the exact experiment code before launching."
        )
    diff_material = _git(repo_root, "diff", "--binary", "HEAD") + "\n" + status
    return {
        "commit": commit,
        "dirty": dirty,
        "dirty_state_sha256": hashlib.sha256(diff_material.encode("utf-8")).hexdigest() if dirty else None,
        "root": str(repo_root),
    }


def _require_domain(sidecar: dict[str, Any], path: Path) -> None:
    if sidecar.get("domain") != DOMAIN:
        raise LineageError(
            f"Cross-domain artifact rejected: {path} has domain={sidecar.get('domain')!r}, expected {DOMAIN!r}."
        )


def _require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise LineageError(f"Lineage mismatch for {label}: got {actual!r}, expected {expected!r}")


def _validate_rank_local_resume_artifacts(
    trainer_path: Path,
    *,
    step: int,
    world_size: int,
) -> list[str]:
    manifest_path = trainer_path / RANK_LOCAL_MANIFEST
    hash_path = trainer_path / RANK_LOCAL_MANIFEST_HASH
    for path in (manifest_path, hash_path):
        if not path.is_file() or path.is_symlink():
            raise LineageError(f"Missing or unsafe rank-local resume manifest artifact: {path}")
    manifest_bytes = manifest_path.read_bytes()
    expected_hash = hashlib.sha256(manifest_bytes).hexdigest()
    expected_hash_line = f"{expected_hash}  {RANK_LOCAL_MANIFEST}\n"
    if hash_path.read_text(encoding="utf-8") != expected_hash_line:
        raise LineageError(f"Rank-local manifest checksum mismatch: {manifest_path}")
    try:
        manifest = json.loads(manifest_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LineageError(f"Invalid rank-local resume manifest: {manifest_path}") from exc
    expected_names = [f"rank_local_state_rank_{rank:05d}.pt" for rank in range(world_size)]
    expected_scalars = {
        "schema_version": 1,
        "state_kind": "wm4vla_rank_local_manifest",
        "iteration": step,
        "world_size": world_size,
    }
    if not isinstance(manifest, dict) or set(manifest) != {*expected_scalars, "files"}:
        raise LineageError(f"Unexpected rank-local manifest fields: {manifest_path}")
    for key, expected in expected_scalars.items():
        _require_equal(f"rank-local manifest {key}", manifest.get(key), expected)
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != set(expected_names):
        raise LineageError(f"Rank-local manifest file set does not match world_size={world_size}")
    for name in expected_names:
        path = trainer_path / name
        entry = files[name]
        if not path.is_file() or path.is_symlink():
            raise LineageError(f"Missing or unsafe rank-local resume sidecar: {path}")
        if not isinstance(entry, dict) or set(entry) != {"sha256", "size_bytes"}:
            raise LineageError(f"Invalid rank-local manifest entry: {name}")
        _require_equal(f"rank-local {name} size", entry["size_bytes"], path.stat().st_size)
        _require_equal(f"rank-local {name} sha256", entry["sha256"], sha256_file(path))
    return [*expected_names, RANK_LOCAL_MANIFEST, RANK_LOCAL_MANIFEST_HASH]


def _recorded_sha(sidecar: dict[str, Any], flat_key: str, nested_key: str) -> Any:
    """Read the canonical flat hash or its structured compatibility form."""

    if sidecar.get(flat_key):
        return sidecar[flat_key]
    nested = sidecar.get(nested_key)
    if isinstance(nested, dict):
        return nested.get("sha256")
    return None


def _recorded_git(sidecar: dict[str, Any]) -> tuple[Any, bool]:
    """Read git identity from both LightVAE and Cosmos sidecar layouts."""

    structured = sidecar.get("git")
    if isinstance(structured, dict):
        return structured.get("commit"), bool(structured.get("dirty"))
    return sidecar.get("git_sha"), bool(sidecar.get("git_dirty"))


def verify_artifact_sidecar(
    artifact_path: str | os.PathLike[str],
    sidecar_path: str | os.PathLike[str],
    expected_type: str,
) -> tuple[dict[str, Any], str]:
    artifact = Path(artifact_path).expanduser().resolve()
    sidecar_file = Path(sidecar_path).expanduser().resolve()
    sidecar = load_json(sidecar_file)
    _require_domain(sidecar, sidecar_file)
    _require_equal("schema_version", sidecar.get("schema_version"), SCHEMA_VERSION)
    _require_equal("artifact_type", sidecar.get("artifact_type"), expected_type)
    actual_sha = sha256_file(artifact)
    recorded_sha = sidecar.get("artifact_sha256")
    if not recorded_sha:
        raise LineageError(f"Artifact sidecar is unsealed (artifact_sha256 is empty): {sidecar_file}")
    _require_equal(f"{expected_type} artifact_sha256", actual_sha, recorded_sha)
    return sidecar, actual_sha


def _require_nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LineageError(f"External LightVAE {label} must be a non-empty string")
    return value


def _external_lightvae_inputs(
    sidecar: dict[str, Any],
    artifact_path: Path,
    artifact_sha256: str,
    git: dict[str, Any],
    dataset_manifest_sha256: str,
) -> dict[str, Any]:
    """Validate an externally trained LightVAE without claiming local training provenance."""

    if set(sidecar) != EXTERNAL_LIGHTVAE_SIDECAR_KEYS:
        raise LineageError("External LightVAE sidecar keys are not canonical")
    recorded_artifact_path = Path(
        _require_nonempty_string(sidecar.get("artifact_path"), "artifact_path")
    ).expanduser()
    if recorded_artifact_path.is_symlink():
        raise LineageError("External LightVAE artifact_path must not be a symlink")
    _require_equal(
        "External LightVAE artifact_path",
        recorded_artifact_path.resolve(),
        artifact_path.resolve(),
    )
    _require_equal(
        "External LightVAE artifact_basename",
        sidecar.get("artifact_basename"),
        artifact_path.name,
    )
    optimizer_step = sidecar.get("optimizer_step")
    if (
        not isinstance(optimizer_step, int)
        or isinstance(optimizer_step, bool)
        or optimizer_step < 0
    ):
        raise LineageError("External LightVAE optimizer_step must be a non-negative integer")

    source_manifest = sidecar.get("source_manifest")
    if (
        not isinstance(source_manifest, dict)
        or set(source_manifest) != EXTERNAL_LIGHTVAE_SOURCE_MANIFEST_KEYS
    ):
        raise LineageError("External LightVAE source_manifest must be a JSON object")
    recorded_source_manifest_path = Path(
        _require_nonempty_string(source_manifest.get("path"), "source_manifest.path")
    ).expanduser()
    if recorded_source_manifest_path.is_symlink():
        raise LineageError("External LightVAE source_manifest.path must not be a symlink")
    source_manifest_path = recorded_source_manifest_path.resolve()
    source_manifest_sha256 = _require_nonempty_string(
        source_manifest.get("sha256"), "source_manifest.sha256"
    )
    _require_equal(
        "External LightVAE source_manifest.sha256",
        sha256_file(source_manifest_path),
        source_manifest_sha256,
    )
    source_manifest_payload = load_json(source_manifest_path)
    manifest_artifact = source_manifest_payload.get("artifact")
    if not isinstance(manifest_artifact, dict):
        raise LineageError("External LightVAE source manifest is missing artifact metadata")
    _require_equal(
        "External LightVAE source manifest artifact.sha256",
        manifest_artifact.get("sha256"),
        artifact_sha256,
    )

    source = sidecar.get("source")
    if not isinstance(source, dict) or set(source) != EXTERNAL_LIGHTVAE_SOURCE_KEYS:
        raise LineageError("External LightVAE source must be a JSON object")
    source_host = _require_nonempty_string(source.get("host"), "source.host")
    source_path = _require_nonempty_string(source.get("path"), "source.path")
    _require_equal(
        "External LightVAE source.artifact_sha256",
        source.get("artifact_sha256"),
        artifact_sha256,
    )
    _require_equal(
        "External LightVAE source.checkpoint_step",
        source.get("checkpoint_step"),
        optimizer_step,
    )
    _require_equal("External LightVAE source.git_sha", source.get("git_sha"), None)
    _require_equal(
        "External LightVAE source.dataset_manifest_sha256",
        source.get("dataset_manifest_sha256"),
        None,
    )
    limitations = source.get("provenance_limitations")
    if (
        not isinstance(limitations, list)
        or not limitations
        or any(not isinstance(item, str) or not item.strip() for item in limitations)
    ):
        raise LineageError(
            "External LightVAE source.provenance_limitations must explicitly list unknown provenance"
        )

    manifest_source = source_manifest_payload.get("source")
    if not isinstance(manifest_source, dict):
        raise LineageError("External LightVAE source manifest is missing source metadata")
    _require_equal(
        "External LightVAE source host", source_host, manifest_source.get("host")
    )
    _require_equal(
        "External LightVAE source path", source_path, manifest_source.get("path")
    )
    manifest_checkpoint = source_manifest_payload.get("source_checkpoint")
    if not isinstance(manifest_checkpoint, dict):
        raise LineageError(
            "External LightVAE source manifest is missing source_checkpoint metadata"
        )
    _require_equal(
        "External LightVAE source manifest checkpoint step",
        manifest_checkpoint.get("global_step"),
        optimizer_step,
    )
    _require_equal(
        "External LightVAE provenance limitations",
        limitations,
        source_manifest_payload.get("provenance_limitations"),
    )

    adoption = sidecar.get("adoption")
    if not isinstance(adoption, dict) or set(adoption) != EXTERNAL_LIGHTVAE_ADOPTION_KEYS:
        raise LineageError("External LightVAE adoption must be a JSON object")
    if git["dirty"]:
        raise LineageError(
            "External LightVAE adoption requires the current code worktree to be clean"
        )
    _require_equal(
        "External LightVAE adoption.git_commit",
        adoption.get("git_commit"),
        git["commit"],
    )
    _require_equal("External LightVAE adoption.git_dirty", adoption.get("git_dirty"), False)
    _require_equal(
        "External LightVAE adoption.dataset_manifest_sha256",
        adoption.get("dataset_manifest_sha256"),
        dataset_manifest_sha256,
    )
    _require_nonempty_string(adoption.get("adopted_at"), "adoption.adopted_at")

    return {
        "lightvae_artifact_origin": EXTERNAL_LIGHTVAE_ORIGIN,
        "lightvae_external_source": source,
        "lightvae_source_manifest": source_manifest,
        "lightvae_adoption": adoption,
    }


def _parse_resolved(items: list[str]) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise LineageError(f"Resolved config entry must be key=value, got {item!r}")
        key, raw_value = item.split("=", 1)
        if not key:
            raise LineageError(f"Resolved config key is empty in {item!r}")
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        resolved[key] = value
    return resolved


def _resolved_sha256(resolved: dict[str, Any]) -> str:
    material = json.dumps(resolved, indent=2, sort_keys=True).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _config_contract_inputs(args: argparse.Namespace, expected_stage: str) -> dict[str, Any]:
    resolved_config_arg = getattr(args, "resolved_config_file", None)
    protocol_contract_arg = getattr(args, "protocol_contract_file", None)
    if not resolved_config_arg and not protocol_contract_arg:
        return {}
    if not resolved_config_arg or not protocol_contract_arg:
        raise LineageError(
            "resolved config and protocol-contract report must be supplied together"
        )
    resolved_config = Path(resolved_config_arg).expanduser().resolve()
    protocol_contract = Path(protocol_contract_arg).expanduser().resolve()
    resolved_sha = sha256_file(resolved_config)
    contract_sha = sha256_file(protocol_contract)
    report = load_json(protocol_contract)
    _require_equal("protocol contract schema_version", report.get("schema_version"), 1)
    _require_equal("protocol contract status", report.get("status"), "validated")
    _require_equal("protocol contract stage", report.get("stage"), expected_stage)
    _require_equal(
        "protocol contract resolved_config_sha256",
        report.get("resolved_config_sha256"),
        resolved_sha,
    )
    return {
        "resolved_hydra_config_path": str(resolved_config),
        "resolved_hydra_config_sha256": resolved_sha,
        "protocol_contract_path": str(protocol_contract),
        "protocol_contract_sha256": contract_sha,
    }


def _storage_contract_inputs(args: argparse.Namespace, expected_stage: str) -> dict[str, Any]:
    report_arg = getattr(args, "storage_contract_file", None)
    if not report_arg:
        return {}
    report_path = Path(report_arg).expanduser().resolve()
    report_sha = sha256_file(report_path)
    report = load_json(report_path)
    _require_equal("storage contract schema_version", report.get("schema_version"), 1)
    _require_equal("storage contract status", report.get("status"), "validated")
    _require_equal("storage contract stage", report.get("stage"), expected_stage)
    _require_equal(
        "storage contract protocol_profile",
        report.get("protocol_profile"),
        args.protocol_profile,
    )
    expected_output_root = Path(args.output).expanduser().resolve().parent
    try:
        report_path.relative_to(expected_output_root)
    except ValueError as exc:
        raise LineageError(
            f"Storage report {report_path} is outside output root {expected_output_root}"
        ) from exc
    output_root = Path(str(report.get("output_root", ""))).expanduser().resolve()
    _require_equal("storage output_root", output_root, expected_output_root)
    _require_equal("storage max_iter", report.get("max_iter"), args.step)
    _require_equal("storage keep_last_full_resume", report.get("keep_last_full_resume"), 1)

    policy = dict(EXPECTED_STORAGE[expected_stage])
    policy["full_resume_interval"] = PROFILE_FULL_RESUME_INTERVALS[
        args.protocol_profile
    ][expected_stage]
    for key, expected in policy.items():
        _require_equal(f"storage {key}", report.get(key), expected)
    profile_final_step = PROFILE_FINAL_STEPS[args.protocol_profile][expected_stage]
    _require_equal("storage profile_final_step", report.get("profile_final_step"), profile_final_step)
    ema_interval = profile_final_step
    _require_equal("storage ema_export_interval", report.get("ema_export_interval"), ema_interval)
    expected_steps = list(range(ema_interval, args.step + 1, ema_interval))
    expected_export_at_end = args.protocol_profile in COMPLETION_PROFILES and (
        expected_stage == "dmd2" or args.step == profile_final_step
    )
    _require_equal(
        "storage ema_export_at_train_end",
        report.get("ema_export_at_train_end"),
        expected_export_at_end,
    )
    if expected_export_at_end and (
        not expected_steps or expected_steps[-1] != args.step
    ):
        expected_steps.append(args.step)
    _require_equal("storage expected_ema_steps", report.get("expected_ema_steps"), expected_steps)
    _require_equal(
        "storage expected_ema_exports",
        report.get("expected_ema_exports"),
        len(expected_steps),
    )
    existing_steps = report.get("existing_ema_steps")
    remaining_steps = report.get("remaining_ema_steps")
    if not isinstance(existing_steps, list) or not all(isinstance(step, int) for step in existing_steps):
        raise LineageError("Storage contract existing_ema_steps must be an integer list")
    if not isinstance(remaining_steps, list) or not all(isinstance(step, int) for step in remaining_steps):
        raise LineageError("Storage contract remaining_ema_steps must be an integer list")
    if existing_steps != sorted(set(existing_steps)):
        raise LineageError("Storage contract existing_ema_steps must be unique and sorted")
    calculated_remaining = sorted(set(expected_steps) - set(existing_steps))
    _require_equal("storage remaining_ema_steps", remaining_steps, calculated_remaining)
    _require_equal(
        "storage existing_ema_exports",
        report.get("existing_ema_exports"),
        len(existing_steps),
    )
    _require_equal(
        "storage remaining_ema_exports",
        report.get("remaining_ema_exports"),
        len(remaining_steps),
    )
    required_free_gib = (
        len(remaining_steps) * policy["ema_export_estimate_gib"]
        + policy["full_checkpoint_estimate_gib"]
        + policy["storage_reserve_gib"]
    )
    _require_equal("storage required_free_gib", report.get("required_free_gib"), required_free_gib)
    available_free_bytes = report.get("available_free_bytes")
    if not isinstance(available_free_bytes, int) or available_free_bytes < required_free_gib * GIB:
        raise LineageError(
            "Storage contract did not record enough available bytes for its required budget"
        )
    return {
        "storage_contract_path": str(report_path),
        "storage_contract_sha256": report_sha,
        "storage_contract": report,
    }


def _common_inputs(args: argparse.Namespace) -> dict[str, Any]:
    data_root = Path(args.data_root).expanduser().resolve()
    if not data_root.is_dir():
        raise LineageError(f"MetaWorld data root does not exist: {data_root}")
    manifest = Path(args.dataset_manifest).expanduser().resolve()
    t5_path = Path(args.t5).expanduser().resolve()
    lightvae_path = Path(args.lightvae).expanduser().resolve()
    lightvae_lineage_path = Path(args.lightvae_lineage).expanduser().resolve()

    dataset_manifest_sha = sha256_file(manifest)
    t5_sha = sha256_file(t5_path)
    lightvae_sidecar, lightvae_sha = verify_artifact_sidecar(
        lightvae_path, lightvae_lineage_path, expected_type="lightvae"
    )
    is_external_lightvae = (
        lightvae_sidecar.get("artifact_origin") == EXTERNAL_LIGHTVAE_ORIGIN
    )
    if not is_external_lightvae:
        _require_equal(
            "LightVAE dataset_manifest_sha256",
            lightvae_sidecar.get("dataset_manifest_sha256"),
            dataset_manifest_sha,
        )
    # LightVAE itself is image-only and may legitimately record ``t5: null``.
    # If its producer did bind a T5 artifact, it must agree; T5 becomes a
    # mandatory lineage edge at the Teacher stage below.
    lightvae_t5_sha = _recorded_sha(lightvae_sidecar, "t5_sha256", "t5")
    if lightvae_t5_sha is not None:
        _require_equal("LightVAE t5_sha256", lightvae_t5_sha, t5_sha)

    git = git_identity(args.code_root, allow_dirty=args.allow_dirty_code)
    external_inputs: dict[str, Any] = {}
    if is_external_lightvae:
        external_inputs = _external_lightvae_inputs(
            lightvae_sidecar,
            lightvae_path,
            lightvae_sha,
            git,
            dataset_manifest_sha,
        )
    else:
        parent_git_commit, parent_git_dirty = _recorded_git(lightvae_sidecar)
        _require_equal("LightVAE git commit", parent_git_commit, git["commit"])
        if parent_git_dirty:
            raise LineageError("Dirty-code LightVAE artifacts are forbidden as canonical parents.")

    return {
        "data_root": str(data_root),
        "dataset_manifest_path": str(manifest),
        "dataset_manifest_sha256": dataset_manifest_sha,
        "t5_path": str(t5_path),
        "t5_sha256": t5_sha,
        "t5": {"path": str(t5_path), "sha256": t5_sha},
        "lightvae_path": str(lightvae_path),
        "lightvae_lineage_path": str(lightvae_lineage_path),
        "parent_lightvae_sha256": lightvae_sha,
        "git": git,
        "git_sha": git["commit"],
        "git_dirty": git["dirty"],
        **external_inputs,
    }


def _merge_or_write(path: Path, candidate: dict[str, Any]) -> None:
    invariant_keys = (
        "schema_version",
        "artifact_type",
        "domain",
        "dataset_manifest_sha256",
        "t5_sha256",
        "parent_lightvae_sha256",
        "parent_teacher_sha256",
        "base_init_sha256",
        "git_sha",
        "git_dirty",
        "trainer",
        "world_size",
        "global_batch_size",
        "seed",
        "protocol_profile",
        *EXTERNAL_LIGHTVAE_LINEAGE_KEYS,
    )
    if path.exists():
        existing = load_json(path)
        for key in invariant_keys:
            _require_equal(f"existing sidecar {key}", existing.get(key), candidate.get(key))
        history = list(existing.get("invocation_history", []))
        invocation = {"step": candidate["step"], "resolved_config": candidate["resolved_config"]}
        if invocation not in history:
            history.append(invocation)
        candidate["invocation_history"] = history
        candidate["artifact_path"] = existing.get("artifact_path")
        candidate["artifact_sha256"] = existing.get("artifact_sha256")
        candidate["artifact_history"] = list(existing.get("artifact_history", []))
    else:
        candidate["invocation_history"] = [
            {"step": candidate["step"], "resolved_config": candidate["resolved_config"]}
        ]
        candidate["artifact_path"] = None
        candidate["artifact_sha256"] = None
        candidate["artifact_history"] = []
    atomic_write_json(path, candidate)


def preflight_teacher(args: argparse.Namespace) -> None:
    common = _common_inputs(args)
    base_path = Path(args.base_init).expanduser().resolve()
    base_sha = sha256_file(base_path)
    resolved_config = _parse_resolved(args.resolved)
    resolved_config.update(_config_contract_inputs(args, "teacher"))
    storage_inputs = _storage_contract_inputs(args, "teacher")
    candidate = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "cosmos_teacher",
        "domain": DOMAIN,
        "artifact_path": None,
        "artifact_sha256": None,
        **common,
        **storage_inputs,
        "base_init_path": str(base_path),
        "base_init_sha256": base_sha,
        "parent_teacher_sha256": None,
        "resolved_config": resolved_config,
        "resolved_config_sha256": _resolved_sha256(resolved_config),
        "step": args.step,
        "trainer": args.trainer,
        "world_size": args.world_size,
        "global_batch_size": args.global_batch_size,
        "seed": args.seed,
        "protocol_profile": args.protocol_profile,
    }
    output = Path(args.output).expanduser().resolve()
    _merge_or_write(output, candidate)
    print(f"[lineage] teacher preflight passed: {output}")


def preflight_dmd2(args: argparse.Namespace) -> None:
    common = _common_inputs(args)
    teacher_path = Path(args.teacher).expanduser().resolve()
    teacher_lineage_path = Path(args.teacher_lineage).expanduser().resolve()
    teacher_sidecar, teacher_sha = verify_artifact_sidecar(
        teacher_path, teacher_lineage_path, expected_type="cosmos_teacher"
    )
    shared_keys = ["dataset_manifest_sha256", "t5_sha256", "parent_lightvae_sha256"]
    if common.get("lightvae_artifact_origin") == EXTERNAL_LIGHTVAE_ORIGIN:
        shared_keys.extend(EXTERNAL_LIGHTVAE_LINEAGE_KEYS)
    for key in shared_keys:
        _require_equal(f"Teacher {key}", teacher_sidecar.get(key), common[key])
    teacher_git_commit, teacher_git_dirty = _recorded_git(teacher_sidecar)
    _require_equal("Teacher git commit", teacher_git_commit, common["git"]["commit"])
    if teacher_git_dirty:
        raise LineageError("Dirty-code Teacher artifacts are forbidden as canonical parents.")

    resolved_config = _parse_resolved(args.resolved)
    resolved_config.update(_config_contract_inputs(args, "dmd2"))
    storage_inputs = _storage_contract_inputs(args, "dmd2")
    candidate = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "cosmos_dmd2",
        "domain": DOMAIN,
        "artifact_path": None,
        "artifact_sha256": None,
        **common,
        **storage_inputs,
        "base_init_path": teacher_sidecar.get("base_init_path"),
        "base_init_sha256": teacher_sidecar.get("base_init_sha256"),
        "parent_teacher_path": str(teacher_path),
        "parent_teacher_lineage_path": str(teacher_lineage_path),
        "parent_teacher_sha256": teacher_sha,
        "resolved_config": resolved_config,
        "resolved_config_sha256": _resolved_sha256(resolved_config),
        "step": args.step,
        "trainer": args.trainer,
        "world_size": args.world_size,
        "global_batch_size": args.global_batch_size,
        "seed": args.seed,
        "protocol_profile": args.protocol_profile,
    }
    output = Path(args.output).expanduser().resolve()
    _merge_or_write(output, candidate)
    print(f"[lineage] DMD2 preflight passed: {output}")


def _numerics_report_inputs(
    report_arg: str | None,
    sidecar: dict[str, Any],
    step: int,
) -> dict[str, Any]:
    if not report_arg:
        return {}
    report_path = Path(report_arg).expanduser().resolve()
    report_sha = sha256_file(report_path)
    report = load_json(report_path)
    expected_stage = {
        "cosmos_teacher": "teacher",
        "cosmos_dmd2": "dmd2",
    }.get(sidecar.get("artifact_type"))
    if expected_stage is None:
        raise LineageError(
            f"Numerics report is unsupported for artifact type {sidecar.get('artifact_type')!r}"
        )
    _require_equal("numerics schema_version", report.get("schema_version"), 1)
    _require_equal("numerics status", report.get("status"), "runtime_validated")
    _require_equal("numerics stage", report.get("stage"), expected_stage)
    _require_equal("numerics trainer_seed", report.get("trainer_seed"), sidecar.get("seed"))
    _require_equal("numerics trainer_max_iter", report.get("trainer_max_iter"), step)
    _require_equal("numerics expected policy", report.get("expected"), EXPECTED_NUMERICS)
    actual = report.get("actual")
    if not isinstance(actual, dict):
        raise LineageError("Numerics runtime report has no actual-state object")
    for key, expected in EXPECTED_NUMERICS.items():
        _require_equal(f"numerics actual.{key}", actual.get(key), expected)
    _require_equal("numerics actual.cudnn_allow_tf32", actual.get("cudnn_allow_tf32"), True)
    _require_equal(
        "numerics actual.cuda_matmul_allow_tf32",
        actual.get("cuda_matmul_allow_tf32"),
        True,
    )
    _require_equal(
        "numerics actual.deterministic_warn_only",
        actual.get("deterministic_warn_only"),
        False,
    )
    runtime = report.get("runtime")
    if not isinstance(runtime, dict):
        raise LineageError("Numerics runtime report has no runtime object")
    _require_equal("numerics runtime.world_size", runtime.get("world_size"), sidecar.get("world_size"))
    return {
        "numerics_runtime_report_path": str(report_path),
        "numerics_runtime_report_sha256": report_sha,
        "numerics_runtime": runtime,
        "numerics_policy": actual,
    }


def _retention_report_inputs(
    report_arg: str | None,
    sidecar: dict[str, Any],
    step: int,
    *,
    require_paper_final: bool,
) -> dict[str, Any]:
    if not report_arg:
        return {}
    expected_stage = {
        "cosmos_teacher": "teacher",
        "cosmos_dmd2": "dmd2",
    }.get(sidecar.get("artifact_type"))
    if expected_stage is None:
        raise LineageError(
            f"Retention report is unsupported for artifact type {sidecar.get('artifact_type')!r}"
        )
    storage = sidecar.get("storage_contract")
    if not isinstance(storage, dict):
        raise LineageError("Checkpoint retention requires a validated storage preflight contract")
    report_path = Path(report_arg).expanduser().resolve()
    report_sha = sha256_file(report_path)
    report = load_json(report_path)
    _require_equal("retention schema_version", report.get("schema_version"), 1)
    _require_equal("retention status", report.get("status"), "runtime_validated")
    _require_equal("retention stage", report.get("stage"), expected_stage)
    _require_equal("retention trainer_max_iter", report.get("trainer_max_iter"), step)
    _require_equal("retention final_iteration", report.get("final_iteration"), step)
    _require_equal("retention latest_resume_step", report.get("latest_resume_step"), step)
    _require_equal("retention keep_last", report.get("keep_last"), 1)
    world_size = sidecar.get("world_size")
    if not isinstance(world_size, int) or isinstance(world_size, bool) or world_size <= 0:
        raise LineageError("Artifact sidecar has invalid world_size for rank-local resume")
    _require_equal("retention rank_local_world_size", report.get("rank_local_world_size"), world_size)

    policy = EXPECTED_STORAGE[expected_stage]
    for key in (
        "full_checkpoint_estimate_gib",
        "ema_export_estimate_gib",
        "storage_reserve_gib",
    ):
        _require_equal(f"retention {key}", report.get(key), policy[key])
    preserve_steps = report.get("preserve_steps")
    if not isinstance(preserve_steps, list) or not all(isinstance(value, int) for value in preserve_steps):
        raise LineageError("Retention preserve_steps must be an integer list")
    if preserve_steps != sorted(set(preserve_steps)):
        raise LineageError("Retention preserve_steps must be unique and sorted")
    if require_paper_final and step not in preserve_steps:
        raise LineageError("Completion requires the final paper step in retention preserve_steps")
    retained_steps = report.get("retained_full_resume_steps")
    if not isinstance(retained_steps, list) or not all(isinstance(value, int) for value in retained_steps):
        raise LineageError("Retention retained_full_resume_steps must be an integer list")
    if retained_steps != sorted(set(retained_steps)):
        raise LineageError("Retention retained_full_resume_steps must be unique and sorted")
    if step not in retained_steps:
        raise LineageError("Retention report does not retain the final latest resume state")
    unexpected_retained = sorted(set(retained_steps) - ({step} | set(preserve_steps)))
    if unexpected_retained:
        raise LineageError(f"Retention report contains unexpected full states: {unexpected_retained}")

    output_root = Path(str(storage.get("output_root", ""))).expanduser().resolve()
    checkpoint_root = Path(str(report.get("checkpoint_root", ""))).expanduser().resolve()
    expected_checkpoint_root = (report_path.parent.parent / "checkpoints").resolve()
    _require_equal("retention checkpoint_root", checkpoint_root, expected_checkpoint_root)
    try:
        checkpoint_root.relative_to(output_root)
    except ValueError as exc:
        raise LineageError(
            f"Retention checkpoint root {checkpoint_root} is outside storage output root {output_root}"
        ) from exc
    if not checkpoint_root.is_dir():
        raise LineageError(f"Retention checkpoint root does not exist: {checkpoint_root}")
    quarantines = sorted(
        path.name
        for pattern in (".resume_prune_*", ".orphan_quarantine_*")
        for path in checkpoint_root.glob(pattern)
        if path.exists()
    )
    if quarantines:
        raise LineageError(f"Interrupted retention quarantine remains: {quarantines}")

    actual_full_steps: list[int] = []
    actual_rank_local_manifests: list[dict[str, Any]] = []
    for iteration_path in checkpoint_root.glob("iter_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]"):
        if not iteration_path.is_dir() or iteration_path.is_symlink():
            raise LineageError(f"Checkpoint iteration must be a regular directory: {iteration_path}")
        iteration_step = int(iteration_path.name.removeprefix("iter_"))
        present_heavy = [key for key in HEAVY_STATE_KEYS if (iteration_path / key).exists()]
        if not present_heavy:
            continue
        if present_heavy != list(HEAVY_STATE_KEYS):
            raise LineageError(
                f"Partial heavy checkpoint state remains at {iteration_path}: {present_heavy}"
            )
        for key in HEAVY_STATE_KEYS:
            state_path = iteration_path / key
            if not state_path.is_dir() or state_path.is_symlink() or not (state_path / ".metadata").is_file():
                raise LineageError(f"Incomplete DCP state remains at {state_path}")
        _validate_rank_local_resume_artifacts(
            iteration_path / "trainer",
            step=iteration_step,
            world_size=world_size,
        )
        actual_rank_local_manifests.append(
            {
                "step": iteration_step,
                "world_size": world_size,
                "manifest_sha256": sha256_file(
                    iteration_path / "trainer" / RANK_LOCAL_MANIFEST
                ),
            }
        )
        actual_full_steps.append(iteration_step)
    _require_equal("retention actual full steps", sorted(actual_full_steps), retained_steps)
    _require_equal(
        "retention rank-local manifest records",
        report.get("retained_rank_local_manifests"),
        sorted(actual_rank_local_manifests, key=lambda value: value["step"]),
    )

    actual_ema_steps: list[int] = []
    for ema_path in output_root.rglob("model_ema_bf16.pt"):
        if not ema_path.is_file() or ema_path.is_symlink() or not ema_path.parent.name.startswith("iter_"):
            raise LineageError(f"Invalid retained EMA export: {ema_path}")
        actual_ema_steps.append(int(ema_path.parent.name.removeprefix("iter_")))
    if len(actual_ema_steps) != len(set(actual_ema_steps)):
        raise LineageError(f"Duplicate retained EMA export steps: {sorted(actual_ema_steps)}")
    _require_equal(
        "retention actual EMA steps",
        sorted(actual_ema_steps),
        storage.get("expected_ema_steps"),
    )

    pruned_records = report.get("pruned_resume_states")
    if not isinstance(pruned_records, list):
        raise LineageError("Retention pruned_resume_states must be a list")
    for record in pruned_records:
        if not isinstance(record, dict):
            raise LineageError("Retention prune record must be an object")
        if record.get("removed_state_keys") != list(HEAVY_STATE_KEYS):
            raise LineageError(f"Incomplete retention prune record: {record!r}")
        expected_removed_rank_local = [
            *(f"rank_local_state_rank_{rank:05d}.pt" for rank in range(world_size)),
            RANK_LOCAL_MANIFEST,
            RANK_LOCAL_MANIFEST_HASH,
        ]
        if record.get("removed_rank_local_resume_artifacts") != expected_removed_rank_local:
            raise LineageError(f"Incomplete rank-local prune record: {record!r}")
        pruned_manifest_sha = record.get("rank_local_manifest_sha256")
        if (
            not isinstance(pruned_manifest_sha, str)
            or len(pruned_manifest_sha) != 64
            or any(character not in "0123456789abcdef" for character in pruned_manifest_sha)
        ):
            raise LineageError(f"Invalid pruned rank-local manifest digest: {record!r}")
        if not isinstance(record.get("step"), int) or record["step"] in retained_steps:
            raise LineageError(f"Invalid retention prune step: {record!r}")
    orphan_recoveries = report.get("orphan_recoveries", [])
    if not isinstance(orphan_recoveries, list):
        raise LineageError("Retention orphan_recoveries must be a list")
    for event in orphan_recoveries:
        if not isinstance(event, dict):
            raise LineageError(f"Invalid orphan recovery event: {event!r}")
        if event.get("status") not in {
            "removed_after_audit",
            "removed_after_restart_audit",
        }:
            raise LineageError(f"Unfinished checkpoint orphan recovery: {event!r}")
        if not isinstance(event.get("step"), int) or not isinstance(event.get("quarantine_name"), str):
            raise LineageError(f"Invalid checkpoint orphan recovery identity: {event!r}")
        inventory = event.get("inventory")
        if not isinstance(inventory, list) or not all(
            isinstance(item, dict)
            and isinstance(item.get("path"), str)
            and isinstance(item.get("size_bytes"), int)
            and item["size_bytes"] >= 0
            for item in inventory
        ):
            raise LineageError(f"Invalid checkpoint orphan recovery inventory: {event!r}")
    return {
        "checkpoint_retention_report_path": str(report_path),
        "checkpoint_retention_report_sha256": report_sha,
        "checkpoint_retention_policy": {
            "keep_last": 1,
            "preserve_steps": preserve_steps,
            "retained_full_resume_steps": retained_steps,
            "retained_rank_local_manifests": report["retained_rank_local_manifests"],
            "pruned_resume_states": pruned_records,
            "orphan_recoveries": orphan_recoveries,
        },
    }


def seal(args: argparse.Namespace) -> None:
    lineage_path = Path(args.lineage).expanduser().resolve()
    sidecar = load_json(lineage_path)
    _require_domain(sidecar, lineage_path)
    completion_output = getattr(args, "completion_output", None)
    if completion_output:
        expected_stage = {
            "cosmos_teacher": "teacher",
            "cosmos_dmd2": "dmd2",
        }.get(sidecar.get("artifact_type"))
        profile = sidecar.get("protocol_profile")
        if expected_stage is None or profile not in PROFILE_FINAL_STEPS:
            raise LineageError(
                "completion requires a known Cosmos stage and protocol profile"
            )
        if profile not in COMPLETION_PROFILES:
            raise LineageError(
                f"completion is forbidden for non-paper protocol profile {profile!r}"
            )
        profile_final_step = PROFILE_FINAL_STEPS[profile][expected_stage]
        _require_equal("completion profile-final step", args.step, profile_final_step)
        _require_equal("completion lineage step", sidecar.get("step"), profile_final_step)
    artifact_path = Path(args.artifact).expanduser().resolve()
    artifact_sha = sha256_file(artifact_path)
    numerics_inputs = _numerics_report_inputs(
        getattr(args, "numerics_report_file", None),
        sidecar,
        args.step,
    )
    retention_inputs = _retention_report_inputs(
        getattr(args, "checkpoint_retention_report_file", None),
        sidecar,
        args.step,
        require_paper_final=bool(completion_output),
    )
    completion_inputs: dict[str, Any] = {}
    if completion_output:
        if not numerics_inputs:
            raise LineageError("completion sidecar requires a validated numerics runtime report")
        if not retention_inputs:
            raise LineageError("completion sidecar requires a validated checkpoint-retention report")
        if not sidecar.get("storage_contract_sha256"):
            raise LineageError("completion sidecar requires a validated storage preflight contract")
        resolved_config_arg = getattr(args, "resolved_config_file", None)
        protocol_contract_arg = getattr(args, "protocol_contract_file", None)
        if not resolved_config_arg or not protocol_contract_arg:
            raise LineageError(
                "completion sidecar requires resolved config and protocol-contract report"
            )
        resolved_config = Path(resolved_config_arg).expanduser().resolve()
        protocol_contract = Path(protocol_contract_arg).expanduser().resolve()
        resolved_sha = sha256_file(resolved_config)
        contract_sha = sha256_file(protocol_contract)
        recorded = sidecar.get("resolved_config", {})
        _require_equal(
            "completion resolved_hydra_config_sha256",
            resolved_sha,
            recorded.get("resolved_hydra_config_sha256"),
        )
        _require_equal(
            "completion protocol_contract_sha256",
            contract_sha,
            recorded.get("protocol_contract_sha256"),
        )
        completion_inputs = {
            "resolved_config": resolved_config,
            "protocol_contract": protocol_contract,
            "resolved_sha": resolved_sha,
            "contract_sha": contract_sha,
        }
    history = list(sidecar.get("artifact_history", []))
    record = {
        "artifact_path": str(artifact_path),
        "artifact_sha256": artifact_sha,
        "step": args.step,
    }
    if record not in history:
        history.append(record)
    sidecar["artifact_path"] = str(artifact_path)
    sidecar["artifact_sha256"] = artifact_sha
    sidecar["artifact_history"] = history
    sidecar["step"] = args.step
    sidecar.update(numerics_inputs)
    sidecar.update(retention_inputs)
    atomic_write_json(lineage_path, sidecar)
    artifact_sidecar = Path(f"{artifact_path}.lineage.json")
    atomic_write_json(artifact_sidecar, sidecar)
    if completion_output:
        resolved_config = completion_inputs["resolved_config"]
        protocol_contract = completion_inputs["protocol_contract"]
        resolved_sha = completion_inputs["resolved_sha"]
        contract_sha = completion_inputs["contract_sha"]
        completion_path = Path(completion_output).expanduser().resolve()
        completion = {
            "schema_version": 1,
            "status": "complete",
            "stage": sidecar["artifact_type"],
            "domain": sidecar["domain"],
            "step": args.step,
            "artifact_path": str(artifact_path),
            "artifact_sha256": artifact_sha,
            "artifact_lineage_path": str(artifact_sidecar),
            "lineage_sha256": sha256_file(artifact_sidecar),
            "resolved_config_path": str(resolved_config),
            "resolved_config_sha256": resolved_sha,
            "protocol_contract_path": str(protocol_contract),
            "protocol_contract_sha256": contract_sha,
            "storage_contract_path": sidecar["storage_contract_path"],
            "storage_contract_sha256": sidecar["storage_contract_sha256"],
            "storage_contract": sidecar["storage_contract"],
            "checkpoint_retention_report_path": retention_inputs[
                "checkpoint_retention_report_path"
            ],
            "checkpoint_retention_report_sha256": retention_inputs[
                "checkpoint_retention_report_sha256"
            ],
            "checkpoint_retention_policy": retention_inputs[
                "checkpoint_retention_policy"
            ],
            "numerics_runtime_report_path": numerics_inputs[
                "numerics_runtime_report_path"
            ],
            "numerics_runtime_report_sha256": numerics_inputs[
                "numerics_runtime_report_sha256"
            ],
            "numerics_policy": numerics_inputs["numerics_policy"],
            "numerics_runtime": numerics_inputs["numerics_runtime"],
            "git_sha": sidecar.get("git_sha"),
            "protocol_profile": sidecar.get("protocol_profile"),
            "seed": sidecar.get("seed"),
            "world_size": sidecar.get("world_size"),
            "global_batch_size": sidecar.get("global_batch_size"),
        }
        atomic_write_json(completion_path, completion)
        print(f"[lineage] completion sidecar -> {completion_path}")
    print(f"[lineage] sealed {artifact_sha} -> {artifact_sidecar}")


def check(args: argparse.Namespace) -> None:
    sidecar, digest = verify_artifact_sidecar(args.artifact, args.lineage, args.artifact_type)
    print(
        json.dumps(
            {
                "artifact_type": sidecar["artifact_type"],
                "domain": sidecar["domain"],
                "artifact_sha256": digest,
            },
            sort_keys=True,
        )
    )


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--t5", required=True)
    parser.add_argument("--lightvae", required=True)
    parser.add_argument("--lightvae-lineage", required=True)
    parser.add_argument("--code-root", required=True)
    parser.add_argument("--allow-dirty-code", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--trainer", required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--global-batch-size", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--protocol-profile",
        choices=tuple(PROFILE_FINAL_STEPS),
        required=True,
    )
    parser.add_argument("--resolved", action="append", default=[])
    parser.add_argument("--resolved-config-file")
    parser.add_argument("--protocol-contract-file")
    parser.add_argument("--storage-contract-file")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    teacher = commands.add_parser("preflight-teacher")
    _add_common(teacher)
    teacher.add_argument("--base-init", required=True)
    teacher.set_defaults(func=preflight_teacher)

    dmd2 = commands.add_parser("preflight-dmd2")
    _add_common(dmd2)
    dmd2.add_argument("--teacher", required=True)
    dmd2.add_argument("--teacher-lineage", required=True)
    dmd2.set_defaults(func=preflight_dmd2)

    seal_parser = commands.add_parser("seal")
    seal_parser.add_argument("--lineage", required=True)
    seal_parser.add_argument("--artifact", required=True)
    seal_parser.add_argument("--step", type=int, required=True)
    seal_parser.add_argument("--resolved-config-file")
    seal_parser.add_argument("--protocol-contract-file")
    seal_parser.add_argument("--numerics-report-file")
    seal_parser.add_argument("--checkpoint-retention-report-file")
    seal_parser.add_argument("--completion-output")
    seal_parser.set_defaults(func=seal)

    check_parser = commands.add_parser("check")
    check_parser.add_argument("--artifact", required=True)
    check_parser.add_argument("--lineage", required=True)
    check_parser.add_argument("--artifact-type", required=True)
    check_parser.set_defaults(func=check)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        args.func(args)
        return 0
    except LineageError as exc:
        print(f"lineage error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
