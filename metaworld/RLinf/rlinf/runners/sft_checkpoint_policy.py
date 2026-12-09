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

"""Atomic, tiered checkpoints for the canonical WM4VLA OpenPI SFT run.

The training checkpoint (FSDP model, optimizer, scheduler, and RNG state) is
not the same artifact as the consolidated weights consumed by evaluation.  A
single policy keeps those two meanings explicit and prevents every periodic
save from materializing another multi-gigabyte ``full_weights.pt`` file.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

CHECKPOINT_CONTRACT = "wm4vla-pi05-sft-checkpoint-v1"
POLICY_CONTRACT = "wm4vla-pi05-sft-tiered-v1"
SAMPLE_EQUIVALENT_POLICY_CONTRACT = (
    "wm4vla-pi05-sft-sample-equivalent-8gpu-v1"
)
PROBE_POLICY_CONTRACT = "wm4vla-pi05-sft-engineering-probe-v1"
POINTER_CONTRACT = "wm4vla-pi05-sft-checkpoint-pointer-v1"
PROBE_STATUS_CONTRACT = "wm4vla-pi05-sft-engineering-probe-status-v1"
PAPER_EXPERIMENT_STATUS = "paper"
SAMPLE_EQUIVALENT_EXPERIMENT_STATUS = "sample_equivalent_8gpu"
PROBE_EXPERIMENT_STATUS = "non_paper_engineering_probe"


@dataclass(frozen=True)
class LoadedCheckpoint:
    """A validated checkpoint and its immutable manifest identity."""

    path: Path
    manifest: dict[str, Any]
    manifest_sha256: str


@dataclass(frozen=True)
class WM4VLASFTCheckpointPolicy:
    """Validated storage policy for paper, sample-equivalent, or probe runs."""

    contract: str
    experiment_status: str
    paper_registry_eligible: bool
    save_interval: int
    optimizer_steps: int
    keep_last_resume: int
    full_weights_steps: tuple[int, ...]
    paper_eval_step: int | None
    probe_stop_after_updates: int | None

    @classmethod
    def from_config(
        cls, cfg: DictConfig, *, required: bool = False
    ) -> "WM4VLASFTCheckpointPolicy | None":
        """Parse and validate ``runner.checkpoint_policy``.

        The exact values are intentionally fixed for the canonical experiment;
        changing a GPU model must not silently change persistence or checkpoint
        selection semantics.
        """

        raw_cfg = OmegaConf.select(cfg, "runner.checkpoint_policy")
        if raw_cfg is None:
            if required:
                raise ValueError(
                    "Canonical WM4VLA SFT requires runner.checkpoint_policy."
                )
            return None
        raw = OmegaConf.to_container(raw_cfg, resolve=True)
        if not isinstance(raw, dict):
            raise ValueError("runner.checkpoint_policy must be a mapping.")
        policy_contract = raw.get("contract")
        if policy_contract not in {
            POLICY_CONTRACT,
            SAMPLE_EQUIVALENT_POLICY_CONTRACT,
            PROBE_POLICY_CONTRACT,
        }:
            raise ValueError(
                f"Unsupported WM4VLA checkpoint policy: {policy_contract!r}."
            )
        if raw.get("schema_version") != 1:
            raise ValueError("Unsupported WM4VLA checkpoint policy schema.")
        if raw.get("atomic_directory_commit") is not True:
            raise ValueError(
                "Canonical checkpoints require atomic_directory_commit=true."
            )
        if raw.get("fsync_before_commit") is not True:
            raise ValueError("Canonical checkpoints require fsync_before_commit=true.")

        save_interval = _positive_int(cfg.runner.get("save_interval"), "save_interval")
        optimizer_steps = _positive_int(
            cfg.runner.get("optimizer_steps"), "optimizer_steps"
        )
        keep_last_resume = _positive_int(
            raw.get("keep_last_resume"), "keep_last_resume"
        )
        full_weights_raw = raw.get("full_weights_steps")
        if not isinstance(full_weights_raw, list) or not full_weights_raw:
            raise ValueError("checkpoint_policy.full_weights_steps must be a list.")
        full_weights_steps = tuple(
            _positive_int(step, "full_weights_steps") for step in full_weights_raw
        )
        if tuple(sorted(set(full_weights_steps))) != full_weights_steps:
            raise ValueError("full_weights_steps must be sorted and unique.")
        actual_common = {
            "save_interval": save_interval,
            "optimizer_steps": optimizer_steps,
            "keep_last_resume": keep_last_resume,
            "full_weights_steps": full_weights_steps,
        }
        if policy_contract == POLICY_CONTRACT:
            expected_common = {
                "save_interval": 500,
                "optimizer_steps": 30_000,
                "keep_last_resume": 2,
                "full_weights_steps": (30_000,),
            }
            paper_eval_step = _positive_int(
                raw.get("paper_eval_step"), "paper_eval_step"
            )
            if raw.get("experiment_status") != PAPER_EXPERIMENT_STATUS:
                raise ValueError(
                    "Paper checkpoint policy requires experiment_status='paper'."
                )
            if raw.get("paper_registry_eligible") is not True:
                raise ValueError(
                    "Paper checkpoint policy requires paper_registry_eligible=true."
                )
            if cfg.runner.get("probe_stop_after_updates") is not None:
                raise ValueError(
                    "Paper checkpoint policy forbids probe_stop_after_updates."
                )
            if actual_common != expected_common or paper_eval_step != 30_000:
                raise ValueError(
                    "Canonical WM4VLA checkpoint policy differs from the paper "
                    "contract: "
                    f"actual={actual_common | {'paper_eval_step': paper_eval_step}}, "
                    f"expected={expected_common | {'paper_eval_step': 30_000}}."
                )
            return cls(
                contract=POLICY_CONTRACT,
                experiment_status=PAPER_EXPERIMENT_STATUS,
                paper_registry_eligible=True,
                paper_eval_step=paper_eval_step,
                probe_stop_after_updates=None,
                **actual_common,
            )

        if policy_contract == SAMPLE_EQUIVALENT_POLICY_CONTRACT:
            expected_common = {
                "save_interval": 250,
                "optimizer_steps": 15_000,
                "keep_last_resume": 2,
                "full_weights_steps": (15_000,),
            }
            if (
                raw.get("experiment_status")
                != SAMPLE_EQUIVALENT_EXPERIMENT_STATUS
            ):
                raise ValueError(
                    "Eight-GPU sample-equivalent checkpoint policy requires "
                    "experiment_status='sample_equivalent_8gpu'."
                )
            if raw.get("paper_registry_eligible") is not False:
                raise ValueError(
                    "Eight-GPU sample-equivalent checkpoint policy requires "
                    "paper_registry_eligible=false."
                )
            if raw.get("paper_eval_step") is not None:
                raise ValueError(
                    "Eight-GPU sample-equivalent checkpoint policy forbids "
                    "paper_eval_step; this run is evaluable but is not the exact "
                    "four-GPU paper optimizer trajectory."
                )
            if cfg.runner.get("probe_stop_after_updates") is not None:
                raise ValueError(
                    "Eight-GPU sample-equivalent checkpoint policy forbids "
                    "probe_stop_after_updates."
                )
            if actual_common != expected_common:
                raise ValueError(
                    "Eight-GPU WM4VLA sample-equivalent checkpoint policy "
                    f"changed: actual={actual_common}, expected={expected_common}."
                )
            return cls(
                contract=SAMPLE_EQUIVALENT_POLICY_CONTRACT,
                experiment_status=SAMPLE_EQUIVALENT_EXPERIMENT_STATUS,
                paper_registry_eligible=False,
                paper_eval_step=None,
                probe_stop_after_updates=None,
                **actual_common,
            )

        expected_common = {
            "save_interval": 20,
            "optimizer_steps": 100,
            "keep_last_resume": 2,
            "full_weights_steps": (100,),
        }
        if raw.get("experiment_status") != PROBE_EXPERIMENT_STATUS:
            raise ValueError(
                "Engineering probe requires "
                "experiment_status='non_paper_engineering_probe'."
            )
        if raw.get("paper_registry_eligible") is not False:
            raise ValueError(
                "Engineering probe requires paper_registry_eligible=false."
            )
        if raw.get("paper_eval_step") is not None:
            raise ValueError("Engineering probe forbids paper_eval_step.")
        probe_stop_after_updates = _positive_int(
            cfg.runner.get("probe_stop_after_updates"),
            "probe_stop_after_updates",
        )
        if actual_common != expected_common or probe_stop_after_updates != 20:
            raise ValueError(
                "WM4VLA engineering probe differs from its sealed non-paper "
                "contract: "
                f"actual={actual_common | {'probe_stop_after_updates': probe_stop_after_updates}}, "
                f"expected={expected_common | {'probe_stop_after_updates': 20}}."
            )
        return cls(
            contract=PROBE_POLICY_CONTRACT,
            experiment_status=PROBE_EXPERIMENT_STATUS,
            paper_registry_eligible=False,
            paper_eval_step=None,
            probe_stop_after_updates=probe_stop_after_updates,
            **actual_common,
        )

    def saves_full_weights(self, step: int) -> bool:
        """Return whether ``step`` materializes consolidated eval weights."""

        return int(step) in self.full_weights_steps

    def is_paper_eval(self, step: int) -> bool:
        """Return whether ``step`` is the predeclared paper checkpoint."""

        return self.paper_eval_step is not None and int(step) == self.paper_eval_step

    def reaches_execution_stop(self, step: int) -> bool:
        """Return whether a completed checkpoint permits the probe to exit."""

        return (
            self.experiment_status == PROBE_EXPERIMENT_STATUS
            and self.probe_stop_after_updates is not None
            and int(step) == self.probe_stop_after_updates
        )


def resolve_resume_checkpoint(path_raw: str | os.PathLike[str]) -> Path:
    """Resolve either a checkpoint directory or ``latest_resume.json`` pointer."""

    path = Path(path_raw).expanduser()
    if path.is_dir():
        return path.resolve()
    pointer = _read_resume_pointer(path)
    relative = pointer.get("checkpoint")
    if (
        not isinstance(relative, str)
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
    ):
        raise ValueError(f"Unsafe checkpoint pointer target: {relative!r}")
    target = (path.parent / relative).resolve()
    if target.parent != path.parent.resolve():
        raise ValueError(f"Checkpoint pointer escapes its directory: {path}")
    return target


def load_complete_checkpoint(
    checkpoint_path: str | os.PathLike[str],
    *,
    cfg: DictConfig | None = None,
) -> LoadedCheckpoint:
    """Validate completion, inventory, and optional scientific resume fields."""

    source_path = Path(checkpoint_path).expanduser()
    pointer = None if source_path.is_dir() else _read_resume_pointer(source_path)
    path = resolve_resume_checkpoint(source_path)
    manifest_path = path / "checkpoint_manifest.json"
    complete_path = path / "COMPLETE.json"
    for required_path in (manifest_path, complete_path):
        if required_path.is_symlink() or not required_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint is not atomically complete; missing {required_path}."
            )
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    try:
        manifest = json.loads(manifest_bytes)
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid checkpoint metadata under {path}") from exc
    if manifest.get("schema_version") != 1:
        raise ValueError(f"Unsupported checkpoint manifest schema under {path}")
    if manifest.get("contract") != CHECKPOINT_CONTRACT:
        raise ValueError(f"Unsupported checkpoint contract under {path}")
    experiment_status = manifest.get("experiment_status")
    paper_registry_eligible = manifest.get("paper_registry_eligible")
    if experiment_status == PAPER_EXPERIMENT_STATUS:
        if paper_registry_eligible is not True:
            raise ValueError(f"Paper checkpoint eligibility is inconsistent: {path}")
    elif experiment_status in {
        SAMPLE_EQUIVALENT_EXPERIMENT_STATUS,
        PROBE_EXPERIMENT_STATUS,
    }:
        if paper_registry_eligible is not False:
            raise ValueError(
                f"Non-paper checkpoint eligibility is inconsistent: {path}"
            )
        if manifest.get("paper_eval_checkpoint") is not False:
            raise ValueError(
                f"Non-paper checkpoint may not be a paper-eval checkpoint: {path}"
            )
    else:
        raise ValueError(f"Unknown checkpoint experiment_status under {path}")
    if complete != {
        "contract": CHECKPOINT_CONTRACT,
        "experiment_status": manifest.get("experiment_status"),
        "manifest_sha256": manifest_sha256,
        "paper_registry_eligible": manifest.get("paper_registry_eligible"),
        "status": "complete",
    }:
        raise ValueError(f"Checkpoint completion marker does not match {path}")
    if pointer is not None:
        if pointer.get("checkpoint_manifest_sha256") != manifest_sha256:
            raise ValueError(
                f"Resume pointer manifest identity is stale: {source_path}"
            )
        if pointer.get("optimizer_updates_completed") != manifest.get(
            "optimizer_updates_completed"
        ):
            raise ValueError(f"Resume pointer optimizer step is stale: {source_path}")
        for field in (
            "experiment_status",
            "paper_registry_eligible",
            "optimizer_updates_target",
        ):
            if pointer.get(field) != manifest.get(field):
                raise ValueError(f"Resume pointer {field} is stale: {source_path}")

    step = _positive_int(
        manifest.get("optimizer_updates_completed"),
        "optimizer_updates_completed",
    )
    if path.name != f"global_step_{step}":
        raise ValueError(
            f"Checkpoint directory/optimizer step mismatch: {path.name}, {step}."
        )
    _validate_inventory(path, manifest)
    if cfg is not None:
        _validate_resume_scientific_contract(manifest, cfg)
    return LoadedCheckpoint(path, manifest, manifest_sha256)


def build_checkpoint_manifest(
    staging_path: Path,
    cfg: DictConfig,
    *,
    step: int,
    full_weights: bool,
    paper_eval: bool,
    resume_lineage: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build metadata after all ranks finish writing a staged checkpoint."""

    actor_path = staging_path / "actor"
    dcp_path = actor_path / "dcp_checkpoint"
    metadata_path = dcp_path / ".metadata"
    distcp_paths = sorted(dcp_path.glob("*.distcp"))
    if metadata_path.is_symlink() or not metadata_path.is_file() or not distcp_paths:
        raise FileNotFoundError(
            f"Staged checkpoint has no complete FSDP DCP state: {dcp_path}"
        )

    wm_cfg = OmegaConf.select(cfg, "actor.model.wm4vla_train")
    world_size = int(wm_cfg.get("expected_world_size", -1))
    expected_rng_names = {
        f"data_rng_state.rank_{rank:05d}.pt" for rank in range(world_size)
    }
    actual_rng_names = {
        path.name for path in actor_path.glob("data_rng_state.rank_*.pt")
    }
    if actual_rng_names != expected_rng_names:
        raise ValueError(
            "Checkpoint rank-local data/RNG states are incomplete: "
            f"actual={sorted(actual_rng_names)}, expected={sorted(expected_rng_names)}."
        )

    full_weights_path = actor_path / "model_state_dict/full_weights.pt"
    if full_weights != full_weights_path.is_file() or full_weights_path.is_symlink():
        raise ValueError(
            "Consolidated-weight presence does not match the tiered checkpoint "
            f"policy at optimizer step {step}."
        )

    inventory = _build_inventory(actor_path)
    identity_payload = {
        "contract": CHECKPOINT_CONTRACT,
        "checkpoint_policy_contract": str(cfg.runner.checkpoint_policy.contract),
        "experiment_status": str(cfg.runner.checkpoint_policy.experiment_status),
        "optimizer_updates_completed": int(step),
        "optimizer_updates_target": int(cfg.runner.optimizer_steps),
        "actor_seed": int(cfg.actor.seed),
        "offline_code_git_commit": str(
            wm_cfg.expected_provenance.code_git_commit
        ),
        "training_code_git_commit": str(
            wm_cfg.get(
                "training_code_git_commit",
                wm_cfg.expected_provenance.code_git_commit,
            )
        ),
        "offline_manifest_index_sha256": str(wm_cfg.manifest_index_sha256),
        "base_policy_checkpoint_sha256": str(wm_cfg.base_policy_checkpoint_sha256),
    }
    checkpoint_id = hashlib.sha256(_canonical_json_bytes(identity_payload)).hexdigest()
    accumulation = (
        int(cfg.actor.global_batch_size)
        // int(cfg.actor.micro_batch_size)
        // world_size
    )
    precision_cfg = OmegaConf.to_container(wm_cfg.precision_contract, resolve=True)
    numerics_cfg = OmegaConf.to_container(wm_cfg.numerics_contract, resolve=True)
    policy_cfg = OmegaConf.to_container(cfg.runner.checkpoint_policy, resolve=True)
    if not isinstance(policy_cfg, dict):  # pragma: no cover - validated upstream
        raise ValueError("runner.checkpoint_policy must be a mapping.")
    experiment_status = str(policy_cfg["experiment_status"])
    paper_registry_eligible = bool(policy_cfg["paper_registry_eligible"])
    is_probe_final = experiment_status == PROBE_EXPERIMENT_STATUS and int(step) == int(
        cfg.runner.optimizer_steps
    )
    if paper_eval:
        checkpoint_kind = "resume+paper_eval"
    elif (
        experiment_status == SAMPLE_EQUIVALENT_EXPERIMENT_STATUS
        and int(step) == int(cfg.runner.optimizer_steps)
    ):
        checkpoint_kind = "resume+sample_equivalent_eval"
    elif is_probe_final:
        checkpoint_kind = "resume+non_paper_engineering_probe_final"
    else:
        checkpoint_kind = "resume"
    return {
        "schema_version": 1,
        "contract": CHECKPOINT_CONTRACT,
        "checkpoint_id": checkpoint_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_kind": checkpoint_kind,
        "checkpoint_policy_contract": str(policy_cfg["contract"]),
        "experiment_status": experiment_status,
        "paper_registry_eligible": paper_registry_eligible,
        "optimizer_updates_completed": int(step),
        "scheduler_updates_completed": int(step),
        "optimizer_updates_target": int(cfg.runner.optimizer_steps),
        "trainer": "RLinf.SFTRunner+PyTorch.FSDP.full_shard",
        "world_size": world_size,
        "per_device_batch": int(cfg.actor.micro_batch_size),
        "gradient_accumulation": accumulation,
        "global_batch": int(cfg.actor.global_batch_size),
        "actor_seed": int(cfg.actor.seed),
        "save_interval": int(cfg.runner.save_interval),
        "execution_stop_after_updates": cfg.runner.get(
            "probe_stop_after_updates", None
        ),
        "has_resume_state": True,
        "has_full_weights": bool(full_weights),
        "paper_eval_checkpoint": bool(paper_eval),
        "precision_contract": precision_cfg,
        "numerics_contract": numerics_cfg,
        "optimizer_scheduler_contract": _optimizer_scheduler_contract(cfg),
        "data_lineage_contract": _data_lineage_contract(cfg),
        "resume_lineage": resume_lineage,
        "inventory": inventory,
    }


def commit_staged_checkpoint(staging_path: Path, final_path: Path) -> LoadedCheckpoint:
    """Durably fsync and atomically rename a fully described checkpoint."""

    if final_path.exists() or final_path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {final_path}")
    manifest_path = staging_path / "checkpoint_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Staged checkpoint manifest is missing: {manifest_path}"
        )
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    try:
        manifest = json.loads(manifest_bytes)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid staged checkpoint manifest: {manifest_path}"
        ) from exc
    _atomic_write_json(
        staging_path / "COMPLETE.json",
        {
            "contract": CHECKPOINT_CONTRACT,
            "experiment_status": manifest["experiment_status"],
            "manifest_sha256": manifest_sha256,
            "paper_registry_eligible": manifest["paper_registry_eligible"],
            "status": "complete",
        },
    )
    _validate_inventory(staging_path, manifest)
    for path in sorted(staging_path.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Checkpoint may not contain symlinks: {path}")
        if path.is_file():
            with path.open("rb") as file:
                os.fsync(file.fileno())
    _fsync_directory(staging_path)
    _fsync_directory(staging_path.parent)
    os.replace(staging_path, final_path)
    _fsync_directory(final_path.parent)
    return LoadedCheckpoint(final_path, manifest, manifest_sha256)


def write_checkpoint_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Write the staged manifest with stable JSON serialization."""

    _atomic_write_bytes(path, _canonical_json_bytes(manifest) + b"\n")


def lineage_record(checkpoint: LoadedCheckpoint) -> dict[str, Any]:
    """Return path-independent lineage for checkpoints produced after resume."""

    return {
        "checkpoint_id": checkpoint.manifest["checkpoint_id"],
        "checkpoint_manifest_sha256": checkpoint.manifest_sha256,
        "optimizer_updates_completed": checkpoint.manifest[
            "optimizer_updates_completed"
        ],
    }


def update_checkpoint_pointers(
    checkpoints_root: Path, checkpoint: LoadedCheckpoint
) -> None:
    """Atomically publish resume and, when applicable, paper-eval pointers."""

    relative = checkpoint.path.name
    resume_pointer = {
        "schema_version": 1,
        "contract": POINTER_CONTRACT,
        "kind": "resume",
        "experiment_status": checkpoint.manifest["experiment_status"],
        "paper_registry_eligible": checkpoint.manifest["paper_registry_eligible"],
        "checkpoint": relative,
        "optimizer_updates_completed": checkpoint.manifest[
            "optimizer_updates_completed"
        ],
        "optimizer_updates_target": checkpoint.manifest["optimizer_updates_target"],
        "checkpoint_manifest_sha256": checkpoint.manifest_sha256,
    }
    _atomic_write_json(checkpoints_root / "latest_resume.json", resume_pointer)
    if checkpoint.manifest["paper_eval_checkpoint"]:
        full_entry = next(
            entry
            for entry in checkpoint.manifest["inventory"]
            if entry["path"] == "actor/model_state_dict/full_weights.pt"
        )
        _atomic_write_json(
            checkpoints_root / "paper_eval.json",
            {
                "schema_version": 1,
                "contract": POINTER_CONTRACT,
                "kind": "paper_eval",
                "experiment_status": PAPER_EXPERIMENT_STATUS,
                "paper_registry_eligible": True,
                "checkpoint": relative,
                "optimizer_updates_completed": checkpoint.manifest[
                    "optimizer_updates_completed"
                ],
                "checkpoint_manifest_sha256": checkpoint.manifest_sha256,
                "full_weights": full_entry,
            },
        )
    elif (
        checkpoint.manifest["experiment_status"]
        == SAMPLE_EQUIVALENT_EXPERIMENT_STATUS
    ):
        paper_pointer = checkpoints_root / "paper_eval.json"
        if paper_pointer.exists() or paper_pointer.is_symlink():
            raise FileExistsError(
                "Sample-equivalent checkpoint root contains a paper_eval pointer; "
                "refusing to mix exact-paper and sample-equivalent artifacts."
            )
        completed = int(checkpoint.manifest["optimizer_updates_completed"])
        target = int(checkpoint.manifest["optimizer_updates_target"])
        if completed == target:
            full_entry = next(
                entry
                for entry in checkpoint.manifest["inventory"]
                if entry["path"] == "actor/model_state_dict/full_weights.pt"
            )
            _atomic_write_json(
                checkpoints_root / "evaluation.json",
                {
                    "schema_version": 1,
                    "contract": POINTER_CONTRACT,
                    "kind": "sample_equivalent_eval",
                    "experiment_status": SAMPLE_EQUIVALENT_EXPERIMENT_STATUS,
                    "paper_registry_eligible": False,
                    "checkpoint": relative,
                    "optimizer_updates_completed": completed,
                    "optimizer_updates_target": target,
                    "checkpoint_manifest_sha256": checkpoint.manifest_sha256,
                    "full_weights": full_entry,
                },
            )
    elif checkpoint.manifest["experiment_status"] == PROBE_EXPERIMENT_STATUS:
        paper_pointer = checkpoints_root / "paper_eval.json"
        if paper_pointer.exists() or paper_pointer.is_symlink():
            raise FileExistsError(
                "Engineering-probe checkpoint root contains a paper_eval pointer; "
                "refusing to mix paper and non-paper artifacts."
            )
        completed = int(checkpoint.manifest["optimizer_updates_completed"])
        target = int(checkpoint.manifest["optimizer_updates_target"])
        stop_after = checkpoint.manifest["execution_stop_after_updates"]
        if completed == target:
            execution_state = "complete"
        elif completed == stop_after:
            execution_state = "paused_after_complete_checkpoint"
        else:
            execution_state = "running_checkpoint"
        probe_status = {
            "schema_version": 1,
            "contract": PROBE_STATUS_CONTRACT,
            "kind": "engineering_probe_status",
            "experiment_status": PROBE_EXPERIMENT_STATUS,
            "paper_registry_eligible": False,
            "paper_eval_checkpoint": False,
            "execution_state": execution_state,
            "checkpoint": relative,
            "optimizer_updates_completed": completed,
            "optimizer_updates_target": target,
            "checkpoint_manifest_sha256": checkpoint.manifest_sha256,
        }
        _atomic_write_json(
            checkpoints_root / "engineering_probe_status.json", probe_status
        )
        if completed == target:
            full_entry = next(
                entry
                for entry in checkpoint.manifest["inventory"]
                if entry["path"] == "actor/model_state_dict/full_weights.pt"
            )
            _atomic_write_json(
                checkpoints_root / "engineering_probe_final.json",
                probe_status
                | {
                    "kind": "non_paper_engineering_probe_final",
                    "full_weights": full_entry,
                },
            )


def retain_managed_checkpoints(
    checkpoints_root: Path,
    policy: WM4VLASFTCheckpointPolicy,
    *,
    prevalidated: LoadedCheckpoint | None = None,
) -> list[Path]:
    """Keep the last resume checkpoints plus protected paper-eval artifacts."""

    stale_deletions = sorted(checkpoints_root.glob(".deleting-global_step_*"))
    if stale_deletions:
        raise FileExistsError(
            "A prior checkpoint retention operation is incomplete; inspect "
            f"before continuing: {stale_deletions}."
        )
    loaded: list[LoadedCheckpoint] = []
    for path in sorted(checkpoints_root.glob("global_step_*")):
        if path.is_dir():
            if prevalidated is not None and path == prevalidated.path:
                loaded.append(prevalidated)
            else:
                loaded.append(load_complete_checkpoint(path))
    loaded.sort(key=lambda item: int(item.manifest["optimizer_updates_completed"]))
    keep = {item.path for item in loaded[-policy.keep_last_resume :]}
    keep.update(item.path for item in loaded if item.manifest["paper_eval_checkpoint"])
    for checkpoint in loaded:
        if checkpoint.path in keep:
            continue
        deleting = checkpoints_root / f".deleting-{checkpoint.path.name}"
        if deleting.exists() or deleting.is_symlink():
            raise FileExistsError(
                f"Stale checkpoint deletion marker exists: {deleting}"
            )
        os.replace(checkpoint.path, deleting)
        _fsync_directory(checkpoints_root)
        shutil.rmtree(deleting)
        _fsync_directory(checkpoints_root)
    return sorted(keep)


def write_storage_report(
    checkpoints_root: Path, *, prevalidated: LoadedCheckpoint | None = None
) -> None:
    """Record actual retained bytes without affecting the training trajectory."""

    entries = []
    for path in sorted(checkpoints_root.glob("global_step_*")):
        if not path.is_dir():
            continue
        loaded = (
            prevalidated
            if prevalidated is not None and path == prevalidated.path
            else load_complete_checkpoint(path)
        )
        resume_bytes = sum(
            int(item["size_bytes"])
            for item in loaded.manifest["inventory"]
            if item["path"] != "actor/model_state_dict/full_weights.pt"
        )
        eval_bytes = sum(
            int(item["size_bytes"])
            for item in loaded.manifest["inventory"]
            if item["path"] == "actor/model_state_dict/full_weights.pt"
        )
        metadata_bytes = sum(
            file.stat().st_size
            for file in path.rglob("*")
            if file.is_file() and "actor" not in file.relative_to(path).parts[:1]
        )
        entries.append(
            {
                "checkpoint": path.name,
                "resume_bytes": resume_bytes,
                "eval_full_weights_bytes": eval_bytes,
                "checkpoint_metadata_bytes": metadata_bytes,
                "total_bytes": resume_bytes + eval_bytes + metadata_bytes,
            }
        )
    _atomic_write_json(
        checkpoints_root / "checkpoint_storage.json",
        {
            "schema_version": 1,
            "contract": "wm4vla-pi05-sft-checkpoint-storage-v1",
            "retained": entries,
            "retained_total_bytes": sum(item["total_bytes"] for item in entries),
        },
    )


def _validate_resume_scientific_contract(
    manifest: dict[str, Any], cfg: DictConfig
) -> None:
    wm_cfg = OmegaConf.select(cfg, "actor.model.wm4vla_train")
    world_size = int(wm_cfg.get("expected_world_size", -1))
    accumulation = (
        int(cfg.actor.global_batch_size)
        // int(cfg.actor.micro_batch_size)
        // world_size
    )
    expected = {
        "checkpoint_policy_contract": str(cfg.runner.checkpoint_policy.contract),
        "experiment_status": str(cfg.runner.checkpoint_policy.experiment_status),
        "paper_registry_eligible": bool(
            cfg.runner.checkpoint_policy.paper_registry_eligible
        ),
        "optimizer_updates_target": int(cfg.runner.optimizer_steps),
        "trainer": "RLinf.SFTRunner+PyTorch.FSDP.full_shard",
        "world_size": world_size,
        "per_device_batch": int(cfg.actor.micro_batch_size),
        "gradient_accumulation": accumulation,
        "global_batch": int(cfg.actor.global_batch_size),
        "actor_seed": int(cfg.actor.seed),
        "save_interval": int(cfg.runner.save_interval),
        "execution_stop_after_updates": cfg.runner.get(
            "probe_stop_after_updates", None
        ),
        "has_resume_state": True,
        "precision_contract": OmegaConf.to_container(
            wm_cfg.precision_contract, resolve=True
        ),
        "numerics_contract": OmegaConf.to_container(
            wm_cfg.numerics_contract, resolve=True
        ),
        "optimizer_scheduler_contract": _optimizer_scheduler_contract(cfg),
        "data_lineage_contract": _data_lineage_contract(cfg),
    }
    for key, expected_value in expected.items():
        if manifest.get(key) != expected_value:
            raise ValueError(
                f"Resume checkpoint scientific mismatch for {key}: "
                f"checkpoint={manifest.get(key)!r}, run={expected_value!r}."
            )
    if int(manifest["optimizer_updates_completed"]) > int(
        manifest["optimizer_updates_target"]
    ):
        raise ValueError("Resume checkpoint exceeds the declared optimizer horizon.")


def _optimizer_scheduler_contract(cfg: DictConfig) -> dict[str, Any]:
    """Return the complete optimizer/scheduler inputs used by the actor."""

    raw = OmegaConf.to_container(cfg.actor.optim, resolve=True)
    if not isinstance(raw, dict):
        raise ValueError("actor.optim must be a mapping.")
    return {"implementation": "torch.optim.AdamW", "config": raw}


def _data_lineage_contract(cfg: DictConfig) -> dict[str, Any]:
    """Bind resume to the exact offline images, source data, and base policy."""

    wm_cfg = OmegaConf.select(cfg, "actor.model.wm4vla_train")
    provenance = OmegaConf.to_container(wm_cfg.expected_provenance, resolve=True)
    generation = OmegaConf.to_container(wm_cfg.expected_generation, resolve=True)
    if not isinstance(provenance, dict) or not isinstance(generation, dict):
        raise ValueError(
            "wm4vla_train expected_provenance/expected_generation must be mappings."
        )
    return {
        "offline_manifest_index_sha256": str(wm_cfg.manifest_index_sha256),
        "base_policy_checkpoint_sha256": str(wm_cfg.base_policy_checkpoint_sha256),
        "training_code_git_commit": str(
            wm_cfg.get(
                "training_code_git_commit",
                wm_cfg.expected_provenance.code_git_commit,
            )
        ),
        "expected_generation": generation,
        "expected_provenance": provenance,
    }


def _build_inventory(actor_path: Path) -> list[dict[str, Any]]:
    inventory = []
    for path in sorted(actor_path.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Checkpoint may not contain symlinks: {path}")
        if not path.is_file():
            continue
        relative = path.relative_to(actor_path.parent).as_posix()
        item: dict[str, Any] = {
            "path": relative,
            "size_bytes": path.stat().st_size,
            "integrity": "sha256",
            "sha256": _sha256_file(path),
        }
        inventory.append(item)
    return inventory


def _validate_inventory(checkpoint_path: Path, manifest: dict[str, Any]) -> None:
    inventory = manifest.get("inventory")
    if not isinstance(inventory, list) or not inventory:
        raise ValueError(f"Checkpoint inventory is absent under {checkpoint_path}")
    expected_paths = set()
    for item in inventory:
        if not isinstance(item, dict):
            raise ValueError("Checkpoint inventory entries must be mappings.")
        relative = item.get("path")
        if (
            not isinstance(relative, str)
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or relative in expected_paths
        ):
            raise ValueError(
                f"Unsafe/duplicate checkpoint inventory path: {relative!r}"
            )
        expected_paths.add(relative)
        path = checkpoint_path / relative
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Checkpoint inventory file is missing: {path}")
        if path.stat().st_size != item.get("size_bytes"):
            raise ValueError(f"Checkpoint file size mismatch: {path}")
        integrity = item.get("integrity")
        if integrity == "sha256":
            if _sha256_file(path) != item.get("sha256"):
                raise ValueError(f"Checkpoint file SHA-256 mismatch: {path}")
        elif integrity != "size":
            raise ValueError(f"Unknown checkpoint integrity mode for {path}")
    actual_paths = {
        path.relative_to(checkpoint_path).as_posix()
        for path in (checkpoint_path / "actor").rglob("*")
        if path.is_file()
    }
    if actual_paths != expected_paths:
        raise ValueError(
            "Checkpoint actor inventory changed: "
            f"missing={sorted(expected_paths - actual_paths)}, "
            f"unexpected={sorted(actual_paths - expected_paths)}."
        )
    has_full = "actor/model_state_dict/full_weights.pt" in actual_paths
    if has_full != bool(manifest.get("has_full_weights")):
        raise ValueError("Checkpoint full-weight declaration is inconsistent.")


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.") from exc
    if parsed <= 0 or parsed != value:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return parsed


def _read_resume_pointer(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {path}")
    try:
        pointer = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid checkpoint pointer JSON: {path}") from exc
    if pointer.get("contract") != POINTER_CONTRACT or pointer.get("kind") != "resume":
        raise ValueError(f"Not a WM4VLA resume pointer: {path}")
    return pointer


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _atomic_write_json(path: Path, value: Any) -> None:
    _atomic_write_bytes(path, _canonical_json_bytes(value) + b"\n")


def _atomic_write_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"Refusing to overwrite temporary file: {temporary}")
    with temporary.open("xb") as file:
        file.write(value)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)
    _fsync_directory(path.parent)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
