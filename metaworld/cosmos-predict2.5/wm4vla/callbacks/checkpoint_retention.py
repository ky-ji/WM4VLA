"""Bounded full-resume retention without deleting lightweight EMA exports."""

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Iterable

from cosmos_predict2._src.imaginaire.utils import distributed, log
from cosmos_predict2._src.imaginaire.utils.callback import Callback
from cosmos_predict2._src.imaginaire.utils.rank_local_resume import (
    MANIFEST_FILENAME,
    MANIFEST_HASH_FILENAME,
    rank_state_filename,
    validate_rank_local_manifest,
)


ITERATION_DIR = re.compile(r"iter_(\d{9})$")
HEAVY_STATE_KEYS = ("model", "optim", "scheduler", "trainer")


def _has_valid_rank_local_resume(path: Path, *, step: int, world_size: int) -> bool:
    validate_rank_local_manifest(
        path / "trainer",
        expected_iteration=step,
        expected_world_size=world_size,
    )
    return True


class CheckpointRetentionCallback(Callback):
    """Keep bounded resume state while retaining all EMA/eval artifacts.

    Pruning runs only after the checkpointer reports a successful save and its
    ``latest_checkpoint.txt`` points at a complete new checkpoint. Only the
    four known DCP state directories are moved and deleted. The iteration
    directory and files such as ``model_ema_bf16.pt`` are never removed.
    """

    def __init__(
        self,
        *,
        stage: str,
        keep_last: int = 1,
        preserve_steps: Iterable[int] = (),
        full_checkpoint_estimate_gib: int,
        ema_export_estimate_gib: int,
        storage_reserve_gib: int,
    ) -> None:
        super().__init__()
        if stage not in {"teacher", "dmd2"}:
            raise ValueError(f"Unsupported checkpoint-retention stage: {stage!r}")
        if not isinstance(keep_last, int) or keep_last < 1:
            raise ValueError("checkpoint retention keep_last must be at least one")
        steps = sorted({int(step) for step in preserve_steps})
        if any(step < 0 for step in steps):
            raise ValueError("checkpoint retention preserve_steps must be non-negative")
        estimates = {
            "full_checkpoint_estimate_gib": full_checkpoint_estimate_gib,
            "ema_export_estimate_gib": ema_export_estimate_gib,
            "storage_reserve_gib": storage_reserve_gib,
        }
        if any(not isinstance(value, int) or value < 0 for value in estimates.values()):
            raise ValueError("checkpoint storage estimates must be non-negative integers")
        self.stage = stage
        self.keep_last = keep_last
        self.preserve_steps = steps
        self.estimates = estimates

    @property
    def _root(self) -> Path:
        return Path(self.config.job.path_local) / "checkpoints"

    @property
    def _report_path(self) -> Path:
        return Path(self.config.job.path_local) / "protocol" / "checkpoint_retention.json"

    @staticmethod
    def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            temporary = Path(handle.name)
        temporary.replace(path)

    def _load_report(self) -> dict[str, Any]:
        invariants = {
            "schema_version": 1,
            "stage": self.stage,
            "checkpoint_root": str(self._root.resolve()),
            "keep_last": self.keep_last,
            "rank_local_world_size": distributed.get_world_size(),
            **self.estimates,
        }
        if self._report_path.is_file():
            value = json.loads(self._report_path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise RuntimeError("checkpoint retention report is not a JSON object")
            for key, expected in invariants.items():
                if value.get(key) != expected:
                    raise RuntimeError(
                        f"checkpoint retention report drift for {key}: "
                        f"got {value.get(key)!r}, expected {expected!r}"
                    )
            return value
        return {
            **invariants,
            "status": "active",
            "preserve_steps": self.preserve_steps,
            "pruned_resume_states": [],
            "orphan_recoveries": [],
        }

    def _iteration_dirs(self) -> list[tuple[int, Path]]:
        if not self._root.is_dir():
            return []
        result = []
        for path in self._root.iterdir():
            match = ITERATION_DIR.fullmatch(path.name)
            if match and path.is_dir() and not path.is_symlink():
                result.append((int(match.group(1)), path))
        return sorted(result)

    def _latest_step(self) -> int:
        marker = self._root / "latest_checkpoint.txt"
        if not marker.is_file():
            raise RuntimeError(f"checkpoint retention found no latest marker: {marker}")
        value = marker.read_text(encoding="utf-8").strip()
        match = ITERATION_DIR.fullmatch(value)
        if not match:
            raise RuntimeError(f"invalid latest checkpoint marker: {value!r}")
        step = int(match.group(1))
        latest = self._root / value
        missing = [
            key
            for key in HEAVY_STATE_KEYS
            if not (latest / key).is_dir() or not (latest / key / ".metadata").is_file()
        ]
        if missing:
            raise RuntimeError(
                f"latest checkpoint {latest} is incomplete; missing DCP metadata for {missing}"
            )
        validate_rank_local_manifest(
            latest / "trainer",
            expected_iteration=step,
            expected_world_size=distributed.get_world_size(),
        )
        return step

    @staticmethod
    def _inventory(directory: Path) -> list[dict[str, Any]]:
        return [
            {
                "path": path.relative_to(directory).as_posix(),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(directory.rglob("*"))
            if path.is_file() and not path.is_symlink()
        ]

    def _recover_stale_orphan_quarantines(self) -> None:
        if not self._root.is_dir():
            return
        stale = sorted(
            path
            for path in self._root.glob(".orphan_quarantine_iter_*")
            if path.is_dir() and not path.is_symlink()
        )
        if not stale:
            return
        report = self._load_report()
        recoveries = list(report.get("orphan_recoveries", []))
        for quarantine in stale:
            event = next(
                (
                    candidate
                    for candidate in recoveries
                    if candidate.get("quarantine_name") == quarantine.name
                ),
                None,
            )
            if event is None:
                match = re.match(r"^\.orphan_quarantine_iter_(\d{9})_", quarantine.name)
                if match is None:
                    raise RuntimeError(f"unrecognized checkpoint orphan quarantine: {quarantine}")
                event = {
                    "step": int(match.group(1)),
                    "latest_checkpoint_before_recovery": None,
                    "quarantine_name": quarantine.name,
                    "detected_dcp_metadata": [],
                    "detected_manifest_artifacts": [],
                    "inventory": self._inventory(quarantine),
                    "status": "discovered_after_interrupted_quarantine",
                }
                recoveries.append(event)
            shutil.rmtree(quarantine)
            event["status"] = "removed_after_restart_audit"
        report["orphan_recoveries"] = recoveries
        self._atomic_json(self._report_path, report)

    def on_save_checkpoint_start(self, model: Any, iteration: int = 0) -> None:
        del model
        target = self._root / f"iter_{iteration:09d}"
        # All ranks inspect the same pre-recovery filesystem state. Without
        # this rendezvous, rank 0 could move the target before a slower rank
        # decides whether it must participate in the recovery barrier.
        distributed.barrier()
        if distributed.is_rank0():
            self._recover_stale_orphan_quarantines()
        distributed.barrier()
        if not target.exists():
            return
        if not target.is_dir() or target.is_symlink():
            raise RuntimeError(
                f"refusing to recover a non-directory checkpoint target: {target}"
            )
        marker = self._root / "latest_checkpoint.txt"
        latest_value = marker.read_text(encoding="utf-8").strip() if marker.is_file() else None
        if latest_value is not None and not ITERATION_DIR.fullmatch(latest_value):
            raise RuntimeError(f"refusing partial-save recovery with invalid latest marker: {latest_value!r}")
        if latest_value == target.name:
            raise RuntimeError(f"refusing to overwrite the checkpoint published as latest: {target}")

        metadata_keys = [
            key
            for key in HEAVY_STATE_KEYS
            if (target / key).is_dir()
            and not (target / key).is_symlink()
            and (target / key / ".metadata").is_file()
        ]
        trainer_path = target / "trainer"
        manifest_artifacts = [
            name
            for name in (MANIFEST_FILENAME, MANIFEST_HASH_FILENAME)
            if (trainer_path / name).exists() or (trainer_path / name).is_symlink()
        ]
        if metadata_keys == list(HEAVY_STATE_KEYS) or manifest_artifacts:
            raise RuntimeError(
                "refusing automatic recovery of a checkpoint that looks complete or published: "
                f"target={target}, DCP metadata={metadata_keys}, manifest={manifest_artifacts}"
            )

        distributed.barrier()
        if distributed.is_rank0():
            quarantine = self._root / (
                f".orphan_quarantine_{target.name}_{os.getpid()}_{time.time_ns()}"
            )
            inventory = self._inventory(target)
            os.replace(target, quarantine)
            report = self._load_report()
            recoveries = list(report.get("orphan_recoveries", []))
            event = {
                "step": iteration,
                "latest_checkpoint_before_recovery": latest_value,
                "quarantine_name": quarantine.name,
                "detected_dcp_metadata": metadata_keys,
                "detected_manifest_artifacts": manifest_artifacts,
                "inventory": inventory,
                "status": "quarantined",
            }
            recoveries.append(event)
            report["orphan_recoveries"] = recoveries
            self._atomic_json(self._report_path, report)
            shutil.rmtree(quarantine)
            event["status"] = "removed_after_audit"
            self._atomic_json(self._report_path, report)
            log.warning(
                f"Recovered interrupted non-latest checkpoint save at {target}; "
                f"old latest pointer remains {latest_value!r}"
            )
        distributed.barrier()
        if target.exists() or target.is_symlink():
            raise RuntimeError(f"partial checkpoint quarantine did not clear target: {target}")

    def _prune(self, saved_iteration: int) -> None:
        latest_step = self._latest_step()
        if latest_step != saved_iteration:
            raise RuntimeError(
                f"latest checkpoint step {latest_step} does not equal successful save {saved_iteration}"
            )
        iteration_dirs = self._iteration_dirs()
        last_steps = {step for step, _ in iteration_dirs[-self.keep_last :]}
        protected = last_steps | set(self.preserve_steps) | {latest_step}
        report = self._load_report()
        pruned_records = list(report.get("pruned_resume_states", []))

        for step, path in iteration_dirs:
            if step in protected:
                continue
            present_keys = [key for key in HEAVY_STATE_KEYS if (path / key).exists()]
            if not present_keys:
                continue
            if present_keys != list(HEAVY_STATE_KEYS):
                raise RuntimeError(
                    f"refusing to prune partial resume state at {path}; present keys={present_keys}"
                )
            heavy_children = [path / key for key in HEAVY_STATE_KEYS]
            incomplete = [
                child.name
                for child in heavy_children
                if not child.is_dir() or child.is_symlink() or not (child / ".metadata").is_file()
            ]
            if incomplete:
                raise RuntimeError(
                    f"refusing to prune incomplete DCP state at {path}; invalid keys={incomplete}"
                )
            world_size = distributed.get_world_size()
            validate_rank_local_manifest(
                path / "trainer",
                expected_iteration=step,
                expected_world_size=world_size,
            )
            rank_local_artifacts = [
                *(rank_state_filename(rank) for rank in range(world_size)),
                MANIFEST_FILENAME,
                MANIFEST_HASH_FILENAME,
            ]
            rank_local_manifest_sha256 = hashlib.sha256(
                (path / "trainer" / MANIFEST_FILENAME).read_bytes()
            ).hexdigest()
            quarantine = Path(
                tempfile.mkdtemp(prefix=f".resume_prune_{path.name}.", dir=self._root)
            )
            moved: list[str] = []
            try:
                for child in heavy_children:
                    destination = quarantine / child.name
                    os.replace(child, destination)
                    moved.append(child.name)
                shutil.rmtree(quarantine)
            except Exception:
                log.error(
                    f"Interrupted while pruning old resume state {path}; latest {latest_step} remains protected"
                )
                raise
            record = {
                "step": step,
                "removed_state_keys": moved,
                "removed_rank_local_resume_artifacts": rank_local_artifacts,
                "rank_local_manifest_sha256": rank_local_manifest_sha256,
            }
            if record not in pruned_records:
                pruned_records.append(record)

        report.update(
            {
                "status": "active",
                "latest_resume_step": latest_step,
                "keep_last": self.keep_last,
                "preserve_steps": self.preserve_steps,
                "pruned_resume_states": pruned_records,
                **self.estimates,
            }
        )
        self._atomic_json(self._report_path, report)

    def on_save_checkpoint_success(self, iteration: int = 0, elapsed_time: float = 0) -> None:
        del elapsed_time
        if distributed.is_rank0():
            self._prune(iteration)

    def on_train_end(self, model: Any, iteration: int = 0) -> None:
        del model
        if distributed.is_rank0():
            # Idempotently finish a successful-save prune. This also recovers
            # the narrow interruption window after DCP metadata/latest marker
            # were committed but before on_save_checkpoint_success completed.
            self._prune(iteration)
            latest_step = self._latest_step()
            complete_steps: set[int] = set()
            retained_rank_local_manifests: list[dict[str, Any]] = []
            world_size = distributed.get_world_size()
            for step, path in self._iteration_dirs():
                present = [key for key in HEAVY_STATE_KEYS if (path / key).exists()]
                if not present:
                    continue
                if present != list(HEAVY_STATE_KEYS):
                    raise RuntimeError(
                        f"partial full-resume state remains at {path}: {present}"
                    )
                invalid = [
                    key
                    for key in HEAVY_STATE_KEYS
                    if not (path / key).is_dir()
                    or (path / key).is_symlink()
                    or not (path / key / ".metadata").is_file()
                ]
                if invalid:
                    raise RuntimeError(f"invalid full-resume state remains at {path}: {invalid}")
                _has_valid_rank_local_resume(path, step=step, world_size=world_size)
                complete_steps.add(step)
                retained_rank_local_manifests.append(
                    {
                        "step": step,
                        "world_size": world_size,
                        "manifest_sha256": hashlib.sha256(
                            (path / "trainer" / MANIFEST_FILENAME).read_bytes()
                        ).hexdigest(),
                    }
                )
            allowed = {latest_step} | set(self.preserve_steps)
            unexpected = sorted(complete_steps - allowed)
            if unexpected:
                raise RuntimeError(
                    f"checkpoint retention left unexpected full resume steps: {unexpected}"
                )
            report = self._load_report()
            report.update(
                {
                    "status": "runtime_validated",
                    "trainer_max_iter": int(self.config.trainer.max_iter),
                    "final_iteration": iteration,
                    "latest_resume_step": latest_step,
                    "retained_full_resume_steps": sorted(complete_steps),
                    "retained_rank_local_manifests": retained_rank_local_manifests,
                }
            )
            self._atomic_json(self._report_path, report)
            log.critical(
                f"Validated bounded full-resume retention: {self._report_path}",
                rank0_only=True,
            )
        distributed.barrier()
