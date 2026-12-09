# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools
import hashlib
import inspect
import json
import os
import random
import signal
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.utils.data

from cosmos_predict2._src.imaginaire.flags import INTERNAL
from cosmos_predict2._src.imaginaire.utils.context_managers import distributed_init
from cosmos_predict2._src.imaginaire.utils.profiling import maybe_enable_memory_snapshot, maybe_enable_profiling

try:
    from megatron.core import parallel_state

    USE_MEGATRON = True
except ImportError:
    USE_MEGATRON = False
    print("Megatron-core is not installed.")


from cosmos_predict2._src.imaginaire.lazy_config import LazyConfig, instantiate
from cosmos_predict2._src.imaginaire.model import ImaginaireModel
from cosmos_predict2._src.imaginaire.utils import callback, distributed, ema, log, misc
from cosmos_predict2._src.imaginaire.utils.checkpointer import Checkpointer
from cosmos_predict2._src.imaginaire.utils.misc import StragglerDetectorV2
from cosmos_predict2._src.imaginaire.utils.rank_local_resume import (
    MANIFEST_FILENAME,
    MANIFEST_HASH_FILENAME,
    rank_state_filename,
)
from cosmos_predict2._src.imaginaire.utils.sampler_epoch import (
    build_data_cursor,
    data_position_from_optimizer_step,
    phase_contract_from_env,
    resolve_resume_position,
    set_dataloader_epoch,
    skip_microbatches,
)


class ImaginaireTrainer:
    """The base trainer class of Imaginaire.

    All trainers in Imaginaire should inherit ImaginaireTrainer. It contains the basic functionality for model training
    (particularly suited for large-scale training), including data parallel (DDP/FSDP), model weight average (EMA),
    mixed-precision training (fp16/bf16).

    Attributes:
        checkpointer (Checkpointer): checkpointer object to save/load model weights and optimizer states.
        training_timer (misc.Timer): Timer object to time code blocks and functions.
    """

    def __init__(self, config):
        """Constructor of the trainer.

        Args:
            config (Config): The config object for the Imaginaire codebase.
        """
        super().__init__()
        self.config = config
        # Set up the distributed computing environment.
        with distributed_init():
            distributed.init()
            # Set up parallel states.
            if hasattr(config.model, "context_parallel_size"):
                if config.model_parallel.context_parallel_size > 1:
                    raise ValueError(
                        "Both config.model.context_parallel_size and config.model_parallel.context_parallel_size are set. "
                        "config.model.context_parallel_size is deprecated. Please only set config.model_parallel.context_parallel_size."
                    )
                else:
                    log.critical(
                        "Using deprecated config.model.context_parallel_size. Please use config.model_parallel.context_parallel_size instead."
                    )
                    config.model_parallel.context_parallel_size = config.model.context_parallel_size
            if USE_MEGATRON:
                if (
                    "create_gloo_process_groups"
                    in inspect.signature(parallel_state.initialize_model_parallel).parameters
                ):
                    parallel_state.initialize_model_parallel(
                        pipeline_model_parallel_size=config.model_parallel.pipeline_model_parallel_size,
                        tensor_model_parallel_size=config.model_parallel.tensor_model_parallel_size,
                        context_parallel_size=config.model_parallel.context_parallel_size,
                        create_gloo_process_groups=False,
                    )
                else:
                    parallel_state.initialize_model_parallel(
                        pipeline_model_parallel_size=config.model_parallel.pipeline_model_parallel_size,
                        tensor_model_parallel_size=config.model_parallel.tensor_model_parallel_size,
                        context_parallel_size=config.model_parallel.context_parallel_size,
                    )
                # `config.model_parallel.sequence_parallel` is a bool that indicates whether to use sequence parallelism.
                # It is not part of the original `parallel_state` API, so we need to set it manually.
                parallel_state.sequence_parallel = config.model_parallel.sequence_parallel
                if parallel_state.sequence_parallel:
                    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"

        # Create the local job directory, save the config file, and pipe to a local log.
        if distributed.is_rank0():
            os.makedirs(config.job.path_local, exist_ok=True)
            # Save the config as .pkl for reproducibility.
            LazyConfig.save_pkl(config, f"{config.job.path_local}/config.pkl")
            # Save the config as .yaml for reading or parsing experiment hyperparameters.
            LazyConfig.save_yaml(config, f"{config.job.path_local}/config.yaml")
        dist.barrier()
        # Audit-mode configuration is rejected before callback/checkpointer
        # construction.  This keeps a malformed load-only run from invoking
        # callback constructors or starting an asynchronous checkpoint worker.
        self._resume_audit_early = self._resume_audit_collective_stage(
            "early_config",
            lambda: self._validate_resume_audit_early_config(config),
            require_identical_result=True,
        )
        if INTERNAL:
            log.init_loguru_file(f"{config.job.path_local}/stdout.log")
            if distributed.is_rank0():
                # Print important environment variables and the effective config.
                log.info("Config:\n" + config.pretty_print(use_color=True))
            misc.print_environ_variables(["TORCH_HOME", "IMAGINAIRE_OUTPUT_ROOT", "ENABLE_ONELOGGER"])
        else:
            misc.print_environ_variables(["HF_HOME", "IMAGINAIRE_OUTPUT_ROOT"])
        # Set the random seed. If multi-GPU, different ranks are set with different seeds.
        misc.set_random_seed(seed=config.trainer.seed, by_rank=True)
        # Initialize cuDNN.
        torch.backends.cudnn.deterministic = config.trainer.cudnn.deterministic
        torch.backends.cudnn.benchmark = config.trainer.cudnn.benchmark
        # Floating-point precision settings.
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
        # Initialize the callback functions.
        self.callbacks = callback.CallBackGroup(config=config, trainer=self)
        # Initialize the model checkpointer.
        if config.checkpoint.type is None:
            self.checkpointer = Checkpointer(config.checkpoint, config.job, callbacks=self.callbacks)
        else:
            self.checkpointer: Checkpointer = instantiate(
                config.checkpoint.type, config.checkpoint, config.job, callbacks=self.callbacks
            )
        # Initialize the timer for speed benchmarking.
        self.training_timer = misc.TrainingTimer()
        # Initialize Straggler Detection
        self.straggler_detector = StragglerDetectorV2(
            enabled=self.config.trainer.straggler_detection.enabled,
            report_freq=self.config.trainer.straggler_detection.report_freq,
            profile_freq=self.config.trainer.straggler_detection.profile_freq,
            max_diff=self.config.trainer.straggler_detection.max_diff,
            raise_error=self.config.trainer.straggler_detection.raise_error,
        )
        self.straggler_detector.initialize()
        # Send a TimeoutError if a training step takes over timeout_period seconds.
        signal.signal(signal.SIGALRM, functools.partial(misc.timeout_handler, config.trainer.timeout_period))  # type: ignore

    @staticmethod
    def _skip_generic_dcp_checkpoints() -> bool:
        """Return whether this process explicitly opted out of trainer DCP saves."""
        return os.environ.get("WM4VLA_SKIP_DCP_CHECKPOINTS", "").strip().lower() == "true"

    def _save_training_checkpoint(
        self,
        model: ImaginaireModel,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        *,
        iteration: int,
    ) -> None:
        """Save trainer state unless an ephemeral WM4VLA trial opted out.

        This gate intentionally covers only the generic checkpointer. Callback
        hooks (including the WM4VLA EMA export) and checkpointer finalization
        remain part of the normal train lifecycle.
        """
        if self._skip_generic_dcp_checkpoints():
            log.info(
                "Skipping generic DCP checkpoint at iteration "
                f"{iteration} because WM4VLA_SKIP_DCP_CHECKPOINTS=true."
            )
            return
        self.checkpointer.save(model, optimizer, scheduler, grad_scaler, iteration=iteration)

    @staticmethod
    def _assert_model_search_validation_split(dataloader_val: torch.utils.data.DataLoader) -> None:
        """Fail closed before a trial can evaluate on the formal external split."""

        expected_manifest = os.environ.get("WM4VLA_MODEL_SEARCH_CANARY_MANIFEST")
        expected_file_sha256 = os.environ.get("WM4VLA_MODEL_SEARCH_CANARY_FILE_SHA256")
        if not expected_manifest and not expected_file_sha256:
            return
        if not expected_manifest or not expected_file_sha256:
            raise RuntimeError("Incomplete WM4VLA model-search validation contract")

        primary_dataset = getattr(dataloader_val, "dataset", None)
        sampler = getattr(dataloader_val, "sampler", None)
        sampler_dataset = getattr(sampler, "dataset", None)
        datasets = [("dataloader_val.dataset", primary_dataset)]
        if sampler_dataset is not primary_dataset:
            datasets.append(("dataloader_val.sampler.dataset", sampler_dataset))

        for label, dataset in datasets:
            if dataset is None:
                raise RuntimeError(f"{label} is missing under the model-search contract")
            split = getattr(dataset, "model_search_split", None)
            selected_ids = getattr(dataset, "_selected_episode_ids", None)
            external_validation = getattr(dataset, "external_validation", None)
            if split is None or selected_ids is None or external_validation is None:
                raise RuntimeError(f"{label} did not load the sealed model-search split")
            if split.get("file_sha256") != expected_file_sha256:
                raise RuntimeError(f"{label} model-search manifest SHA256 drift")
            search_ids = split.get("search_validation_episode_ids")
            if selected_ids != search_ids:
                raise RuntimeError(f"{label} is not selecting search-validation episodes")
            formal_ids = external_validation.get("validation_episode_ids")
            if formal_ids is None or selected_ids & formal_ids:
                raise RuntimeError(f"{label} overlaps the formal external validation split")

        if sampler_dataset is not None and len(primary_dataset) != len(sampler_dataset):
            raise RuntimeError(
                "Validation dataset/sampler length mismatch under the model-search contract"
            )

    @staticmethod
    def _atomic_write_resume_audit_json(path: Path, payload: dict[str, Any]) -> None:
        """Publish one immutable resume-audit attestation."""

        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() or path.is_symlink():
            raise RuntimeError(f"refusing to overwrite resume-audit artifact: {path}")
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _resume_audit_collective_stage(
        stage: str,
        action,
        *,
        require_identical_result: bool = False,
    ):
        """Turn a rank-local audit exception into one all-rank failure."""

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        result = None
        try:
            result = action()
            local_status = {
                "rank": rank,
                "stage": stage,
                "ok": True,
                "result_present": result is not None,
            }
            if require_identical_result:
                local_status["result"] = result
        except Exception as exc:  # noqa: BLE001 - propagate every rank-local audit failure together.
            local_status = {
                "rank": rank,
                "stage": stage,
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        gathered: list[dict[str, Any] | None] = [None] * world_size
        dist.all_gather_object(gathered, local_status)
        failures = [
            status
            for expected_rank, status in enumerate(gathered)
            if not isinstance(status, dict)
            or status.get("rank") != expected_rank
            or status.get("stage") != stage
            or not status.get("ok")
            or "result_present" not in status
        ]
        if failures:
            raise RuntimeError(f"resume-audit distributed stage {stage!r} failed: {failures}")
        result_presence = {status["result_present"] for status in gathered}
        if len(result_presence) != 1:
            raise RuntimeError(
                f"resume-audit distributed stage {stage!r} disagreed on whether audit state exists"
            )
        if require_identical_result:
            baseline = gathered[0].get("result")
            mismatched = [status for status in gathered if status.get("result") != baseline]
            if mismatched:
                raise RuntimeError(
                    f"resume-audit distributed stage {stage!r} returned inconsistent contracts: {mismatched}"
                )
        return result

    @staticmethod
    def _resume_audit_file_identity(path: Path) -> dict[str, Any]:
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"resume-audit source artifact is missing or unsafe: {path}")
        return {"sha256": ImaginaireTrainer._sha256(path), "size_bytes": path.stat().st_size}

    @staticmethod
    def _validate_resume_audit_early_config(config) -> dict[str, Any] | None:
        """Reject malformed load-only runs before callback construction."""

        names = {
            "enabled": "WM4VLA_RESUME_AUDIT_ONLY",
            "iteration": "WM4VLA_EXPECTED_RESUME_ITERATION",
            "checkpoint": "WM4VLA_EXPECTED_RESUME_CHECKPOINT",
            "batches": "WM4VLA_EXPECTED_RESUME_BATCHES_PER_EPOCH",
            "world_size": "WM4VLA_EXPECTED_RESUME_WORLD_SIZE",
        }
        present = {key: bool(os.environ.get(name)) for key, name in names.items()}
        if not any(present.values()):
            return None
        if not all(present.values()):
            missing = [names[key] for key, is_present in present.items() if not is_present]
            raise RuntimeError(f"incomplete WM4VLA resume-audit contract; missing {missing}")
        if os.environ[names["enabled"]] != "true":
            raise RuntimeError(f"{names['enabled']} must be exactly 'true'")
        try:
            expected_iteration = int(os.environ[names["iteration"]])
            expected_batches = int(os.environ[names["batches"]])
            expected_world_size = int(os.environ[names["world_size"]])
        except ValueError as exc:
            raise RuntimeError("resume-audit numeric contract values must be integers") from exc
        if expected_iteration <= 0 or expected_batches <= 0 or expected_world_size <= 0:
            raise RuntimeError("resume-audit numeric contract values must be positive")
        topology_profile = os.environ.get(
            "L20_TOPOLOGY_PROFILE",
            "l20_3_l20_4_l20_5_default",
        )
        supported_topology_profiles = {
            "l20_3_l20_4_l20_5_default",
            "l20_1_l20_3_l20_5_3x6",
        }
        if topology_profile not in supported_topology_profiles:
            raise RuntimeError(
                "DreamDojo resume-audit received unsupported "
                f"L20_TOPOLOGY_PROFILE={topology_profile!r}"
            )
        if expected_world_size != 18:
            raise RuntimeError("DreamDojo resume-audit requires the formal 18-rank topology")
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("resume-audit requires an initialized distributed process group")
        if dist.get_world_size() != expected_world_size:
            raise RuntimeError(
                "resume-audit distributed world-size mismatch: "
                f"got {dist.get_world_size()}, expected {expected_world_size}"
            )

        expected_checkpoint = Path(os.environ[names["checkpoint"]]).resolve(strict=True)
        expected_name = f"iter_{expected_iteration:09d}"
        if expected_checkpoint.name != expected_name:
            raise RuntimeError(
                "resume-audit checkpoint basename mismatch: "
                f"got {expected_checkpoint.name!r}, expected {expected_name!r}"
            )
        audit_output = Path(config.job.path_local).resolve(strict=True)
        if (
            audit_output == expected_checkpoint
            or audit_output in expected_checkpoint.parents
            or expected_checkpoint in audit_output.parents
        ):
            raise RuntimeError("resume-audit output and source checkpoint must be disjoint")

        checkpoint_config = config.checkpoint
        required_config = {
            "load_training_state": True,
            "strict_resume": True,
            "dcp_allow_mismatched_size": False,
            "dcp_async_mode_enabled": False,
        }
        for name, expected in required_config.items():
            actual = getattr(checkpoint_config, name)
            if actual is not expected:
                raise RuntimeError(
                    f"resume-audit checkpoint.{name} is {actual!r}, expected {expected!r}"
                )
        if list(checkpoint_config.keys_not_to_resume):
            raise RuntimeError("resume-audit checkpoint.keys_not_to_resume must be empty")
        if checkpoint_config.load_from_object_store.enabled:
            raise RuntimeError("resume-audit forbids loading from object storage")
        if checkpoint_config.save_to_object_store.enabled:
            raise RuntimeError("resume-audit forbids saving to object storage")
        if Path(checkpoint_config.load_path).resolve(strict=True) != expected_checkpoint:
            raise RuntimeError("resume-audit checkpoint.load_path does not match the expected source")
        if int(config.trainer.max_iter) != expected_iteration:
            raise RuntimeError(
                "resume-audit trainer.max_iter must equal the expected restored iteration"
            )
        if len(config.trainer.callbacks) != 0:
            raise RuntimeError("resume-audit requires an empty trainer callback set")
        return {
            "expected_iteration": expected_iteration,
            "expected_batches_per_epoch": expected_batches,
            "expected_world_size": expected_world_size,
            "checkpoint": str(expected_checkpoint),
        }

    def _prepare_resume_audit(self) -> dict[str, Any] | None:
        """Bind the exact source and full-state selector before DCP load."""

        early = self._validate_resume_audit_early_config(self.config)
        if early != self._resume_audit_early:
            raise RuntimeError("resume-audit environment/config changed after trainer initialization")
        if early is None:
            return None

        # This must execute before DCP load: it is the switch that makes the
        # production DCP planner strict and enables rank-local sidecar loading.
        phase_contract_from_env(required=True)
        expected_components = ["model", "optim", "scheduler", "trainer"]
        selector = getattr(self.checkpointer, "keys_to_resume_during_load", None)
        if not callable(selector):
            raise RuntimeError("resume-audit requires the distributed DCP checkpointer")
        resume_keys, selected_checkpoint = selector()
        if sorted(resume_keys) != expected_components:
            raise RuntimeError(
                f"resume-audit selected keys {sorted(resume_keys)!r}, expected {expected_components!r}"
            )
        expected_checkpoint = Path(early["checkpoint"])
        if selected_checkpoint is None or Path(selected_checkpoint).resolve(strict=True) != expected_checkpoint:
            raise RuntimeError("resume-audit checkpointer selected an unexpected checkpoint")

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        trainer_dir = expected_checkpoint / "trainer"
        common_files: dict[str, dict[str, Any]] = {}
        for role in expected_components:
            role_dir = expected_checkpoint / role
            if not role_dir.is_dir() or role_dir.is_symlink():
                raise RuntimeError(f"resume-audit checkpoint role is missing or unsafe: {role_dir}")
            relative = f"{role}/.metadata"
            common_files[relative] = self._resume_audit_file_identity(expected_checkpoint / relative)
        for filename in (MANIFEST_FILENAME, MANIFEST_HASH_FILENAME):
            relative = f"trainer/{filename}"
            common_files[relative] = self._resume_audit_file_identity(expected_checkpoint / relative)

        manifest_path = trainer_dir / MANIFEST_FILENAME
        try:
            source_manifest = json.loads(manifest_path.read_bytes())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("resume-audit rank-local manifest is not valid JSON") from exc
        required_manifest_keys = {"schema_version", "state_kind", "iteration", "world_size", "files"}
        if not isinstance(source_manifest, dict) or set(source_manifest) != required_manifest_keys:
            raise RuntimeError("resume-audit rank-local manifest fields are invalid")
        if (
            source_manifest["schema_version"] != 1
            or source_manifest["state_kind"] != "wm4vla_rank_local_manifest"
            or source_manifest["iteration"] != early["expected_iteration"]
            or source_manifest["world_size"] != world_size
        ):
            raise RuntimeError("resume-audit rank-local manifest identity mismatch")
        expected_sidecar_names = {rank_state_filename(index) for index in range(world_size)}
        manifest_files = source_manifest.get("files")
        if not isinstance(manifest_files, dict) or set(manifest_files) != expected_sidecar_names:
            raise RuntimeError("resume-audit rank-local manifest sidecar set is invalid")
        manifest_hash_path = trainer_dir / MANIFEST_HASH_FILENAME
        expected_hash_line = f"{self._sha256(manifest_path)}  {MANIFEST_FILENAME}\n"
        if manifest_hash_path.read_text(encoding="utf-8") != expected_hash_line:
            raise RuntimeError("resume-audit rank-local manifest SHA-256 does not match")

        sidecar_name = rank_state_filename(rank)
        sidecar_identity = self._resume_audit_file_identity(trainer_dir / sidecar_name)
        if manifest_files[sidecar_name] != sidecar_identity:
            raise RuntimeError("resume-audit current-rank sidecar identity does not match its manifest")
        return {
            **early,
            "components": expected_components,
            "source_common_files": common_files,
            "source_manifest": source_manifest,
            "rank_sidecar_name": sidecar_name,
            "rank_sidecar_identity": sidecar_identity,
        }

    @staticmethod
    def _resume_audit_rng_matches(loaded_state: dict[str, Any]) -> dict[str, bool]:
        expected_numpy = loaded_state["numpy_random_state"]
        actual_numpy = np.random.get_state()
        numpy_matches = (
            actual_numpy[0] == expected_numpy[0]
            and np.array_equal(actual_numpy[1], expected_numpy[1])
            and actual_numpy[2:] == expected_numpy[2:]
        )
        expected_cuda = loaded_state["torch_cuda_rng_state"]
        cuda_matches = bool(
            expected_cuda is not None
            and torch.cuda.is_available()
            and torch.equal(
                torch.cuda.get_rng_state(torch.cuda.current_device()).cpu(),
                expected_cuda.cpu(),
            )
        )
        return {
            "python": random.getstate() == loaded_state["python_random_state"],
            "numpy": numpy_matches,
            "torch_cpu": torch.equal(torch.get_rng_state().cpu(), loaded_state["torch_cpu_rng_state"].cpu()),
            "torch_cuda": cuda_matches,
        }

    def _verify_resume_audit_source_unchanged(self, audit: dict[str, Any]) -> None:
        checkpoint = Path(audit["checkpoint"])
        for relative, expected in audit["source_common_files"].items():
            actual = self._resume_audit_file_identity(checkpoint / relative)
            if actual != expected:
                raise RuntimeError(f"resume-audit source artifact changed during load: {relative}")
        sidecar_path = checkpoint / "trainer" / audit["rank_sidecar_name"]
        if self._resume_audit_file_identity(sidecar_path) != audit["rank_sidecar_identity"]:
            raise RuntimeError("resume-audit rank sidecar changed during load")

    def _build_resume_audit_manifest(
        self,
        *,
        report_dir: Path,
        audit: dict[str, Any],
        iteration: int,
        world_size: int,
    ) -> None:
        """Rank-0 validation and publication after every rank has reported."""

        self._verify_resume_audit_source_unchanged(audit)
        report_files: dict[str, dict[str, Any]] = {}
        for report_rank in range(world_size):
            name = f"rank_{report_rank:05d}.json"
            path = report_dir / name
            identity = self._resume_audit_file_identity(path)
            try:
                report = json.loads(path.read_bytes())
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"resume-audit rank report is invalid JSON: {path}") from exc
            expected_scalars = {
                "schema_version": 2,
                "state_kind": "wm4vla_dreamdojo_resume_audit_rank",
                "rank": report_rank,
                "world_size": world_size,
                "source_checkpoint": audit["checkpoint"],
                "restored_iteration": iteration,
                "loaded_components": audit["components"],
                "rng_state_matches_sidecar": True,
                "rank_local_rng_restored": True,
                "training_batches_consumed": 0,
                "optimizer_steps_executed": 0,
                "checkpoint_saves_executed": 0,
            }
            for key, expected in expected_scalars.items():
                if report.get(key) != expected:
                    raise RuntimeError(
                        f"resume-audit rank {report_rank} report mismatch for {key}: "
                        f"got {report.get(key)!r}, expected {expected!r}"
                    )
            expected_sidecar = rank_state_filename(report_rank)
            if report.get("source_common_files") != audit["source_common_files"]:
                raise RuntimeError(f"resume-audit rank {report_rank} source identity mismatch")
            if report.get("rng_components_match") != {
                "python": True,
                "numpy": True,
                "torch_cpu": True,
                "torch_cuda": True,
            }:
                raise RuntimeError(f"resume-audit rank {report_rank} RNG component proof mismatch")
            loaded_cursor = report.get("loaded_cursor")
            if (
                not isinstance(loaded_cursor, dict)
                or report.get("resume_microbatches_replayed") != loaded_cursor.get("microbatch_offset")
                or report.get("microbatch_offset") != loaded_cursor.get("microbatch_offset")
            ):
                raise RuntimeError(f"resume-audit rank {report_rank} cursor replay proof mismatch")
            if report.get("source_rank_sidecar_name") != expected_sidecar:
                raise RuntimeError(f"resume-audit rank {report_rank} reported the wrong sidecar")
            if report.get("source_rank_sidecar_identity") != audit["source_manifest"]["files"][expected_sidecar]:
                raise RuntimeError(f"resume-audit rank {report_rank} sidecar identity mismatch")
            attestation = report.get("dcp_load_attestation")
            expected_attestation_fields = {
                "checkpoint_path",
                "selected_keys",
                "completed_keys",
                "iteration",
                "exact_training_resume",
                "succeeded",
            }
            if not isinstance(attestation, dict) or set(attestation) != expected_attestation_fields or (
                attestation.get("checkpoint_path") != audit["checkpoint"]
                or attestation.get("selected_keys") != audit["components"]
                or attestation.get("completed_keys") != audit["components"]
                or attestation.get("iteration") != iteration
                or attestation.get("exact_training_resume") is not True
                or attestation.get("succeeded") is not True
            ):
                raise RuntimeError(f"resume-audit rank {report_rank} DCP attestation mismatch")
            report_files[name] = identity

        manifest = {
            "schema_version": 2,
            "state_kind": "wm4vla_dreamdojo_resume_audit_manifest",
            "status": "passed",
            "world_size": world_size,
            "source_checkpoint": audit["checkpoint"],
            "restored_iteration": iteration,
            "loaded_components": audit["components"],
            "source_checkpoint_files": audit["source_common_files"],
            "source_rank_local_manifest": audit["source_manifest"],
            "rank_reports": report_files,
            "training_batches_consumed": 0,
            "optimizer_steps_executed": 0,
            "checkpoint_saves_executed": 0,
        }
        self._atomic_write_resume_audit_json(report_dir / "resume_audit_manifest.json", manifest)

    def _complete_resume_audit(
        self,
        *,
        iteration: int,
        dataloader_train: torch.utils.data.DataLoader,
        audit: dict[str, Any],
    ) -> None:
        """Replay the real cursor path, restore RNG, attest, and return before training."""

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        report_dir = Path(self.config.job.path_local) / "resume_audit"

        def validate_replay_restore_and_report() -> dict[str, Any]:
            expected_iteration = audit["expected_iteration"]
            if type(iteration) is not int or iteration != expected_iteration:
                raise RuntimeError(
                    f"resume-audit restored iteration {iteration!r}, expected {expected_iteration}"
                )
            if world_size != audit["expected_world_size"]:
                raise RuntimeError("resume-audit runtime world size changed after initialization")

            attestation_getter = getattr(self.checkpointer, "get_last_load_attestation", None)
            if not callable(attestation_getter):
                raise RuntimeError("resume-audit checkpointer cannot attest its actual DCP load")
            attestation = attestation_getter()
            expected_attestation_fields = {
                "checkpoint_path",
                "selected_keys",
                "completed_keys",
                "iteration",
                "exact_training_resume",
                "succeeded",
            }
            if not isinstance(attestation, dict) or set(attestation) != expected_attestation_fields:
                raise RuntimeError("resume-audit DCP load attestation fields are invalid")
            actual_checkpoint = attestation["checkpoint_path"]
            if actual_checkpoint is None or Path(actual_checkpoint).resolve(strict=True) != Path(audit["checkpoint"]):
                raise RuntimeError("resume-audit DCP actually loaded an unexpected checkpoint")
            if attestation["selected_keys"] != audit["components"]:
                raise RuntimeError("resume-audit DCP selected component list is not exact")
            if attestation["completed_keys"] != audit["components"]:
                raise RuntimeError("resume-audit DCP did not complete every component exactly once")
            if type(attestation["iteration"]) is not int or attestation["iteration"] != iteration:
                raise RuntimeError("resume-audit DCP iteration attestation mismatch")
            if attestation["exact_training_resume"] is not True or attestation["succeeded"] is not True:
                raise RuntimeError("resume-audit DCP did not complete a strict full-state load")

            loaded_state_getter = getattr(self.checkpointer, "get_loaded_rank_local_state_for_audit", None)
            if not callable(loaded_state_getter):
                raise RuntimeError("resume-audit checkpointer cannot expose loaded rank-local state")
            loaded_state = loaded_state_getter()
            if not isinstance(loaded_state, dict):
                raise RuntimeError("resume-audit did not load rank-local state")
            if (
                loaded_state.get("rank") != rank
                or loaded_state.get("world_size") != world_size
                or loaded_state.get("iteration") != iteration
            ):
                raise RuntimeError("resume-audit loaded rank-local state identity mismatch")

            phase_contract = phase_contract_from_env(required=True)
            try:
                batches_per_epoch = len(dataloader_train)
            except (TypeError, ValueError) as exc:
                raise RuntimeError("resume-audit requires a finite dataloader") from exc
            if batches_per_epoch != audit["expected_batches_per_epoch"]:
                raise RuntimeError(
                    "resume-audit dataloader length mismatch: "
                    f"got {batches_per_epoch}, expected {audit['expected_batches_per_epoch']}"
                )
            loaded_cursor_getter = getattr(self.checkpointer, "get_loaded_data_cursor", None)
            if not callable(loaded_cursor_getter):
                raise RuntimeError("resume-audit checkpointer cannot expose the loaded cursor")
            loaded_cursor = loaded_cursor_getter()
            if loaded_cursor != loaded_state.get("data_cursor"):
                raise RuntimeError("resume-audit cursor getter disagrees with the loaded sidecar")
            data_epoch, microbatch_offset, resume_mode = resolve_resume_position(
                optimizer_step=iteration,
                phase_contract=phase_contract,
                grad_accum_steps=self.config.trainer.grad_accum_iter,
                batches_per_epoch=batches_per_epoch,
                loaded_cursor=loaded_cursor,
            )
            if resume_mode != "same_phase_resume":
                raise RuntimeError(f"resume-audit requires same_phase_resume, got {resume_mode!r}")

            # Execute the production resume cursor path exactly, but never ask
            # the iterator for the first post-cursor training batch.
            if not set_dataloader_epoch(dataloader_train, data_epoch):
                raise RuntimeError("resume-audit dataloader sampler cannot apply the restored epoch")
            dataloader_train_iter = iter(dataloader_train)
            if microbatch_offset:
                skip_microbatches(dataloader_train_iter, microbatch_offset)
            restore = getattr(self.checkpointer, "restore_rank_local_resume_state", None)
            if not callable(restore) or restore() is not True:
                raise RuntimeError("resume-audit failed to restore rank-local RNG state")
            rng_matches = self._resume_audit_rng_matches(loaded_state)
            if not all(rng_matches.values()):
                raise RuntimeError(f"resume-audit restored RNG differs from sidecar: {rng_matches}")
            self._verify_resume_audit_source_unchanged(audit)

            rank_report = {
                "schema_version": 2,
                "state_kind": "wm4vla_dreamdojo_resume_audit_rank",
                "rank": rank,
                "world_size": world_size,
                "source_checkpoint": str(Path(actual_checkpoint).resolve(strict=True)),
                "restored_iteration": iteration,
                "loaded_components": attestation["completed_keys"],
                "dcp_load_attestation": attestation,
                "batches_per_epoch": batches_per_epoch,
                "sampler_epoch": data_epoch,
                "microbatch_offset": microbatch_offset,
                "resume_microbatches_replayed": microbatch_offset,
                "resume_mode": resume_mode,
                "loaded_cursor": loaded_cursor,
                "source_common_files": audit["source_common_files"],
                "source_rank_sidecar_name": audit["rank_sidecar_name"],
                "source_rank_sidecar_identity": audit["rank_sidecar_identity"],
                "rng_components_match": rng_matches,
                "rng_state_matches_sidecar": True,
                "rank_local_rng_restored": True,
                "training_batches_consumed": 0,
                "optimizer_steps_executed": 0,
                "checkpoint_saves_executed": 0,
            }
            self._atomic_write_resume_audit_json(report_dir / f"rank_{rank:05d}.json", rank_report)
            return rank_report

        rank_report = self._resume_audit_collective_stage(
            "validate_replay_restore_report",
            validate_replay_restore_and_report,
        )
        self._resume_audit_collective_stage("checkpointer_finalize", self.checkpointer.finalize)

        manifest_status: list[dict[str, Any] | None] = [None]
        if rank == 0:
            try:
                self._build_resume_audit_manifest(
                    report_dir=report_dir,
                    audit=audit,
                    iteration=iteration,
                    world_size=world_size,
                )
                manifest_status[0] = {"ok": True}
            except Exception as exc:  # noqa: BLE001 - broadcast rank-0 failure to every rank.
                manifest_status[0] = {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
        dist.broadcast_object_list(manifest_status, src=0)
        if not isinstance(manifest_status[0], dict) or not manifest_status[0].get("ok"):
            raise RuntimeError(f"resume-audit manifest publication failed: {manifest_status[0]}")
        log.success(
            "WM4VLA DreamDojo resume-audit passed: "
            f"iteration={iteration}, rank={rank}/{world_size}, "
            f"sampler_epoch={rank_report['sampler_epoch']}, "
            f"microbatch_offset={rank_report['microbatch_offset']}",
            rank0_only=False,
        )

    def train(
        self,
        model: ImaginaireModel,
        dataloader_train: torch.utils.data.DataLoader,
        dataloader_val: torch.utils.data.DataLoader,
    ) -> None:
        """The training function.

        Args:
            model (ImaginaireModel): The PyTorch model.
            dataloader_train (torch.utils.data.DataLoader): The training data loader.
            dataloader_val (torch.utils.data.DataLoader): The validation data loader.
        """
        resume_audit = self._resume_audit_collective_stage(
            "preload_prepare",
            self._prepare_resume_audit,
        )
        # Leaving this for backward compability for now, but we can think about moving this to model.on_train_start for all models.
        model = model.to("cuda", memory_format=self.config.trainer.memory_format)  # type: ignore
        model.on_train_start(self.config.trainer.memory_format)

        # Initialize the optimizer, scheduler, and grad_scaler.
        self.callbacks.on_optimizer_init_start()
        optimizer, scheduler = model.init_optimizer_scheduler(self.config.optimizer, self.config.scheduler)
        grad_scaler = torch.amp.GradScaler("cuda", **self.config.trainer.grad_scaler_args)
        self.callbacks.on_optimizer_init_end()
        # Load the model checkpoint and get the starting iteration number.
        iteration = self.checkpointer.load(model, optimizer, scheduler, grad_scaler)
        if resume_audit is not None:
            self._complete_resume_audit(
                iteration=iteration,
                dataloader_train=dataloader_train,
                audit=resume_audit,
            )
            return
        starting_iteration = iteration
        grad_accum_iter = 0
        log.critical(f"Distributed parallelism mode: {self.config.trainer.distributed_parallelism}")
        if self.config.trainer.distributed_parallelism == "ddp":
            # Create a DDP model wrapper.
            model_ddp = distributed.parallel_model_wrapper(self.config.trainer.ddp, model)
        elif self.config.trainer.distributed_parallelism == "fsdp":
            model_ddp = model
        else:
            raise ValueError(f"Unknown distributed parallelism mode: {self.config.trainer.distributed_parallelism}")

        log.info("Starting training...")
        self.callbacks.on_train_start(model, iteration=iteration)
        # Initial validation.
        if self.config.trainer.run_validation and iteration == 0:
            self.validate(model, dataloader_val, iteration=iteration)
        _end_training = False
        phase_contract = phase_contract_from_env()
        if phase_contract is None:
            try:
                batches_per_epoch = len(dataloader_train)
                data_epoch, resume_microbatch_offset = data_position_from_optimizer_step(
                    iteration,
                    self.config.trainer.grad_accum_iter,
                    batches_per_epoch,
                )
            except (TypeError, ValueError):
                # Generic iterable/infinite dataloaders own their resume logic.
                batches_per_epoch = None
                data_epoch, resume_microbatch_offset = 0, 0
            resume_mode = "legacy_global_position"
        else:
            try:
                batches_per_epoch = len(dataloader_train)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    "WM4VLA exact resume requires a finite dataloader with a stable length"
                ) from exc
            loaded_cursor_getter = getattr(self.checkpointer, "get_loaded_data_cursor", None)
            if not callable(loaded_cursor_getter):
                raise RuntimeError("configured checkpointer does not support WM4VLA rank-local resume")
            data_epoch, resume_microbatch_offset, resume_mode = resolve_resume_position(
                optimizer_step=iteration,
                phase_contract=phase_contract,
                grad_accum_steps=self.config.trainer.grad_accum_iter,
                batches_per_epoch=batches_per_epoch,
                loaded_cursor=loaded_cursor_getter(),
            )
        log.critical(
            f"Dataloader resume mode={resume_mode}, epoch={data_epoch}, "
            f"microbatch_offset={resume_microbatch_offset}"
        )

        def prepare_exact_checkpoint(checkpoint_iteration: int) -> None:
            if phase_contract is None:
                return
            assert batches_per_epoch is not None
            setter = getattr(self.checkpointer, "set_data_cursor", None)
            if not callable(setter):
                raise RuntimeError("configured checkpointer cannot persist the WM4VLA data cursor")
            setter(
                build_data_cursor(
                    optimizer_step=checkpoint_iteration,
                    phase_contract=phase_contract,
                    grad_accum_steps=self.config.trainer.grad_accum_iter,
                    batches_per_epoch=batches_per_epoch,
                )
            )

        rank_rng_restore_pending = phase_contract is not None
        with (
            maybe_enable_profiling(self.config, global_step=iteration) as torch_profiler,
            maybe_enable_memory_snapshot(self.config, global_step=iteration) as memory_profiler,
        ):
            while True:
                set_dataloader_epoch(dataloader_train, data_epoch)
                dataloader_train_iter = iter(dataloader_train)
                if resume_microbatch_offset:
                    log.info(
                        "Restoring dataloader position at sampler epoch "
                        f"{data_epoch}, microbatch offset {resume_microbatch_offset}."
                    )
                    skip_microbatches(dataloader_train_iter, resume_microbatch_offset)
                    resume_microbatch_offset = 0
                if rank_rng_restore_pending:
                    restore = getattr(self.checkpointer, "restore_rank_local_resume_state", None)
                    if not callable(restore):
                        raise RuntimeError("configured checkpointer cannot restore rank-local RNG state")
                    restore()
                    rank_rng_restore_pending = False
                while True:
                    # A resume at max_iter is a finalization-only recovery: do
                    # not consume a data batch (and its RNG) when no optimizer
                    # update remains.
                    if iteration >= self.config.trainer.max_iter:
                        _end_training = True
                        break
                    self.callbacks.on_before_dataloading(iteration)
                    try:
                        with (
                            self.training_timer("dataloader_train"),
                            self.straggler_detector.profile_section(
                                "dataloading",
                                self.config.trainer.straggler_detection.analyze_dataloading,
                                profile_cuda=False,
                            ),
                        ):
                            data_batch = next(dataloader_train_iter)
                    except StopIteration:
                        break
                    finally:
                        self.callbacks.on_after_dataloading(iteration)
                    # Move all tensors in the data batch to GPU device.
                    data_batch = misc.to(data_batch, device="cuda")
                    # The actual training step.
                    self.callbacks.on_training_step_start(model, data_batch, iteration=iteration)
                    self.callbacks.on_training_step_batch_start(model, data_batch, iteration=iteration)
                    if not model.training:
                        model_ddp.train()
                    assert model_ddp.training, "model_ddp is not in training mode."
                    assert model.training, "model is not in training mode."
                    output_batch, loss, grad_accum_iter = self.training_step(
                        model_ddp,
                        optimizer,
                        scheduler,
                        grad_scaler,
                        data_batch,
                        iteration=iteration,
                        grad_accum_iter=grad_accum_iter,
                    )
                    self.callbacks.on_training_step_batch_end(
                        model, data_batch, output_batch, loss, iteration=iteration
                    )
                    # If the gradients are still being accumulated, continue to load the next training batch.
                    if grad_accum_iter != 0:
                        # The assignment above cannot release the previous step's
                        # outputs until the next forward has completed.  Drop these
                        # references explicitly so large per-rank batches do not
                        # carry one step's activations into the next forward.
                        del output_batch, loss, data_batch
                        continue
                    # Do the following when an actual optimizer (update) step has been made.
                    iteration += 1
                    self.callbacks.on_training_step_end(model, data_batch, output_batch, loss, iteration=iteration)
                    # Validation.
                    if self.config.trainer.run_validation and iteration % self.config.trainer.validation_iter == 0:
                        self.validate(model, dataloader_val, iteration=iteration)
                    # This iteration is successful; reset the timeout signal.
                    signal.alarm(self.config.trainer.timeout_period)
                    self.straggler_detector.generate_report(iteration)
                    if torch_profiler:
                        torch_profiler.step()
                    if memory_profiler:
                        memory_profiler.step()
                    # Persist only after all work associated with this optimizer
                    # step.  The next batch therefore starts from the RNG state
                    # captured in the checkpoint sidecar.
                    if iteration % self.config.checkpoint.save_iter == 0:
                        prepare_exact_checkpoint(iteration)
                        self._save_training_checkpoint(
                            model, optimizer, scheduler, grad_scaler, iteration=iteration
                        )
                    # Keep the peak for the next forward independent of tensors
                    # returned by this completed step.  This matters for local
                    # batch 64, where retaining even a small output tensor can
                    # exhaust an 80 GiB A100 on the following iteration.
                    del output_batch, loss, data_batch
                if _end_training:
                    break
                data_epoch += 1
        log.success("Done with training.")
        if (
            iteration % self.config.checkpoint.save_iter != 0
            and iteration != starting_iteration
        ):
            prepare_exact_checkpoint(iteration)
            self._save_training_checkpoint(model, optimizer, scheduler, grad_scaler, iteration=iteration)
        self.callbacks.on_train_end(model, iteration=iteration)
        self.checkpointer.finalize()
        distributed.barrier()
        self.callbacks.on_app_end()

    def training_step(
        self,
        model_ddp: torch.nn.Module | distributed.DistributedDataParallel,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        data: dict[str, torch.Tensor],
        iteration: int = 0,
        grad_accum_iter: int = 0,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, int]:
        """The training step.

        Args:
            model_ddp (torch.nn.Module | distributed.DistributedDataParallel): The model with a DDP wrapper or, the bare
              module, depending on whether distributed training is enabled or not.
            optimizer (torch.optim.Optimizer): The model optimizer.
            scheduler (torch.optim.lr_scheduler.LRScheduler): The optimization scheduler.
            grad_scaler (torch.amp.GradScaler): The gradient scaler (for mixed precision training).
            data (dict[str, torch.Tensor]): Data batch (dictionary of tensors).
            iteration (int): Current iteration number.
            grad_accum_iter (int): Number of gradient accumulation iterations.

        Returns:
            output (dict[str, torch.Tensor]): The model output from the training data batch (dictionary of tensors).
            loss (torch.Tensor): The total loss of the training data batch.
        """
        # Only let DDP sync gradient at the last iteration of the gradient accumulation window
        with distributed.ddp_sync_grad(model_ddp, grad_accum_iter == self.config.trainer.grad_accum_iter - 1):
            self.callbacks.on_before_forward(iteration=iteration)
            with self.training_timer("forward"):
                with self.straggler_detector.profile_section(
                    "fwd", self.config.trainer.straggler_detection.analyze_forward
                ):
                    output_batch, loss = model_ddp.training_step(data, iteration)
            self.callbacks.on_after_forward(iteration=iteration)
            self.callbacks.on_before_backward(model_ddp, loss, iteration=iteration)
            with self.training_timer("backward"):
                with self.straggler_detector.profile_section(
                    "bwd", self.config.trainer.straggler_detection.analyze_backward
                ):
                    loss_scaled = grad_scaler.scale(loss / self.config.trainer.grad_accum_iter)
                    loss_scaled.backward()
                    if self.config.trainer.distributed_parallelism == "ddp":
                        model_ddp.module.on_after_backward()
                    else:
                        model_ddp.on_after_backward()
            self.callbacks.on_after_backward(model_ddp, iteration=iteration)
        grad_accum_iter += 1
        if grad_accum_iter == self.config.trainer.grad_accum_iter:
            with self.training_timer("optimizer_step"):
                with self.straggler_detector.profile_section(
                    "opt", self.config.trainer.straggler_detection.analyze_optimizer
                ):
                    self.callbacks.on_before_optimizer_step(
                        model_ddp, optimizer, scheduler, grad_scaler, iteration=iteration
                    )
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                    scheduler.step()
                    self.callbacks.on_before_zero_grad(model_ddp, optimizer, scheduler, iteration=iteration)
                    if self.config.trainer.distributed_parallelism == "ddp":
                        model_ddp.module.on_before_zero_grad(optimizer, scheduler, iteration=iteration)
                    else:
                        model_ddp.on_before_zero_grad(optimizer, scheduler, iteration=iteration)
                    optimizer.zero_grad(set_to_none=True)
            grad_accum_iter = 0
        return output_batch, loss, grad_accum_iter

    @torch.no_grad()
    def validate(self, model: ImaginaireModel, dataloader_val: torch.utils.data.DataLoader, iteration: int = 0) -> None:
        """Validate on the full validation dataset.

        Args:
            model (ImaginaireModel): The PyTorch model.
            dataloader_val (torch.utils.data.DataLoader): The validation data loader.
            iteration (int): Current iteration number.
        """
        ImaginaireTrainer._assert_model_search_validation_split(dataloader_val)
        self.callbacks.on_validation_start(model, dataloader_val, iteration=iteration)
        was_training = model.training
        cuda_devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        python_rng_state = random.getstate()
        numpy_rng_state = np.random.get_state()

        # Validation uses common random numbers at every checkpoint and restores
        # all caller-visible RNG/mode state.  This keeps a stochastic diffusion
        # loss comparable across candidates without changing subsequent training.
        validation_seed = self.config.trainer.seed + distributed.get_rank()
        try:
            with torch.random.fork_rng(devices=cuda_devices):
                random.seed(validation_seed)
                np.random.seed(validation_seed)
                torch.random.default_generator.manual_seed(validation_seed)
                if cuda_devices:
                    torch.cuda.manual_seed(validation_seed)

                model.eval()
                model_ema_scope = getattr(model, "ema_scope", None)
                if callable(model_ema_scope):
                    ema_context = model_ema_scope("validation")
                else:
                    ema_context = ema.ema_scope(model, enabled=model.config.ema.enabled)

                # Evaluate on the configured prefix of the validation set.
                with ema_context:
                    for val_iter, data_batch in enumerate(dataloader_val):
                        if self.config.trainer.max_val_iter is not None and val_iter >= self.config.trainer.max_val_iter:
                            break
                        data_batch = misc.to(data_batch, device="cuda")
                        self.callbacks.on_validation_step_start(model, data_batch, iteration=iteration)
                        output_batch, loss = model.validation_step(data_batch, iteration)
                        self.callbacks.on_validation_step_end(
                            model, data_batch, output_batch, loss, iteration=iteration
                        )
        finally:
            random.setstate(python_rng_state)
            np.random.set_state(numpy_rng_state)
            model.train(was_training)
        self.callbacks.on_validation_end(model, iteration=iteration)
