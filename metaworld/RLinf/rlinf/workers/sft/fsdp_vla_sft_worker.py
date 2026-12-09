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
import dataclasses
import hashlib
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils import _pytree

from rlinf.config import SupportedModel
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.openpi.wm4vla_data_protocol import (
    configure_openpi_data_protocol,
    openpi_torch_loader,
)
from rlinf.models.embodiment.openpi.wm4vla_provenance import (
    configure_wm4vla_precision_runtime,
)
from rlinf.utils.pytree import register_pytree_dataclasses
from rlinf.utils.utils import seed_everything
from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker


class FSDPVlaSftWorker(FSDPSftWorker):
    def __init__(self, cfg: DictConfig):
        wm_cfg = OmegaConf.select(cfg, "actor.model.wm4vla_train")
        self._strict_data_resume = bool(
            wm_cfg is not None
            and wm_cfg.get("enabled", False)
            and wm_cfg.get("canonical_mode", False)
            and wm_cfg.get("strict_data_resume", False)
        )
        configure_wm4vla_precision_runtime(cfg)
        super().__init__(cfg)
        # FSDPSftWorker has selected LOCAL_RANK at this point, so CUDA seeding
        # cannot accidentally initialize the wrong device before set_device().
        seed_everything(int(cfg.actor.seed))

    def init_worker(self):
        seed = int(self.cfg.actor.seed)
        seed_everything(seed)
        super().init_worker()
        if self._strict_data_resume:
            self._validate_runtime_precision_contract()
        rank_seed = seed_everything(seed + int(self._rank))
        logging.info(
            "Seeded WM4VLA SFT rank %s/%s with rank seed %s "
            "(Python/NumPy/Torch/CUDA); OpenPI data seed=%s",
            self._rank,
            self._world_size,
            rank_seed,
            seed,
        )

    @staticmethod
    def _with_openpi_model_overrides(config, openpi_cfg):
        """Apply OpenPI model overrides that also affect data loading."""
        if openpi_cfg is None:
            return config
        raw_cfg = OmegaConf.to_container(openpi_cfg, resolve=True)
        if not raw_cfg:
            return config

        model_fields = {field.name for field in dataclasses.fields(config.model)}
        model_kwargs = {
            key: value for key, value in raw_cfg.items() if key in model_fields
        }
        if not model_kwargs:
            return config

        return dataclasses.replace(
            config,
            model=dataclasses.replace(config.model, **model_kwargs),
        )

    @staticmethod
    def _wm4vla_train_kwargs(cfg: DictConfig) -> dict[str, Any] | None:
        wm_cfg = OmegaConf.select(cfg, "actor.model.wm4vla_train")
        if wm_cfg is None or not wm_cfg.get("enabled", False):
            return None

        raw_cfg = OmegaConf.to_container(wm_cfg, resolve=True)
        wm_image_root = raw_cfg.get("wm_image_root")
        if not wm_image_root:
            raise ValueError(
                "actor.model.wm4vla_train.wm_image_root must be set when "
                "wm4vla_train.enabled is true."
            )

        return {
            "wm_image_root": wm_image_root,
            "delay": int(raw_cfg.get("delay", 8)),
            "wm_image_pattern": raw_cfg.get(
                "wm_image_pattern",
                "episode_{episode_index:06d}/frame_{frame_index:06d}.png",
            ),
            "manifest_path": raw_cfg.get("manifest_path"),
            "image_key": raw_cfg.get("image_key", "observation.image"),
            "fallback_to_real_for_missing": bool(
                raw_cfg.get("fallback_to_real_for_missing", False)
            ),
            "canonical_mode": bool(raw_cfg.get("canonical_mode", False)),
            "history_frames": raw_cfg.get("history_frames"),
            "allow_real_history_frames": bool(
                raw_cfg.get("allow_real_history_frames", True)
            ),
            "expected_provenance": raw_cfg.get("expected_provenance"),
            "validate_images_on_init": bool(
                raw_cfg.get("validate_images_on_init", False)
            ),
        }

    def _create_openpi_data_loader(self, openpi_data_loader, config):
        wm4vla_kwargs = self._wm4vla_train_kwargs(self.cfg)
        if wm4vla_kwargs is None:
            return openpi_data_loader.create_data_loader(
                config, framework="pytorch", shuffle=True
            )

        from rlinf.models.embodiment.openpi.wm4vla_image_dataset import (
            WM4VLAImageReplacementDataset,
        )

        original_create_torch_dataset = openpi_data_loader.create_torch_dataset

        def create_torch_dataset_with_wm4vla(*args, **kwargs):
            dataset = original_create_torch_dataset(*args, **kwargs)
            return WM4VLAImageReplacementDataset(dataset, **wm4vla_kwargs)

        logging.info(
            "Enabled WM4VLA SFT image replacement: "
            f"delay={wm4vla_kwargs['delay']}, "
            f"root={wm4vla_kwargs['wm_image_root']}, "
            f"pattern={wm4vla_kwargs['wm_image_pattern']}, "
            f"manifest={wm4vla_kwargs.get('manifest_path')}"
        )
        openpi_data_loader.create_torch_dataset = create_torch_dataset_with_wm4vla
        try:
            return self._create_openpi_data_loader_under_lock(
                openpi_data_loader, config
            )
        finally:
            openpi_data_loader.create_torch_dataset = original_create_torch_dataset

    @staticmethod
    def _create_openpi_data_loader_under_lock(openpi_data_loader, config):
        """Serialize the first Arrow-cache build across distributed ranks."""
        from filelock import FileLock

        cache_root = (
            os.environ.get("HF_DATASETS_CACHE")
            or os.environ.get("HF_HOME")
            or os.environ.get("HF_LEROBOT_HOME")
            or "/tmp"
        )
        repo_id = str(getattr(config.data, "repo_id", "openpi-dataset"))
        repo_digest = hashlib.sha256(repo_id.encode()).hexdigest()[:16]
        lock_dir = Path(cache_root).expanduser() / ".rlinf-locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / f"openpi-dataset-{repo_digest}.lock"
        timeout = float(
            os.environ.get("RLINF_OPENPI_DATASET_INIT_LOCK_TIMEOUT", "1800")
        )

        logging.info("Waiting for OpenPI dataset init lock: %s", lock_path)
        with FileLock(lock_path, timeout=timeout):
            logging.info("Acquired OpenPI dataset init lock: %s", lock_path)
            return openpi_data_loader.create_data_loader(
                config, framework="pytorch", shuffle=True
            )

    def build_dataloader(self, data_paths: list[str], eval_dataset: bool = False):
        if SupportedModel(self.cfg.actor.model.model_type) in [SupportedModel.OPENPI]:
            import openpi.training.data_loader as openpi_data_loader

            from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
            from rlinf.models.embodiment.openpi.lerobot_compat import (
                patch_lerobot_path_format,
            )

            patch_lerobot_path_format()
            wm_cfg = OmegaConf.select(self.cfg, "actor.model.wm4vla_train")
            canonical_dataset_path = (
                str(wm_cfg.get("dataset_path"))
                if wm_cfg is not None
                and wm_cfg.get("enabled", False)
                and wm_cfg.get("canonical_mode", False)
                else None
            )
            config = get_openpi_config(
                self.cfg.actor.model.openpi.config_name,
                model_path=self.cfg.actor.model.model_path,
                batch_size=self.cfg.actor.micro_batch_size * self._world_size,
                repo_id=canonical_dataset_path,
                data_kwargs=getattr(self.cfg.actor, "openpi_data", None),
            )
            openpi_num_workers = (
                int(wm_cfg.get("openpi_num_workers", config.num_workers))
                if wm_cfg is not None and wm_cfg.get("enabled", False)
                else int(config.num_workers)
            )
            config = dataclasses.replace(
                config,
                seed=int(self.cfg.actor.seed),
                num_workers=openpi_num_workers,
            )
            config = self._with_openpi_model_overrides(
                config, self.cfg.actor.model.openpi
            )
            data_loader = self._create_openpi_data_loader(openpi_data_loader, config)
            self._configure_openpi_data_loader(data_loader, config)
            return data_loader, data_loader.data_config()
        elif SupportedModel(self.cfg.actor.model.model_type) in [SupportedModel.VLASH]:
            from rlinf.models.embodiment.vlash.data_loader import (
                build_vlash_sft_dataloader,
            )

            return build_vlash_sft_dataloader(self.cfg, self._world_size, data_paths)
        elif SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.LINGBOTVLA
        ]:
            from rlinf.models.embodiment.lingbotvla.sft_builder import (
                build_lingbot_sft_dataloader,
            )

            return build_lingbot_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths
            )
        elif SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.DREAMZERO
        ]:
            self._dreamzero_loss = None
            from rlinf.data.datasets.dreamzero import (
                build_dreamzero_sft_dataloader,
            )

            return build_dreamzero_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        else:
            raise KeyError(
                f"not support such model type {self.cfg.actor.model.model_type} for SFT right now."
            )

    def _configure_openpi_data_loader(self, data_loader, config) -> None:
        """Bind OpenPI shuffling to RLinf seed/epoch and expose finite epochs."""
        configure_openpi_data_protocol(
            data_loader,
            openpi_global_batch_size=int(config.batch_size),
            actor_global_batch_size=int(self.cfg.actor.global_batch_size),
            actor_micro_batch_size=int(self.cfg.actor.micro_batch_size),
            seed=int(self.cfg.actor.seed),
            strict=self._strict_data_resume,
        )

    def save_checkpoint(
        self,
        save_path: str,
        step: int = 0,
        save_full_model_weights: bool = True,
    ):
        if self._strict_data_resume and int(self.optimizer_steps) != int(step):
            raise RuntimeError(
                "Runner/worker optimizer update mismatch before checkpoint: "
                f"runner={step}, worker={self.optimizer_steps}."
            )
        super().save_checkpoint(
            save_path,
            step,
            save_full_model_weights=save_full_model_weights,
        )
        if self._strict_data_resume:
            self._save_reproducibility_state(save_path, step)

    def load_checkpoint(self, load_path: str):
        super().load_checkpoint(load_path)
        if self._strict_data_resume:
            self._load_reproducibility_state(load_path)

    def _reproducibility_state_path(self, checkpoint_path: str) -> Path:
        return Path(checkpoint_path) / f"data_rng_state.rank_{int(self._rank):05d}.pt"

    def _save_reproducibility_state(self, save_path: str, step: int) -> None:
        _, torch_loader = openpi_torch_loader(self.data_loader)
        generator = getattr(torch_loader, "generator", None)
        state = {
            "schema_version": 2,
            "global_step": int(step),
            "optimizer_updates_completed": int(self.optimizer_steps),
            "rank": int(self._rank),
            "world_size": int(self._world_size),
            "actor_seed": int(self.cfg.actor.seed),
            "per_device_batch": int(self.micro_batch_size),
            "global_batch": int(self.global_batch_size),
            "gradient_accumulation": int(self.gradient_accumulation),
            "optimizer_class": (
                f"{type(self.optimizer).__module__}.{type(self.optimizer).__qualname__}"
            ),
            "optimizer_state_dtype_inventory": self._optimizer_dtype_inventory(),
            "model_parameter_dtype_inventory_local": self._model_dtype_inventory(),
            "lr_scheduler_last_epoch": int(self.lr_scheduler.last_epoch),
            "cuda_matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_tf32": bool(torch.backends.cudnn.allow_tf32),
            "data_epoch": int(self._data_epoch),
            "data_iter_offset": int(self._data_iter_offset),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
            "data_loader_generator_state": (
                generator.get_state() if generator is not None else None
            ),
        }
        path = self._reproducibility_state_path(save_path)
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(state, temporary_path)
        os.replace(temporary_path, path)

    def _load_reproducibility_state(self, load_path: str) -> None:
        path = self._reproducibility_state_path(load_path)
        if not path.is_file():
            message = f"Reproducibility state is missing from checkpoint: {path}"
            if self._strict_data_resume:
                raise FileNotFoundError(message)
            logging.warning(message)
            return
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(path, map_location="cpu")

        for key, expected in {
            "schema_version": 2,
            "rank": int(self._rank),
            "world_size": int(self._world_size),
            "actor_seed": int(self.cfg.actor.seed),
            "per_device_batch": int(self.micro_batch_size),
            "global_batch": int(self.global_batch_size),
            "gradient_accumulation": int(self.gradient_accumulation),
            "optimizer_updates_completed": int(state.get("global_step", -1)),
            "cuda_matmul_tf32": 0,
            "cudnn_tf32": 0,
        }.items():
            if int(state.get(key, -1)) != expected:
                raise RuntimeError(
                    f"Checkpoint reproducibility state mismatch for {key}: "
                    f"{state.get(key)!r} != {expected}."
                )

        expected_optimizer_class = (
            f"{type(self.optimizer).__module__}.{type(self.optimizer).__qualname__}"
        )
        if state.get("optimizer_class") != expected_optimizer_class:
            raise RuntimeError(
                "Checkpoint optimizer implementation mismatch: "
                f"{state.get('optimizer_class')!r} != {expected_optimizer_class!r}."
            )
        if (
            state.get("optimizer_state_dtype_inventory")
            != self._optimizer_dtype_inventory()
        ):
            raise RuntimeError("Checkpoint optimizer-state dtype inventory mismatch.")
        if (
            state.get("model_parameter_dtype_inventory_local")
            != self._model_dtype_inventory()
        ):
            raise RuntimeError("Checkpoint model-parameter dtype inventory mismatch.")
        if int(state.get("lr_scheduler_last_epoch", -1)) != int(
            self.lr_scheduler.last_epoch
        ):
            raise RuntimeError("Checkpoint LR-scheduler update state mismatch.")

        self.optimizer_steps = int(state["optimizer_updates_completed"])
        self._data_epoch = int(state["data_epoch"])
        self._data_iter_offset = int(state["data_iter_offset"])
        self.set_data_epoch(self._data_epoch, strict=self._strict_data_resume)
        self.data_iter = iter(self.data_loader)
        for offset in range(self._data_iter_offset):
            try:
                next(self.data_iter)
            except StopIteration as exc:
                raise RuntimeError(
                    "Checkpoint data_iter_offset exceeds the saved data epoch: "
                    f"epoch={self._data_epoch}, offset={self._data_iter_offset}, "
                    f"failed_at={offset}."
                ) from exc

        # Skipping to the saved position executes dataset transforms. Restore
        # RNGs afterwards so the next training batch/noise exactly follows the
        # checkpointed state.
        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        if torch.cuda.is_available() and state["cuda_rng_state_all"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
        _, torch_loader = openpi_torch_loader(self.data_loader)
        generator = getattr(torch_loader, "generator", None)
        if generator is not None and state["data_loader_generator_state"] is not None:
            generator.set_state(state["data_loader_generator_state"])
        logging.info(
            "Restored exact WM4VLA data/RNG position: epoch=%s, offset=%s, "
            "rank=%s, checkpoint_step=%s",
            self._data_epoch,
            self._data_iter_offset,
            self._rank,
            state.get("global_step"),
        )

    def _validate_runtime_precision_contract(self) -> None:
        if type(self.optimizer) is not torch.optim.AdamW:
            raise RuntimeError(
                "Canonical WM4VLA SFT requires torch.optim.AdamW, got "
                f"{type(self.optimizer)!r}."
            )
        if self.grad_scaler.is_enabled():
            raise RuntimeError("Canonical WM4VLA SFT requires GradScaler disabled.")
        if torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError("Canonical WM4VLA SFT requires CUDA matmul TF32 off.")
        if torch.backends.cudnn.allow_tf32:
            raise RuntimeError("Canonical WM4VLA SFT requires cuDNN TF32 off.")
        if torch.backends.cudnn.benchmark:
            raise RuntimeError("Canonical WM4VLA SFT requires cuDNN benchmark off.")
        if not torch.backends.cudnn.deterministic:
            raise RuntimeError("Canonical WM4VLA SFT requires cuDNN deterministic on.")
        if not torch.are_deterministic_algorithms_enabled():
            raise RuntimeError(
                "Canonical WM4VLA SFT requires deterministic algorithms on."
            )
        if torch.is_deterministic_algorithms_warn_only_enabled():
            raise RuntimeError(
                "Canonical WM4VLA SFT deterministic algorithms must fail, not warn."
            )
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise RuntimeError(
                "Canonical WM4VLA SFT requires CUBLAS_WORKSPACE_CONFIG=:4096:8."
            )
        for parameter, state in self.optimizer.state.items():
            for moment_name in ("exp_avg", "exp_avg_sq"):
                moment = state.get(moment_name)
                if not isinstance(moment, torch.Tensor):
                    raise RuntimeError(
                        f"AdamW state is missing {moment_name} for a parameter."
                    )
                if moment.dtype != parameter.dtype or moment.shape != parameter.shape:
                    raise RuntimeError(
                        "Canonical AdamW moments must use their native parameter "
                        f"dtype/shape; {moment_name}={moment.dtype}/{moment.shape}, "
                        f"parameter={parameter.dtype}/{parameter.shape}."
                    )
        parameter_dtypes = set(self._model_dtype_inventory())
        if not parameter_dtypes or not parameter_dtypes.issubset(
            {"bfloat16", "float32"}
        ):
            raise RuntimeError(
                "Canonical Pi0.5 FSDP parameters must retain native BF16/F32 "
                f"dtypes, got {sorted(parameter_dtypes)}."
            )
        logging.info(
            "Canonical Pi0.5 native precision rank=%s parameters=%s optimizer=%s "
            "TF32(cuda/cudnn)=false/false deterministic=true warn_only=false "
            "cudnn(benchmark/deterministic)=false/true",
            self._rank,
            self._model_dtype_inventory(),
            self._optimizer_dtype_inventory(),
        )

    def _model_dtype_inventory(self) -> dict[str, dict[str, int]]:
        return self._tensor_inventory(self.model.parameters())

    def _optimizer_dtype_inventory(self) -> dict[str, dict[str, int]]:
        tensors = []
        for optimizer_state in self.optimizer.state.values():
            for value in optimizer_state.values():
                if isinstance(value, torch.Tensor):
                    tensors.append(value)
        return self._tensor_inventory(tensors)

    @staticmethod
    def _tensor_inventory(tensors) -> dict[str, dict[str, int]]:
        inventory: dict[str, dict[str, int]] = {}
        for tensor in tensors:
            dtype = str(tensor.dtype).removeprefix("torch.")
            entry = inventory.setdefault(dtype, {"tensors": 0, "elements": 0})
            entry["tensors"] += 1
            entry["elements"] += int(tensor.numel())
        return inventory

    def get_eval_model_output(self, batch: dict[str, Any]):
        # now the eval is not supported for embodied sft
        raise NotImplementedError("eval is not supported for embodied sft right now.")

    def get_train_model_output(self, batch: dict[str, Any]):
        if SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.LINGBOTVLA,
            SupportedModel.DREAMZERO,
        ]:
            batch_data = _pytree.tree_map(
                lambda x: (
                    torch.as_tensor(x, device=self.device).contiguous().clone()
                    if isinstance(x, torch.Tensor)
                    else x
                ),
                batch,
            )
            with self.amp_context:
                losses_dict = self.model(forward_type=ForwardType.SFT, data=batch_data)
            if losses_dict.get("dynamics_loss", None) is not None:
                self._dreamzero_loss = {
                    "dynamics_loss": losses_dict["dynamics_loss"],
                    "action_loss": losses_dict["action_loss"],
                }
            return losses_dict["loss"]
        observation, actions = batch

        register_pytree_dataclasses(observation)
        observation = _pytree.tree_map(
            lambda x: (
                torch.as_tensor(x, device=self.device).contiguous().clone()
                if x is not None
                else x
            ),
            observation,
        )
        actions = actions.to(torch.float32)
        actions = actions.to(self.device)

        with self.amp_context:
            losses = self.model(
                forward_type=ForwardType.SFT,
                data={"observation": observation, "actions": actions},
            )

        # train model return the loss
        return losses

    def run_training(self):
        train_metrics = super().run_training()
        if (
            SupportedModel(self.cfg.actor.model.model_type)
            in [SupportedModel.DREAMZERO]
            and self._dreamzero_loss is not None
        ):
            train_metrics.update(
                {
                    "dynamics_loss": self._dreamzero_loss["dynamics_loss"],
                    "action_loss": self._dreamzero_loss["action_loss"],
                }
            )
            self._dreamzero_loss = None
        return train_metrics
