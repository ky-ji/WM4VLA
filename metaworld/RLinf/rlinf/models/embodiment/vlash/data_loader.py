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
"""VLASH data-loader integration for OpenPI SFT."""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import openpi.training.data_loader as _data
import openpi.transforms as _transforms
from omegaconf import DictConfig, OmegaConf
from openpi.training import config as _config

from rlinf.models.embodiment.vlash.datasets import VLASHDataset

VLASH_POLICY_METADATA_KEY = "vlash_train"
ORIGINAL_CREATE_DATA_LOADER = _data.create_data_loader
ORIGINAL_CREATE_TORCH_DATASET = _data.create_torch_dataset


@dataclasses.dataclass(frozen=True)
class VLASHSettings:
    dataset_root: str | None = None
    max_delay_steps: int = 4
    fixed_delay_steps: int | None = None
    tolerance_s: float = 1e-4
    use_state_ground_truth: bool = False
    state_key: str = "state"
    action_key: str | None = None


def _as_plain_dict(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, DictConfig):
        return OmegaConf.to_container(raw, resolve=True)
    if isinstance(raw, dict):
        return raw
    raise TypeError(f"Expected dict-like VLASH settings, got {type(raw).__name__}.")


def _first_data_path(data_paths: Any) -> str | None:
    if data_paths is None:
        return None
    if isinstance(data_paths, str):
        return data_paths
    if isinstance(data_paths, (list, tuple)) and data_paths:
        return str(data_paths[0])
    return str(data_paths)


def _get_vlash_settings(config: _config.TrainConfig) -> VLASHSettings | None:
    metadata = config.policy_metadata or {}
    raw = metadata.get(VLASH_POLICY_METADATA_KEY)
    if raw is None:
        return None
    if isinstance(raw, VLASHSettings):
        return raw
    raw_dict = _as_plain_dict(raw)
    return VLASHSettings(
        dataset_root=raw_dict.get("dataset_root"),
        max_delay_steps=int(raw_dict.get("max_delay_steps", 4)),
        fixed_delay_steps=(
            int(raw_dict["fixed_delay_steps"])
            if raw_dict.get("fixed_delay_steps") is not None
            else None
        ),
        tolerance_s=float(raw_dict.get("tolerance_s", 1e-4)),
        use_state_ground_truth=bool(raw_dict.get("use_state_ground_truth", False)),
        state_key=str(raw_dict.get("state_key", "state")),
        action_key=raw_dict.get("action_key"),
    )


def _with_vlash_metadata(
    config: _config.TrainConfig,
    settings: VLASHSettings,
) -> _config.TrainConfig:
    policy_metadata = dict(config.policy_metadata or {})
    policy_metadata[VLASH_POLICY_METADATA_KEY] = dataclasses.asdict(settings)
    return dataclasses.replace(config, policy_metadata=policy_metadata)


def _with_openpi_model_overrides(
    config: _config.TrainConfig,
    openpi_cfg: Any,
) -> _config.TrainConfig:
    """Apply OpenPI model overrides that also affect data loading."""
    raw_cfg = _as_plain_dict(openpi_cfg)
    if not raw_cfg:
        return config

    model_fields = {field.name for field in dataclasses.fields(config.model)}
    model_kwargs = {key: value for key, value in raw_cfg.items() if key in model_fields}
    if not model_kwargs:
        return config

    return dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, **model_kwargs),
    )


def _with_data_assets_dir(
    config: _config.TrainConfig,
    assets_dir: str | None,
) -> _config.TrainConfig:
    if assets_dir is None:
        return config
    data_config = config.data
    if not (
        dataclasses.is_dataclass(data_config)
        and hasattr(data_config, "assets")
        and dataclasses.is_dataclass(data_config.assets)
    ):
        return config
    data_config = dataclasses.replace(
        data_config,
        assets=dataclasses.replace(data_config.assets, assets_dir=assets_dir),
    )
    return dataclasses.replace(config, data=data_config)


def create_vlash_torch_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    settings: VLASHSettings,
):
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create VLASH dataset.")
    if repo_id == "fake":
        raise NotImplementedError("VLASH wrapper does not support fake datasets.")

    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(
        repo_id, root=settings.dataset_root
    )
    delta_timestamps = {
        key: [t / dataset_meta.fps for t in range(action_horizon)]
        for key in data_config.action_sequence_keys
    }
    action_key = settings.action_key
    if action_key is None:
        action_key = (
            data_config.action_sequence_keys[0]
            if data_config.action_sequence_keys
            else "actions"
        )

    dataset = VLASHDataset(
        repo_id,
        root=settings.dataset_root,
        delta_timestamps=delta_timestamps,
        max_delay_steps=settings.max_delay_steps,
        fixed_delay_steps=settings.fixed_delay_steps,
        tolerance_s=settings.tolerance_s,
        use_state_ground_truth=settings.use_state_ground_truth,
        state_key=settings.state_key,
        action_key=action_key,
    )

    if data_config.prompt_from_task:
        dataset = _data.TransformedDataset(
            dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)]
        )
    return dataset


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding=None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: str = "jax",
):
    settings = _get_vlash_settings(config)
    if settings is None:
        return _data.create_data_loader(
            config,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )

    logging.info("Using VLASH dataset settings: %s", settings)

    def _patched_create_torch_dataset(
        data_config, action_horizon, model_config, *args, **kwargs
    ):
        del model_config, args, kwargs
        return create_vlash_torch_dataset(data_config, action_horizon, settings)

    _data.create_torch_dataset = _patched_create_torch_dataset
    try:
        return ORIGINAL_CREATE_DATA_LOADER(
            config,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    finally:
        _data.create_torch_dataset = ORIGINAL_CREATE_TORCH_DATASET


def build_vlash_sft_dataloader(
    cfg: DictConfig,
    world_size: int,
    data_paths: Any,
):
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from rlinf.models.embodiment.openpi.lerobot_compat import patch_lerobot_path_format

    patch_lerobot_path_format()

    config = get_openpi_config(
        cfg.actor.model.openpi.config_name,
        model_path=cfg.actor.model.model_path,
        batch_size=cfg.actor.micro_batch_size * world_size,
        data_kwargs=getattr(cfg.actor, "openpi_data", None),
    )
    config = _with_openpi_model_overrides(config, cfg.actor.model.openpi)
    vlash_cfg = _as_plain_dict(getattr(cfg.actor.model, "vlash", None))
    config = _with_data_assets_dir(
        config,
        vlash_cfg.get("assets_dir") or vlash_cfg.get("norm_stats_dir"),
    )
    dataset_root = vlash_cfg.get("dataset_root") or _first_data_path(data_paths)
    settings = VLASHSettings(
        dataset_root=dataset_root,
        max_delay_steps=int(vlash_cfg.get("max_delay_steps", 4)),
        fixed_delay_steps=(
            int(vlash_cfg["fixed_delay_steps"])
            if vlash_cfg.get("fixed_delay_steps") is not None
            else None
        ),
        tolerance_s=float(vlash_cfg.get("tolerance_s", 1e-4)),
        use_state_ground_truth=bool(vlash_cfg.get("use_state_ground_truth", False)),
        state_key=str(vlash_cfg.get("state_key", "state")),
        action_key=vlash_cfg.get("action_key"),
    )
    config = _with_vlash_metadata(config, settings)
    data_loader = create_data_loader(config, framework="pytorch", shuffle=True)
    return data_loader, data_loader.data_config()
