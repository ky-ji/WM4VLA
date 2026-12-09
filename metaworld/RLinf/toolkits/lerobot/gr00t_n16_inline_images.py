# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GR00T N1.6 loader extension for images embedded in LeRobot parquet files."""

from __future__ import annotations

import sys
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

INLINE_IMAGE_LOADER_MARKER = "_rlinf_supports_inline_lerobot_images"
LANGUAGE_META_KEYS = {"task", "sub_task"}
_BASE_LEROBOT_EPISODE_LOADER = None


def decode_inline_image(value: Any, dataset_root: Path) -> np.ndarray:
    """Decode a LeRobot image cell into an RGB uint8 HWC array."""
    if isinstance(value, Image.Image):
        return np.asarray(value.convert("RGB"), dtype=np.uint8)

    if isinstance(value, dict):
        image_bytes = value.get("bytes")
        image_path = value.get("path")
        if image_bytes is not None:
            value = bytes(image_bytes)
        elif image_path:
            value = Path(image_path)
        else:
            raise ValueError("Image dictionary contains neither bytes nor a path")

    if isinstance(value, (bytes, bytearray, memoryview)):
        with Image.open(BytesIO(bytes(value))) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)

    if isinstance(value, (str, Path)):
        path = Path(value)
        if not path.is_absolute():
            path = dataset_root / path
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)

    array = np.asarray(value)
    if array.ndim == 3 and array.shape[0] in (1, 3, 4):
        array = np.moveaxis(array, 0, -1)
    if np.issubdtype(array.dtype, np.floating):
        scale = 255.0 if float(np.max(array)) <= 1.0 else 1.0
        array = np.clip(array * scale, 0, 255).astype(np.uint8)
    else:
        array = array.astype(np.uint8, copy=False)
    return np.asarray(Image.fromarray(array).convert("RGB"), dtype=np.uint8)


def _decode_image_column(
    original_df: pd.DataFrame,
    original_key: str,
    dataset_root: Path,
    episode_index: int,
) -> pd.Series:
    """Decode real images or manifest-selected WM4VLA replacements."""
    from toolkits.lerobot.gr00t_n16_wm4vla_images import (
        get_wm4vla_image_manifest_from_env,
    )

    manifest = get_wm4vla_image_manifest_from_env()
    if manifest is None:
        return original_df[original_key].map(
            lambda value: decode_inline_image(value, dataset_root)
        )
    if "frame_index" not in original_df:
        raise KeyError("WM4VLA image replacement requires frame_index in parquet")

    decoded_images = []
    for value, frame_index in zip(
        original_df[original_key], original_df["frame_index"], strict=True
    ):
        replacement_path = manifest.resolve(episode_index, int(frame_index))
        decoded_images.append(
            decode_inline_image(
                replacement_path if replacement_path is not None else value,
                dataset_root,
            )
        )
    return pd.Series(decoded_images, index=original_df.index, dtype=object)


def _replace_wm4vla_state_with_source_actions(
    original_df: pd.DataFrame,
    episode_index: int,
) -> pd.DataFrame:
    """Use each manifest image's source-frame action as the policy state."""
    from toolkits.lerobot.gr00t_n16_wm4vla_images import (
        get_wm4vla_image_manifest_from_env,
    )

    manifest = get_wm4vla_image_manifest_from_env()
    if manifest is None:
        return original_df
    if "frame_index" not in original_df:
        raise KeyError("WM4VLA state replacement requires frame_index in parquet")
    if "observation.state" not in original_df:
        raise KeyError("WM4VLA state replacement requires observation.state in parquet")
    if "action" not in original_df:
        raise KeyError("WM4VLA state replacement requires action in parquet")

    frame_positions: dict[int, int] = {}
    for position, frame_index in enumerate(original_df["frame_index"]):
        frame_index = int(frame_index)
        if frame_index in frame_positions:
            raise ValueError(
                f"Duplicate frame_index={frame_index} in episode {episode_index}"
            )
        frame_positions[frame_index] = position

    policy_states = []
    for current_position, frame_index in enumerate(original_df["frame_index"]):
        record = manifest.resolve_record(episode_index, int(frame_index))
        if record is None:
            policy_states.append(
                np.zeros_like(
                    np.asarray(original_df["action"].iloc[current_position])
                )
            )
            continue
        if record.source_frame_index is None:
            raise ValueError(
                "WM4VLA manifest record is missing source_frame_index for "
                f"episode_index={episode_index}, frame_index={int(frame_index)}"
            )
        try:
            source_position = frame_positions[record.source_frame_index]
        except KeyError as exc:
            raise IndexError(
                "WM4VLA source frame is not present in the episode parquet: "
                f"episode_index={episode_index}, "
                f"frame_index={int(frame_index)}, "
                f"source_frame_index={record.source_frame_index}"
            ) from exc
        policy_states.append(original_df["action"].iloc[source_position])

    policy_df = original_df.copy()
    policy_df["observation.state"] = pd.Series(
        policy_states,
        index=original_df.index,
        dtype=object,
    )
    return policy_df


def _replace_wm4vla_state_statistics(
    statistics: dict[str, Any],
) -> dict[str, Any]:
    """Match policy-state normalization to the source actions stored in it."""
    action_statistics = statistics.get("action", {})
    try:
        state_statistics = {
            "eef_position": deepcopy(action_statistics["eef_delta"]),
            "gripper": deepcopy(action_statistics["gripper"]),
        }
    except KeyError as exc:
        raise KeyError(
            "WM4VLA a[t-D] state requires action statistics for "
            "eef_delta and gripper"
        ) from exc

    updated = deepcopy(statistics)
    updated["state"] = state_statistics
    return updated


def _get_wm4vla_dataset_statistics(self) -> dict[str, Any]:
    """Return dataset statistics for the a[t-D] policy-state protocol."""
    if _BASE_LEROBOT_EPISODE_LOADER is None:
        raise RuntimeError("The original GR00T episode loader is not installed")
    statistics = _BASE_LEROBOT_EPISODE_LOADER.get_dataset_statistics(self)
    from toolkits.lerobot.gr00t_n16_wm4vla_images import (
        get_wm4vla_image_manifest_from_env,
    )

    if get_wm4vla_image_manifest_from_env() is None:
        return statistics
    return _replace_wm4vla_state_statistics(statistics)


def _enable_wm4vla_statistics_override() -> None:
    """Make dataset a[t-D] statistics replace checkpoint state statistics."""
    from gr00t.configs import base_config

    current_get_default_config = base_config.get_default_config
    if getattr(current_get_default_config, "_rlinf_wm4vla_statistics", False):
        return

    def get_default_config_with_wm4vla_statistics(*args, **kwargs):
        config = current_get_default_config(*args, **kwargs)
        config.data.override_pretraining_statistics = True
        return config

    get_default_config_with_wm4vla_statistics._rlinf_wm4vla_statistics = True
    base_config.get_default_config = get_default_config_with_wm4vla_statistics


def _load_parquet_data_with_inline_images(self, episode_index: int) -> pd.DataFrame:
    """Load low-dimensional data and decode configured inline image columns."""
    chunk_idx = episode_index // self.chunk_size
    parquet_filename = self.data_path_pattern.format(
        episode_chunk=chunk_idx,
        episode_index=episode_index,
    )
    parquet_path = self.dataset_path / parquet_filename
    original_df = pd.read_parquet(parquet_path)
    loaded_df = pd.DataFrame(index=original_df.index)

    if "language" in self.modality_configs:
        for key in self.modality_configs["language"].modality_keys:
            if key in LANGUAGE_META_KEYS:
                continue
            if not key.startswith("annotation."):
                raise ValueError(f"Language key must start with 'annotation.': {key}")
            subkey = key.removeprefix("annotation.")
            if subkey not in self.modality_meta["annotation"]:
                raise KeyError(f"Language key {subkey} is missing from modality.json")
            original_key = self.modality_meta["annotation"][subkey].get(
                "original_key", key
            )
            loaded_df[f"language.{key}"] = original_df[original_key].map(
                self.tasks_map.__getitem__
            )

    for modality_type in ("state", "action"):
        if modality_type not in self.modality_configs:
            continue
        modality_df = (
            _replace_wm4vla_state_with_source_actions(original_df, episode_index)
            if modality_type == "state"
            else original_df
        )
        joint_groups_df = self._extract_joint_groups(
            modality_df,
            self.modality_configs[modality_type].modality_keys,
            modality_type,
        )
        for joint_group in joint_groups_df.columns:
            loaded_df[f"{modality_type}.{joint_group}"] = joint_groups_df[joint_group]

    if "video" in self.modality_configs:
        for image_key in self.modality_configs["video"].modality_keys:
            original_key = self.modality_meta["video"][image_key].get(
                "original_key", f"observation.images.{image_key}"
            )
            feature = self.feature_config.get(original_key)
            if feature is None:
                raise KeyError(
                    f"Image feature {original_key} is missing from info.json"
                )
            if feature.get("dtype") != "image":
                continue
            loaded_df[f"video.{image_key}"] = _decode_image_column(
                original_df,
                original_key,
                self.dataset_path,
                episode_index,
            )

    return loaded_df


def _load_external_video_data(self, episode_index: int, indices: np.ndarray):
    """Use the official video decoder only for non-inline camera features."""
    from gr00t.utils.video_utils import get_frames_by_indices

    video_data = {}
    if not self.video_path_pattern or "video" not in self.modality_configs:
        return video_data

    chunk_idx = episode_index // self.chunk_size
    for image_key in self.modality_configs["video"].modality_keys:
        original_key = self.modality_meta["video"][image_key].get(
            "original_key", f"observation.images.{image_key}"
        )
        feature = self.feature_config.get(original_key)
        if feature is None:
            raise KeyError(f"Image feature {original_key} is missing from info.json")
        if feature.get("dtype") == "image":
            continue

        video_filename = self.video_path_pattern.format(
            episode_chunk=chunk_idx,
            video_key=original_key,
            episode_index=episode_index,
        )
        video_path = self.dataset_path / video_filename
        video_data[image_key] = get_frames_by_indices(
            str(video_path),
            indices,
            video_backend=self.video_backend,
            video_backend_kwargs=self.video_backend_kwargs or {},
        )
    return video_data


def install_inline_image_loader():
    """Install the inline-image subclass into N1.6's dataset entry points."""
    global _BASE_LEROBOT_EPISODE_LOADER

    from gr00t.data.dataset import lerobot_episode_loader as loader_module

    from toolkits.lerobot.gr00t_n16_wm4vla_images import (
        get_wm4vla_image_manifest_from_env,
    )

    current_class = loader_module.LeRobotEpisodeLoader
    if getattr(current_class, INLINE_IMAGE_LOADER_MARKER, False):
        return current_class
    _BASE_LEROBOT_EPISODE_LOADER = current_class

    wm4vla_enabled = get_wm4vla_image_manifest_from_env() is not None
    if wm4vla_enabled:
        _enable_wm4vla_statistics_override()

    inline_class = type(
        "InlineImageLeRobotEpisodeLoader",
        (current_class,),
        {
            "__module__": __name__,
            INLINE_IMAGE_LOADER_MARKER: True,
            "_load_parquet_data": _load_parquet_data_with_inline_images,
            "_load_video_data": _load_external_video_data,
            "get_dataset_statistics": _get_wm4vla_dataset_statistics,
        },
    )
    globals()["InlineImageLeRobotEpisodeLoader"] = inline_class
    loader_module.LeRobotEpisodeLoader = inline_class

    # Replace references held by modules that may already have imported the
    # official class before this hook ran.
    for module_name in (
        "gr00t.data.dataset.sharded_single_step_dataset",
        "gr00t.data.stats",
        "gr00t.eval.open_loop_eval",
        "gr00t.policy.replay_policy",
    ):
        module = sys.modules.get(module_name)
        if module is not None:
            module.LeRobotEpisodeLoader = inline_class
    return inline_class
