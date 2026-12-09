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
"""LeRobot dataset wrapper for VLASH-style temporal delay sampling."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable

import torch
from datasets import load_dataset
from lerobot.common.datasets.lerobot_dataset import (
    LeRobotDataset,
    hf_transform_to_torch,
)


class VLASHDataset(LeRobotDataset):
    """LeRobotDataset with temporal delay augmentation.

    The observation image is read at timestep ``t`` while sequence fields such
    as the action chunk are queried from ``t + offset``. The offset is either
    fixed by ``fixed_delay_steps`` or sampled uniformly in
    ``[0, max_delay_steps]`` independently of episode boundaries. Out-of-bounds
    sequence positions are clamped for lookup and marked through the
    corresponding ``*_is_pad`` mask.

    For MetaWorld-style datasets, ``use_state_ground_truth`` should stay
    ``False`` so offset states use the previous action ``a_{t+offset-1}`` as a
    proxy future state. For LIBERO-style datasets, set it to ``True`` so offset
    states use the recorded future state ``s_{t+offset}``.
    """

    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        episodes: list[int] | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[str, list[float]] | None = None,
        tolerance_s: float = 1e-4,
        revision: str | None = None,
        force_cache_sync: bool = False,
        download_videos: bool = True,
        video_backend: str | None = None,
        max_delay_steps: int = 0,
        fixed_delay_steps: int | None = None,
        *,
        use_state_ground_truth: bool = False,
        state_key: str = "state",
        action_key: str = "actions",
    ) -> None:
        if max_delay_steps < 0:
            raise ValueError(
                f"max_delay_steps must be non-negative, got {max_delay_steps}"
            )
        if fixed_delay_steps is not None and fixed_delay_steps < 0:
            raise ValueError(
                f"fixed_delay_steps must be non-negative, got {fixed_delay_steps}"
            )

        self.max_delay_steps = int(max_delay_steps)
        self.fixed_delay_steps = (
            int(fixed_delay_steps) if fixed_delay_steps is not None else None
        )
        self.use_state_ground_truth = use_state_ground_truth
        self.state_key = state_key
        self.action_key = action_key
        self._last_offset = 0

        super().__init__(
            repo_id=repo_id,
            root=root,
            episodes=episodes,
            image_transforms=image_transforms,
            delta_timestamps=delta_timestamps,
            tolerance_s=tolerance_s,
            revision=revision,
            force_cache_sync=force_cache_sync,
            download_videos=download_videos,
            video_backend=video_backend,
        )

        if self.delta_indices is None:
            raise ValueError("VLASHDataset requires delta_timestamps.")

    def _format_episode_path(
        self,
        template: str,
        ep_idx: int,
        **extra_kwargs,
    ) -> Path:
        """Format LeRobot v2/v3 episode file path templates."""
        ep_idx = int(ep_idx)
        episode_chunk = int(self.meta.get_episode_chunk(ep_idx))
        chunks_size = int(self.meta.chunks_size)
        path = Path(
            template.format(
                episode_chunk=episode_chunk,
                chunk_index=episode_chunk,
                episode_index=ep_idx,
                file_index=ep_idx,
                **extra_kwargs,
            )
        )
        if "{file_index" not in template:
            return path

        local_path = Path(
            template.format(
                episode_chunk=episode_chunk,
                chunk_index=episode_chunk,
                episode_index=ep_idx,
                file_index=ep_idx % chunks_size,
                **extra_kwargs,
            )
        )
        if (
            local_path != path
            and (self.root / local_path).exists()
            and not (self.root / path).exists()
        ):
            return local_path
        return path

    def _get_data_file_path(self, ep_idx: int) -> Path:
        return self._format_episode_path(self.meta.data_path, ep_idx)

    def _get_video_file_path(self, ep_idx: int, vid_key: str) -> Path:
        return self._format_episode_path(
            self.meta.video_path,
            ep_idx,
            video_key=vid_key,
        )

    def _uses_file_index_paths(self) -> bool:
        return (
            "{file_index" in self.meta.data_path
            or "{chunk_index" in self.meta.data_path
        )

    def _data_files_from_disk(self) -> list[Path]:
        return sorted(
            path.relative_to(self.root)
            for path in (self.root / "data").glob("chunk-*/*.parquet")
        )

    def _video_files_from_disk(self) -> list[Path]:
        return sorted(
            path.relative_to(self.root)
            for path in (self.root / "videos").glob("*/*/*.mp4")
        )

    def _data_files_for_episodes(self, episodes: list[int]) -> list[Path]:
        if not self._uses_file_index_paths():
            return [self._get_data_file_path(ep_idx) for ep_idx in episodes]

        import pyarrow.parquet as pq

        episode_set = {int(ep_idx) for ep_idx in episodes}
        matched_files = []
        for rel_path in self._data_files_from_disk():
            table = pq.read_table(
                self.root / rel_path,
                columns=["episode_index"],
            )
            file_episodes = {int(ep_idx) for ep_idx in table["episode_index"].unique()}
            if episode_set.intersection(file_episodes):
                matched_files.append(rel_path)
        return matched_files

    def get_episodes_file_paths(self) -> list[Path]:
        episodes = (
            self.episodes
            if self.episodes is not None
            else list(range(self.meta.total_episodes))
        )

        if self._uses_file_index_paths():
            data_files = (
                self._data_files_from_disk()
                if self.episodes is None
                else self._data_files_for_episodes(episodes)
            )
            fpaths = [str(fpath) for fpath in data_files]
        else:
            fpaths = [str(self._get_data_file_path(ep_idx)) for ep_idx in episodes]

        if len(self.meta.video_keys) > 0 and self._uses_file_index_paths():
            fpaths += [str(fpath) for fpath in self._video_files_from_disk()]
        elif len(self.meta.video_keys) > 0:
            fpaths += [
                str(self._get_video_file_path(ep_idx, vid_key))
                for vid_key in self.meta.video_keys
                for ep_idx in episodes
            ]
        return fpaths

    def load_hf_dataset(self):
        episodes = (
            self.episodes
            if self.episodes is not None
            else list(range(self.meta.total_episodes))
        )
        files = [
            str(self.root / rel_path)
            for rel_path in self._data_files_for_episodes(episodes)
        ]
        hf_dataset = load_dataset("parquet", data_files=files, split="train")
        if self.episodes is not None:
            episode_set = {int(ep_idx) for ep_idx in self.episodes}
            hf_dataset = hf_dataset.filter(
                lambda item: int(item["episode_index"]) in episode_set
            )
        hf_dataset.set_transform(hf_transform_to_torch)
        return hf_dataset

    def _episode_bounds(self, ep_idx: int) -> tuple[int, int]:
        """Return episode start and exclusive end indices."""
        ep_idx = int(ep_idx)
        if hasattr(self, "meta") and hasattr(self.meta, "episodes"):
            episode = self.meta.episodes[ep_idx]
            if "dataset_from_index" in episode and "dataset_to_index" in episode:
                return (
                    int(episode["dataset_from_index"]),
                    int(episode["dataset_to_index"]),
                )

        return (
            int(self.episode_data_index["from"][ep_idx].item()),
            int(self.episode_data_index["to"][ep_idx].item()),
        )

    def _get_query_indices(
        self, idx: int, ep_idx: int
    ) -> tuple[dict[str, list[int]], dict[str, torch.BoolTensor]]:
        ep_start, ep_end = self._episode_bounds(ep_idx)
        offset = self._sample_delay_steps()
        self._last_offset = offset

        query_indices = {
            key: [
                max(ep_start, min(ep_end - 1, idx + delta + offset))
                for delta in delta_idx
            ]
            for key, delta_idx in self.delta_indices.items()
        }
        padding = {
            f"{key}_is_pad": torch.BoolTensor(
                [
                    (idx + delta + offset < ep_start) | (idx + delta + offset >= ep_end)
                    for delta in delta_idx
                ]
            )
            for key, delta_idx in self.delta_indices.items()
        }
        return query_indices, padding

    def _sample_delay_steps(self) -> int:
        """Return the fixed delay or sample a delay from the configured range."""
        if self.fixed_delay_steps is not None:
            return self.fixed_delay_steps
        if self.max_delay_steps > 0:
            return random.randint(0, self.max_delay_steps)
        return 0

    def __getitem__(self, idx: int) -> dict:
        item = super().__getitem__(idx)

        offset = self._last_offset
        item["vlash_offset"] = torch.tensor(offset, dtype=torch.int64)
        if offset <= 0:
            return item

        ep_idx = item["episode_index"].item()
        ep_start, ep_end = self._episode_bounds(ep_idx)

        if self.use_state_ground_truth:
            future_idx = max(ep_start, min(ep_end - 1, idx + offset))
            new_state = self.hf_dataset[future_idx][self.state_key]
        else:
            prev_idx = max(ep_start, min(ep_end - 1, idx + offset - 1))
            obs_state = item[self.state_key]
            prev_action = self.hf_dataset[prev_idx][self.action_key]

            if obs_state.dim() != 1 or prev_action.dim() != 1:
                raise ValueError(
                    "VLASHDataset only supports 1D state and action tensors."
                )
            if obs_state.shape[0] != prev_action.shape[0]:
                raise ValueError(
                    "State and action dimensions differ. "
                    "Set use_state_ground_truth=True for this dataset."
                )

            new_state = prev_action

        item[self.state_key] = new_state
        return item
