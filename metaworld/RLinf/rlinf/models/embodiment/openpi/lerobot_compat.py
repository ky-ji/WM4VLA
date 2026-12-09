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

"""Compatibility helpers for LeRobot dataset format drift."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any


def patch_lerobot_path_format() -> None:
    """Make older LeRobot readers handle newer cache path layouts.

    Some cached datasets use ``chunk_index`` / ``file_index`` in
    ``meta/info.json``, while the LeRobot version pinned in this environment
    formats paths with ``episode_chunk`` / ``episode_index``. Some caches also
    contain multiple parquet layouts under ``data/``. Patch the loader to read
    the files referenced by metadata instead of scanning every parquet file.
    """

    import lerobot.common.datasets.lerobot_dataset as lerobot_dataset

    metadata_cls = lerobot_dataset.LeRobotDatasetMetadata
    dataset_cls = lerobot_dataset.LeRobotDataset
    if getattr(metadata_cls, "_rlinf_path_format_patch", False):
        return

    original_pull_from_repo = dataset_cls.pull_from_repo

    def format_path(
        metadata: Any,
        template: str,
        ep_index: int,
        **extra_kwargs: Any,
    ) -> Path:
        ep_index = int(ep_index)
        episode_chunk = int(metadata.get_episode_chunk(ep_index))
        path = Path(
            template.format(
                episode_chunk=episode_chunk,
                chunk_index=episode_chunk,
                episode_index=ep_index,
                file_index=ep_index,
                **extra_kwargs,
            )
        )
        if "{file_index" not in template:
            return path

        local_path = Path(
            template.format(
                episode_chunk=episode_chunk,
                chunk_index=episode_chunk,
                episode_index=ep_index,
                file_index=ep_index % int(metadata.chunks_size),
                **extra_kwargs,
            )
        )
        if (
            local_path != path
            and (metadata.root / local_path).exists()
            and not (metadata.root / path).exists()
        ):
            return local_path
        return path

    def get_data_file_path(self, ep_index: int) -> Path:
        return format_path(self, self.data_path, ep_index)

    def get_video_file_path(self, ep_index: int, vid_key: str) -> Path:
        return format_path(self, self.video_path, ep_index, video_key=vid_key)

    def uses_sharded_data_paths(self) -> bool:
        return (
            "{file_index" in self.meta.data_path
            or "{chunk_index" in self.meta.data_path
        )

    def data_files_from_disk(self) -> list[Path]:
        return sorted(
            path.relative_to(self.root)
            for path in (self.root / "data").glob("chunk-*/*.parquet")
        )

    def data_files_for_episodes(self, episodes: list[int]) -> list[Path]:
        if not uses_sharded_data_paths(self):
            return [self.meta.get_data_file_path(ep_idx) for ep_idx in episodes]

        if self.episodes is None:
            return data_files_from_disk(self)

        import pyarrow.parquet as pq

        episode_set = {int(ep_idx) for ep_idx in episodes}
        matched_files = []
        for rel_path in data_files_from_disk(self):
            table = pq.read_table(self.root / rel_path, columns=["episode_index"])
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
        fpaths = [str(fpath) for fpath in data_files_for_episodes(self, episodes)]

        if len(self.meta.video_keys) > 0:
            fpaths += [
                str(self.meta.get_video_file_path(ep_idx, vid_key))
                for vid_key in self.meta.video_keys
                for ep_idx in episodes
            ]

        return list(dict.fromkeys(fpaths))

    def load_hf_dataset(self):
        episodes = (
            self.episodes
            if self.episodes is not None
            else list(range(self.meta.total_episodes))
        )
        files = [
            str(self.root / rel_path)
            for rel_path in data_files_for_episodes(self, episodes)
        ]
        hf_dataset = lerobot_dataset.load_dataset(
            "parquet", data_files=list(dict.fromkeys(files)), split="train"
        )
        if self.episodes is not None:
            episode_set = {int(ep_idx) for ep_idx in self.episodes}
            hf_dataset = hf_dataset.filter(
                lambda item: int(item["episode_index"]) in episode_set
            )
        hf_dataset.set_transform(lerobot_dataset.hf_transform_to_torch)
        return hf_dataset

    def pull_from_repo(
        self,
        allow_patterns: list[str] | str | None = None,
        ignore_patterns: list[str] | str | None = None,
    ) -> None:
        """Avoid a Hub snapshot when every requested local file is present.

        ``LeRobotDataset`` falls back to ``snapshot_download`` whenever its
        first Arrow-cache load raises ``FileNotFoundError``. During distributed
        startup that can be a transient cache race rather than a missing
        episode. A four-rank job would then issue thousands of redundant HEAD
        requests for an otherwise complete local dataset.
        """
        requested = allow_patterns
        if requested is None:
            requested = self.get_episodes_file_paths()
        if isinstance(requested, str):
            requested = [requested]

        requested_paths = [Path(path) for path in requested]
        if requested_paths and all(
            (self.root / path).is_file() for path in requested_paths
        ):
            logging.info(
                "Skipping LeRobot Hub snapshot: all %d requested files exist under %s",
                len(requested_paths),
                self.root,
            )
            return

        original_pull_from_repo(
            self,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
        )

    metadata_cls.get_data_file_path = get_data_file_path
    metadata_cls.get_video_file_path = get_video_file_path
    dataset_cls.get_episodes_file_paths = get_episodes_file_paths
    dataset_cls.load_hf_dataset = load_hf_dataset
    dataset_cls.pull_from_repo = pull_from_repo
    metadata_cls._rlinf_path_format_patch = True
