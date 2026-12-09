# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dataset adapter for the frozen MetaWorld MT50 LeRobot v2 episode layout.

MetaWorld differs from the LIBERO adapters in two important ways:
  - It has one camera: observation.image.
  - Source images may be 480x480 and are resized here to 256x256.

Each item returns one single-view short video with the same leading view
dimension used by the shared wm4vla collate function:
  video        : [1, 3, 5, 256, 256] uint8
  action       : [1, max_delay, 5] float32 by default, or [1, 4, 384]
                 for the DreamDojo union-action encoding
  delay_scalar : [1, 1] float32
  t5_text_embeddings : [1, 512, 1024] task T5 by default, or the official
                       [1, 512, 100352] CR1 empty embedding for DreamDojo

The opt-in ``joint_delay_tree`` ablation instead returns six exact K1 clips:
  video        : [1, 6, 3, 5, 256, 256] uint8
  action       : [1, 6, 5] float32       # A1..A6, all valid
  delay_scalar : [1, 6, 1] float32       # normalized delays 1..6
"""

from __future__ import annotations

import io
import json
import os
import pathlib
import pickle
import warnings
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from wm4vla.conditioning import normalize_delay_scalar, pack_masked_action_sequence
from wm4vla.conditioning.dreamdojo_action import adapt_metaworld_action_to_dreamdojo
from wm4vla.configs.wm_conditioning import (
    METAWORLD_ACTION_CHUNK_LEN,
    METAWORLD_TRAIN_DELAY_MIN,
)
from wm4vla.datasets.metaworld_snapshot import canonical_episode_paths

_DEFAULT_DATA_ROOT = "./data/metaworld_mt50"

_IMAGE_KEY = "observation.image"
_ACT_KEY = "action"

_TEMPORAL_COMPRESSION = 4
_SEQUENCE_LENGTH = 1 + _TEMPORAL_COMPRESSION
_TARGET_IMAGE_SIZE = 256
_MAX_RETRIES = 16

_ACTION_ENCODING_MASKED_V1 = "wm4vla_masked_v1"
_ACTION_ENCODING_DREAMDOJO_V1 = "dreamdojo_union_reserved_v1"
_ACTION_ENCODINGS = {_ACTION_ENCODING_MASKED_V1, _ACTION_ENCODING_DREAMDOJO_V1}

_TEXT_ENCODING_T5_TASK_V1 = "t5_task_v1"
_TEXT_ENCODING_DREAMDOJO_CR1_EMPTY_V1 = "dreamdojo_cr1_empty_v1"
_TEXT_ENCODINGS = {_TEXT_ENCODING_T5_TASK_V1, _TEXT_ENCODING_DREAMDOJO_CR1_EMPTY_V1}

_BILINEAR = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR


def _decode_image(cell, image_size: int) -> np.ndarray:
    """Decode a LeRobot image cell into an RGB uint8 array with fixed size."""
    if not isinstance(cell, dict):
        raise TypeError(f"Expected dict image cell, got {type(cell)}")

    raw = cell.get("bytes") or cell.get("path")
    if not isinstance(raw, (bytes, bytearray)):
        raise ValueError(f"Unexpected image cell format: {list(cell.keys())}")

    image = Image.open(io.BytesIO(raw)).convert("RGB")
    if image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), _BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def _load_task_map(data_root: pathlib.Path) -> dict[int, str]:
    tasks_file = data_root / "meta" / "tasks.jsonl"
    if not tasks_file.exists():
        return {}
    text = tasks_file.read_text().strip()
    if not text:
        return {}
    return {item["task_index"]: item["task"] for item in (json.loads(line) for line in text.splitlines())}


class MetaWorldDataset(Dataset):
    """PyTorch dataset for single-camera MetaWorld skip-dynamics training."""

    def __init__(
        self,
        data_root: str | None = None,
        max_delay: int = METAWORLD_ACTION_CHUNK_LEN,
        sampled_delay_min: int | None = None,
        sampled_delay_max: int | None = None,
        fixed_delay: int | None = None,
        delay_normalization_max: int | None = None,
        val_ratio: float = 0.1,
        mode: str = "train",
        seed: int = 0,
        t5_emb_path: str | None = None,
        task_indices: Sequence[int] | None = None,
        image_size: int = _TARGET_IMAGE_SIZE,
        joint_delay_tree: bool = False,
        strict_indexing: bool = False,
        supported_delay_min: int = METAWORLD_TRAIN_DELAY_MIN,
        manifest_path: str | None = None,
        external_validation_manifest: str | None = None,
        external_validation_file_sha256: str | None = None,
        external_validation_identity_sha256: str | None = None,
        external_validation_dataset_entries_sha256: str | None = None,
        external_validation_dataset_tree_sha256: str | None = None,
        model_search_canary_manifest: str | None = None,
        model_search_canary_file_sha256: str | None = None,
        action_encoding: str = _ACTION_ENCODING_MASKED_V1,
        text_encoding: str = _TEXT_ENCODING_T5_TASK_V1,
        dreamdojo_cr1_emb_path: str | None = None,
        shared_delay_k6_exact: bool = False,
    ):
        super().__init__()
        if mode not in ("train", "val"):
            raise ValueError(f"mode must be 'train' or 'val', got {mode!r}")

        if data_root is None:
            data_root = os.environ.get("METAWORLD_DATA_ROOT", _DEFAULT_DATA_ROOT)

        self.data_root = pathlib.Path(data_root)
        self.max_delay = int(max_delay)
        self.supported_delay_min = int(supported_delay_min)
        self.sampled_delay_min = (
            self.supported_delay_min
            if sampled_delay_min is None
            else int(sampled_delay_min)
        )
        self.sampled_delay_max = self.max_delay if sampled_delay_max is None else int(sampled_delay_max)
        self.fixed_delay = None if fixed_delay is None else int(fixed_delay)
        self.delay_normalization_max = (
            self.max_delay if delay_normalization_max is None else int(delay_normalization_max)
        )
        self.mode = mode
        self.sequence_length = _SEQUENCE_LENGTH
        self.task_indices = set(task_indices) if task_indices is not None else None
        self.image_size = int(image_size)
        self.joint_delay_tree = bool(joint_delay_tree)
        self.strict_indexing = bool(strict_indexing)
        if action_encoding not in _ACTION_ENCODINGS:
            raise ValueError(f"action_encoding must be one of {sorted(_ACTION_ENCODINGS)}, got {action_encoding!r}")
        self.action_encoding = action_encoding
        if text_encoding not in _TEXT_ENCODINGS:
            raise ValueError(f"text_encoding must be one of {sorted(_TEXT_ENCODINGS)}, got {text_encoding!r}")
        if (action_encoding == _ACTION_ENCODING_DREAMDOJO_V1) != (
            text_encoding == _TEXT_ENCODING_DREAMDOJO_CR1_EMPTY_V1
        ):
            raise ValueError("DreamDojo action and CR1 text encodings must be enabled together")
        self.text_encoding = text_encoding
        self.shared_delay_k6_exact = bool(shared_delay_k6_exact)
        if self.joint_delay_tree and self.shared_delay_k6_exact:
            raise ValueError("joint_delay_tree and shared_delay_k6_exact are mutually exclusive")
        if self.joint_delay_tree:
            if self.max_delay != METAWORLD_ACTION_CHUNK_LEN:
                raise ValueError(
                    "joint-delay Tree mode requires exactly "
                    f"{METAWORLD_ACTION_CHUNK_LEN} delay branches"
                )
            if self.sampled_delay_min != METAWORLD_TRAIN_DELAY_MIN:
                raise ValueError(
                    "joint-delay Tree mode requires the complete delay range "
                    f"{METAWORLD_TRAIN_DELAY_MIN}..{METAWORLD_ACTION_CHUNK_LEN}"
                )
            if self.sampled_delay_max != self.max_delay:
                raise ValueError(
                    "joint-delay Tree mode requires sampled_delay_max == max_delay"
                )
            if self.fixed_delay is not None:
                raise ValueError("joint-delay Tree mode packs all delays and forbids fixed_delay")
        if self.shared_delay_k6_exact:
            if (
                self.action_encoding != _ACTION_ENCODING_DREAMDOJO_V1
                or self.text_encoding != _TEXT_ENCODING_DREAMDOJO_CR1_EMPTY_V1
            ):
                raise ValueError("K6 exact mode requires DreamDojo action and CR1 encodings")
            if self.max_delay != 6 or self.supported_delay_min != 1:
                raise ValueError("K6 exact mode requires the immutable delay range 1..6")
            if self.fixed_delay is not None:
                raise ValueError("K6 exact mode packs all delays and forbids fixed_delay")
        self.fps = self._read_fps()
        self.manifest_path = manifest_path or os.environ.get("METAWORLD_DATASET_MANIFEST")
        self.dataset_tree_sha256 = os.environ.get("METAWORLD_DATASET_TREE_SHA256")
        self.dataset_revision = os.environ.get("METAWORLD_DATASET_REVISION")
        self.dataset_snapshot = None
        self.external_validation = None
        self.model_search_split = None
        self._selected_episode_ids: set[int] | None = None

        if self.manifest_path:
            if not self.dataset_tree_sha256:
                raise ValueError("METAWORLD_DATASET_MANIFEST requires METAWORLD_DATASET_TREE_SHA256")
            if not self.dataset_revision:
                raise ValueError("METAWORLD_DATASET_MANIFEST requires METAWORLD_DATASET_REVISION")
            self._episode_files, self.dataset_snapshot = canonical_episode_paths(
                self.data_root,
                self.manifest_path,
                expected_tree_sha256=self.dataset_tree_sha256,
                expected_revision=self.dataset_revision,
            )
        else:
            data_dir = self.data_root / "data"
            self._episode_files = sorted(data_dir.glob("chunk-*/*.parquet"))
            if not self._episode_files:
                raise FileNotFoundError(
                    f"No MetaWorld parquet files found in {data_dir}/chunk-*"
                )

        external_validation_manifest = external_validation_manifest or os.environ.get(
            "METAWORLD_EXTERNAL_VALIDATION_MANIFEST"
        )
        model_search_canary_manifest = model_search_canary_manifest or os.environ.get(
            "WM4VLA_MODEL_SEARCH_CANARY_MANIFEST"
        )
        if external_validation_manifest or model_search_canary_manifest:
            raise RuntimeError(
                "External frozen validation / canary manifests are not bundled in this release. "
                "Leave METAWORLD_EXTERNAL_VALIDATION_MANIFEST and WM4VLA_MODEL_SEARCH_CANARY_MANIFEST "
                "unset to use the standard deterministic 90/10 Meta-World split."
            )

        if not (1 <= self.supported_delay_min <= self.max_delay):
            raise ValueError(
                f"supported_delay_min must be in [1, {self.max_delay}], "
                f"got {self.supported_delay_min}"
            )
        if not (self.supported_delay_min <= self.sampled_delay_min <= self.max_delay):
            raise ValueError(
                f"sampled_delay_min must be in [{self.supported_delay_min}, {self.max_delay}], "
                f"got {self.sampled_delay_min}"
            )
        if not (self.sampled_delay_min <= self.sampled_delay_max <= self.max_delay):
            raise ValueError(
                f"sampled_delay_max must be in [{self.sampled_delay_min}, {self.max_delay}], "
                f"got {self.sampled_delay_max}"
            )
        if self.fixed_delay is not None and not (
            self.supported_delay_min <= self.fixed_delay <= self.max_delay
        ):
            raise ValueError(
                f"fixed_delay must be in [{self.supported_delay_min}, {self.max_delay}], "
                f"got {self.fixed_delay}"
            )
        if self.fixed_delay is not None and self.sampled_delay_max < self.fixed_delay:
            raise ValueError(
                f"sampled_delay_max must be >= fixed_delay, got {self.sampled_delay_max} < {self.fixed_delay}"
            )
        effective_delay_max = (
            self.max_delay
            if (self.joint_delay_tree or self.shared_delay_k6_exact)
            else (self.fixed_delay if self.fixed_delay is not None else self.sampled_delay_max)
        )
        if self.delay_normalization_max < effective_delay_max:
            raise ValueError(
                "delay_normalization_max must be >= effective delay max, "
                f"got {self.delay_normalization_max} < {effective_delay_max}"
            )
        self._window_delay_max = effective_delay_max

        self._windows = self._build_windows(val_ratio=val_ratio, seed=seed)
        if not self._windows:
            fixed_delay_str = f", fixed_delay={self.fixed_delay}" if self.fixed_delay is not None else ""
            raise RuntimeError(
                f"No valid MetaWorld windows found (mode={mode}, max_delay={max_delay}, "
                f"sampled_delay_min={self.sampled_delay_min}, "
                f"sampled_delay_max={self.sampled_delay_max}{fixed_delay_str})."
            )

        task_filter_str = f", task_indices={sorted(self.task_indices)}" if self.task_indices else ""
        fixed_delay_str = f", fixed_delay={self.fixed_delay}" if self.fixed_delay is not None else ""
        print(
            f"[MetaWorldDataset] mode={mode}: {len(self._windows):,} windows "
            f"(max_delay={max_delay}, sampled_delay_min={self.sampled_delay_min}, "
            f"sampled_delay_max={self.sampled_delay_max}{fixed_delay_str}{task_filter_str}, "
            f"image_size={self.image_size}, joint_delay_tree={self.joint_delay_tree}, "
            f"action_encoding={self.action_encoding}, "
            f"text_encoding={self.text_encoding}, shared_delay_k6_exact={self.shared_delay_k6_exact}, "
            f"data_root={data_root})"
        )

        self._task_index_to_str = _load_task_map(self.data_root)
        if self.text_encoding == _TEXT_ENCODING_DREAMDOJO_CR1_EMPTY_V1:
            self._t5_embs = None
            self._dreamdojo_cr1_embedding = self._load_dreamdojo_cr1_embedding(dreamdojo_cr1_emb_path)
        else:
            self._t5_embs = self._load_t5_embeddings(t5_emb_path)
            self._dreamdojo_cr1_embedding = None

    def __len__(self) -> int:
        return len(self._windows)

    @property
    def windows(self) -> tuple[tuple[pathlib.Path, int, int], ...]:
        """Ordered, immutable window metadata for deterministic evaluation."""

        return tuple(self._windows)

    def __getitem__(self, index: int) -> dict:
        if self.strict_indexing:
            return self._load_sample(index)
        rng_state = np.random.get_state()
        last_error: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                return self._load_sample(index)
            except Exception as exc:
                last_error = exc
                np.random.set_state(rng_state)
        raise RuntimeError(
            f"MetaWorldDataset failed {_MAX_RETRIES} deterministic retries at index={index}; "
            "substituting another sample is forbidden"
        ) from last_error

    def _read_fps(self) -> float:
        info_file = self.data_root / "meta" / "info.json"
        if not info_file.exists():
            return 80.0
        info = json.loads(info_file.read_text())
        return float(info.get("fps", 80.0))

    def _build_windows(self, val_ratio: float, seed: int) -> list[tuple[pathlib.Path, int, int]]:
        all_files = self._episode_files

        episode_infos: list[tuple[pathlib.Path, int, int, int]] = []
        for file_path in all_files:
            df_meta = pd.read_parquet(file_path, columns=["episode_index", "frame_index", "task_index"])
            for ep_index, ep_df in df_meta.groupby("episode_index", sort=False):
                task_index = int(ep_df["task_index"].iloc[0])
                episode_infos.append((file_path, int(ep_index), task_index, len(ep_df)))

        if self.external_validation is not None and self._selected_episode_ids is not None:
            if seed != 0 or val_ratio != 0.1:
                raise ValueError(
                    f"Frozen MetaWorld split requires seed=0 and val_ratio=0.1; got seed={seed}, val_ratio={val_ratio}"
                )
            episode_ids = [episode_index for _, episode_index, _, _ in episode_infos]
            if len(set(episode_ids)) != len(episode_ids):
                raise ValueError("MetaWorld dataset contains duplicate episode identities")
            frozen_ids = (
                self.external_validation["training_episode_ids"] | self.external_validation["validation_episode_ids"]
            )
            if set(episode_ids) != frozen_ids:
                raise ValueError("MetaWorld episode identities differ from the frozen split")

            windows: list[tuple[pathlib.Path, int, int]] = []
            selected_task_indices: set[int] = set()
            for file_path, ep_index, task_index, total_frames in episode_infos:
                if ep_index not in self._selected_episode_ids:
                    continue
                if self.task_indices is not None and task_index not in self.task_indices:
                    continue
                selected_task_indices.add(task_index)
                max_valid_start = total_frames - self._window_delay_max
                for start_t in range(max_valid_start):
                    windows.append((file_path, ep_index, start_t))

            self._selected_task_indices = selected_task_indices
            return windows

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(episode_infos))
        n_val = max(1, int(len(episode_infos) * val_ratio))
        val_set = set(perm[:n_val].tolist())

        windows = []
        selected_task_indices = set()
        for i, (file_path, ep_index, task_index, total_frames) in enumerate(episode_infos):
            if (i in val_set) != (self.mode == "val"):
                continue
            if self.task_indices is not None and task_index not in self.task_indices:
                continue
            selected_task_indices.add(task_index)
            max_valid_start = total_frames - self._window_delay_max
            for start_t in range(max_valid_start):
                windows.append((file_path, ep_index, start_t))

        self._selected_task_indices = selected_task_indices
        return windows

    def _load_t5_embeddings(self, t5_emb_path: str | None) -> dict:
        if t5_emb_path == "":
            raise ValueError("MetaWorld training requires precomputed T5 embeddings; t5_emb_path='' is not allowed.")

        pkl_path = pathlib.Path(t5_emb_path) if t5_emb_path else (self.data_root / "meta" / "t5_embeddings.pkl")
        if not pkl_path.is_file():
            raise FileNotFoundError(
                f"MetaWorld T5 embeddings not found: {pkl_path}. "
                "Zero-vector fallback is forbidden for paper experiments."
            )

        with open(pkl_path, "rb") as f:
            t5_embs = pickle.load(f)
        if not isinstance(t5_embs, dict) or not t5_embs:
            raise ValueError(f"MetaWorld T5 embedding file is empty or invalid: {pkl_path}")

        available_task_indices = sorted(self._available_task_indices())
        unknown_task_indices = [index for index in available_task_indices if index not in self._task_index_to_str]
        if unknown_task_indices:
            raise KeyError(f"MetaWorld tasks.jsonl has no description for sampled task_index={unknown_task_indices[0]}")
        # ``_available_task_indices`` reflects the selected dataset windows;
        # validate only task descriptions that can actually be sampled.
        missing_descriptions = [
            self._task_index_to_str[index]
            for index in available_task_indices
            if self._task_index_to_str[index] not in t5_embs
        ]
        if missing_descriptions:
            raise KeyError(
                f"MetaWorld T5 file {pkl_path} misses {len(missing_descriptions)} sampled task descriptions; "
                f"first missing: {missing_descriptions[0]!r}"
            )
        for index in available_task_indices:
            description = self._task_index_to_str[index]
            embedding = t5_embs[description]
            if not isinstance(embedding, torch.Tensor):
                raise TypeError(
                    f"MetaWorld T5 embedding for task_index={index} must be a torch.Tensor, got {type(embedding)}"
                )
            if tuple(embedding.shape) not in ((512, 1024), (1, 512, 1024)):
                raise ValueError(
                    f"Invalid T5 embedding shape for task_index={index}: "
                    f"expected (512, 1024) or (1, 512, 1024), got {tuple(embedding.shape)}"
                )

        print(f"[MetaWorldDataset] Loaded T5 embeddings for {len(t5_embs)} tasks from {pkl_path}")
        return t5_embs

    @staticmethod
    def _load_dreamdojo_cr1_embedding(cr1_emb_path: str | None) -> torch.Tensor:
        path_value = cr1_emb_path or os.environ.get("DREAMDOJO_CR1_EMB_PATH")
        if not path_value:
            raise ValueError("DreamDojo training requires DREAMDOJO_CR1_EMB_PATH")
        path = pathlib.Path(path_value)
        if not path.is_file():
            raise FileNotFoundError(f"DreamDojo CR1 embedding not found: {path}")
        embedding = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if not isinstance(embedding, torch.Tensor):
            raise TypeError(f"DreamDojo CR1 asset must contain one tensor, got {type(embedding)}")
        if tuple(embedding.shape) != (1, 512, 100352):
            raise ValueError(
                "DreamDojo CR1 embedding must have shape (1, 512, 100352), "
                f"got {tuple(embedding.shape)}"
            )
        if embedding.dtype != torch.bfloat16:
            raise TypeError(f"DreamDojo CR1 embedding must be bfloat16, got {embedding.dtype}")
        print(f"[MetaWorldDataset] Loaded DreamDojo CR1 empty-string embedding from {path}")
        return embedding

    def _available_task_indices(self) -> set[int]:
        """Return task ids represented by this split without decoding images."""

        return set(self._selected_task_indices)

    def _load_sample(self, index: int) -> dict:
        file_path, ep_index, start_t = self._windows[index]

        if self.joint_delay_tree:
            return self._load_joint_delay_tree_sample(file_path, ep_index, start_t)
        if self.shared_delay_k6_exact:
            return self._load_shared_delay_k6_sample(file_path, ep_index, start_t)

        if self.fixed_delay is not None:
            delay = self.fixed_delay
        else:
            delay = int(np.random.randint(self.sampled_delay_min, self.sampled_delay_max + 1))
        pred_t = start_t + delay

        df = pd.read_parquet(file_path)
        ep_df = df[df["episode_index"] == ep_index].sort_values("frame_index").reset_index(drop=True)
        if pred_t >= len(ep_df):
            raise IndexError(f"pred_t={pred_t} out of episode length {len(ep_df)}")

        img_t = _decode_image(ep_df[_IMAGE_KEY].iloc[start_t], image_size=self.image_size)
        img_pred = _decode_image(ep_df[_IMAGE_KEY].iloc[pred_t], image_size=self.image_size)

        frames = np.stack([img_t, img_pred, img_pred, img_pred, img_pred], axis=0)
        video = torch.from_numpy(frames[None].astype(np.uint8)).permute(0, 4, 1, 2, 3)

        act_seq = np.stack(
            [np.asarray(ep_df[_ACT_KEY].iloc[start_t + offset], dtype=np.float32) for offset in range(delay)],
            axis=0,
        )
        action_seq = pack_masked_action_sequence(
            actions=act_seq,
            delay=delay,
            chunk_len=self.max_delay,
        )
        if self.action_encoding == _ACTION_ENCODING_DREAMDOJO_V1:
            action_seq = adapt_metaworld_action_to_dreamdojo(action_seq)
        delay_scalar = normalize_delay_scalar(delay=delay, max_delay=self.delay_normalization_max)
        action = torch.from_numpy(action_seq).unsqueeze(0)
        delay_scalar = torch.from_numpy(delay_scalar).unsqueeze(0)

        task_index = int(ep_df["task_index"].iloc[0])
        key = [f"metaworld_mt50/task{task_index:02d}/ep{ep_index:04d}/t{start_t:04d}_d{delay}"]

        if self._dreamdojo_cr1_embedding is not None:
            text_embedding = self._dreamdojo_cr1_embedding
        else:
            assert self._t5_embs is not None
            try:
                task_str = self._task_index_to_str[task_index]
                t5_emb = self._t5_embs[task_str].squeeze(0).float()
            except KeyError as exc:
                raise KeyError(f"Missing MetaWorld task/T5 mapping for task_index={task_index}") from exc
            if tuple(t5_emb.shape) != (512, 1024):
                raise ValueError(
                    f"Invalid T5 embedding shape for task_index={task_index}: "
                    f"expected (512, 1024), got {tuple(t5_emb.shape)}"
                )
            text_embedding = t5_emb.unsqueeze(0)

        return {
            "video": video,
            "action": action,
            "delay_scalar": delay_scalar,
            "__key__": key,
            "fps": torch.full((1,), self.fps, dtype=torch.float32),
            "image_size": torch.full((1, 4), float(self.image_size), dtype=torch.float32),
            "num_frames": self.sequence_length,
            "padding_mask": torch.zeros(1, 1, self.image_size, self.image_size),
            "t5_text_embeddings": text_embedding,
        }

    def _load_shared_delay_k6_sample(
        self,
        file_path: pathlib.Path,
        ep_index: int,
        start_t: int,
    ) -> dict:
        """Load six exact K1 pixel clips for one shared source observation."""

        ep_df = pd.read_parquet(file_path)
        ep_df = ep_df[ep_df["episode_index"] == ep_index].sort_values(
            "frame_index"
        ).reset_index(drop=True)
        if start_t + self.max_delay >= len(ep_df):
            raise IndexError(
                f"K6 target t={start_t + self.max_delay} out of episode length {len(ep_df)}"
            )

        source = _decode_image(
            ep_df[_IMAGE_KEY].iloc[start_t], image_size=self.image_size
        )
        clips = []
        for delay in range(1, self.max_delay + 1):
            target = _decode_image(
                ep_df[_IMAGE_KEY].iloc[start_t + delay], image_size=self.image_size
            )
            clips.append(np.stack([source, target, target, target, target], axis=0))
        video = torch.from_numpy(np.stack(clips, axis=0).astype(np.uint8)).permute(
            0, 4, 1, 2, 3
        )
        video = video.unsqueeze(0)  # [V=1, K=6, C=3, pixel_T=5, H, W]

        act_seq = np.stack(
            [
                np.asarray(ep_df[_ACT_KEY].iloc[start_t + offset], dtype=np.float32)
                for offset in range(self.max_delay)
            ],
            axis=0,
        )
        action_seq = pack_masked_action_sequence(
            actions=act_seq,
            delay=self.max_delay,
            chunk_len=self.max_delay,
        )
        action_seq = adapt_metaworld_action_to_dreamdojo(action_seq)
        delay_scalars = np.stack(
            [
                normalize_delay_scalar(delay=delay, max_delay=self.delay_normalization_max)
                for delay in range(1, self.max_delay + 1)
            ],
            axis=0,
        )

        task_index = int(ep_df["task_index"].iloc[0])
        key = [
            f"metaworld_mt50/task{task_index:02d}/ep{ep_index:04d}/"
            f"t{start_t:04d}_k6exact_d1-6"
        ]
        if self._dreamdojo_cr1_embedding is None:
            raise RuntimeError("K6 exact mode requires the DreamDojo CR1 embedding")

        return {
            "video": video,
            "action": torch.from_numpy(action_seq).unsqueeze(0),
            "delay_scalar": torch.from_numpy(delay_scalars).unsqueeze(0),
            "__key__": key,
            "fps": torch.full((1,), self.fps, dtype=torch.float32),
            "image_size": torch.full(
                (1, 4), float(self.image_size), dtype=torch.float32
            ),
            "num_frames": 5,
            "padding_mask": torch.zeros(
                1, 1, self.image_size, self.image_size
            ),
            "t5_text_embeddings": self._dreamdojo_cr1_embedding,
        }

    def _load_joint_delay_tree_sample(
        self,
        file_path: pathlib.Path,
        ep_index: int,
        start_t: int,
    ) -> dict:
        """Load six exact K1 clips that share one source observation.

        The leading branch axis is intentionally preserved for the model's
        batched VAE encode.  Encoding six independent five-frame clips before
        packing their latents keeps the tokenizer input identical to the main
        single-delay path.
        """

        df = pd.read_parquet(file_path)
        ep_df = (
            df[df["episode_index"] == ep_index]
            .sort_values("frame_index")
            .reset_index(drop=True)
        )
        if start_t + self.max_delay >= len(ep_df):
            raise IndexError(
                f"joint-delay target t={start_t + self.max_delay} "
                f"out of episode length {len(ep_df)}"
            )

        source = _decode_image(
            ep_df[_IMAGE_KEY].iloc[start_t], image_size=self.image_size
        )
        clips = []
        for delay in range(1, self.max_delay + 1):
            target = _decode_image(
                ep_df[_IMAGE_KEY].iloc[start_t + delay], image_size=self.image_size
            )
            clips.append(np.stack([source, target, target, target, target], axis=0))
        video = torch.from_numpy(np.stack(clips).astype(np.uint8)).permute(0, 4, 1, 2, 3)
        video = video.unsqueeze(0)  # [V=1, K=6, C=3, pixel_T=5, H, W]

        actions = np.stack(
            [
                np.asarray(ep_df[_ACT_KEY].iloc[start_t + offset], dtype=np.float32)
                for offset in range(self.max_delay)
            ],
            axis=0,
        )
        # All six real action slots are encoded once.  The Tree cross-attention
        # context is exactly [A1..A6]; its joint mask exposes A1..Ad to Fd and
        # never materializes or attends to a PAD token.
        action = pack_masked_action_sequence(
            actions=actions,
            delay=self.max_delay,
            chunk_len=self.max_delay,
        )
        delay_scalar = np.stack(
            [
                normalize_delay_scalar(
                    delay=delay,
                    max_delay=self.delay_normalization_max,
                )
                for delay in range(1, self.max_delay + 1)
            ],
            axis=0,
        )

        task_index = int(ep_df["task_index"].iloc[0])
        key = [
            f"metaworld_mt50/task{task_index:02d}/ep{ep_index:04d}/"
            f"t{start_t:04d}_k6_tree_d1-{self.max_delay}"
        ]
        if self._t5_embs is not None:
            task_str = self._task_index_to_str[task_index]
            t5_emb = self._t5_embs[task_str].squeeze(0).float()
        else:
            t5_emb = torch.zeros(512, 1024, dtype=torch.float32)

        return {
            "video": video,
            "action": torch.from_numpy(action).unsqueeze(0),
            "delay_scalar": torch.from_numpy(delay_scalar).unsqueeze(0),
            "__key__": key,
            "fps": torch.full((1,), self.fps, dtype=torch.float32),
            "image_size": torch.full((1, 4), float(self.image_size), dtype=torch.float32),
            "num_frames": self.sequence_length,
            "padding_mask": torch.zeros(1, 1, self.image_size, self.image_size),
            "t5_text_embeddings": t5_emb.unsqueeze(0),
        }
