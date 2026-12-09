#!/usr/bin/env python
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

"""Prepare inline-image MetaWorld LeRobot v2.1 data for GR00T N1.6 SFT.

The original parquet files and ``meta/info.json`` remain unchanged. This tool
only adds GR00T's ``meta/modality.json`` and the low-dimensional statistics
required by the official loader in ``meta/stats.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

DEFAULT_REPO_ID = "lerobot/metaworld_mt50"
DEFAULT_REVISION = "v2.1"
IMAGE_KEY = "observation.image"
STATE_KEY = "observation.state"
ACTION_KEY = "action"
VIDEO_VIEW = "front"


def build_modality_metadata() -> dict[str, Any]:
    """Return the GR00T modality schema for MetaWorld's 4D control space."""
    return {
        "state": {
            "eef_position": {
                "start": 0,
                "end": 3,
                "original_key": STATE_KEY,
            },
            "gripper": {
                "start": 3,
                "end": 4,
                "original_key": STATE_KEY,
            },
        },
        "action": {
            "eef_delta": {
                "start": 0,
                "end": 3,
                "original_key": ACTION_KEY,
            },
            "gripper": {
                "start": 3,
                "end": 4,
                "original_key": ACTION_KEY,
            },
        },
        "video": {
            VIDEO_VIEW: {
                "original_key": IMAGE_KEY,
            }
        },
        "annotation": {
            "human.action.task_description": {
                "original_key": "task_index",
            }
        },
    }


def calculate_array_statistics(values: np.ndarray) -> dict[str, list[float]]:
    """Calculate the six statistics required by the N1.6 processor."""
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError(f"Expected a non-empty 2D array, got shape {values.shape}")
    values = values.astype(np.float64, copy=False)
    return {
        "mean": np.mean(values, axis=0).tolist(),
        "std": np.std(values, axis=0).tolist(),
        "min": np.min(values, axis=0).tolist(),
        "max": np.max(values, axis=0).tolist(),
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
    }


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=4)
        file.write("\n")
    temporary_path.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _episode_path(
    dataset_root: Path,
    pattern: str,
    episode_index: int,
    chunk_size: int,
) -> Path:
    return dataset_root / pattern.format(
        episode_chunk=episode_index // chunk_size,
        episode_index=episode_index,
    )


def validate_dataset(dataset_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate the source revision and inline-image data contract."""
    info_path = dataset_root / "meta/info.json"
    episodes_path = dataset_root / "meta/episodes.jsonl"
    tasks_path = dataset_root / "meta/tasks.jsonl"
    for path in (info_path, episodes_path, tasks_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required MetaWorld metadata is missing: {path}")

    info = _read_json(info_path)
    if info.get("codebase_version") != DEFAULT_REVISION:
        raise ValueError(
            "GR00T N1.6 preparation requires the LeRobot v2.1 revision; "
            f"found {info.get('codebase_version')!r}"
        )
    required_features = {IMAGE_KEY, STATE_KEY, ACTION_KEY, "task_index"}
    missing_features = required_features - set(info.get("features", {}))
    if missing_features:
        raise ValueError(
            f"Dataset is missing required features: {sorted(missing_features)}"
        )
    image_dtype = info["features"][IMAGE_KEY].get("dtype")
    if image_dtype != "image":
        raise ValueError(
            f"Expected parquet-embedded image feature {IMAGE_KEY!r}, got {image_dtype!r}"
        )

    episodes = _read_jsonl(episodes_path)
    if len(episodes) != int(info["total_episodes"]):
        raise ValueError(
            f"info.json declares {info['total_episodes']} episodes, "
            f"but episodes.jsonl contains {len(episodes)}"
        )
    return info, episodes


def _as_vector(value: Any, *, key: str, path: Path) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim == 0:
        vector = vector.reshape(1)
    if vector.ndim != 1:
        raise ValueError(f"{key} in {path} must be 1D, got shape {vector.shape}")
    return vector


def generate_statistics(
    dataset_root: Path,
    info: dict[str, Any],
    episodes: Iterable[dict[str, Any]],
) -> dict[str, dict[str, list[float]]]:
    """Generate statistics for all low-dimensional float features."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas and a parquet engine are required") from exc

    data_pattern = info["data_path"]
    chunk_size = int(info["chunks_size"])
    float_features = [
        key
        for key, feature in info["features"].items()
        if "float" in feature.get("dtype", "")
    ]
    collected: dict[str, list[np.ndarray]] = {key: [] for key in float_features}
    for episode in episodes:
        episode_index = int(episode["episode_index"])
        parquet_path = _episode_path(
            dataset_root,
            data_pattern,
            episode_index,
            chunk_size,
        )
        if not parquet_path.is_file():
            raise FileNotFoundError(f"Episode parquet is missing: {parquet_path}")
        frame = pd.read_parquet(parquet_path, columns=float_features)
        for key in collected:
            values = [
                _as_vector(value, key=key, path=parquet_path) for value in frame[key]
            ]
            collected[key].append(np.stack(values))

    return {
        key: calculate_array_statistics(np.concatenate(parts, axis=0))
        for key, parts in collected.items()
    }


def prepare_dataset(dataset_root: Path) -> dict[str, Any]:
    """Add GR00T metadata to an inline-image MetaWorld dataset."""
    info, episodes = validate_dataset(dataset_root)
    original_info = (dataset_root / "meta/info.json").read_bytes()

    _atomic_write_json(dataset_root / "meta/modality.json", build_modality_metadata())
    print("Computing low-dimensional normalization statistics...")
    statistics = generate_statistics(dataset_root, info, episodes)
    _atomic_write_json(dataset_root / "meta/stats.json", statistics)

    if (dataset_root / "meta/info.json").read_bytes() != original_info:
        raise RuntimeError("Dataset preparation unexpectedly modified meta/info.json")
    return {
        "dataset_root": str(dataset_root),
        "episodes": len(episodes),
        "frames": int(info["total_frames"]),
        "tasks": int(info["total_tasks"]),
        "image_storage": "parquet",
        "image_shape": info["features"][IMAGE_KEY]["shape"],
        "action_dim": 4,
        "state_dim": 4,
    }


def download_dataset(dataset_root: Path, repo_id: str, revision: str) -> None:
    """Download the pinned LeRobot dataset revision into ``dataset_root``."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required for --download") from exc

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=dataset_root,
        allow_patterns=["data/**", "meta/**", "README.md"],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.revision != DEFAULT_REVISION:
        raise ValueError(
            f"Only revision {DEFAULT_REVISION!r} is supported, got {args.revision!r}"
        )

    dataset_root = args.dataset_root.expanduser().resolve()
    if args.download:
        download_dataset(dataset_root, args.repo_id, args.revision)
    summary = prepare_dataset(dataset_root)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
