#!/usr/bin/env python3
"""Export deterministic MetaWorld validation windows for WM diagnostics."""

from __future__ import annotations

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from wm4vla_rlinf.benchmarks.manifest import (
    sample_window_starts,
    select_validation_indices,
)


def _parse_ints(value: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not values:
        raise ValueError("Expected at least one comma-separated integer.")
    return values


def _load_task_descriptions(data_root: Path) -> dict[int, str]:
    path = data_root / "meta" / "tasks.jsonl"
    if not path.is_file():
        return {}
    descriptions = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        descriptions[int(item["task_index"])] = str(item.get("task", ""))
    return descriptions


def _decode_image(cell: Any, data_root: Path) -> Image.Image:
    if not isinstance(cell, dict):
        raise TypeError(f"Expected a LeRobot image struct, got {type(cell).__name__}")
    raw = cell.get("bytes")
    if isinstance(raw, (bytes, bytearray)):
        return Image.open(io.BytesIO(raw)).convert("RGB")
    image_path = cell.get("path")
    if image_path:
        path = Path(str(image_path)).expanduser()
        if not path.is_absolute():
            path = data_root / path
        return Image.open(path).convert("RGB")
    raise ValueError("LeRobot image struct contains neither bytes nor path.")


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text)
    temporary.replace(path)


def _save_image(path: Path, image: Image.Image) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    image.save(temporary, format="PNG")
    temporary.replace(path)


def _save_array(path: Path, array: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    temporary.replace(path)


def _episode_descriptors(files: list[Path]) -> list[tuple[Path, int, int, int]]:
    import pyarrow.parquet as parquet

    descriptors = []
    for path in files:
        table = parquet.read_table(
            path,
            columns=["episode_index", "task_index"],
        )
        episodes: dict[int, list[int]] = defaultdict(list)
        for episode_index, task_index in zip(
            table["episode_index"].to_pylist(),
            table["task_index"].to_pylist(),
            strict=True,
        ):
            episodes[int(episode_index)].append(int(task_index))
        for episode_index, task_indices in episodes.items():
            if len(set(task_indices)) != 1:
                raise ValueError(
                    f"Episode {episode_index} has multiple task indices in {path}."
                )
            descriptors.append(
                (path, episode_index, task_indices[0], len(task_indices))
            )
    return descriptors


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    import pyarrow.parquet as parquet

    data_root = args.data_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    data_files = sorted((data_root / "data").glob("chunk-*/*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No parquet files under {data_root / 'data'}")

    delays = _parse_ints(args.delays)
    offsets = _parse_ints(args.delay_offsets)
    if any(delay < 1 for delay in delays):
        raise ValueError("All target delays must be positive.")
    if any(delay + offset < 1 for delay in delays for offset in offsets):
        raise ValueError("Delay offsets create a non-positive candidate delay.")
    maximum_delay = max(delay + max(offsets) for delay in delays)

    descriptors = _episode_descriptors(data_files)
    validation_indices = select_validation_indices(
        len(descriptors),
        val_ratio=args.val_ratio,
        split_seed=args.split_seed,
    )
    selected = [descriptors[index] for index in validation_indices]
    task_filter = set(args.task_indices) if args.task_indices else None
    if task_filter is not None:
        selected = [item for item in selected if item[2] in task_filter]
    if args.max_episodes is not None:
        selected = selected[: args.max_episodes]
    if not selected:
        raise ValueError("No validation episodes remain after filtering.")

    manifest_path = output_root / "manifest.jsonl"
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Manifest already exists: {manifest_path}; pass --overwrite to replace it."
        )
    asset_root = output_root / "assets"
    asset_root.mkdir(parents=True, exist_ok=True)
    task_descriptions = _load_task_descriptions(data_root)
    records = []

    for file_path, episode_index, task_index, episode_length in selected:
        starts = sample_window_starts(
            episode_length=episode_length,
            maximum_delay=maximum_delay,
            samples_per_episode=args.samples_per_episode,
            seed=args.sample_seed,
            episode_index=episode_index,
        )
        if not starts:
            continue
        table = parquet.read_table(
            file_path,
            columns=[
                "observation.image",
                "action",
                "frame_index",
                "episode_index",
            ],
        )
        rows = [
            index
            for index, value in enumerate(table["episode_index"].to_pylist())
            if int(value) == episode_index
        ]
        rows.sort(key=lambda index: int(table["frame_index"][index].as_py()))
        images = [table["observation.image"][index].as_py() for index in rows]
        actions = [table["action"][index].as_py() for index in rows]

        for start in starts:
            condition = _decode_image(images[start], data_root)
            action_window = np.asarray(
                actions[start : start + maximum_delay],
                dtype=np.float32,
            )
            for delay in delays:
                sample_id = f"episode-{episode_index:06d}-t{start:04d}-d{delay}"
                condition_name = f"{sample_id}-condition.png"
                target_name = f"{sample_id}-target.png"
                actions_name = f"{sample_id}-actions.npy"
                _save_image(asset_root / condition_name, condition)
                _save_image(
                    asset_root / target_name,
                    _decode_image(images[start + delay], data_root),
                )
                _save_array(asset_root / actions_name, action_window)
                records.append(
                    {
                        "sample_id": sample_id,
                        "condition_image": f"assets/{condition_name}",
                        "target_image": f"assets/{target_name}",
                        "actions": f"assets/{actions_name}",
                        "delay": delay,
                        "task_description": task_descriptions.get(task_index, ""),
                        "episode_index": episode_index,
                        "start_t": start,
                        "task_index": task_index,
                    }
                )

    if not records:
        raise ValueError("Selected validation episodes contain no valid windows.")
    output_root.mkdir(parents=True, exist_ok=True)
    _atomic_text(
        manifest_path,
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
    )
    metadata = {
        "data_root": str(data_root),
        "delays": list(delays),
        "delay_offsets": list(offsets),
        "maximum_action_window": maximum_delay,
        "num_dataset_episodes": len(descriptors),
        "num_selected_episodes": len(selected),
        "num_samples": len(records),
        "val_ratio": args.val_ratio,
        "split_seed": args.split_seed,
        "sample_seed": args.sample_seed,
        "samples_per_episode": args.samples_per_episode,
        "task_indices": sorted(task_filter) if task_filter is not None else None,
    }
    _atomic_text(
        output_root / "metadata.json",
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--delays", default="5,8")
    parser.add_argument("--delay-offsets", default="-1,0,1")
    parser.add_argument("--samples-per-episode", type=int, default=2)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--task-indices", type=int, nargs="*", default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    metadata = prepare(args)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
