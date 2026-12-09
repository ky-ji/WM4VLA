#! /usr/bin/env python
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

"""Generate offline WM4VLA images for MetaWorld SFT.

For each target frame t, this script predicts the policy image from
observation.image[t-D] and action[t-D:t], then writes it under the target frame
name. The original LeRobot dataset remains unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import random
import re
import subprocess
import sys
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]
_WM4VLA_SRC_ROOT = _REPO_ROOT / "wm4vla_rlinf" / "src"
for path in (_REPO_ROOT, _WM4VLA_SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from rlinf.models.embodiment.openpi.wm4vla_provenance import (  # noqa: E402
    validate_sha256_artifact,
)

_DEFAULT_WORLD_MODEL_CLASS = (
    "wm4vla_rlinf.adapters.subprocess_world_model.SubprocessMetaWorldWorldModel"
)
_DEFAULT_INNER_CLASS = (
    "wm4vla_rlinf.adapters.metaworld_distilled_lightvae."
    "MetaWorldDistilledLightVAEWorldModel"
)
_DREAMDOJO_INNER_CLASS = (
    "wm4vla_rlinf.adapters.metaworld_distilled_lightvae."
    "MetaWorldDreamDojoDistilledLightVAEWorldModel"
)
_DEFAULT_OUTPUT_PATTERN = "episode_{episode_index:06d}/frame_{frame_index:06d}.png"
_DEFAULT_RANDOM_OUTPUT_PATTERN = (
    "episode_{episode_index:06d}/frame_{frame_index:06d}_delay_{delay:02d}.png"
)
_CANONICAL_MANIFEST_SCHEMA_VERSION = 1
_MANIFEST_HEADER = "wm4vla_manifest_header"
_MANIFEST_FOOTER = "wm4vla_manifest_footer"
_GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_IMMUTABLE_REVISION_RE = re.compile(r"^[0-9a-f]{40,64}$")


def _load_class(class_path: str) -> type[Any]:
    module_name, sep, attr_name = class_path.rpartition(".")
    if not sep:
        raise ValueError(f"Expected dotted class path, got {class_path!r}")
    module = importlib.import_module(module_name)
    cls = getattr(module, attr_name)
    if not callable(cls):
        raise TypeError(f"{class_path!r} is not callable.")
    return cls


def _get_value(sample: Mapping[str, Any], key: str) -> Any:
    if key in sample:
        return sample[key]
    cursor: Any = sample
    separator = "/" if "/" in key else "."
    for part in [part for part in key.split(separator) if part]:
        if not isinstance(cursor, Mapping) or part not in cursor:
            raise KeyError(f"Sample does not contain key {key!r}")
        cursor = cursor[part]
    return cursor


def _to_scalar(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.detach().cpu().item())
    if isinstance(value, np.ndarray):
        return int(value.item())
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def _to_hwc_uint8(image: Any) -> np.ndarray:
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    array = np.asarray(image)
    if array.ndim != 3:
        raise ValueError(f"Expected image with 3 dims, got {array.shape}")
    if array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.transpose(array, (1, 2, 0))
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.shape[-1] == 4:
        array = array[..., :3]
    if array.shape[-1] != 3:
        raise ValueError(f"Expected RGB image, got {array.shape}")
    if array.dtype != np.uint8:
        if (
            np.issubdtype(array.dtype, np.floating)
            and array.size
            and array.max() <= 1.0
        ):
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def _to_action_row(action: Any) -> np.ndarray:
    if isinstance(action, torch.Tensor):
        action = action.detach().cpu().numpy()
    array = np.asarray(action, dtype=np.float32)
    if array.ndim != 1:
        raise ValueError(f"Expected single action row, got {array.shape}")
    return array


def _parse_episodes(raw: str | None, total_episodes: int) -> list[int]:
    if raw is None or raw.strip() == "":
        return list(range(total_episodes))

    episodes: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            episodes.update(range(int(start), int(end) + 1))
        else:
            episodes.add(int(part))
    return sorted(episodes)


def _sample_task(sample: Mapping[str, Any], tasks: Mapping[int, str]) -> str:
    if "task" in sample:
        task = sample["task"]
        if isinstance(task, bytes):
            return task.decode("utf-8")
        if isinstance(task, str):
            return task
    if "task_index" not in sample:
        return ""
    return str(tasks.get(_to_scalar(sample["task_index"]), ""))


def _episode_bounds(dataset: Any, episode_index: int) -> tuple[int, int]:
    ep_data_index = dataset.episode_data_index
    start = _to_scalar(ep_data_index["from"][episode_index])
    end = _to_scalar(ep_data_index["to"][episode_index])
    return start, end


def _uses_random_delay(args: argparse.Namespace) -> bool:
    return args.delay_min is not None or args.delay_max is not None


def _has_variable_delay(args: argparse.Namespace) -> bool:
    return _uses_random_delay(args) and int(args.delay_min) != int(args.delay_max)


def _delay_bounds(args: argparse.Namespace) -> tuple[int, int]:
    if _uses_random_delay(args):
        return int(args.delay_min), int(args.delay_max)
    delay = int(args.delay)
    return delay, delay


def _stable_delay(
    *,
    seed: int,
    episode_index: int,
    frame_index: int,
    delay_min: int,
    delay_max: int,
) -> int:
    if delay_min == delay_max:
        return delay_min
    key = f"{seed}:{episode_index}:{frame_index}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    value = int.from_bytes(digest, byteorder="big", signed=False)
    return delay_min + value % (delay_max - delay_min + 1)


def _stable_frame_seed(*, seed: int, episode_index: int, frame_index: int) -> int:
    """Derive independent deterministic WM noise for one target frame."""

    key = f"wm4vla-noise:{seed}:{episode_index}:{frame_index}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False) % (2**31 - 1)


def _seed_noise_chain(seed: int) -> None:
    """Seed every stateful RNG available to the offline WM adapter."""

    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))


def _manifest_path(
    *,
    output_root: Path,
    manifest_name: str | None,
    num_shards: int,
    shard_index: int,
) -> Path | None:
    if not manifest_name:
        return None

    if "{" in manifest_name:
        formatted = manifest_name.format(
            shard_index=shard_index,
            num_shards=num_shards,
        )
        path = Path(formatted)
    else:
        path = Path(manifest_name)
        if num_shards > 1:
            path = path.with_name(f"{path.stem}.shard_{shard_index:05d}{path.suffix}")

    if path.is_absolute():
        return path
    return output_root / path


def _write_manifest_record(
    manifest_file: Any,
    *,
    repo_id: str,
    episode_index: int,
    frame_index: int,
    source_frame_index: int,
    delay: int,
    noise_seed: int,
    path: str,
    image_sha256: str | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
) -> None:
    if manifest_file is None:
        return
    record = {
        "repo_id": repo_id,
        "episode_index": int(episode_index),
        "frame_index": int(frame_index),
        "source_frame_index": int(source_frame_index),
        "delay": int(delay),
        "noise_seed": int(noise_seed),
        "path": path,
    }
    if image_sha256 is not None:
        record["image_sha256"] = image_sha256
    if image_width is not None or image_height is not None:
        if image_width is None or image_height is None:
            raise ValueError("image_width and image_height must be set together.")
        record["image_width"] = int(image_width)
        record["image_height"] = int(image_height)
    manifest_file.write(json.dumps(record, sort_keys=True) + "\n")


def _write_manifest_header(
    manifest_file: Any,
    *,
    provenance: dict[str, str],
    generation: dict[str, Any],
) -> None:
    manifest_file.write(
        json.dumps(
            {
                "record_type": _MANIFEST_HEADER,
                "schema_version": _CANONICAL_MANIFEST_SCHEMA_VERSION,
                "provenance": provenance,
                "generation": generation,
            },
            sort_keys=True,
        )
        + "\n"
    )


def _write_manifest_footer(
    manifest_file: Any,
    *,
    record_count: int,
    assigned_records: int,
) -> None:
    manifest_file.write(
        json.dumps(
            {
                "record_type": _MANIFEST_FOOTER,
                "schema_version": _CANONICAL_MANIFEST_SCHEMA_VERSION,
                "complete": True,
                "record_count": int(record_count),
                "assigned_records": int(assigned_records),
            },
            sort_keys=True,
        )
        + "\n"
    )


def _canonical_provenance(args: argparse.Namespace) -> dict[str, str]:
    if args.domain != "metaworld":
        raise ValueError("Canonical offline generation requires --domain metaworld.")
    if not _GIT_COMMIT_RE.fullmatch(str(args.code_git_commit or "").lower()):
        raise ValueError("--code-git-commit must be a full 40-character commit.")
    if not _IMMUTABLE_REVISION_RE.fullmatch(str(args.dataset_revision or "").lower()):
        raise ValueError(
            "--dataset-revision must be an immutable 40-64 character hex revision."
        )

    repository_root = _REPO_ROOT.parent
    actual_commit = (
        subprocess.run(
            ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .lower()
    )
    if actual_commit != str(args.code_git_commit).lower():
        raise ValueError(
            "--code-git-commit does not match the checked-out source: "
            f"{args.code_git_commit} != {actual_commit}."
        )
    dirty = subprocess.run(
        [
            "git",
            "-C",
            str(repository_root),
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise ValueError(
            "Canonical offline generation requires a clean Git worktree so the "
            "recorded commit fully identifies the code."
        )

    artifact_specs = {
        "lightvae_checkpoint_sha256": (
            args.lightvae_artifact_path or args.lightvae_pth,
            args.lightvae_sha256,
        ),
        "teacher_checkpoint_sha256": (
            args.teacher_artifact_path,
            args.teacher_sha256,
        ),
        "dmd2_checkpoint_sha256": (
            args.wm_checkpoint_path,
            args.dmd2_sha256,
        ),
    }
    provenance = {
        "domain": "metaworld",
        "dataset_id": str(args.repo_id),
        "dataset_revision": str(args.dataset_revision).lower(),
        "dataset_snapshot_sha256": validate_sha256_artifact(
            args.dataset_path,
            str(args.dataset_sha256 or ""),
            label="dataset_snapshot_sha256",
        ),
        "code_git_commit": actual_commit,
    }
    for key, (path, expected_digest) in artifact_specs.items():
        if not path:
            raise ValueError(f"Canonical offline generation requires a path for {key}.")
        provenance[key] = validate_sha256_artifact(
            path,
            str(expected_digest or ""),
            label=key,
        )
    dreamdojo_cr1_path = getattr(args, "dreamdojo_cr1_path", None)
    dreamdojo_cr1_sha256 = getattr(args, "dreamdojo_cr1_sha256", None)
    if dreamdojo_cr1_path or dreamdojo_cr1_sha256:
        if not dreamdojo_cr1_path or not dreamdojo_cr1_sha256:
            raise ValueError(
                "--dreamdojo-cr1-path and --dreamdojo-cr1-sha256 must be set together."
            )
        provenance["dreamdojo_cr1_embedding_sha256"] = validate_sha256_artifact(
            dreamdojo_cr1_path,
            dreamdojo_cr1_sha256,
            label="dreamdojo_cr1_embedding_sha256",
        )
    return provenance


def _verify_png(path: Path) -> None:
    try:
        with Image.open(path) as image:
            image.verify()
    except Exception as exc:
        raise ValueError(f"Existing offline image is corrupt: {path}") from exc


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _log_progress(
    args: argparse.Namespace,
    *,
    status: str,
    assigned: int,
    written: int,
    skipped: int,
    episode_index: int,
    frame_index: int,
    delay: int,
    path: str,
) -> None:
    if args.log_every <= 0 or assigned % args.log_every != 0:
        return
    print(
        "[progress] "
        f"shard={args.shard_index}/{args.num_shards} status={status} "
        f"assigned={assigned} written={written} skipped={skipped} "
        f"episode={episode_index} frame={frame_index} delay={delay} "
        f"path={path}",
        flush=True,
    )


def _build_world_model(args: argparse.Namespace):
    cls = _load_class(args.world_model_class)
    common_kwargs: dict[str, Any] = {}
    for key, value in {
        "checkpoint_path": args.wm_checkpoint_path,
        "distill_wm_root": args.distill_wm_root,
        "lightvae_pth": args.lightvae_pth,
        "lightx2v_root": args.lightx2v_root,
        "t5_emb_path": args.t5_emb_path,
        "data_root": args.metaworld_data_root,
        "device": args.wm_device,
        "num_steps": args.wm_num_steps,
        "max_delay": args.wm_max_delay,
        "image_size": args.wm_image_size,
        "fps": args.wm_fps,
        "dreamdojo_cr1_emb_path": args.dreamdojo_cr1_path,
    }.items():
        if value is not None:
            common_kwargs[key] = value

    init_kwargs = json.loads(args.world_model_init_kwargs_json)
    if not isinstance(init_kwargs, dict):
        raise TypeError("--world-model-init-kwargs-json must decode to an object.")

    if args.world_model_class == _DEFAULT_WORLD_MODEL_CLASS:
        if not args.wm_python:
            raise ValueError("--wm-python is required for the subprocess adapter.")
        inner_init_kwargs = dict(init_kwargs.pop("inner_init_kwargs", {}))
        inner_init_kwargs.update(common_kwargs)
        return cls(
            python=args.wm_python,
            inner_class_path=args.inner_world_model_class,
            inner_init_kwargs=inner_init_kwargs,
            cwd=args.wm_cwd,
            log_path=args.wm_log_path,
            **init_kwargs,
        )

    init_kwargs.update(common_kwargs)
    return cls(**init_kwargs)


def _load_lerobot_dataset(
    repo_id: str,
    dataset_root: str | Path | None,
) -> tuple[Any, Any]:
    """Load a LeRobot dataset from an explicit local root when provided."""
    from lerobot.common.datasets.lerobot_dataset import (
        LeRobotDataset,
        LeRobotDatasetMetadata,
    )

    root = Path(dataset_root).expanduser() if dataset_root is not None else None
    metadata = LeRobotDatasetMetadata(repo_id, root=root)
    dataset = LeRobotDataset(repo_id, root=root)
    return metadata, dataset


def generate(args: argparse.Namespace) -> None:
    from rlinf.models.embodiment.openpi.lerobot_compat import (
        patch_lerobot_path_format,
    )

    patch_lerobot_path_format()
    dataset_root = args.metaworld_data_root or getattr(args, "dataset_path", None)
    metadata, dataset = _load_lerobot_dataset(
        args.repo_id,
        dataset_root,
    )

    episodes = _parse_episodes(args.episodes, metadata.total_episodes)
    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]

    if args.num_shards < 1:
        raise ValueError(f"--num-shards must be >= 1, got {args.num_shards}")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError(
            f"--shard-index must be in [0, {args.num_shards}), got {args.shard_index}"
        )

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    random_delay = _uses_random_delay(args)
    delay_min, delay_max = _delay_bounds(args)
    min_history_delay = delay_max if args.require_max_delay_history else delay_min
    manifest_path = _manifest_path(
        output_root=output_root,
        manifest_name=args.manifest_name,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    provenance = _canonical_provenance(args) if args.canonical_manifest else None
    generation = (
        {
            "delay_min": int(delay_min),
            "delay_max": int(delay_max),
            "history_frames": int(min_history_delay),
            "wm_internal_image_size": int(args.wm_image_size),
            "seed": int(args.seed),
            "num_shards": int(args.num_shards),
            "shard_index": int(args.shard_index),
        }
        if args.canonical_manifest
        else None
    )
    _seed_noise_chain(args.seed)
    world_model = None if args.dry_run else _build_world_model(args)
    manifest_file = None
    manifest_write_path = manifest_path
    if args.canonical_manifest and manifest_path is not None:
        manifest_write_path = manifest_path.with_suffix(
            manifest_path.suffix + ".incomplete"
        )
    written = 0
    skipped = 0
    assigned = 0
    manifest_records = 0
    target_ordinal = 0
    stop_generation = False
    generation_succeeded = False

    try:
        if manifest_write_path is not None:
            manifest_write_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_file = manifest_write_path.open("w")
            if args.canonical_manifest:
                _write_manifest_header(
                    manifest_file,
                    provenance=provenance,
                    generation=generation,
                )

        for episode_index in episodes:
            if stop_generation:
                break
            start, end = _episode_bounds(dataset, episode_index)
            if end - start <= min_history_delay:
                skipped += max(0, end - start)
                continue

            iterator = range(start + min_history_delay, end)
            progress = tqdm(
                iterator,
                desc=f"episode {episode_index}",
                leave=False,
                disable=args.no_progress,
            )
            for target_global_index in progress:
                target_sample = dataset[target_global_index]
                target_episode = _to_scalar(target_sample["episode_index"])
                if target_episode != episode_index:
                    raise RuntimeError(
                        f"Episode index changed inside bounds: expected "
                        f"{episode_index}, got {target_episode}"
                    )

                frame_index = _to_scalar(target_sample["frame_index"])
                if args.canonical_manifest:
                    expected_frame_index = target_global_index - start
                    if frame_index != expected_frame_index:
                        raise RuntimeError(
                            "Canonical MetaWorld generation requires zero-based, "
                            "contiguous episode frame indices: "
                            f"episode={target_episode}, global_index="
                            f"{target_global_index}, frame={frame_index}, "
                            f"expected={expected_frame_index}."
                        )
                delay = (
                    _stable_delay(
                        seed=args.seed,
                        episode_index=target_episode,
                        frame_index=frame_index,
                        delay_min=delay_min,
                        delay_max=delay_max,
                    )
                    if random_delay
                    else delay_min
                )
                if target_global_index - delay < start:
                    skipped += 1
                    continue

                if target_ordinal % args.num_shards != args.shard_index:
                    target_ordinal += 1
                    continue
                target_ordinal += 1
                assigned += 1

                relative_path = args.output_pattern.format(
                    episode_index=target_episode,
                    frame_index=frame_index,
                    source_frame_index=frame_index - delay,
                    delay=delay,
                )
                relative_path = Path(relative_path).as_posix()
                output_path = output_root / relative_path
                if args.canonical_manifest:
                    try:
                        output_path.resolve().relative_to(output_root.resolve())
                    except ValueError as exc:
                        raise ValueError(
                            "Canonical output pattern escapes --output-root: "
                            f"{relative_path}"
                        ) from exc
                frame_noise_seed = _stable_frame_seed(
                    seed=args.seed,
                    episode_index=target_episode,
                    frame_index=frame_index,
                )
                if output_path.exists() and not args.overwrite:
                    if args.canonical_manifest:
                        raise FileExistsError(
                            "Canonical generation will not silently reuse an "
                            "existing image whose noise/checkpoint lineage cannot "
                            f"be proven. Pass --overwrite: {output_path}"
                        )
                    _verify_png(output_path)
                    _write_manifest_record(
                        manifest_file,
                        repo_id=args.repo_id,
                        episode_index=target_episode,
                        frame_index=frame_index,
                        source_frame_index=frame_index - delay,
                        delay=delay,
                        noise_seed=frame_noise_seed,
                        path=relative_path,
                    )
                    if manifest_file is not None:
                        manifest_records += 1
                    skipped += 1
                    _log_progress(
                        args,
                        status="exists",
                        assigned=assigned,
                        written=written,
                        skipped=skipped,
                        episode_index=target_episode,
                        frame_index=frame_index,
                        delay=delay,
                        path=relative_path,
                    )
                    continue
                if args.limit_frames is not None and written >= args.limit_frames:
                    stop_generation = True
                    break

                frame_start = time.perf_counter()
                source_sample = dataset[target_global_index - delay]
                source_episode = _to_scalar(source_sample["episode_index"])
                if source_episode != target_episode:
                    raise RuntimeError(
                        "Delay window crossed episode boundary for "
                        f"episode_index={target_episode}, frame_index={frame_index}"
                    )
                if args.canonical_manifest:
                    source_frame_index = _to_scalar(source_sample["frame_index"])
                    if source_frame_index != frame_index - delay:
                        raise RuntimeError(
                            "Canonical delay source does not match the declared "
                            "frame index: "
                            f"episode={target_episode}, target={frame_index}, "
                            f"delay={delay}, source={source_frame_index}."
                        )

                source_image = _to_hwc_uint8(_get_value(source_sample, args.image_key))
                actions = np.stack(
                    [
                        _to_action_row(_get_value(dataset[action_idx], args.action_key))
                        for action_idx in range(
                            target_global_index - delay,
                            target_global_index,
                        )
                    ],
                    axis=0,
                )
                task_description = _sample_task(target_sample, metadata.tasks)
                prepare_ms = (time.perf_counter() - frame_start) * 1000.0

                if args.dry_run:
                    pred_image = source_image
                    wm_ms = 0.0
                else:
                    wm_start = time.perf_counter()
                    try:
                        _seed_noise_chain(frame_noise_seed)
                        pred_image = world_model.predict_for_eval(
                            image=source_image,
                            action=actions,
                            inference_delay=delay,
                            task_description=task_description,
                            seed=frame_noise_seed,
                        )
                    except Exception:
                        print(
                            "[frame_error] "
                            f"shard={args.shard_index}/{args.num_shards} "
                            f"episode={target_episode} frame={frame_index} "
                            f"source_frame={frame_index - delay} delay={delay} "
                            f"target_global_index={target_global_index} "
                            f"path={relative_path}",
                            flush=True,
                        )
                        traceback.print_exc()
                        raise
                    wm_ms = (time.perf_counter() - wm_start) * 1000.0
                    pred_image = _to_hwc_uint8(pred_image)
                    if (
                        args.canonical_manifest
                        and pred_image.shape[:2] != source_image.shape[:2]
                    ):
                        raise ValueError(
                            "Canonical WM output must preserve the source image "
                            "resolution: "
                            f"output={pred_image.shape[:2]}, "
                            f"source={source_image.shape[:2]}."
                        )

                save_start = time.perf_counter()
                output_path.parent.mkdir(parents=True, exist_ok=True)
                temporary_output_path = output_path.with_name(
                    f".{output_path.name}.tmp.{os.getpid()}"
                )
                Image.fromarray(pred_image).save(temporary_output_path, format="PNG")
                _verify_png(temporary_output_path)
                os.replace(temporary_output_path, output_path)
                image_sha256 = (
                    _sha256_file(output_path) if args.canonical_manifest else None
                )
                image_height, image_width = (
                    (int(pred_image.shape[0]), int(pred_image.shape[1]))
                    if args.canonical_manifest
                    else (None, None)
                )
                save_ms = (time.perf_counter() - save_start) * 1000.0
                _write_manifest_record(
                    manifest_file,
                    repo_id=args.repo_id,
                    episode_index=target_episode,
                    frame_index=frame_index,
                    source_frame_index=frame_index - delay,
                    delay=delay,
                    noise_seed=frame_noise_seed,
                    path=relative_path,
                    image_sha256=image_sha256,
                    image_width=image_width,
                    image_height=image_height,
                )
                if manifest_file is not None:
                    manifest_records += 1
                written += 1
                total_ms = (time.perf_counter() - frame_start) * 1000.0
                print(
                    "[frame_timing] "
                    f"shard={args.shard_index}/{args.num_shards} "
                    f"written={written} episode={target_episode} "
                    f"frame={frame_index} delay={delay} "
                    f"prepare_ms={prepare_ms:.2f} wm_ms={wm_ms:.2f} "
                    f"save_ms={save_ms:.2f} total_ms={total_ms:.2f} "
                    f"path={relative_path}",
                    flush=True,
                )
                if args.limit_frames is not None and written >= args.limit_frames:
                    stop_generation = True
                    break

        if args.canonical_manifest:
            if stop_generation:
                raise RuntimeError(
                    "Canonical generation stopped before covering the full dataset."
                )
            if manifest_file is None:
                raise RuntimeError("Canonical generation requires a manifest file.")
            _write_manifest_footer(
                manifest_file,
                record_count=manifest_records,
                assigned_records=assigned,
            )
        generation_succeeded = True
    finally:
        if manifest_file is not None:
            manifest_file.flush()
            os.fsync(manifest_file.fileno())
            manifest_file.close()
        if (
            args.canonical_manifest
            and generation_succeeded
            and manifest_write_path is not None
            and manifest_path is not None
        ):
            os.replace(manifest_write_path, manifest_path)
        if world_model is not None and hasattr(world_model, "close"):
            world_model.close()

    print(
        f"Done. shard={args.shard_index}/{args.num_shards} assigned={assigned} "
        f"written={written} skipped={skipped} "
        f"output_root={output_root.resolve()} "
        f"manifest={manifest_path.resolve() if manifest_path is not None else None}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="lerobot/metaworld_mt50")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--delay", type=int, default=8)
    parser.add_argument("--delay-min", type=int, default=None)
    parser.add_argument("--delay-max", type=int, default=None)
    parser.add_argument(
        "--output-pattern",
        default=_DEFAULT_OUTPUT_PATTERN,
    )
    parser.add_argument("--manifest-name", default=None)
    parser.add_argument(
        "--canonical-manifest",
        action="store_true",
        help=(
            "Write a versioned, complete manifest with immutable data/code/"
            "checkpoint provenance. Partial or dirty-code runs are rejected."
        ),
    )
    parser.add_argument("--domain", default="metaworld")
    parser.add_argument("--dataset-revision", default=None)
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--dataset-sha256", default=None)
    parser.add_argument("--code-git-commit", default=None)
    parser.add_argument("--lightvae-sha256", default=None)
    parser.add_argument("--teacher-sha256", default=None)
    parser.add_argument("--dmd2-sha256", default=None)
    parser.add_argument("--dreamdojo-cr1-path", default=None)
    parser.add_argument("--dreamdojo-cr1-sha256", default=None)
    parser.add_argument("--lightvae-artifact-path", default=None)
    parser.add_argument("--teacher-artifact-path", default=None)
    parser.add_argument("--dmd2-artifact-path", default=None)
    parser.add_argument("--image-key", default="observation.image")
    parser.add_argument("--action-key", default="action")
    parser.add_argument("--episodes", default=None, help="Comma/range list, e.g. 0,3-5")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--limit-frames", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument(
        "--require-max-delay-history",
        action="store_true",
        help=(
            "For random-delay generation, start each episode at delay_max instead "
            "of delay_min. This matches the all-delay intersection used by the "
            "fixed-delay random manifest builder."
        ),
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=0,
        help="Print one progress line every N assigned frames; 0 disables it.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)

    parser.add_argument("--world-model-class", default=_DEFAULT_WORLD_MODEL_CLASS)
    parser.add_argument("--world-model-init-kwargs-json", default="{}")
    parser.add_argument("--inner-world-model-class", default=_DEFAULT_INNER_CLASS)
    parser.add_argument("--wm-python", default=None)
    parser.add_argument("--wm-cwd", default=None)
    parser.add_argument("--wm-log-path", default=None)
    parser.add_argument("--wm-checkpoint-path", default=None)
    parser.add_argument("--distill-wm-root", default=None)
    parser.add_argument("--lightvae-pth", default=None)
    parser.add_argument("--lightx2v-root", default=None)
    parser.add_argument("--t5-emb-path", default=None)
    parser.add_argument(
        "--metaworld-data-root",
        default=None,
        help=(
            "Local LeRobot MetaWorld dataset root. This path is also passed to "
            "the world-model adapter."
        ),
    )
    parser.add_argument("--wm-device", default=None)
    parser.add_argument("--wm-num-steps", type=int, default=None)
    parser.add_argument("--wm-max-delay", type=int, default=None)
    parser.add_argument("--wm-image-size", type=int, default=None)
    parser.add_argument("--wm-fps", type=float, default=None)
    args = parser.parse_args()
    dreamdojo_mode = args.inner_world_model_class == _DREAMDOJO_INNER_CLASS

    if _uses_random_delay(args):
        if args.delay_min is None or args.delay_max is None:
            raise ValueError("--delay-min and --delay-max must be set together.")
        if args.delay_min < 1:
            raise ValueError("--delay-min must be >= 1.")
        if args.delay_max < args.delay_min:
            raise ValueError("--delay-max must be >= --delay-min.")
        if args.wm_max_delay is not None and args.delay_max > args.wm_max_delay:
            raise ValueError("--delay-max must be <= --wm-max-delay when both are set.")
        if args.wm_max_delay is None:
            args.wm_max_delay = args.delay_max
        if _has_variable_delay(args) and args.output_pattern == _DEFAULT_OUTPUT_PATTERN:
            args.output_pattern = _DEFAULT_RANDOM_OUTPUT_PATTERN
        if args.manifest_name is None:
            args.manifest_name = "manifest.jsonl"
    elif args.delay < 1:
        raise ValueError("--delay must be >= 1 for offline WM image generation.")

    if dreamdojo_mode:
        if args.wm_max_delay != 6:
            raise ValueError(
                "DreamDojo MetaWorld generation requires --wm-max-delay 6."
            )
        if not args.dreamdojo_cr1_path:
            raise ValueError(
                "DreamDojo MetaWorld generation requires --dreamdojo-cr1-path."
            )
    elif args.dreamdojo_cr1_path or args.dreamdojo_cr1_sha256:
        raise ValueError(
            "DreamDojo CR1 arguments require "
            f"--inner-world-model-class {_DREAMDOJO_INNER_CLASS}."
        )

    if args.canonical_manifest:
        allowed_delay_contracts = (
            {(1, 6)} if dreamdojo_mode else {(5, 8), (8, 8)}
        )
        if (args.delay_min, args.delay_max) not in allowed_delay_contracts:
            raise ValueError(
                "Canonical MetaWorld generation delay contract mismatch: "
                f"allowed={sorted(allowed_delay_contracts)} actual="
                f"{(args.delay_min, args.delay_max)}."
            )
        if not args.require_max_delay_history:
            raise ValueError(
                "Canonical MetaWorld generation requires "
                "--require-max-delay-history so only the insufficient-history "
                "prefix uses real observations."
            )
        if args.wm_image_size != 256:
            raise ValueError(
                "Canonical MetaWorld generation requires --wm-image-size 256."
            )
        if not args.manifest_name:
            raise ValueError("Canonical generation requires --manifest-name.")
        if not args.dataset_path:
            raise ValueError(
                "Canonical generation requires --dataset-path for an immutable "
                "local dataset snapshot."
            )
        if not args.wm_checkpoint_path:
            raise ValueError(
                "Canonical generation requires --wm-checkpoint-path for the "
                "actual DMD2 checkpoint loaded by the world model."
            )
        if (
            args.dmd2_artifact_path is not None
            and Path(args.dmd2_artifact_path).resolve()
            != Path(args.wm_checkpoint_path).resolve()
        ):
            raise ValueError(
                "Canonical --dmd2-artifact-path, when supplied, must identify "
                "the same path as --wm-checkpoint-path."
            )
        if args.dry_run:
            raise ValueError("Canonical manifests cannot be produced by --dry-run.")
        if (
            args.episodes is not None
            or args.max_episodes is not None
            or args.limit_frames is not None
        ):
            raise ValueError(
                "Canonical manifests must cover the complete dataset; "
                "--episodes, --max-episodes, and --limit-frames are forbidden."
            )
    generate(args)


if __name__ == "__main__":
    main()
