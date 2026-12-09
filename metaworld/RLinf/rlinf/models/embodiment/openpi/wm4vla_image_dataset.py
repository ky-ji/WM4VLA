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

"""Dataset wrapper for WM4VLA offline image replacement."""

from __future__ import annotations

import glob
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, SupportsIndex

import numpy as np
import torch
from PIL import Image

_CANONICAL_MANIFEST_SCHEMA_VERSION = 1
_MANIFEST_HEADER = "wm4vla_manifest_header"
_MANIFEST_FOOTER = "wm4vla_manifest_footer"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_IMMUTABLE_REVISION_RE = re.compile(r"^[0-9a-f]{40,64}$")
_CANONICAL_PROVENANCE_KEYS = (
    "domain",
    "dataset_id",
    "dataset_revision",
    "dataset_snapshot_sha256",
    "code_git_commit",
    "lightvae_checkpoint_sha256",
    "teacher_checkpoint_sha256",
    "dmd2_checkpoint_sha256",
)
_OPTIONAL_CANONICAL_SHA256_PROVENANCE_KEYS = (
    "dreamdojo_cr1_embedding_sha256",
)


@dataclass(frozen=True)
class WM4VLAManifest:
    """Validated offline-image manifest and its immutable lineage."""

    records: dict[tuple[int, int], dict[str, Any]]
    provenance: dict[str, str] | None
    generation: dict[str, Any] | None
    paths: tuple[Path, ...]


class WM4VLAImageReplacementDataset:
    """Replace one LeRobot image key with offline world-model images.

    The wrapped dataset still returns the original LeRobot sample schema. Only
    ``image_key`` is replaced; state, actions, task ids, and prompts are passed
    through unchanged.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        wm_image_root: str | Path,
        delay: int = 8,
        wm_image_pattern: str = (
            "episode_{episode_index:06d}/frame_{frame_index:06d}.png"
        ),
        manifest_path: str | Path | None = None,
        image_key: str = "observation.image",
        episode_key: str = "episode_index",
        frame_key: str = "frame_index",
        fallback_to_real_for_missing: bool = False,
        canonical_mode: bool = False,
        history_frames: int | None = None,
        allow_real_history_frames: bool = True,
        expected_provenance: Mapping[str, Any] | None = None,
        validate_images_on_init: bool = False,
    ) -> None:
        if delay < 0:
            raise ValueError(f"delay must be non-negative, got {delay}")
        if not wm_image_pattern:
            raise ValueError("wm_image_pattern must be non-empty")

        self.dataset = dataset
        self.wm_image_root = Path(wm_image_root)
        self.delay = int(delay)
        self.wm_image_pattern = wm_image_pattern
        self.manifest_paths = _resolve_manifest_paths(
            self.wm_image_root,
            manifest_path,
        )
        self.canonical_mode = bool(canonical_mode)
        self.fallback_to_real_for_missing = bool(fallback_to_real_for_missing)
        if self.canonical_mode and self.manifest_paths is None:
            raise ValueError("canonical WM4VLA training requires manifest_path")
        if self.canonical_mode and self.fallback_to_real_for_missing:
            raise ValueError(
                "canonical WM4VLA training forbids fallback_to_real_for_missing"
            )

        self.manifest_bundle = (
            load_wm4vla_manifest(
                self.manifest_paths,
                self.wm_image_root,
                canonical=self.canonical_mode,
                expected_provenance=expected_provenance,
                validate_images=bool(validate_images_on_init),
            )
            if self.manifest_paths is not None
            else None
        )
        self.manifest = (
            self.manifest_bundle.records if self.manifest_bundle is not None else None
        )
        manifest_history = (
            self.manifest_bundle.generation.get("history_frames")
            if self.manifest_bundle is not None
            and self.manifest_bundle.generation is not None
            else None
        )
        if history_frames is None:
            history_frames = manifest_history if manifest_history is not None else delay
        if int(history_frames) < 0:
            raise ValueError(
                f"history_frames must be non-negative, got {history_frames}"
            )
        if (
            self.canonical_mode
            and manifest_history is not None
            and int(history_frames) != int(manifest_history)
        ):
            raise ValueError(
                "Configured history_frames does not match the canonical manifest: "
                f"{history_frames} != {manifest_history}"
            )
        self.history_frames = int(history_frames)
        self.allow_real_history_frames = bool(allow_real_history_frames)
        self.image_key = image_key
        self.episode_key = episode_key
        self.frame_key = frame_key

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: SupportsIndex) -> Mapping[str, Any]:
        sample = self.dataset[index]
        episode_index = _as_int(_get_value(sample, self.episode_key), self.episode_key)
        frame_index = _as_int(_get_value(sample, self.frame_key), self.frame_key)

        if self.manifest is not None:
            manifest_record = self.manifest.get((episode_index, frame_index))
            if manifest_record is None:
                if self.allow_real_history_frames and frame_index < self.history_frames:
                    return sample
                if self.fallback_to_real_for_missing:
                    return sample
                raise FileNotFoundError(
                    "WM4VLA manifest record not found for "
                    f"episode_index={episode_index}, frame_index={frame_index}: "
                    f"{self.manifest_paths}"
                )

            wm_image_path = manifest_record["path"]
            if not wm_image_path.exists():
                if self.fallback_to_real_for_missing:
                    return sample
                raise FileNotFoundError(
                    "WM4VLA image not found for "
                    f"episode_index={episode_index}, frame_index={frame_index}, "
                    f"delay={manifest_record['delay']}: {wm_image_path}"
                )

            original_image = _get_value(sample, self.image_key)
            wm_image = _load_image_like(wm_image_path, original_image)
            return _set_value(sample, self.image_key, wm_image)

        if self.allow_real_history_frames and frame_index < self.history_frames:
            return sample

        wm_image_path = self.resolve_wm_image_path(episode_index, frame_index)
        if not wm_image_path.exists():
            if self.fallback_to_real_for_missing:
                return sample
            raise FileNotFoundError(
                "WM4VLA image not found for "
                f"episode_index={episode_index}, frame_index={frame_index}: "
                f"{wm_image_path}"
            )

        original_image = _get_value(sample, self.image_key)
        wm_image = _load_image_like(wm_image_path, original_image)
        return _set_value(sample, self.image_key, wm_image)

    def resolve_wm_image_path(self, episode_index: int, frame_index: int) -> Path:
        source_frame_index = frame_index - self.delay
        formatted = self.wm_image_pattern.format(
            episode_index=int(episode_index),
            frame_index=int(frame_index),
            source_frame_index=int(source_frame_index),
            delay=int(self.delay),
        )
        path = Path(formatted)
        if path.is_absolute():
            return path
        return self.wm_image_root / path


def _resolve_manifest_paths(
    wm_image_root: Path,
    manifest_path: str | Path | None,
) -> list[Path] | None:
    if manifest_path is None or str(manifest_path) == "":
        return None
    raw_path = str(manifest_path)
    if glob.has_magic(raw_path):
        paths = (
            sorted(Path(match) for match in glob.glob(raw_path))
            if Path(raw_path).is_absolute()
            else sorted(wm_image_root.glob(raw_path))
        )
        if not paths:
            raise FileNotFoundError(
                f"WM4VLA manifest pattern matched no files: {raw_path}"
            )
        return paths

    path = Path(raw_path)
    if path.is_absolute():
        resolved_path = path
    else:
        resolved_path = wm_image_root / path

    if resolved_path.is_dir():
        paths = sorted(resolved_path.glob("*.jsonl"))
        if not paths:
            raise FileNotFoundError(
                f"WM4VLA manifest directory contains no .jsonl files: {resolved_path}"
            )
        return paths
    return [resolved_path]


def load_wm4vla_manifest(
    manifest_paths: list[Path],
    wm_image_root: Path,
    *,
    canonical: bool = False,
    expected_provenance: Mapping[str, Any] | None = None,
    validate_images: bool = False,
) -> WM4VLAManifest:
    """Load a manifest, failing closed on canonical lineage/integrity errors."""

    records: dict[tuple[int, int], dict[str, Any]] = {}
    canonical_headers: list[dict[str, Any]] = []
    shard_indices: set[int] = set()
    declared_num_shards: int | None = None

    for manifest_path in manifest_paths:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"WM4VLA manifest not found: {manifest_path}")

        header: dict[str, Any] | None = None
        footer: dict[str, Any] | None = None
        local_record_count = 0
        saw_data = False
        with manifest_path.open() as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    raw_record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at {manifest_path}:{line_number}: {exc}"
                    ) from exc
                if not isinstance(raw_record, dict):
                    raise ValueError(
                        f"Manifest entry at {manifest_path}:{line_number} "
                        "must be a JSON object."
                    )

                record_type = raw_record.get("record_type")
                if record_type == _MANIFEST_HEADER:
                    if header is not None or saw_data or footer is not None:
                        raise ValueError(
                            f"Misplaced/duplicate manifest header at "
                            f"{manifest_path}:{line_number}."
                        )
                    header = raw_record
                    continue
                if record_type == _MANIFEST_FOOTER:
                    if footer is not None:
                        raise ValueError(
                            f"Duplicate manifest footer at "
                            f"{manifest_path}:{line_number}."
                        )
                    footer = raw_record
                    continue
                if footer is not None:
                    raise ValueError(
                        f"Manifest data appears after footer at "
                        f"{manifest_path}:{line_number}."
                    )

                saw_data = True
                try:
                    episode_index = _as_int(
                        raw_record["episode_index"], "episode_index"
                    )
                    frame_index = _as_int(raw_record["frame_index"], "frame_index")
                    delay = _as_int(raw_record["delay"], "delay")
                    path = Path(raw_record["path"])
                except KeyError as exc:
                    raise ValueError(
                        f"Manifest record at {manifest_path}:{line_number} "
                        f"is missing key {exc.args[0]!r}."
                    ) from exc

                if delay < 0:
                    raise ValueError(
                        f"Manifest record at {manifest_path}:{line_number} "
                        f"has negative delay {delay}."
                    )
                if not path.is_absolute():
                    path = wm_image_root / path

                image_sha256: str | None = None
                image_width: int | None = None
                image_height: int | None = None
                if canonical:
                    try:
                        path.resolve().relative_to(wm_image_root.resolve())
                    except ValueError as exc:
                        raise ValueError(
                            f"Canonical manifest path escapes wm_image_root at "
                            f"{manifest_path}:{line_number}: {path}"
                        ) from exc

                    try:
                        source_frame_index = _as_int(
                            raw_record["source_frame_index"], "source_frame_index"
                        )
                    except KeyError as exc:
                        raise ValueError(
                            f"Canonical manifest record at "
                            f"{manifest_path}:{line_number} is missing "
                            "'source_frame_index'."
                        ) from exc
                    if frame_index - source_frame_index != delay:
                        raise ValueError(
                            f"Canonical manifest delay mismatch at "
                            f"{manifest_path}:{line_number}: frame={frame_index}, "
                            f"source={source_frame_index}, delay={delay}."
                        )
                    generation_record = (
                        header.get("generation") if header is not None else None
                    )
                    provenance_record = (
                        header.get("provenance") if header is not None else None
                    )
                    if not isinstance(generation_record, dict) or not isinstance(
                        provenance_record, dict
                    ):
                        raise ValueError(
                            f"Canonical manifest header lacks generation/provenance: "
                            f"{manifest_path}"
                        )
                    delay_min = _as_int(
                        generation_record.get("delay_min", -1), "delay_min"
                    )
                    delay_max = _as_int(
                        generation_record.get("delay_max", -1), "delay_max"
                    )
                    history_frames = _as_int(
                        generation_record.get("history_frames", -1),
                        "history_frames",
                    )
                    if not delay_min <= delay <= delay_max:
                        raise ValueError(
                            f"Canonical manifest delay is outside its declared "
                            f"range at {manifest_path}:{line_number}: "
                            f"delay={delay}, range=[{delay_min}, {delay_max}]."
                        )
                    if frame_index < history_frames or source_frame_index < 0:
                        raise ValueError(
                            f"Canonical manifest record violates its history "
                            f"boundary at {manifest_path}:{line_number}: "
                            f"frame={frame_index}, source={source_frame_index}, "
                            f"history_frames={history_frames}."
                        )
                    if str(raw_record.get("repo_id", "")) != str(
                        provenance_record.get("dataset_id", "")
                    ):
                        raise ValueError(
                            f"Canonical manifest record dataset_id mismatch at "
                            f"{manifest_path}:{line_number}."
                        )
                    try:
                        noise_seed = _as_int(raw_record["noise_seed"], "noise_seed")
                    except KeyError as exc:
                        raise ValueError(
                            f"Canonical manifest record at "
                            f"{manifest_path}:{line_number} is missing "
                            "'noise_seed'."
                        ) from exc
                    header_seed = (
                        header.get("generation", {}).get("seed")
                        if header is not None
                        else None
                    )
                    if header_seed is None:
                        raise ValueError(
                            f"Canonical manifest header lacks generation.seed: "
                            f"{manifest_path}"
                        )
                    expected_noise_seed = _stable_noise_seed(
                        seed=int(header_seed),
                        episode_index=episode_index,
                        frame_index=frame_index,
                    )
                    if noise_seed != expected_noise_seed:
                        raise ValueError(
                            f"Canonical manifest noise seed mismatch at "
                            f"{manifest_path}:{line_number}: "
                            f"{noise_seed} != {expected_noise_seed}."
                        )
                    image_sha256 = str(raw_record.get("image_sha256", "")).lower()
                    if not _SHA256_RE.fullmatch(image_sha256):
                        raise ValueError(
                            f"Canonical manifest record at "
                            f"{manifest_path}:{line_number} requires a valid "
                            "image_sha256."
                        )
                    try:
                        image_width = _as_int(raw_record["image_width"], "image_width")
                        image_height = _as_int(
                            raw_record["image_height"], "image_height"
                        )
                    except KeyError as exc:
                        raise ValueError(
                            f"Canonical manifest record at "
                            f"{manifest_path}:{line_number} is missing "
                            f"{exc.args[0]!r}."
                        ) from exc
                    if image_width <= 0 or image_height <= 0:
                        raise ValueError(
                            f"Canonical manifest record at "
                            f"{manifest_path}:{line_number} requires positive "
                            "image_width/image_height."
                        )

                key = (episode_index, frame_index)
                if key in records:
                    raise ValueError(
                        "Duplicate WM4VLA manifest record for "
                        f"episode_index={episode_index}, frame_index={frame_index} "
                        f"at {manifest_path}:{line_number}."
                    )

                records[key] = {
                    "delay": delay,
                    "path": path,
                    "image_sha256": image_sha256 or raw_record.get("image_sha256"),
                    "image_width": image_width or raw_record.get("image_width"),
                    "image_height": image_height or raw_record.get("image_height"),
                }
                local_record_count += 1

        if canonical:
            if header is None:
                raise ValueError(
                    f"Canonical manifest is missing a header: {manifest_path}"
                )
            if footer is None:
                raise ValueError(
                    f"Canonical manifest is incomplete (missing footer): "
                    f"{manifest_path}"
                )
            if header.get("schema_version") != _CANONICAL_MANIFEST_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported canonical manifest schema in {manifest_path}: "
                    f"{header.get('schema_version')!r}"
                )
            if footer.get("schema_version") != _CANONICAL_MANIFEST_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported canonical manifest footer schema in "
                    f"{manifest_path}: {footer.get('schema_version')!r}"
                )
            if footer.get("complete") is not True:
                raise ValueError(
                    f"Canonical manifest is marked incomplete: {manifest_path}"
                )
            if int(footer.get("record_count", -1)) != local_record_count:
                raise ValueError(
                    f"Canonical manifest record count mismatch in {manifest_path}: "
                    f"footer={footer.get('record_count')!r}, "
                    f"actual={local_record_count}."
                )
            if int(footer.get("assigned_records", -1)) != local_record_count:
                raise ValueError(
                    f"Canonical manifest did not cover every assigned frame in "
                    f"{manifest_path}: assigned={footer.get('assigned_records')!r}, "
                    f"records={local_record_count}."
                )

            generation = header.get("generation")
            provenance = header.get("provenance")
            if not isinstance(generation, dict) or not isinstance(provenance, dict):
                raise ValueError(
                    f"Canonical manifest header lacks generation/provenance: "
                    f"{manifest_path}"
                )
            shard_index = int(generation.get("shard_index", -1))
            num_shards = int(generation.get("num_shards", -1))
            if num_shards < 1 or not 0 <= shard_index < num_shards:
                raise ValueError(
                    f"Invalid shard metadata in canonical manifest {manifest_path}: "
                    f"shard_index={shard_index}, num_shards={num_shards}."
                )
            if shard_index in shard_indices:
                raise ValueError(
                    f"Duplicate canonical manifest shard index {shard_index}."
                )
            if declared_num_shards is not None and num_shards != declared_num_shards:
                raise ValueError("Canonical manifest shards disagree on num_shards.")
            declared_num_shards = num_shards
            shard_indices.add(shard_index)
            canonical_headers.append(header)

    provenance: dict[str, str] | None = None
    generation: dict[str, Any] | None = None
    if canonical:
        if expected_provenance is None:
            raise ValueError("canonical WM4VLA training requires expected_provenance")
        if declared_num_shards is None or shard_indices != set(
            range(declared_num_shards)
        ):
            raise ValueError(
                "Canonical manifest shard set is incomplete: "
                f"found={sorted(shard_indices)}, expected="
                f"{list(range(declared_num_shards or 0))}."
            )

        first_header = canonical_headers[0]
        provenance = dict(first_header["provenance"])
        generation = dict(first_header["generation"])
        generation.pop("shard_index", None)
        for header in canonical_headers[1:]:
            other_generation = dict(header["generation"])
            other_generation.pop("shard_index", None)
            if header["provenance"] != provenance or other_generation != generation:
                raise ValueError(
                    "Canonical manifest shards have inconsistent provenance or "
                    "generation settings."
                )
        _validate_canonical_provenance(provenance, expected_provenance)

    for (episode_index, frame_index), record in records.items():
        path = record["path"]
        if canonical and not path.is_file():
            raise FileNotFoundError(
                "Canonical WM4VLA image is missing for "
                f"episode_index={episode_index}, frame_index={frame_index}: {path}"
            )
        if validate_images:
            actual_image_sha256 = _sha256_file(path)
            if canonical and actual_image_sha256 != record["image_sha256"]:
                raise ValueError(
                    "Canonical WM4VLA image hash mismatch for "
                    f"episode_index={episode_index}, frame_index={frame_index}: "
                    f"actual={actual_image_sha256}, "
                    f"expected={record['image_sha256']}: {path}"
                )
            try:
                with Image.open(path) as image:
                    image_size = image.size
                    image_format = image.format
                    image_mode = image.mode
                    image.verify()
            except Exception as exc:
                raise ValueError(
                    "Invalid WM4VLA image for "
                    f"episode_index={episode_index}, frame_index={frame_index}: "
                    f"{path}"
                ) from exc
            if canonical:
                expected_size = (
                    int(record["image_width"]),
                    int(record["image_height"]),
                )
                if (
                    image_format != "PNG"
                    or image_mode != "RGB"
                    or image_size != expected_size
                ):
                    raise ValueError(
                        "Canonical WM4VLA image format/size mismatch for "
                        f"episode_index={episode_index}, frame_index={frame_index}: "
                        f"format={image_format}, mode={image_mode}, "
                        f"size={image_size}, expected=PNG/RGB/"
                        f"{expected_size[0]}x{expected_size[1]}: {path}"
                    )

    return WM4VLAManifest(
        records=records,
        provenance=provenance,
        generation=generation,
        paths=tuple(manifest_paths),
    )


def _validate_canonical_provenance(
    provenance: Mapping[str, Any],
    expected_provenance: Mapping[str, Any],
) -> None:
    for key in _CANONICAL_PROVENANCE_KEYS:
        value = str(provenance.get(key, "")).lower()
        expected = str(expected_provenance.get(key, "")).lower()
        if not value or not expected:
            raise ValueError(f"Canonical WM4VLA provenance requires non-empty {key!r}.")
        if value != expected:
            raise ValueError(
                f"Canonical WM4VLA provenance mismatch for {key}: "
                f"manifest={value!r}, expected={expected!r}."
            )

    if str(provenance["domain"]).lower() != "metaworld":
        raise ValueError("Canonical WM4VLA SFT only accepts domain='metaworld'.")
    if not _GIT_COMMIT_RE.fullmatch(str(provenance["code_git_commit"]).lower()):
        raise ValueError("code_git_commit must be a full 40-character Git commit.")
    if not _IMMUTABLE_REVISION_RE.fullmatch(
        str(provenance["dataset_revision"]).lower()
    ):
        raise ValueError(
            "dataset_revision must be an immutable 40-64 character hex revision."
        )
    for key in (
        "dataset_snapshot_sha256",
        "lightvae_checkpoint_sha256",
        "teacher_checkpoint_sha256",
        "dmd2_checkpoint_sha256",
    ):
        if not _SHA256_RE.fullmatch(str(provenance[key]).lower()):
            raise ValueError(f"{key} must be a lowercase SHA-256 digest.")

    for key in _OPTIONAL_CANONICAL_SHA256_PROVENANCE_KEYS:
        value = str(provenance.get(key, "")).lower()
        expected = str(expected_provenance.get(key, "")).lower()
        if bool(value) != bool(expected):
            raise ValueError(
                f"Canonical WM4VLA provenance presence mismatch for {key}: "
                f"manifest={bool(value)}, expected={bool(expected)}."
            )
        if not value:
            continue
        if not _SHA256_RE.fullmatch(value) or not _SHA256_RE.fullmatch(expected):
            raise ValueError(f"{key} must be a lowercase SHA-256 digest.")
        if value != expected:
            raise ValueError(
                f"Canonical WM4VLA provenance mismatch for {key}: "
                f"manifest={value!r}, expected={expected!r}."
            )


def _stable_noise_seed(*, seed: int, episode_index: int, frame_index: int) -> int:
    key = f"wm4vla-noise:{seed}:{episode_index}:{frame_index}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False) % (2**31 - 1)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_int(value: Any, key: str) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(
                f"{key} must be scalar, got tensor shape {tuple(value.shape)}"
            )
        return int(value.detach().cpu().item())
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(f"{key} must be scalar, got array shape {value.shape}")
        return int(value.item())
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def _get_value(sample: Any, key: str) -> Any:
    if not isinstance(sample, Mapping):
        raise TypeError(f"Expected mapping sample, got {type(sample)!r}")
    if key in sample:
        return sample[key]

    cursor: Any = sample
    for part in _split_key(key):
        if not isinstance(cursor, Mapping) or part not in cursor:
            raise KeyError(f"Sample does not contain key {key!r}")
        cursor = cursor[part]
    return cursor


def _set_value(sample: Mapping[str, Any], key: str, value: Any) -> Mapping[str, Any]:
    if key in sample:
        output = dict(sample)
        output[key] = value
        return output

    parts = _split_key(key)
    output = dict(sample)
    cursor: dict[str, Any] = output
    for part in parts[:-1]:
        if part not in cursor or not isinstance(cursor[part], Mapping):
            raise KeyError(f"Sample does not contain key {key!r}")
        child = dict(cursor[part])
        cursor[part] = child
        cursor = child
    cursor[parts[-1]] = value
    return output


def _split_key(key: str) -> list[str]:
    separator = "/" if "/" in key else "."
    return [part for part in key.split(separator) if part]


def _load_image_like(path: Path, reference_image: Any) -> Any:
    with Image.open(path) as image:
        rgb_hwc = np.array(image.convert("RGB"), dtype=np.uint8)

    arranged = _match_layout(rgb_hwc, reference_image)
    arranged = np.ascontiguousarray(arranged)

    if isinstance(reference_image, torch.Tensor):
        return torch.from_numpy(arranged)
    if isinstance(reference_image, Image.Image):
        if arranged.ndim == 3 and arranged.shape[-1] == 3:
            return Image.fromarray(arranged)
        return Image.fromarray(np.transpose(arranged, (1, 2, 0)))
    return arranged


def _match_layout(rgb_hwc: np.ndarray, reference_image: Any) -> np.ndarray:
    shape = getattr(reference_image, "shape", None)
    if shape is None and isinstance(reference_image, Image.Image):
        return rgb_hwc
    if shape is None or len(shape) < 3:
        return rgb_hwc

    shape = tuple(int(dim) for dim in shape)
    if shape[0] in (1, 3, 4) and shape[-1] not in (1, 3, 4):
        return np.transpose(rgb_hwc, (2, 0, 1))
    if shape[0] == 3 and len(shape) == 3:
        return np.transpose(rgb_hwc, (2, 0, 1))
    return rgb_hwc
