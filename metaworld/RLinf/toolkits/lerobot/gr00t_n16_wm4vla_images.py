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

"""Manifest-backed WM4VLA image replacement for GR00T N1.6 training."""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

WM_IMAGE_ROOT_ENV = "GR00T_WM4VLA_IMAGE_ROOT"
WM_MANIFEST_PATH_ENV = "GR00T_WM4VLA_MANIFEST_PATH"
WM_FALLBACK_ENV = "GR00T_WM4VLA_FALLBACK_TO_REAL"


@dataclass(frozen=True)
class WM4VLAImageRecord:
    """One target frame's world-model image and temporal source metadata."""

    image_path: Path
    source_frame_index: int | None
    delay: int


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def _resolve_manifest_paths(image_root: Path, manifest_path: str) -> list[Path]:
    if glob.has_magic(manifest_path):
        paths = (
            sorted(Path(match) for match in glob.glob(manifest_path))
            if Path(manifest_path).is_absolute()
            else sorted(image_root.glob(manifest_path))
        )
    else:
        path = Path(manifest_path)
        path = path if path.is_absolute() else image_root / path
        paths = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]

    if not paths:
        raise FileNotFoundError(
            f"WM4VLA manifest path matched no files: {manifest_path}"
        )
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"WM4VLA manifest files are missing: {missing}")
    return paths


class WM4VLAImageManifest:
    """Resolve offline world-model images by LeRobot episode and frame index."""

    def __init__(
        self,
        image_root: str | Path,
        manifest_path: str | Path,
        *,
        fallback_to_real: bool,
    ) -> None:
        self.image_root = Path(image_root).expanduser().resolve()
        if not self.image_root.is_dir():
            raise FileNotFoundError(
                f"WM4VLA image root does not exist: {self.image_root}"
            )
        self.manifest_paths = _resolve_manifest_paths(
            self.image_root, str(manifest_path)
        )
        self.fallback_to_real = bool(fallback_to_real)
        self.records = self._load_records()
        if not self.records:
            raise ValueError(f"WM4VLA manifest is empty: {self.manifest_paths}")

    def _load_records(self) -> dict[tuple[int, int], WM4VLAImageRecord]:
        records: dict[tuple[int, int], WM4VLAImageRecord] = {}
        for manifest_path in self.manifest_paths:
            with manifest_path.open(encoding="utf-8") as manifest_file:
                for line_number, line in enumerate(manifest_file, start=1):
                    if not line.strip():
                        continue
                    raw_record = json.loads(line)
                    try:
                        episode_index = int(raw_record["episode_index"])
                        frame_index = int(raw_record["frame_index"])
                        delay = int(raw_record["delay"])
                        source_frame_index = raw_record.get("source_frame_index")
                        if source_frame_index is not None:
                            source_frame_index = int(source_frame_index)
                        image_path = Path(raw_record["path"])
                    except KeyError as exc:
                        raise ValueError(
                            f"Manifest record at {manifest_path}:{line_number} "
                            f"is missing key {exc.args[0]!r}"
                        ) from exc
                    if delay < 0:
                        raise ValueError(
                            f"Manifest record at {manifest_path}:{line_number} "
                            f"has negative delay {delay}"
                        )
                    if not image_path.is_absolute():
                        image_path = self.image_root / image_path
                    records[(episode_index, frame_index)] = WM4VLAImageRecord(
                        image_path=image_path,
                        source_frame_index=source_frame_index,
                        delay=delay,
                    )
        return records

    def resolve_record(
        self,
        episode_index: int,
        frame_index: int,
    ) -> WM4VLAImageRecord | None:
        """Return one usable replacement record under the fallback policy."""
        key = (int(episode_index), int(frame_index))
        record = self.records.get(key)
        if record is None:
            if self.fallback_to_real:
                return None
            raise FileNotFoundError(
                "WM4VLA manifest record not found for "
                f"episode_index={key[0]}, frame_index={key[1]}"
            )
        if not record.image_path.is_file():
            if self.fallback_to_real:
                return None
            raise FileNotFoundError(
                "WM4VLA image not found for "
                f"episode_index={key[0]}, frame_index={key[1]}: "
                f"{record.image_path}"
            )
        return record

    def resolve(self, episode_index: int, frame_index: int) -> Path | None:
        """Return a replacement path, or use fallback policy when unavailable."""
        record = self.resolve_record(episode_index, frame_index)
        return record.image_path if record is not None else None


@lru_cache(maxsize=1)
def get_wm4vla_image_manifest_from_env() -> WM4VLAImageManifest | None:
    """Build the process-local manifest configured by training environment vars."""
    image_root = os.environ.get(WM_IMAGE_ROOT_ENV)
    manifest_path = os.environ.get(WM_MANIFEST_PATH_ENV)
    if not image_root and not manifest_path:
        return None
    if not image_root or not manifest_path:
        raise ValueError(
            f"{WM_IMAGE_ROOT_ENV} and {WM_MANIFEST_PATH_ENV} must be set together"
        )
    fallback = _parse_bool(os.environ.get(WM_FALLBACK_ENV, "true"))
    return WM4VLAImageManifest(
        image_root=image_root,
        manifest_path=manifest_path,
        fallback_to_real=fallback,
    )


def clear_wm4vla_image_manifest_cache() -> None:
    """Clear the process-local manifest cache, primarily for tests."""
    get_wm4vla_image_manifest_from_env.cache_clear()


__all__ = [
    "WM_FALLBACK_ENV",
    "WM_IMAGE_ROOT_ENV",
    "WM_MANIFEST_PATH_ENV",
    "WM4VLAImageRecord",
    "WM4VLAImageManifest",
    "clear_wm4vla_image_manifest_cache",
    "get_wm4vla_image_manifest_from_env",
]
