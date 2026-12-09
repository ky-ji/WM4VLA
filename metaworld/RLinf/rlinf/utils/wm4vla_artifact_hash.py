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

"""Lightweight, stable hashing for WM4VLA files and directory snapshots."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TREE_HASH_DOMAIN = b"wm4vla-tree-sha256-v1\0"


def sha256_artifact(path: str | Path) -> str:
    """Hash one file or a directory tree using a stable content contract.

    Files use ordinary SHA-256. Directories use ``wm4vla-tree-sha256-v1``:
    sorted POSIX relative paths and each referenced file's SHA-256 are hashed
    together. Symlinked files are followed, which supports Hugging Face cache
    snapshots while keeping the digest independent of absolute paths.
    """

    artifact = Path(path).expanduser()
    if artifact.is_file():
        return _sha256_file(artifact)
    if not artifact.is_dir():
        raise FileNotFoundError(f"Artifact path does not exist: {artifact}")

    files = sorted(
        (candidate for candidate in artifact.rglob("*") if candidate.is_file()),
        key=lambda candidate: candidate.relative_to(artifact).as_posix(),
    )
    if not files:
        raise ValueError(f"Artifact directory contains no files: {artifact}")

    digest = hashlib.sha256()
    digest.update(_TREE_HASH_DOMAIN)
    for file_path in files:
        relative_path = file_path.relative_to(artifact).as_posix().encode("utf-8")
        digest.update(len(relative_path).to_bytes(8, "big"))
        digest.update(relative_path)
        digest.update(bytes.fromhex(_sha256_file(file_path)))
    return digest.hexdigest()


def validate_sha256_artifact(
    path: str | Path,
    expected_sha256: str,
    *,
    label: str,
) -> str:
    """Hash ``path`` and raise if it differs from the declared digest."""

    expected = str(expected_sha256).lower()
    if not _SHA256_RE.fullmatch(expected):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest.")
    actual = sha256_artifact(path)
    if actual != expected:
        raise ValueError(
            f"{label} hash mismatch for {path}: actual={actual}, expected={expected}."
        )
    return actual


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
