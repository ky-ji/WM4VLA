"""Standard-library validation for the canonical MetaWorld dataset view."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence


TREE_HASH_DOMAIN = b"wm4vla-tree-sha256-v1\0"
EPISODE_PARQUET = re.compile(r"data/chunk-[^/]+/episode_\d{6}\.parquet$")
EXPECTED_VIEW = {
    "dataset_id": "lerobot/metaworld_mt50",
    "layout": "lerobot_v2_episode_parquet_only",
    "statistics": {
        "episodes": 2500,
        "frames": 204806,
        "environment_tasks": 50,
        "language_task_indices": 49,
    },
    "parquet_files": 2500,
}
REQUIRED_METADATA = {
    ".wm4vla_dataset_view.json",
    "meta/info.json",
    "meta/tasks.jsonl",
    "meta/episodes.jsonl",
    "meta/episodes_stats.jsonl",
}


class MetaWorldSnapshotError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _object_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def tree_sha256_from_entries(entries: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    digest.update(TREE_HASH_DOMAIN)
    seen: set[str] = set()
    for entry in sorted(entries, key=lambda item: str(item.get("path", ""))):
        relative = entry.get("path")
        file_digest = entry.get("sha256")
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            raise MetaWorldSnapshotError(f"Unsafe snapshot path: {relative!r}")
        if relative in seen:
            raise MetaWorldSnapshotError(f"Duplicate snapshot path: {relative}")
        if not isinstance(file_digest, str) or not re.fullmatch(
            r"[0-9a-f]{64}", file_digest
        ):
            raise MetaWorldSnapshotError(
                f"Invalid snapshot SHA256 for {relative}: {file_digest!r}"
            )
        seen.add(relative)
        relative_bytes = relative.encode("utf-8")
        digest.update(len(relative_bytes).to_bytes(8, "big"))
        digest.update(relative_bytes)
        digest.update(bytes.fromhex(file_digest))
    if not seen:
        raise MetaWorldSnapshotError("Dataset snapshot is empty")
    return digest.hexdigest()


def canonical_episode_paths(
    data_root: str | Path,
    manifest_path: str | Path,
    *,
    expected_tree_sha256: str,
    expected_revision: str,
) -> tuple[list[Path], dict[str, Any]]:
    root = Path(data_root).expanduser().resolve()
    manifest = Path(manifest_path).expanduser().resolve()
    if not root.is_dir():
        raise MetaWorldSnapshotError(f"Dataset root is not a directory: {root}")
    if not manifest.is_file():
        raise MetaWorldSnapshotError(f"Dataset snapshot manifest is missing: {manifest}")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_tree_sha256):
        raise MetaWorldSnapshotError("Expected dataset tree SHA256 is invalid")
    if not re.fullmatch(r"[0-9a-f]{40,64}", expected_revision):
        raise MetaWorldSnapshotError("Expected dataset revision is not immutable")

    try:
        snapshot = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MetaWorldSnapshotError(f"Invalid dataset snapshot manifest: {manifest}") from exc
    entries = snapshot.get("entries")
    if snapshot.get("schema_version") != 1 or not isinstance(entries, list):
        raise MetaWorldSnapshotError("Unsupported dataset snapshot schema")
    if snapshot.get("file_count") != len(entries):
        raise MetaWorldSnapshotError("Dataset snapshot file_count is inconsistent")
    if snapshot.get("total_bytes") != sum(entry.get("size", -1) for entry in entries):
        raise MetaWorldSnapshotError("Dataset snapshot total_bytes is inconsistent")
    if snapshot.get("entries_sha256") != _object_sha256(entries):
        raise MetaWorldSnapshotError("Dataset snapshot entries checksum is inconsistent")

    declared: set[str] = set()
    for entry in entries:
        relative = entry.get("path")
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            raise MetaWorldSnapshotError(f"Unsafe dataset snapshot path: {relative!r}")
        if relative in declared:
            raise MetaWorldSnapshotError(f"Duplicate dataset snapshot path: {relative}")
        declared.add(relative)
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise MetaWorldSnapshotError(f"Dataset snapshot file is missing: {path}")
        if path.stat().st_size != entry.get("size"):
            raise MetaWorldSnapshotError(f"Dataset snapshot size mismatch: {path}")
        expected_file_sha = entry.get("sha256")
        if not isinstance(expected_file_sha, str) or not re.fullmatch(
            r"[0-9a-f]{64}", expected_file_sha
        ):
            raise MetaWorldSnapshotError(
                f"Invalid dataset snapshot SHA256 for {relative}: {expected_file_sha!r}"
            )
        actual_file_sha = _sha256_file(path)
        if actual_file_sha != expected_file_sha:
            raise MetaWorldSnapshotError(
                "Dataset snapshot SHA256 mismatch: "
                f"{path} has {actual_file_sha}, expected {expected_file_sha}"
            )

    actual_files = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }
    if actual_files != declared:
        missing = sorted(declared - actual_files)
        extra = sorted(actual_files - declared)
        raise MetaWorldSnapshotError(
            "Physical dataset file set differs from the frozen snapshot: "
            f"missing={missing[:1]}, extra={extra[:1]}"
        )

    tree_digest = tree_sha256_from_entries(entries)
    if tree_digest != expected_tree_sha256:
        raise MetaWorldSnapshotError(
            "Dataset tree SHA256 differs from the preflight contract: "
            f"{tree_digest} != {expected_tree_sha256}"
        )

    missing_metadata = sorted(REQUIRED_METADATA - declared)
    if missing_metadata:
        raise MetaWorldSnapshotError(
            f"Canonical dataset metadata is missing from the snapshot: {missing_metadata[0]}"
        )
    view_path = root / ".wm4vla_dataset_view.json"
    view = json.loads(view_path.read_text(encoding="utf-8"))
    for key, expected in EXPECTED_VIEW.items():
        if view.get(key) != expected:
            raise MetaWorldSnapshotError(
                f"Canonical dataset-view {key} mismatch: {view.get(key)!r} != {expected!r}"
            )
    if view.get("source_revision") != expected_revision:
        raise MetaWorldSnapshotError(
            "Canonical dataset revision mismatch: "
            f"{view.get('source_revision')!r} != {expected_revision!r}"
        )

    declared_parquets = {relative for relative in declared if relative.endswith(".parquet")}
    invalid_parquets = sorted(
        relative for relative in declared_parquets if not EPISODE_PARQUET.fullmatch(relative)
    )
    if invalid_parquets:
        raise MetaWorldSnapshotError(
            f"Snapshot contains a non-canonical parquet layout: {invalid_parquets[0]}"
        )
    actual_parquets = {relative for relative in actual_files if relative.endswith(".parquet")}
    if actual_parquets != declared_parquets:
        missing = sorted(declared_parquets - actual_parquets)
        extra = sorted(actual_parquets - declared_parquets)
        raise MetaWorldSnapshotError(
            "Physical parquet set differs from the frozen snapshot: "
            f"missing={missing[:1]}, extra={extra[:1]}"
        )
    if len(declared_parquets) != EXPECTED_VIEW["parquet_files"]:
        raise MetaWorldSnapshotError(
            f"Expected 2500 canonical episode parquets, got {len(declared_parquets)}"
        )

    paths = [root / relative for relative in sorted(declared_parquets)]
    return paths, {
        "entries_sha256": snapshot["entries_sha256"],
        "tree_sha256": tree_digest,
        "source_revision": expected_revision,
        "parquet_files": len(paths),
    }
