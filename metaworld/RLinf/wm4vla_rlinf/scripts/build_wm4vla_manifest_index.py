#!/usr/bin/env python3
"""Build and validate the immutable index for canonical WM4VLA manifest shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_HEADER = "wm4vla_manifest_header"
_FOOTER = "wm4vla_manifest_footer"
_INDEX_CONTRACT = "wm4vla-offline-manifest-index-v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json_line(raw: str, path: Path, line_number: int) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in {path} at line {line_number}: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise ValueError(f"Manifest line must be an object: {path}:{line_number}")
    return value


def _parse_manifest(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Manifest shard is not a regular file: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError(f"Manifest shard is truncated: {path}")

    header = _load_json_line(lines[0], path, 1)
    footer = _load_json_line(lines[-1], path, len(lines))
    if (
        header.get("record_type") != _HEADER
        or header.get("schema_version") != 1
    ):
        raise ValueError(f"Canonical manifest header is invalid: {path}")
    if (
        footer.get("record_type") != _FOOTER
        or footer.get("schema_version") != 1
        or footer.get("complete") is not True
    ):
        raise ValueError(f"Canonical manifest footer is invalid: {path}")

    for line_number, raw in enumerate(lines[1:-1], start=2):
        record = _load_json_line(raw, path, line_number)
        if "record_type" in record:
            raise ValueError(
                f"Unexpected control record inside manifest: {path}:{line_number}"
            )

    record_count = len(lines) - 2
    if footer.get("record_count") != record_count:
        raise ValueError(
            f"Manifest record count mismatch for {path}: "
            f"footer={footer.get('record_count')!r}, actual={record_count}"
        )
    if footer.get("assigned_records") != record_count:
        raise ValueError(
            f"Manifest assigned-record count mismatch for {path}: "
            f"assigned={footer.get('assigned_records')!r}, actual={record_count}"
        )

    generation = header.get("generation")
    provenance = header.get("provenance")
    if not isinstance(generation, Mapping) or not isinstance(provenance, Mapping):
        raise ValueError(f"Manifest lineage is malformed: {path}")
    shard_index = generation.get("shard_index")
    num_shards = generation.get("num_shards")
    if (
        not isinstance(shard_index, int)
        or not isinstance(num_shards, int)
        or num_shards < 1
        or not 0 <= shard_index < num_shards
    ):
        raise ValueError(f"Manifest shard metadata is invalid: {path}")

    common_generation = dict(generation)
    common_generation.pop("shard_index", None)
    return {
        "shard_index": shard_index,
        "num_shards": num_shards,
        "record_count": record_count,
        "assigned_records": footer["assigned_records"],
        "provenance": dict(provenance),
        "generation": common_generation,
        "manifest_sha256": _sha256_file(path),
    }


def build_index(
    image_root: str | Path,
    *,
    manifest_glob: str = "manifest.shard_*.jsonl",
    output_name: str = "manifest.index.json",
    expected_shards: int | None = None,
) -> tuple[Path, dict[str, Any]]:
    root = Path(image_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Offline image root does not exist: {root}")
    if Path(manifest_glob).is_absolute() or ".." in Path(manifest_glob).parts:
        raise ValueError("manifest_glob must stay inside image_root")
    if Path(output_name).is_absolute() or ".." in Path(output_name).parts:
        raise ValueError("output_name must stay inside image_root")

    incomplete = sorted(root.glob("*.incomplete"))
    if incomplete:
        raise ValueError(f"Incomplete canonical manifest exists: {incomplete[0]}")
    manifest_paths = sorted(root.glob(manifest_glob))
    if not manifest_paths:
        raise FileNotFoundError(
            f"No manifest shards match {manifest_glob!r} under {root}"
        )

    parsed = [_parse_manifest(path) for path in manifest_paths]
    declared_num_shards = parsed[0]["num_shards"]
    required_num_shards = (
        declared_num_shards if expected_shards is None else int(expected_shards)
    )
    if required_num_shards < 1 or declared_num_shards != required_num_shards:
        raise ValueError(
            "Manifest shard count does not match the expected contract: "
            f"declared={declared_num_shards}, expected={required_num_shards}"
        )
    if len(parsed) != required_num_shards:
        raise ValueError(
            f"Expected {required_num_shards} manifest shards, found {len(parsed)}"
        )

    indices = {item["shard_index"] for item in parsed}
    if indices != set(range(required_num_shards)):
        raise ValueError(
            f"Manifest shard indices are incomplete: found={sorted(indices)}"
        )
    common_provenance = parsed[0]["provenance"]
    common_generation = parsed[0]["generation"]
    for item in parsed[1:]:
        if (
            item["num_shards"] != required_num_shards
            or item["provenance"] != common_provenance
            or item["generation"] != common_generation
        ):
            raise ValueError("Manifest shards disagree on lineage or generation")

    path_by_index = {
        item["shard_index"]: path for path, item in zip(manifest_paths, parsed)
    }
    item_by_index = {item["shard_index"]: item for item in parsed}
    shards = []
    for shard_index in range(required_num_shards):
        path = path_by_index[shard_index]
        item = item_by_index[shard_index]
        shards.append(
            {
                "shard_index": shard_index,
                "manifest": path.relative_to(root).as_posix(),
                "manifest_sha256": item["manifest_sha256"],
                "record_count": item["record_count"],
                "assigned_records": item["assigned_records"],
            }
        )

    index = {
        "schema_version": 1,
        "contract": _INDEX_CONTRACT,
        "num_shards": required_num_shards,
        "total_records": sum(item["record_count"] for item in parsed),
        "provenance": common_provenance,
        "generation": common_generation,
        "shards": shards,
    }
    output_path = root / output_name
    encoded = (json.dumps(index, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if output_path.exists():
        if output_path.is_symlink() or output_path.read_bytes() != encoded:
            raise FileExistsError(
                f"Refusing to replace a different manifest index: {output_path}"
            )
        return output_path, index

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return output_path, index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--manifest-glob", default="manifest.shard_*.jsonl")
    parser.add_argument("--output-name", default="manifest.index.json")
    parser.add_argument("--expected-shards", type=int, default=None)
    args = parser.parse_args()

    path, index = build_index(
        args.image_root,
        manifest_glob=args.manifest_glob,
        output_name=args.output_name,
        expected_shards=args.expected_shards,
    )
    print(
        json.dumps(
            {
                "manifest_index": str(path),
                "manifest_index_sha256": _sha256_file(path),
                "num_shards": index["num_shards"],
                "total_records": index["total_records"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
