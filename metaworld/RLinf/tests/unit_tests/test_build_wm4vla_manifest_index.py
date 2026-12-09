import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "wm4vla_rlinf"
    / "scripts"
    / "build_wm4vla_manifest_index.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "build_wm4vla_manifest_index",
    _SCRIPT_PATH,
)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
build_index = _MODULE.build_index


def _write_shard(
    root: Path,
    shard_index: int,
    *,
    num_shards: int = 2,
    provenance: dict | None = None,
) -> Path:
    path = root / f"manifest.shard_{shard_index:05d}.jsonl"
    provenance = provenance or {
        "domain": "metaworld",
        "dataset_id": "lerobot/metaworld_mt50",
    }
    header = {
        "record_type": "wm4vla_manifest_header",
        "schema_version": 1,
        "provenance": provenance,
        "generation": {
            "delay_min": 1,
            "delay_max": 6,
            "history_frames": 6,
            "wm_internal_image_size": 256,
            "seed": 0,
            "num_shards": num_shards,
            "shard_index": shard_index,
        },
    }
    record = {
        "episode_index": shard_index,
        "frame_index": 6,
        "source_frame_index": 5,
        "delay": 1,
        "path": f"episode_{shard_index:06d}/frame_000006_delay_01.png",
    }
    footer = {
        "record_type": "wm4vla_manifest_footer",
        "schema_version": 1,
        "complete": True,
        "record_count": 1,
        "assigned_records": 1,
    }
    path.write_text(
        "\n".join(json.dumps(item, sort_keys=True) for item in (header, record, footer))
        + "\n",
        encoding="utf-8",
    )
    return path


def test_build_index_binds_complete_shard_set(tmp_path):
    paths = [_write_shard(tmp_path, index) for index in range(2)]

    index_path, index = build_index(tmp_path, expected_shards=2)

    assert index_path == tmp_path / "manifest.index.json"
    assert index["total_records"] == 2
    assert [item["shard_index"] for item in index["shards"]] == [0, 1]
    assert index["shards"][0]["manifest_sha256"] == hashlib.sha256(
        paths[0].read_bytes()
    ).hexdigest()
    second_path, second_index = build_index(tmp_path, expected_shards=2)
    assert second_path == index_path
    assert second_index == index


def test_build_index_rejects_inconsistent_provenance(tmp_path):
    _write_shard(tmp_path, 0)
    _write_shard(
        tmp_path,
        1,
        provenance={
            "domain": "metaworld",
            "dataset_id": "different",
        },
    )

    with pytest.raises(ValueError, match="disagree"):
        build_index(tmp_path, expected_shards=2)


def test_build_index_rejects_incomplete_marker(tmp_path):
    _write_shard(tmp_path, 0, num_shards=1)
    (tmp_path / "manifest.shard_00000.jsonl.incomplete").write_text("")

    with pytest.raises(ValueError, match="Incomplete"):
        build_index(tmp_path, expected_shards=1)
