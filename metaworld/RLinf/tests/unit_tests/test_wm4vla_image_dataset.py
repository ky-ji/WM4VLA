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

import hashlib
import json

import numpy as np
import pytest
import torch
from PIL import Image

from rlinf.models.embodiment.openpi.wm4vla_image_dataset import (
    WM4VLAImageReplacementDataset,
    _stable_noise_seed,
    _validate_canonical_provenance,
)

_CANONICAL_PROVENANCE = {
    "domain": "metaworld",
    "dataset_id": "lerobot/metaworld_mt50",
    "dataset_revision": "d" * 40,
    "dataset_snapshot_sha256": "0" * 64,
    "code_git_commit": "c" * 40,
    "lightvae_checkpoint_sha256": "1" * 64,
    "teacher_checkpoint_sha256": "2" * 64,
    "dmd2_checkpoint_sha256": "3" * 64,
}


class _SingleSampleDataset:
    def __init__(self, sample):
        self.sample = sample

    def __len__(self):
        return 1

    def __getitem__(self, index):
        assert index == 0
        return self.sample


def _sample(frame_index=20):
    return {
        "episode_index": torch.tensor(1),
        "frame_index": torch.tensor(frame_index),
        "observation.image": torch.zeros((3, 4, 5), dtype=torch.uint8),
        "observation.state": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        "action": torch.tensor([[0.1, 0.2, 0.3, 0.4]]),
        "task_index": torch.tensor(7),
    }


def _write_wm_image(path, image_size=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if image_size is None:
        image = np.array(
            [
                [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
                [[10, 11, 12], [13, 14, 15], [16, 17, 18]],
            ],
            dtype=np.uint8,
        )
    else:
        image = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        image[..., 0] = 17
        image[..., 1] = 31
        image[..., 2] = 47
    Image.fromarray(image).save(path)
    return image


def _write_manifest(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        for record in records:
            file.write(record + "\n")


def _write_canonical_manifest(
    path,
    records,
    *,
    provenance=None,
    include_footer=True,
    complete=True,
    assigned_records=None,
    shard_index=0,
    num_shards=1,
):
    generation = {
        "delay_min": 5,
        "delay_max": 8,
        "history_frames": 8,
        "wm_internal_image_size": 256,
        "seed": 42,
        "num_shards": num_shards,
        "shard_index": shard_index,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        file.write(
            json.dumps(
                {
                    "record_type": "wm4vla_manifest_header",
                    "schema_version": 1,
                    "provenance": provenance or _CANONICAL_PROVENANCE,
                    "generation": generation,
                }
            )
            + "\n"
        )
        for record in records:
            record = dict(record)
            record.setdefault(
                "repo_id",
                (provenance or _CANONICAL_PROVENANCE)["dataset_id"],
            )
            record.setdefault(
                "noise_seed",
                _stable_noise_seed(
                    seed=42,
                    episode_index=record["episode_index"],
                    frame_index=record["frame_index"],
                ),
            )
            image_path = path.parent / record["path"]
            record.setdefault(
                "image_sha256",
                (
                    hashlib.sha256(image_path.read_bytes()).hexdigest()
                    if image_path.is_file()
                    else "f" * 64
                ),
            )
            if image_path.is_file():
                try:
                    with Image.open(image_path) as image:
                        image_width, image_height = image.size
                except OSError:
                    image_width, image_height = 256, 256
            else:
                image_width, image_height = 256, 256
            record.setdefault("image_width", image_width)
            record.setdefault("image_height", image_height)
            file.write(json.dumps(record) + "\n")
        if include_footer:
            file.write(
                json.dumps(
                    {
                        "record_type": "wm4vla_manifest_footer",
                        "schema_version": 1,
                        "complete": complete,
                        "record_count": len(records),
                        "assigned_records": (
                            len(records)
                            if assigned_records is None
                            else assigned_records
                        ),
                    }
                )
                + "\n"
            )


def test_replaces_observation_image_and_preserves_other_fields(tmp_path):
    sample = _sample(frame_index=20)
    wm_hwc = _write_wm_image(tmp_path / "episode_000001" / "frame_000020.png")

    dataset = WM4VLAImageReplacementDataset(
        _SingleSampleDataset(sample),
        wm_image_root=tmp_path,
        delay=8,
    )

    output = dataset[0]

    expected_chw = torch.from_numpy(np.transpose(wm_hwc, (2, 0, 1)).copy())
    assert torch.equal(output["observation.image"], expected_chw)
    assert output["observation.state"] is sample["observation.state"]
    assert output["action"] is sample["action"]
    assert output["task_index"] is sample["task_index"]


def test_missing_wm_image_falls_back_to_real_image(tmp_path):
    sample = _sample(frame_index=20)
    original_image = sample["observation.image"].clone()
    dataset = WM4VLAImageReplacementDataset(
        _SingleSampleDataset(sample),
        wm_image_root=tmp_path,
        delay=8,
        fallback_to_real_for_missing=True,
    )

    output = dataset[0]

    assert torch.equal(output["observation.image"], original_image)


def test_missing_wm_image_raises_when_fallback_disabled(tmp_path):
    sample = _sample(frame_index=20)
    dataset = WM4VLAImageReplacementDataset(
        _SingleSampleDataset(sample),
        wm_image_root=tmp_path,
        delay=8,
        fallback_to_real_for_missing=False,
    )

    with pytest.raises(FileNotFoundError, match="episode_index=1, frame_index=20"):
        dataset[0]


def test_early_frame_uses_real_image_when_fallback_enabled(tmp_path):
    sample = _sample(frame_index=3)
    original_image = sample["observation.image"].clone()
    _write_wm_image(tmp_path / "episode_000001" / "frame_000003.png")
    dataset = WM4VLAImageReplacementDataset(
        _SingleSampleDataset(sample),
        wm_image_root=tmp_path,
        delay=8,
        fallback_to_real_for_missing=True,
    )

    output = dataset[0]

    assert torch.equal(output["observation.image"], original_image)


def test_manifest_replaces_image_using_recorded_path(tmp_path):
    sample = _sample(frame_index=20)
    wm_hwc = _write_wm_image(tmp_path / "episode_000001" / "frame_000020_delay_07.png")
    _write_manifest(
        tmp_path / "manifest.jsonl",
        [
            (
                '{"episode_index": 1, "frame_index": 20, "delay": 7, '
                '"path": "episode_000001/frame_000020_delay_07.png"}'
            )
        ],
    )

    dataset = WM4VLAImageReplacementDataset(
        _SingleSampleDataset(sample),
        wm_image_root=tmp_path,
        delay=99,
        manifest_path="manifest.jsonl",
    )

    output = dataset[0]

    expected_chw = torch.from_numpy(np.transpose(wm_hwc, (2, 0, 1)).copy())
    assert torch.equal(output["observation.image"], expected_chw)


def test_manifest_missing_record_falls_back_to_real_image(tmp_path):
    sample = _sample(frame_index=20)
    original_image = sample["observation.image"].clone()
    _write_manifest(tmp_path / "manifest.jsonl", [])
    dataset = WM4VLAImageReplacementDataset(
        _SingleSampleDataset(sample),
        wm_image_root=tmp_path,
        manifest_path="manifest.jsonl",
        fallback_to_real_for_missing=True,
    )

    output = dataset[0]

    assert torch.equal(output["observation.image"], original_image)


def test_manifest_missing_record_raises_when_fallback_disabled(tmp_path):
    sample = _sample(frame_index=20)
    _write_manifest(tmp_path / "manifest.jsonl", [])
    dataset = WM4VLAImageReplacementDataset(
        _SingleSampleDataset(sample),
        wm_image_root=tmp_path,
        manifest_path="manifest.jsonl",
        fallback_to_real_for_missing=False,
    )

    with pytest.raises(FileNotFoundError, match="manifest record not found"):
        dataset[0]


def test_manifest_glob_loads_sharded_records(tmp_path):
    sample = _sample(frame_index=20)
    wm_hwc = _write_wm_image(tmp_path / "episode_000001" / "frame_000020_delay_11.png")
    _write_manifest(
        tmp_path / "manifest.shard_00000.jsonl",
        [
            (
                '{"episode_index": 1, "frame_index": 10, "delay": 5, '
                '"path": "episode_000001/frame_000010_delay_05.png"}'
            )
        ],
    )
    _write_manifest(
        tmp_path / "manifest.shard_00001.jsonl",
        [
            (
                '{"episode_index": 1, "frame_index": 20, "delay": 11, '
                '"path": "episode_000001/frame_000020_delay_11.png"}'
            )
        ],
    )

    dataset = WM4VLAImageReplacementDataset(
        _SingleSampleDataset(sample),
        wm_image_root=tmp_path,
        manifest_path="manifest.shard_*.jsonl",
    )

    output = dataset[0]

    expected_chw = torch.from_numpy(np.transpose(wm_hwc, (2, 0, 1)).copy())
    assert torch.equal(output["observation.image"], expected_chw)


def test_canonical_manifest_replaces_image_with_matching_lineage(tmp_path):
    sample = _sample(frame_index=20)
    image_path = tmp_path / "episode_000001" / "frame_000020_delay_07.png"
    # The distilled WM runs internally at 256 but restores MetaWorld's source
    # resolution before saving the policy observation.
    wm_hwc = _write_wm_image(image_path, image_size=480)
    _write_canonical_manifest(
        tmp_path / "manifest.jsonl",
        [
            {
                "episode_index": 1,
                "frame_index": 20,
                "source_frame_index": 13,
                "delay": 7,
                "path": str(image_path.relative_to(tmp_path)),
            }
        ],
    )

    dataset = WM4VLAImageReplacementDataset(
        _SingleSampleDataset(sample),
        wm_image_root=tmp_path,
        manifest_path="manifest.jsonl",
        canonical_mode=True,
        history_frames=8,
        expected_provenance=_CANONICAL_PROVENANCE,
        validate_images_on_init=True,
    )

    expected_chw = torch.from_numpy(np.transpose(wm_hwc, (2, 0, 1)).copy())
    assert torch.equal(dataset[0]["observation.image"], expected_chw)


def test_canonical_manifest_allows_only_insufficient_history_real_frame(tmp_path):
    _write_canonical_manifest(tmp_path / "manifest.jsonl", [])
    early_sample = _sample(frame_index=7)
    late_sample = _sample(frame_index=8)

    early_dataset = WM4VLAImageReplacementDataset(
        _SingleSampleDataset(early_sample),
        wm_image_root=tmp_path,
        manifest_path="manifest.jsonl",
        canonical_mode=True,
        history_frames=8,
        expected_provenance=_CANONICAL_PROVENANCE,
    )
    late_dataset = WM4VLAImageReplacementDataset(
        _SingleSampleDataset(late_sample),
        wm_image_root=tmp_path,
        manifest_path="manifest.jsonl",
        canonical_mode=True,
        history_frames=8,
        expected_provenance=_CANONICAL_PROVENANCE,
    )

    assert early_dataset[0] is early_sample
    with pytest.raises(FileNotFoundError, match="manifest record not found"):
        late_dataset[0]


def test_canonical_manifest_missing_footer_fails_closed(tmp_path):
    _write_canonical_manifest(
        tmp_path / "manifest.jsonl",
        [],
        include_footer=False,
    )

    with pytest.raises(ValueError, match="missing footer"):
        WM4VLAImageReplacementDataset(
            _SingleSampleDataset(_sample()),
            wm_image_root=tmp_path,
            manifest_path="manifest.jsonl",
            canonical_mode=True,
            expected_provenance=_CANONICAL_PROVENANCE,
        )


def test_canonical_manifest_missing_shard_fails_closed(tmp_path):
    _write_canonical_manifest(
        tmp_path / "manifest.shard_00000.jsonl",
        [],
        shard_index=0,
        num_shards=2,
    )

    with pytest.raises(ValueError, match="shard set is incomplete"):
        WM4VLAImageReplacementDataset(
            _SingleSampleDataset(_sample()),
            wm_image_root=tmp_path,
            manifest_path="manifest.shard_00000.jsonl",
            canonical_mode=True,
            expected_provenance=_CANONICAL_PROVENANCE,
        )


def test_canonical_manifest_missing_image_fails_during_preflight(tmp_path):
    _write_canonical_manifest(
        tmp_path / "manifest.jsonl",
        [
            {
                "episode_index": 1,
                "frame_index": 20,
                "source_frame_index": 13,
                "delay": 7,
                "path": "missing.png",
            }
        ],
    )

    with pytest.raises(FileNotFoundError, match="Canonical WM4VLA image is missing"):
        WM4VLAImageReplacementDataset(
            _SingleSampleDataset(_sample()),
            wm_image_root=tmp_path,
            manifest_path="manifest.jsonl",
            canonical_mode=True,
            expected_provenance=_CANONICAL_PROVENANCE,
        )


def test_canonical_manifest_corrupt_image_fails_during_preflight(tmp_path):
    image_path = tmp_path / "corrupt.png"
    image_path.write_bytes(b"not a png")
    _write_canonical_manifest(
        tmp_path / "manifest.jsonl",
        [
            {
                "episode_index": 1,
                "frame_index": 20,
                "source_frame_index": 13,
                "delay": 7,
                "path": "corrupt.png",
            }
        ],
    )

    with pytest.raises(ValueError, match="Invalid WM4VLA image"):
        WM4VLAImageReplacementDataset(
            _SingleSampleDataset(_sample()),
            wm_image_root=tmp_path,
            manifest_path="manifest.jsonl",
            canonical_mode=True,
            expected_provenance=_CANONICAL_PROVENANCE,
            validate_images_on_init=True,
        )


def test_canonical_manifest_wrong_resolution_fails_during_preflight(tmp_path):
    image_path = tmp_path / "wrong_size.png"
    _write_wm_image(image_path)
    _write_canonical_manifest(
        tmp_path / "manifest.jsonl",
        [
            {
                "episode_index": 1,
                "frame_index": 20,
                "source_frame_index": 13,
                "delay": 7,
                "path": "wrong_size.png",
                "image_width": 256,
                "image_height": 256,
            }
        ],
    )

    with pytest.raises(ValueError, match="format/size mismatch"):
        WM4VLAImageReplacementDataset(
            _SingleSampleDataset(_sample()),
            wm_image_root=tmp_path,
            manifest_path="manifest.jsonl",
            canonical_mode=True,
            expected_provenance=_CANONICAL_PROVENANCE,
            validate_images_on_init=True,
        )


def test_canonical_manifest_image_hash_mismatch_fails_during_preflight(tmp_path):
    image_path = tmp_path / "valid.png"
    _write_wm_image(image_path, image_size=256)
    _write_canonical_manifest(
        tmp_path / "manifest.jsonl",
        [
            {
                "episode_index": 1,
                "frame_index": 20,
                "source_frame_index": 13,
                "delay": 7,
                "path": "valid.png",
                "image_sha256": "f" * 64,
            }
        ],
    )

    with pytest.raises(ValueError, match="image hash mismatch"):
        WM4VLAImageReplacementDataset(
            _SingleSampleDataset(_sample()),
            wm_image_root=tmp_path,
            manifest_path="manifest.jsonl",
            canonical_mode=True,
            expected_provenance=_CANONICAL_PROVENANCE,
            validate_images_on_init=True,
        )


def test_canonical_manifest_record_outside_delay_range_fails_closed(tmp_path):
    _write_canonical_manifest(
        tmp_path / "manifest.jsonl",
        [
            {
                "episode_index": 1,
                "frame_index": 20,
                "source_frame_index": 11,
                "delay": 9,
                "path": "unused.png",
            }
        ],
    )

    with pytest.raises(ValueError, match="outside its declared range"):
        WM4VLAImageReplacementDataset(
            _SingleSampleDataset(_sample()),
            wm_image_root=tmp_path,
            manifest_path="manifest.jsonl",
            canonical_mode=True,
            expected_provenance=_CANONICAL_PROVENANCE,
        )


def test_canonical_manifest_provenance_mismatch_fails_closed(tmp_path):
    _write_canonical_manifest(tmp_path / "manifest.jsonl", [])
    expected = dict(_CANONICAL_PROVENANCE)
    expected["dmd2_checkpoint_sha256"] = "4" * 64

    with pytest.raises(ValueError, match="provenance mismatch"):
        WM4VLAImageReplacementDataset(
            _SingleSampleDataset(_sample()),
            wm_image_root=tmp_path,
            manifest_path="manifest.jsonl",
            canonical_mode=True,
            expected_provenance=expected,
        )


def test_canonical_dreamdojo_cr1_provenance_is_symmetric_and_hashed():
    provenance = {
        **_CANONICAL_PROVENANCE,
        "dreamdojo_cr1_embedding_sha256": "5" * 64,
    }

    with pytest.raises(ValueError, match="presence mismatch"):
        _validate_canonical_provenance(provenance, _CANONICAL_PROVENANCE)

    expected = {
        **_CANONICAL_PROVENANCE,
        "dreamdojo_cr1_embedding_sha256": "6" * 64,
    }
    with pytest.raises(ValueError, match="provenance mismatch"):
        _validate_canonical_provenance(provenance, expected)

    _validate_canonical_provenance(provenance, provenance)


def test_canonical_manifest_forbids_general_real_image_fallback(tmp_path):
    _write_canonical_manifest(tmp_path / "manifest.jsonl", [])

    with pytest.raises(ValueError, match="forbids fallback"):
        WM4VLAImageReplacementDataset(
            _SingleSampleDataset(_sample()),
            wm_image_root=tmp_path,
            manifest_path="manifest.jsonl",
            canonical_mode=True,
            fallback_to_real_for_missing=True,
            expected_provenance=_CANONICAL_PROVENANCE,
        )
