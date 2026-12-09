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
from pathlib import Path
from types import SimpleNamespace

import wm4vla_rlinf.scripts.generate_metaworld_offline_wm_images as generator
from wm4vla_rlinf.scripts.generate_metaworld_offline_wm_images import (
    _load_lerobot_dataset,
    _manifest_path,
    _stable_delay,
    _stable_frame_seed,
)


def test_stable_delay_is_deterministic_and_in_range():
    first = _stable_delay(
        seed=123,
        episode_index=7,
        frame_index=42,
        delay_min=5,
        delay_max=12,
    )
    second = _stable_delay(
        seed=123,
        episode_index=7,
        frame_index=42,
        delay_min=5,
        delay_max=12,
    )

    assert first == second
    assert 5 <= first <= 12


def test_stable_frame_seed_is_deterministic_and_sample_specific():
    first = _stable_frame_seed(seed=42, episode_index=7, frame_index=20)
    second = _stable_frame_seed(seed=42, episode_index=7, frame_index=20)
    different = _stable_frame_seed(seed=42, episode_index=7, frame_index=21)

    assert first == second
    assert first != different
    assert 0 <= first < 2**31 - 1


def test_manifest_path_adds_shard_suffix_for_parallel_generation(tmp_path):
    path = _manifest_path(
        output_root=tmp_path,
        manifest_name="manifest.jsonl",
        num_shards=8,
        shard_index=3,
    )

    assert path == tmp_path / "manifest.shard_00003.jsonl"


def test_manifest_path_respects_explicit_shard_template(tmp_path):
    path = _manifest_path(
        output_root=tmp_path,
        manifest_name="manifests/shard_{shard_index:02d}.jsonl",
        num_shards=8,
        shard_index=3,
    )

    assert path == tmp_path / "manifests" / "shard_03.jsonl"


def test_manifest_path_keeps_single_shard_name(tmp_path):
    path = _manifest_path(
        output_root=tmp_path,
        manifest_name="manifest.jsonl",
        num_shards=1,
        shard_index=0,
    )

    assert path == tmp_path / Path("manifest.jsonl")


def test_load_lerobot_dataset_uses_explicit_local_root(tmp_path, monkeypatch):
    import lerobot.common.datasets.lerobot_dataset as lerobot_dataset

    calls = []

    class FakeMetadata:
        def __init__(self, repo_id, root=None):
            calls.append(("metadata", repo_id, root))

    class FakeDataset:
        def __init__(self, repo_id, root=None):
            calls.append(("dataset", repo_id, root))

    monkeypatch.setattr(lerobot_dataset, "LeRobotDatasetMetadata", FakeMetadata)
    monkeypatch.setattr(lerobot_dataset, "LeRobotDataset", FakeDataset)

    metadata, dataset = _load_lerobot_dataset(
        "lerobot/metaworld_mt50",
        str(tmp_path),
    )

    assert isinstance(metadata, FakeMetadata)
    assert isinstance(dataset, FakeDataset)
    assert calls == [
        ("metadata", "lerobot/metaworld_mt50", tmp_path),
        ("dataset", "lerobot/metaworld_mt50", tmp_path),
    ]


def test_canonical_provenance_hashes_actual_loaded_dmd2_checkpoint(
    tmp_path, monkeypatch
):
    commit = "c" * 40
    outputs = iter((commit, ""))
    monkeypatch.setattr(
        generator.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=next(outputs)),
    )

    def artifact(name, content):
        path = tmp_path / name
        path.write_bytes(content)
        return path, hashlib.sha256(content).hexdigest()

    dataset_path, dataset_sha = artifact("dataset.snapshot", b"dataset")
    lightvae_path, lightvae_sha = artifact("lightvae.pt", b"lightvae")
    teacher_path, teacher_sha = artifact("teacher.pt", b"teacher")
    dmd2_path, dmd2_sha = artifact("dmd2.pt", b"actual-loaded-checkpoint")
    args = SimpleNamespace(
        domain="metaworld",
        code_git_commit=commit,
        dataset_revision="d" * 40,
        dataset_path=str(dataset_path),
        dataset_sha256=dataset_sha,
        repo_id="lerobot/metaworld_mt50",
        lightvae_artifact_path=None,
        lightvae_pth=str(lightvae_path),
        lightvae_sha256=lightvae_sha,
        teacher_artifact_path=str(teacher_path),
        teacher_sha256=teacher_sha,
        wm_checkpoint_path=str(dmd2_path),
        dmd2_sha256=dmd2_sha,
        dreamdojo_cr1_path=None,
        dreamdojo_cr1_sha256=None,
    )

    provenance = generator._canonical_provenance(args)

    assert provenance["dmd2_checkpoint_sha256"] == dmd2_sha


def test_canonical_provenance_records_dreamdojo_cr1(tmp_path, monkeypatch):
    commit = "c" * 40
    outputs = iter((commit, ""))
    monkeypatch.setattr(
        generator.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=next(outputs)),
    )

    def artifact(name, content):
        path = tmp_path / name
        path.write_bytes(content)
        return path, hashlib.sha256(content).hexdigest()

    dataset_path, dataset_sha = artifact("dataset.snapshot", b"dataset")
    lightvae_path, lightvae_sha = artifact("lightvae.pt", b"lightvae")
    teacher_path, teacher_sha = artifact("teacher.pt", b"teacher")
    dmd2_path, dmd2_sha = artifact("dmd2.pt", b"dmd2")
    cr1_path, cr1_sha = artifact("cr1.pt", b"cr1")
    args = SimpleNamespace(
        domain="metaworld",
        code_git_commit=commit,
        dataset_revision="d" * 40,
        dataset_path=str(dataset_path),
        dataset_sha256=dataset_sha,
        repo_id="lerobot/metaworld_mt50",
        lightvae_artifact_path=None,
        lightvae_pth=str(lightvae_path),
        lightvae_sha256=lightvae_sha,
        teacher_artifact_path=str(teacher_path),
        teacher_sha256=teacher_sha,
        wm_checkpoint_path=str(dmd2_path),
        dmd2_sha256=dmd2_sha,
        dreamdojo_cr1_path=str(cr1_path),
        dreamdojo_cr1_sha256=cr1_sha,
    )

    provenance = generator._canonical_provenance(args)

    assert provenance["dreamdojo_cr1_embedding_sha256"] == cr1_sha
