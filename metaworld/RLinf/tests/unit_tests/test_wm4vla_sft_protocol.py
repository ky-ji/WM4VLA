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
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from rlinf.models.embodiment.openpi.wm4vla_provenance import (
    _validate_manifest_index,
    sha256_artifact,
)
from rlinf.runners.sft_runner import SFTRunner
from rlinf.utils.utils import seed_everything


def _set_config_environment(monkeypatch, config_root: Path) -> None:
    monkeypatch.setenv("EMBODIED_PATH", str(config_root.parent))
    for key in (
        "WM4VLA_RUN_DIR",
        "WM4VLA_LEROBOT_HOME",
        "WM4VLA_DATASET_PATH",
        "WM4VLA_BASE_POLICY_PATH",
        "WM4VLA_OFFLINE_IMAGE_ROOT",
        "WM4VLA_OFFLINE_MANIFEST",
        "WM4VLA_OFFLINE_MANIFEST_INDEX",
    ):
        monkeypatch.setenv(key, "/tmp/wm4vla-contract-test")
    for key in (
        "WM4VLA_OFFLINE_MANIFEST_INDEX_SHA256",
        "WM4VLA_DATASET_SHA256",
        "WM4VLA_BASE_POLICY_SHA256",
        "WM4VLA_LIGHTVAE_SHA256",
        "WM4VLA_TEACHER_SHA256",
        "WM4VLA_DMD2_SHA256",
    ):
        monkeypatch.setenv(key, "a" * 64)
    monkeypatch.setenv("WM4VLA_DATASET_REVISION", "b" * 40)
    monkeypatch.setenv("WM4VLA_CODE_GIT_COMMIT", "c" * 40)
    monkeypatch.setenv("WM4VLA_HISTORY_FRAMES", "8")


def test_engineering_probe_config_inherits_paper_science_but_not_horizon(
    monkeypatch,
):
    config_root = Path(__file__).resolve().parents[2] / "examples/sft/config"
    _set_config_environment(monkeypatch, config_root)
    with initialize_config_dir(version_base="1.1", config_dir=str(config_root)):
        paper = compose(config_name="metaworld_sft_wm4vla_pi05")
        probe = compose(config_name="metaworld_sft_wm4vla_pi05_engineering_probe")

    assert paper.runner.optimizer_steps == 30_000
    assert paper.runner.checkpoint_policy.experiment_status == "paper"
    assert probe.runner.optimizer_steps == 100
    assert probe.runner.probe_stop_after_updates == 20
    assert probe.runner.checkpoint_policy.paper_registry_eligible is False
    assert probe.actor.optim.total_training_steps == 100
    for key in (
        "lr",
        "value_lr",
        "adam_beta1",
        "adam_beta2",
        "adam_eps",
        "weight_decay",
        "clip_grad",
        "lr_warmup_steps",
        "lr_scheduler",
        "num_cycles",
        "min_lr",
    ):
        assert probe.actor.optim[key] == paper.actor.optim[key]
    assert probe.actor.model.precision == paper.actor.model.precision
    assert probe.actor.fsdp_config == paper.actor.fsdp_config
    assert (
        probe.actor.model.wm4vla_train.precision_contract
        == paper.actor.model.wm4vla_train.precision_contract
    )
    assert (
        probe.actor.model.wm4vla_train.numerics_contract
        == paper.actor.model.wm4vla_train.numerics_contract
    )


def test_dreamdojo_sft_config_seals_delay_history_and_cr1(monkeypatch):
    config_root = Path(__file__).resolve().parents[2] / "examples/sft/config"
    _set_config_environment(monkeypatch, config_root)
    monkeypatch.setenv("WM4VLA_DELAY_MIN", "1")
    monkeypatch.setenv("WM4VLA_DELAY_MAX", "6")
    monkeypatch.setenv("WM4VLA_HISTORY_FRAMES", "6")
    monkeypatch.setenv("WM4VLA_DREAMDOJO_CR1_SHA256", "d" * 64)

    with initialize_config_dir(version_base="1.1", config_dir=str(config_root)):
        config = compose(config_name="metaworld_sft_wm4vla_pi05")

    wm_config = config.actor.model.wm4vla_train
    assert wm_config.history_frames == 6
    assert wm_config.expected_generation.delay_min == 1
    assert wm_config.expected_generation.delay_max == 6
    assert wm_config.expected_generation.history_frames == 6
    assert (
        wm_config.expected_provenance.dreamdojo_cr1_embedding_sha256
        == "d" * 64
    )


def test_sft_runner_uses_explicit_optimizer_steps():
    runner = SFTRunner.__new__(SFTRunner)
    runner.cfg = OmegaConf.create(
        {
            "runner": {
                "optimizer_steps": 30_000,
            }
        }
    )

    runner.set_max_steps()

    assert runner.max_steps == 30_000
    assert runner.num_steps_per_epoch == 1


def test_sft_runner_rejects_conflicting_legacy_step_limit():
    runner = SFTRunner.__new__(SFTRunner)
    runner.cfg = OmegaConf.create(
        {
            "runner": {
                "optimizer_steps": 30_000,
                "max_steps": 20_000,
            }
        }
    )

    with pytest.raises(ValueError, match="conflicts"):
        runner.set_max_steps()


def test_seed_everything_covers_python_numpy_and_torch():
    seed_everything(1234)
    first = (
        random.random(),
        float(np.random.random()),
        torch.rand(4),
    )
    seed_everything(1234)
    second = (
        random.random(),
        float(np.random.random()),
        torch.rand(4),
    )

    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])


def test_artifact_hash_is_content_based_and_detects_changes(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint-v1")

    assert sha256_artifact(checkpoint) == hashlib.sha256(b"checkpoint-v1").hexdigest()

    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "weights.bin").write_bytes(b"weights-v1")
    first = sha256_artifact(tree)
    (tree / "weights.bin").write_bytes(b"weights-v2")
    assert sha256_artifact(tree) != first


def test_offline_manifest_index_binds_exact_consumed_shards(tmp_path):
    shard_paths = []
    shards = []
    for shard_index in range(2):
        path = tmp_path / f"manifest.shard_{shard_index:05d}.jsonl"
        path.write_text(f"shard-{shard_index}\n", encoding="utf-8")
        shard_paths.append(path)
        shards.append(
            {
                "shard_index": shard_index,
                "manifest": path.name,
                "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "record_count": 1,
            }
        )
    index = tmp_path / "manifest.index.json"
    index.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "contract": "wm4vla-offline-manifest-index-v1",
                "num_shards": 2,
                "shards": shards,
            }
        ),
        encoding="utf-8",
    )
    index_sha = hashlib.sha256(index.read_bytes()).hexdigest()

    _validate_manifest_index(tmp_path, shard_paths, index, index_sha)
    shard_paths[0].write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        _validate_manifest_index(tmp_path, shard_paths, index, index_sha)
