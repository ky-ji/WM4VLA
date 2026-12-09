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

"""Regression checks for the real-observation continuation launcher."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = REPO_ROOT / "wm4vla_rlinf/scripts/train_metaworld_pi05_real_image_control.sh"


@pytest.fixture
def launcher_env(tmp_path: Path) -> dict[str, str]:
    """Create only the local path sentinels needed for a dry run."""
    cache = tmp_path / "cache"
    info = cache / "lerobot/metaworld_mt50/meta/info.json"
    info.parent.mkdir(parents=True)
    info.write_text("{}")
    model = tmp_path / "model"
    stats = model / "lerobot/metaworld_mt50/norm_stats.json"
    stats.parent.mkdir(parents=True)
    stats.write_text("{}")
    weights = tmp_path / "own_30k/full_weights.pt"
    weights.parent.mkdir()
    weights.touch()
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").symlink_to("/usr/bin/python3")
    env = os.environ.copy()
    for key in (
        "RESUME_DIR",
        "TOTAL_STEPS",
        "GLOBAL_BATCH_SIZE",
        "MICRO_BATCH_SIZE",
        "SAVE_INTERVAL",
        "GPU_RANKS",
    ):
        env.pop(key, None)
    env.update(
        DRY_RUN="1",
        TRAIN_DATA_PATHS=str(cache),
        INITIAL_CHECKPOINT=str(weights),
        NORM_STATS_DIR=str(model),
        MODEL_PATH=str(tmp_path / "output/initial_model"),
        VENV_PATH=str(venv),
        SAVE_ROOT=str(tmp_path / "output"),
    )
    return env


def test_real_image_control_preserves_training_budget(
    launcher_env: dict[str, str],
) -> None:
    """The control disables image replacement while preserving the 30k budget."""
    result = subprocess.run(
        ["bash", str(LAUNCHER)],
        env=launcher_env,
        text=True,
        capture_output=True,
        check=True,
    )
    command = shlex.split(result.stdout.split("command:\n", 1)[1].strip())
    assert command[:5] == [
        "bash",
        "-o",
        "pipefail",
        "examples/sft/run_vla_sft.sh",
        "metaworld_sft_wm4vla_pi05",
    ]
    for override in (
        "actor.model.wm4vla_train.enabled=false",
        "actor.global_batch_size=32",
        "actor.micro_batch_size=8",
        "runner.max_epochs=30000",
        "runner.max_steps=30000",
        "actor.optim.total_training_steps=30000",
        "runner.logger.logger_backends=[tensorboard]",
        "cluster.component_placement={actor\\,env\\,rollout:6-7}",
    ):
        assert override in command
    assert not any("resume_dir=" in argument for argument in command)
    assert not any("RLinf-Pi05-MetaWorld-SFT" in argument for argument in command)
    assert f"actor.model.model_path={launcher_env['MODEL_PATH']}" in command
    assert not Path(launcher_env["SAVE_ROOT"]).exists()


def test_missing_official_dataset_fails_before_launch(
    launcher_env: dict[str, str],
) -> None:
    """An invalid cache root must fail instead of fetching a different dataset."""
    launcher_env["TRAIN_DATA_PATHS"] += "/missing"
    result = subprocess.run(
        ["bash", str(LAUNCHER)],
        env=launcher_env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Official MetaWorld dataset not found" in result.stderr
    assert not Path(launcher_env["SAVE_ROOT"]).exists()


def test_missing_own_checkpoint_never_falls_back_to_public_weights(
    launcher_env: dict[str, str],
) -> None:
    """A missing own checkpoint must fail instead of selecting other weights."""
    launcher_env["INITIAL_CHECKPOINT"] += ".missing"
    result = subprocess.run(
        ["bash", str(LAUNCHER)],
        env=launcher_env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Own 30k SFT checkpoint missing" in result.stderr
    assert not Path(launcher_env["SAVE_ROOT"]).exists()
