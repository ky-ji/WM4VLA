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

"""Verify cancelled evaluation seeds cannot load a model."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "wm4vla_rlinf/scripts"
GUARD = SCRIPTS / "check_eval_seed_selection.sh"
WRAPPER = SCRIPTS / "run_openpi_metaworld_wm4vla_subprocess.sh"


def run_guard(directory, seed):
    return subprocess.run(
        ["bash", str(GUARD), str(directory), str(seed)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_no_policy_preserves_existing_evaluation(tmp_path):
    assert run_guard(tmp_path / "seed1/job", 1).returncode == 0


@pytest.mark.parametrize("content", ["0", "0\n"])
def test_selected_seed_is_allowed_without_requiring_final_newline(tmp_path, content):
    (tmp_path / ".allowed_eval_seeds").write_text(content)
    assert run_guard(tmp_path / "seed0/job", 0).returncode == 0


@pytest.mark.parametrize("seed", [1, 2])
def test_future_seeds_are_cancelled_by_run_root(tmp_path, seed):
    root = tmp_path / "run with spaces"
    root.mkdir()
    (root / ".allowed_eval_seeds").write_text("0\n")
    result = run_guard(root / f"seed{seed}/h6/stale", seed)
    assert result.returncode == 78
    assert f"Evaluation seed {seed} cancelled" in result.stderr


def test_nearest_run_policy_takes_precedence(tmp_path):
    (tmp_path / ".allowed_eval_seeds").write_text("0\n")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / ".allowed_eval_seeds").write_text("2\n")
    assert run_guard(nested / "seed2/job", 2).returncode == 0
    assert run_guard(nested / "seed0/job", 0).returncode == 78


def test_wrapper_cancels_before_model_checks_or_output_creation(tmp_path):
    (tmp_path / ".allowed_eval_seeds").write_text("0\n")
    directory = tmp_path / "seed1/h6/stale"
    env = os.environ.copy()
    env.update(
        LOG_DIR=str(directory),
        EVAL_SEED="1",
        WM_CHECKPOINT_PATH="/missing/model",
        OPENPI_CKPT="/missing/vla",
    )
    result = subprocess.run(
        ["bash", str(WRAPPER)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 78
    assert "cancelled" in result.stderr
    assert "does not exist" not in result.stderr
    assert not directory.exists()
