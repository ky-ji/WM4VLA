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

import json
import logging
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

from toolkits.eval_scripts_gr00t.metaworld_eval import (
    TASK_DESCRIPTIONS,
    TASK_NAME_TO_ID,
    EvaluationConfig,
    _write_video,
    build_policy_observation,
    combine_action_chunk,
    evaluate_policy,
    validate_checkpoint_contract,
)


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _make_checkpoint_contract(root: Path, action_horizon: int = 16) -> None:
    modality_configs = {
        "new_embodiment": {
            "video": {"modality_keys": ["front"]},
            "state": {"modality_keys": ["eef_position", "gripper"]},
            "action": {
                "modality_keys": ["eef_delta", "gripper"],
                "delta_indices": list(range(action_horizon)),
            },
            "language": {"modality_keys": ["annotation.human.action.task_description"]},
        }
    }
    _write_json(
        root / "processor_config.json",
        {"processor_kwargs": {"modality_configs": modality_configs}},
    )
    _write_json(root / "statistics.json", {"new_embodiment": {}})
    _write_json(root / "config.json", {})


def test_validate_checkpoint_contract_returns_action_horizon(tmp_path):
    _make_checkpoint_contract(tmp_path, action_horizon=8)

    assert validate_checkpoint_contract(tmp_path) == 8


def test_build_policy_observation_and_combine_action_chunk():
    image = np.zeros((32, 48, 3), dtype=np.uint8)
    state = np.array([0.1, 0.2, 0.3, 0.4, 99], dtype=np.float32)

    observation = build_policy_observation(image, state, "Reach a goal position")

    assert observation["video"]["front"].shape == (1, 1, 32, 48, 3)
    assert observation["video"]["front"].dtype == np.uint8
    assert observation["state"]["eef_position"].shape == (1, 1, 3)
    assert observation["state"]["gripper"].shape == (1, 1, 1)
    assert observation["language"] == {
        "annotation.human.action.task_description": [["Reach a goal position"]]
    }

    actions = combine_action_chunk(
        {
            "eef_delta": np.ones((1, 4, 3), dtype=np.float32),
            "gripper": -np.ones((1, 4, 1), dtype=np.float32),
        }
    )
    assert actions.shape == (4, 4)
    np.testing.assert_array_equal(actions[:, :3], 1)
    np.testing.assert_array_equal(actions[:, 3], -1)


def test_write_video_uses_explicit_pyav_codec(tmp_path, monkeypatch):
    calls = []
    fake_imageio = types.ModuleType("imageio")
    fake_imageio_v2 = types.ModuleType("imageio.v2")
    fake_imageio_v2.mimwrite = lambda *args, **kwargs: calls.append((args, kwargs))
    fake_imageio.v2 = fake_imageio_v2
    monkeypatch.setitem(sys.modules, "imageio", fake_imageio)
    monkeypatch.setitem(sys.modules, "imageio.v2", fake_imageio_v2)

    _write_video(
        [np.zeros((24, 32, 3), dtype=np.uint8)],
        tmp_path / "video.mp4",
        temporal_subsample=1,
        source_fps=25,
    )

    assert calls[0][1]["codec"] == "libx264"
    assert calls[0][1]["out_pixel_format"] == "yuv420p"


class _FakeActionSpace:
    low = np.full(4, -1, dtype=np.float32)
    high = np.full(4, 1, dtype=np.float32)


class _FakeMetaWorldEnv:
    def __init__(self):
        self.action_space = _FakeActionSpace()
        self.actions = []
        self.reset_seeds = []
        self.steps = 0
        self.closed = False

    def reset(self, *, seed):
        self.reset_seeds.append(seed)
        self.steps = 0
        return np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32), {}

    def render(self):
        return np.full((24, 32, 3), self.steps, dtype=np.uint8)

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        self.steps += 1
        observation = np.array([self.steps + 0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        return observation, 0.0, False, False, {"success": self.steps >= 2}

    def close(self):
        self.closed = True


class _FakeGr00tPolicy:
    def __init__(self):
        self.observations = []
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1

    def get_action(self, observation):
        self.observations.append(observation)
        return {
            "eef_delta": np.full((1, 4, 3), 2, dtype=np.float32),
            "gripper": np.full((1, 4, 1), -2, dtype=np.float32),
        }, {}


class _RecordingWorldModel:
    def __init__(self):
        self.calls = []

    def predict_for_eval(
        self,
        image,
        action,
        inference_delay,
        task_description="",
        seed=0,
    ):
        self.calls.append(
            {
                "image": np.asarray(image).copy(),
                "action": np.asarray(action).copy(),
                "inference_delay": inference_delay,
                "task_description": task_description,
                "seed": seed,
            }
        )
        return np.full_like(image, 77)


def test_evaluate_policy_runs_success_rollout_and_writes_results(tmp_path):
    env = _FakeMetaWorldEnv()
    policy = _FakeGr00tPolicy()
    config = EvaluationConfig(
        model_path=tmp_path / "checkpoint",
        output_dir=tmp_path / "results",
        tasks=("reach-v3",),
        num_trials_per_task=1,
        max_steps=4,
        action_chunk=2,
        settle_steps=0,
        seed=7,
        num_save_videos=0,
    )
    logger = logging.getLogger("test_gr00t_n16_metaworld_eval")

    summary = evaluate_policy(
        config,
        policy,
        logger,
        env_factory=lambda _env_name, _camera_id: env,
    )

    assert summary["overall"] == {
        "successes": 1,
        "episodes": 1,
        "micro_success_rate": 1.0,
        "macro_success_rate": 1.0,
    }
    task_result = summary["task_results"]["reach-v3"]
    assert task_result["successes"] == 1
    assert task_result["trials"][0]["steps"] == 2
    assert policy.reset_count == 1
    assert len(policy.observations) == 1
    assert env.reset_seeds == [7 + TASK_NAME_TO_ID["reach-v3"] * 1000]
    assert env.closed
    assert len(env.actions) == 2
    np.testing.assert_array_equal(env.actions, [[1, 1, 1, -1]] * 2)

    persisted = json.loads((config.output_dir / "results.json").read_text())
    assert persisted["overall"]["micro_success_rate"] == 1.0
    assert persisted["protocol"]["wm4vla_policy_state_source"] == "current_state"
    assert (
        persisted["task_results"]["reach-v3"]["description"]
        == (TASK_DESCRIPTIONS["reach-v3"])
    )


def test_evaluate_policy_keeps_results_when_video_write_fails(
    tmp_path, monkeypatch, caplog
):
    env = _FakeMetaWorldEnv()
    config = EvaluationConfig(
        model_path=tmp_path / "checkpoint",
        output_dir=tmp_path / "results",
        tasks=("reach-v3",),
        num_trials_per_task=1,
        max_steps=2,
        action_chunk=2,
        settle_steps=0,
        num_save_videos=1,
    )

    def fail_video_write(*_args, **_kwargs):
        raise TypeError("test codec failure")

    monkeypatch.setattr(
        "toolkits.eval_scripts_gr00t.metaworld_eval._write_video",
        fail_video_write,
    )
    with caplog.at_level(logging.WARNING):
        summary = evaluate_policy(
            config,
            _FakeGr00tPolicy(),
            logging.getLogger("test_gr00t_n16_video_failure"),
            env_factory=lambda _env_name, _camera_id: env,
        )

    assert summary["overall"]["successes"] == 1
    assert (config.output_dir / "results.json").is_file()
    assert "Could not write video" in caplog.text


def test_evaluate_policy_replaces_delayed_image_with_world_model(tmp_path):
    env = _FakeMetaWorldEnv()
    policy = _FakeGr00tPolicy()
    world_model = _RecordingWorldModel()
    config = EvaluationConfig(
        model_path=tmp_path / "checkpoint",
        output_dir=tmp_path / "results",
        tasks=("reach-v3",),
        num_trials_per_task=1,
        max_steps=3,
        action_chunk=1,
        settle_steps=0,
        stop_on_success=False,
        num_save_videos=0,
        wm4vla_delay_steps=2,
        wm4vla_seed=13,
    )

    evaluate_policy(
        config,
        policy,
        logging.getLogger("test_gr00t_n16_metaworld_wm4vla_eval"),
        env_factory=lambda _env_name, _camera_id: env,
        world_model=world_model,
    )

    assert len(policy.observations) == 3
    assert policy.observations[0]["video"]["front"][0, 0, 0, 0, 0] == 0
    assert policy.observations[1]["video"]["front"][0, 0, 0, 0, 0] == 1
    assert policy.observations[2]["video"]["front"][0, 0, 0, 0, 0] == 77
    np.testing.assert_allclose(
        policy.observations[0]["state"]["eef_position"][0, 0],
        [0.0, 0.0, 0.0],
    )
    np.testing.assert_allclose(
        policy.observations[1]["state"]["eef_position"][0, 0],
        [0.0, 0.0, 0.0],
    )
    np.testing.assert_array_equal(
        policy.observations[2]["state"]["eef_position"][0, 0],
        [1, 1, 1],
    )
    assert policy.observations[2]["state"]["gripper"][0, 0, 0] == -1
    assert len(world_model.calls) == 1
    call = world_model.calls[0]
    assert call["image"][0, 0, 0] == 0
    assert call["action"].shape == (2, 4)
    np.testing.assert_array_equal(call["action"], [[1, 1, 1, -1]] * 2)
    assert call["inference_delay"] == 2
    assert call["task_description"] == TASK_DESCRIPTIONS["reach-v3"]
    assert call["seed"] == 13
    persisted = json.loads((config.output_dir / "results.json").read_text())
    assert (
        persisted["protocol"]["wm4vla_policy_state_source"]
        == "source_action_a_t_minus_d"
    )


def test_evaluate_policy_uses_delayed_action_with_current_real_image(tmp_path):
    env = _FakeMetaWorldEnv()
    policy = _FakeGr00tPolicy()
    config = EvaluationConfig(
        model_path=tmp_path / "checkpoint",
        output_dir=tmp_path / "results",
        tasks=("reach-v3",),
        num_trials_per_task=1,
        max_steps=3,
        action_chunk=1,
        settle_steps=0,
        stop_on_success=False,
        num_save_videos=0,
        wm4vla_delay_steps=0,
        policy_state_action_delay_steps=2,
    )

    evaluate_policy(
        config,
        policy,
        logging.getLogger("test_gr00t_n16_sft_action_state_eval"),
        env_factory=lambda _env_name, _camera_id: env,
    )

    assert len(policy.observations) == 3
    assert [
        observation["video"]["front"][0, 0, 0, 0, 0]
        for observation in policy.observations
    ] == [0, 1, 2]
    np.testing.assert_array_equal(
        policy.observations[0]["state"]["eef_position"][0, 0],
        [0, 0, 0],
    )
    np.testing.assert_array_equal(
        policy.observations[1]["state"]["eef_position"][0, 0],
        [0, 0, 0],
    )
    np.testing.assert_array_equal(
        policy.observations[2]["state"]["eef_position"][0, 0],
        [1, 1, 1],
    )
    assert policy.observations[2]["state"]["gripper"][0, 0, 0] == -1

    persisted = json.loads((config.output_dir / "results.json").read_text())
    assert persisted["protocol"]["wm4vla_delay_steps"] == 0
    assert persisted["protocol"]["policy_state_action_delay_steps"] == 2
    assert persisted["protocol"]["policy_state_source"] == (
        "source_action_a_t_minus_d"
    )


def test_zero_argument_eval_launcher_builds_command_in_dry_run(tmp_path):
    venv_path = tmp_path / "venv"
    activate = venv_path / "bin" / "activate"
    activate.parent.mkdir(parents=True)
    activate.write_text("")

    fake_python = tmp_path / "python"
    fake_python.write_text("#!/usr/bin/env bash\nexit 0\n")
    fake_python.chmod(0o755)

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "examples/sft/eval_gr00t_n16_metaworld.sh"
    env = os.environ.copy()
    env.update(
        {
            "DRY_RUN": "1",
            "VENV_PATH": str(venv_path),
            "MODEL_PATH": str(checkpoint),
            "OUTPUT_DIR": str(tmp_path / "output"),
            "PYTHON_BIN": str(fake_python),
            "NUM_TRIALS_PER_TASK": "2",
            "ACTION_CHUNK": "3",
        }
    )
    result = subprocess.run(
        ["bash", str(script), "--tasks", "reach-v3"],
        cwd=repo_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "metaworld_eval.py" in result.stdout
    assert "--num-trials-per-task 2" in result.stdout
    assert "--action-chunk 3" in result.stdout
    assert "--tasks reach-v3" in result.stdout


def test_sft_action_delay_eval_launcher_builds_command_in_dry_run(tmp_path):
    venv_path = tmp_path / "venv"
    activate = venv_path / "bin" / "activate"
    activate.parent.mkdir(parents=True)
    activate.write_text("")

    fake_python = tmp_path / "python"
    fake_python.write_text("#!/usr/bin/env bash\nexit 0\n")
    fake_python.chmod(0o755)

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    repo_root = Path(__file__).resolve().parents[2]
    script = (
        repo_root
        / "examples/sft/eval_gr00t_n16_metaworld_sft_action_delay.sh"
    )
    env = os.environ.copy()
    env.update(
        {
            "ACTION_DELAY": "4",
            "DRY_RUN": "1",
            "VENV_PATH": str(venv_path),
            "MODEL_PATH": str(checkpoint),
            "OUTPUT_DIR": str(tmp_path / "output"),
            "PYTHON_BIN": str(fake_python),
        }
    )
    result = subprocess.run(
        ["bash", str(script), "--tasks", "reach-v3"],
        cwd=repo_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "standard-SFT action-state ablation" in result.stdout
    assert "policy image:      current real image I[t]" in result.stdout
    assert "policy state slot: executed action a[t-4]" in result.stdout
    assert "--wm4vla-delay-steps 0" in result.stdout
    assert "--policy-state-action-delay-steps 4" in result.stdout
    assert "--tasks reach-v3" in result.stdout
