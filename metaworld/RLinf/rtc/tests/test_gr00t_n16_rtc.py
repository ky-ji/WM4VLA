"""Unit tests for GR00T N1.6 RTC sampling and temporal alignment."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

RTC_ROOT = pathlib.Path(__file__).resolve().parents[1]
RLINF_ROOT = RTC_ROOT.parent
sys.path.insert(0, str(RTC_ROOT / "src"))
sys.path.insert(0, str(RLINF_ROOT))

import rlinf_rtc.gr00t_n16_model as gr00t_rtc_model  # noqa: E402
import rlinf_rtc.gr00t_n16_training as gr00t_training  # noqa: E402
from rlinf_rtc.common import (  # noqa: E402
    compose_execution_chunk,
    get_prefix_weights,
    shift_chunk,
)
from rlinf_rtc.gr00t_n16_model import (  # noqa: E402
    sample_realtime_actions,
    sample_training_time_actions,
    validate_rtc_parameters,
)
from rlinf_rtc.gr00t_n16_policy import (  # noqa: E402
    GR00TN16RTCPolicy,
    GR00TN16TrainingTimeRTCPolicy,
)
from rlinf_rtc.gr00t_n16_training import (  # noqa: E402
    masked_postfix_mean,
    prepare_training_time_rtc_flow,
    sample_training_time_rtc_delays,
)


def test_linear_prefix_weights_use_effective_overlap() -> None:
    weights = get_prefix_weights(2, 6, 10, "linear")
    torch.testing.assert_close(
        weights,
        torch.tensor([1.0, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0, 0.0, 0.0]),
    )


def test_chunk_composition_and_shift_preserve_alignment() -> None:
    previous = np.arange(20, dtype=np.float32).reshape(10, 2)
    next_chunk = previous + 100
    execution = compose_execution_chunk(previous, next_chunk, 2, 5)
    np.testing.assert_array_equal(
        execution, np.concatenate([previous[:2], next_chunk[2:5]])
    )

    batched = next_chunk[None]
    shifted = shift_chunk(batched, 5, axis=1)
    np.testing.assert_array_equal(shifted[:, :5], batched[:, 5:])
    np.testing.assert_array_equal(shifted[:, 5:], np.zeros((1, 5, 2)))


def test_invalid_delay_and_horizon_are_rejected() -> None:
    with pytest.raises(ValueError, match="execute_horizon >= inference_delay"):
        validate_rtc_parameters(
            inference_delay=6,
            execute_horizon=5,
            effective_action_horizon=16,
            sampling_action_horizon=50,
            num_steps=4,
            max_guidance_weight=5,
        )
    with pytest.raises(ValueError, match="effective action horizon"):
        validate_rtc_parameters(
            inference_delay=4,
            execute_horizon=5,
            effective_action_horizon=51,
            sampling_action_horizon=50,
            num_steps=4,
            max_guidance_weight=5,
        )


def test_realtime_sampling_guides_only_effective_overlap(monkeypatch) -> None:
    class DummyHead:
        config = SimpleNamespace(action_horizon=4)
        action_dim = 1

    monkeypatch.setattr(
        gr00t_rtc_model,
        "_predict_velocity",
        lambda _head, **kwargs: kwargs["actions"] * 0,
    )
    features = torch.zeros(1, 1, 1)
    result = sample_realtime_actions(
        DummyHead(),
        backbone_features=features,
        state_features=features,
        embodiment_id=torch.zeros(1, dtype=torch.long),
        backbone_output=SimpleNamespace(),
        previous_action_chunk=np.zeros((1, 4, 1), dtype=np.float32),
        inference_delay=1,
        execute_horizon=2,
        effective_action_horizon=4,
        prefix_attention_schedule="ones",
        max_guidance_weight=0.5,
        num_steps=1,
        noise=torch.ones(1, 4, 1),
    )
    torch.testing.assert_close(
        result,
        torch.tensor([[[0.5], [0.5], [1.0], [1.0]]]),
    )


def test_training_time_flow_keeps_clean_prefix_and_masks_its_loss() -> None:
    actions = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    noise = torch.full_like(actions, 10.0)
    time = torch.tensor([0.25, 0.75])
    delays = torch.tensor([0, 2])

    trajectory, token_time, prefix_mask = prepare_training_time_rtc_flow(
        actions, noise, time, delays
    )

    torch.testing.assert_close(token_time[0], torch.full((3,), 0.25))
    torch.testing.assert_close(token_time[1], torch.tensor([1.0, 1.0, 0.75]))
    torch.testing.assert_close(trajectory[1, :2], actions[1, :2])
    torch.testing.assert_close(
        trajectory[1, 2], 0.25 * noise[1, 2] + 0.75 * actions[1, 2]
    )
    loss = torch.tensor([[[100.0], [1.0], [3.0]]])
    result = masked_postfix_mean(
        loss,
        torch.ones_like(loss),
        torch.tensor([[True, False, False]]),
    )
    torch.testing.assert_close(result, torch.tensor(2.0))


def test_training_time_delay_distribution_matches_kinetix(monkeypatch) -> None:
    captured = {}

    def fake_multinomial(probabilities, num_samples, replacement):
        captured["probabilities"] = probabilities
        captured["num_samples"] = num_samples
        captured["replacement"] = replacement
        return torch.zeros(num_samples, dtype=torch.long)

    monkeypatch.setattr(torch, "multinomial", fake_multinomial)
    sampled = sample_training_time_rtc_delays(3, 5, "exponential", device="cpu")

    torch.testing.assert_close(
        captured["probabilities"],
        torch.softmax(torch.tensor([4, 3, 2, 1, 0.0]), dim=0),
    )
    assert captured["num_samples"] == 3
    assert captured["replacement"] is True
    torch.testing.assert_close(sampled, torch.zeros(3, dtype=torch.long))


def test_scheduler_patch_accepts_transformers_keyword_arguments(monkeypatch) -> None:
    calls = []

    class DummyTrainer:
        def create_scheduler(self, num_training_steps, optimizer=None):
            calls.append((num_training_steps, optimizer))
            return "scheduler"

    trainer_module = ModuleType("gr00t.experiment.trainer")
    trainer_module.Gr00tTrainer = DummyTrainer
    monkeypatch.setitem(sys.modules, "gr00t.experiment.trainer", trainer_module)
    monkeypatch.setenv("GR00T_TRAINING_TOTAL_STEPS", "30000")

    gr00t_training.patch_gr00t_training_scheduler()
    scheduler = DummyTrainer().create_scheduler(
        num_training_steps=7500, optimizer="optimizer"
    )

    assert scheduler == "scheduler"
    assert calls == [(30000, "optimizer")]


def test_training_time_sampler_hard_conditions_prefix(monkeypatch) -> None:
    class DummyHead:
        config = SimpleNamespace(action_horizon=4)
        action_dim = 1

    calls = []

    def fake_velocity(_head, **kwargs):
        calls.append((kwargs["actions"].clone(), kwargs["forward_time"].clone()))
        return torch.zeros_like(kwargs["actions"])

    monkeypatch.setattr(gr00t_rtc_model, "_predict_velocity", fake_velocity)
    features = torch.zeros(1, 1, 1)
    previous = torch.tensor([[[5.0], [6.0], [0.0], [0.0]]])
    result = sample_training_time_actions(
        DummyHead(),
        backbone_features=features,
        state_features=features,
        embodiment_id=torch.zeros(1, dtype=torch.long),
        backbone_output=SimpleNamespace(),
        previous_action_chunk=previous,
        inference_delay=2,
        num_steps=2,
        noise=torch.ones(1, 4, 1),
    )

    torch.testing.assert_close(result, torch.tensor([[[5.0], [6.0], [1.0], [1.0]]]))
    torch.testing.assert_close(calls[0][0][:, :2], previous[:, :2])
    torch.testing.assert_close(calls[0][1], torch.tensor([[1.0, 1.0, 0.0, 0.0]]))
    torch.testing.assert_close(calls[1][1], torch.tensor([[1.0, 1.0, 0.5, 0.5]]))


def test_training_time_forward_returns_masked_scalar_loss(monkeypatch) -> None:
    class Project:
        def __init__(self, output_dim):
            self.output_dim = output_dim

        def __call__(self, inputs, _embodiment_id):
            if inputs.shape[-1] >= self.output_dim:
                return inputs[..., : self.output_dim]
            return torch.nn.functional.pad(
                inputs, (0, self.output_dim - inputs.shape[-1])
            )

    class PositionEncoding:
        def __call__(self, timesteps):
            return torch.stack((timesteps.float(), timesteps.float()), dim=-1)

    class ActionEncoder:
        W1 = Project(2)
        W2 = Project(2)
        W3 = Project(2)
        pos_encoding = PositionEncoding()

    class DummyHead:
        config = SimpleNamespace(add_pos_embed=False, use_alternate_vl_dit=False)
        action_encoder = ActionEncoder()
        state_encoder = Project(2)
        action_decoder = Project(2)
        state_dropout_prob = 0.0
        state_additive_noise_scale = 0.0
        num_timestep_buckets = 1000
        training = True

        @staticmethod
        def set_frozen_modules_to_eval_mode():
            return None

        @staticmethod
        def process_backbone_output(backbone_output):
            return backbone_output

        @staticmethod
        def sample_time(batch_size, device, dtype):
            return torch.full((batch_size,), 0.5, device=device, dtype=dtype)

        @staticmethod
        def model(**kwargs):
            return kwargs["hidden_states"], None

    monkeypatch.setenv("GR00T_TRAINING_TIME_RTC_MAX_DELAY", "2")
    monkeypatch.setenv("GR00T_TRAINING_TIME_RTC_DELAY_DISTRIBUTION", "uniform")
    monkeypatch.setattr(
        gr00t_training,
        "sample_training_time_rtc_delays",
        lambda *_args, **_kwargs: torch.tensor([1]),
    )
    backbone = SimpleNamespace(
        backbone_features=torch.zeros(1, 2, 2),
        backbone_attention_mask=torch.ones(1, 2),
    )
    action_input = SimpleNamespace(
        state=torch.zeros(1, 1, 2),
        action=torch.ones(1, 3, 2),
        action_mask=torch.ones(1, 3, 2),
        embodiment_id=torch.zeros(1, dtype=torch.long),
    )

    outputs = gr00t_training.training_time_rtc_forward(
        DummyHead(), backbone, action_input
    )

    assert outputs["loss"].ndim == 0
    assert torch.isfinite(outputs["loss"])
    torch.testing.assert_close(outputs["action_mask"][:, 0], torch.zeros(1, 2))
    torch.testing.assert_close(outputs["action_loss"][:, 0], torch.zeros(1, 2))


def test_policy_composes_and_shifts_chunks(monkeypatch) -> None:
    class DummyModel:
        def __init__(self) -> None:
            self.action_head = SimpleNamespace(
                config=SimpleNamespace(action_horizon=6),
                num_inference_timesteps=4,
            )

        def requires_grad_(self, _enabled):
            return self

        def eval(self):
            return self

    base_policy = SimpleNamespace(model=DummyModel())
    policy = GR00TN16RTCPolicy(
        base_policy,
        effective_action_horizon=4,
        inference_delay=1,
        execute_horizon=2,
        num_steps=4,
    )
    monkeypatch.setattr(policy, "_prepare_context", lambda _observation: None)

    initial_normalized = torch.full((1, 6, 4), 10.0)
    initial_environment = np.full((4, 4), 10.0, dtype=np.float32)
    next_normalized = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4)
    next_environment = np.arange(16, dtype=np.float32).reshape(4, 4)
    monkeypatch.setattr(
        policy,
        "_sample_standard",
        lambda _context: (initial_normalized, initial_environment),
    )
    monkeypatch.setattr(
        policy,
        "_sample_realtime",
        lambda _context: (next_normalized, next_environment),
    )

    actions, info = policy.get_action({})
    execution = np.concatenate([actions["eef_delta"], actions["gripper"]], axis=-1)[0]
    np.testing.assert_array_equal(execution[0], initial_environment[0])
    np.testing.assert_array_equal(execution[1], next_environment[1])
    np.testing.assert_array_equal(
        policy._previous_normalized[:, :4], next_normalized.numpy()[:, 2:]
    )
    np.testing.assert_array_equal(
        policy._previous_environment[:2], next_environment[2:]
    )
    assert info["rtc"]["sampling_action_horizon"] == 6


def test_launcher_builds_rtc_command_in_dry_run(tmp_path) -> None:
    venv_path = tmp_path / "venv"
    activate = venv_path / "bin" / "activate"
    activate.parent.mkdir(parents=True)
    activate.write_text("")
    fake_python = tmp_path / "python"
    fake_python.write_text("#!/usr/bin/env bash\nexit 0\n")
    fake_python.chmod(0o755)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    output = tmp_path / "output"
    script = RTC_ROOT / "scripts" / "run_gr00t_n16_metaworld_rtc.sh"

    env = os.environ.copy()
    env.update(
        {
            "DRY_RUN": "1",
            "VENV_PATH": str(venv_path),
            "PYTHON_BIN": str(fake_python),
            "MODEL_PATH": str(checkpoint),
            "OUTPUT_DIR": str(output),
            "RTC_DELAY": "3",
            "EXECUTE_HORIZON": "5",
            "POLICY_NUM_STEPS": "4",
        }
    )
    result = subprocess.run(
        ["bash", str(script), "--tasks", "reach-v3"],
        cwd=RLINF_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "eval_gr00t_n16_metaworld_rtc.py" in result.stdout
    assert "--inference-delay 3" in result.stdout
    assert "--execute-horizon 5" in result.stdout
    assert "--num-steps 4" in result.stdout
    assert "--tasks reach-v3" in result.stdout


def test_training_time_eval_launcher_selects_training_mode(tmp_path) -> None:
    venv_path = tmp_path / "venv"
    activate = venv_path / "bin" / "activate"
    activate.parent.mkdir(parents=True)
    activate.write_text("")
    fake_python = tmp_path / "python"
    fake_python.write_text("#!/usr/bin/env bash\nexit 0\n")
    fake_python.chmod(0o755)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    script = RTC_ROOT / "scripts/run_gr00t_n16_metaworld_training_time_rtc.sh"
    env = os.environ.copy()
    env.update(
        {
            "DRY_RUN": "1",
            "VENV_PATH": str(venv_path),
            "PYTHON_BIN": str(fake_python),
            "MODEL_PATH": str(checkpoint),
            "OUTPUT_DIR": str(tmp_path / "output"),
            "RTC_DELAY": "3",
            "EXECUTE_HORIZON": "5",
        }
    )
    result = subprocess.run(
        ["bash", str(script), "--tasks", "reach-v3"],
        cwd=RLINF_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--rtc-mode training_time" in result.stdout
    assert "--inference-delay 3" in result.stdout
    assert "--tasks reach-v3" in result.stdout


def test_training_launcher_builds_two_phases_in_dry_run(tmp_path) -> None:
    script = RTC_ROOT / "scripts/train_gr00t_n16_metaworld_training_time_rtc.sh"
    env = os.environ.copy()
    env.update(
        {
            "DRY_RUN": "1",
            "OUTPUT_DIR": str(tmp_path / "output"),
            "SFT_STEPS": "6",
            "RTC_STEPS": "2",
            "NUM_GPUS": "1",
            "CUDA_VISIBLE_DEVICES": "0",
            "GLOBAL_BATCH_SIZE": "2",
            "RTC_MAX_DELAY": "5",
            "SAVE_STEPS": "2",
        }
    )
    result = subprocess.run(
        ["bash", str(script)],
        cwd=RLINF_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "GR00T_TRAINING_TIME_RTC_ENABLED=0" in result.stdout
    assert "MAX_STEPS=6" in result.stdout
    assert "GR00T_TRAINING_TIME_RTC_ENABLED=1" in result.stdout
    assert "GR00T_TRAINING_TIME_RTC_MAX_DELAY=5" in result.stdout
    assert "MAX_STEPS=8" in result.stdout
    assert "checkpoint-8" in result.stdout
    assert GR00TN16TrainingTimeRTCPolicy is not GR00TN16RTCPolicy
