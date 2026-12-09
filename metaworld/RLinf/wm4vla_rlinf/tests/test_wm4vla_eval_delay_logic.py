# Copyright 2025 The RLinf Authors.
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

from __future__ import annotations

from collections import deque

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from wm4vla_rlinf.workers.wm4vla_eval_env_worker import (
    _ObservationSnapshot,
    _StageEvalState,
    Wm4vlaEvalEnvWorker,
)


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
        return np.full_like(image, 99)


def _build_worker(
    delay: int,
    replan_steps: int = 5,
    delay_schedule: dict | None = None,
) -> Wm4vlaEvalEnvWorker:
    worker = Wm4vlaEvalEnvWorker.__new__(Wm4vlaEvalEnvWorker)
    worker.cfg = OmegaConf.create(
        {
            "env": {"eval": {"env_type": "metaworld"}},
            "actor": {
                "model": {
                    "num_action_chunks": replan_steps,
                    "action_dim": 4,
                }
            },
            "wm4vla": {
                "inference_delay": delay,
                "replan_steps": replan_steps,
                "seed": 23,
                "delay_schedule": delay_schedule,
            },
        }
    )
    worker.wm_adapter = _RecordingWorldModel()
    return worker


def _build_obs(pixel_value: int) -> dict:
    return {
        "main_images": torch.full((1, 2, 2, 3), pixel_value, dtype=torch.uint8),
        "states": torch.ones((1, 4), dtype=torch.float32),
        "task_descriptions": ["push the puck"],
    }


def _build_state(
    current_obs: dict,
    obs_values: list[int],
    action_values: list[int],
    delay: int,
) -> _StageEvalState:
    obs_history = deque(maxlen=max(8, delay + 1))
    for step_idx, value in enumerate(obs_values):
        obs_history.append(
            _ObservationSnapshot(
                step_idx=step_idx,
                image=np.full((2, 2, 3), value, dtype=np.uint8),
            )
        )

    action_history = deque(maxlen=max(8, delay))
    for value in action_values:
        action_history.append(np.full((4,), value, dtype=np.float32))

    return _StageEvalState(
        current_obs=current_obs,
        obs_history=[obs_history],
        action_history=[action_history],
        action_queues=[deque()],
        step_idx=np.asarray([len(obs_values) - 1], dtype=np.int64),
        replan_idx=np.zeros(1, dtype=np.int64),
    )


def test_delay_can_exceed_replan_steps_in_worker_validation():
    worker = _build_worker(delay=8, replan_steps=5)

    worker._validate_wm4vla_cfg()


def test_negative_delay_is_still_rejected():
    worker = _build_worker(delay=-1, replan_steps=5)

    with pytest.raises(ValueError, match="inference_delay must be >= 0"):
        worker._validate_wm4vla_cfg()


def test_delay_warmup_uses_real_image_when_history_is_short():
    worker = _build_worker(delay=8, replan_steps=5)
    current_obs = _build_obs(pixel_value=42)
    state = _build_state(
        current_obs=current_obs,
        obs_values=[42],
        action_values=[],
        delay=8,
    )

    policy_obs = worker._build_replan_policy_obs(state)

    assert worker.wm_adapter.calls == []
    assert torch.equal(policy_obs["main_images"], current_obs["main_images"])
    assert torch.equal(policy_obs["states"], current_obs["states"])
    assert policy_obs["task_descriptions"] == current_obs["task_descriptions"]


def test_delay_uses_history_across_multiple_replan_chunks():
    worker = _build_worker(delay=8, replan_steps=5)
    current_obs = _build_obs(pixel_value=88)
    state = _build_state(
        current_obs=current_obs,
        obs_values=list(range(9)),
        action_values=list(range(8)),
        delay=8,
    )

    policy_obs = worker._build_replan_policy_obs(state)

    assert policy_obs["main_images"][0, 0, 0, 0].item() == 99
    assert torch.equal(policy_obs["states"], current_obs["states"])
    assert policy_obs["task_descriptions"] == current_obs["task_descriptions"]

    assert len(worker.wm_adapter.calls) == 1
    call = worker.wm_adapter.calls[0]
    assert call["inference_delay"] == 8
    assert call["task_description"] == "push the puck"
    assert call["seed"] == 23
    assert call["image"][0, 0, 0] == 0
    assert call["action"].shape == (8, 4)
    np.testing.assert_allclose(call["action"][:, 0], np.arange(8, dtype=np.float32))


def test_trace_schedule_selects_a_different_history_window_each_replan():
    worker = _build_worker(
        delay=0,
        delay_schedule={"kind": "trace", "values": [2, 3], "cycle": True},
    )
    current_obs = _build_obs(pixel_value=88)
    state = _build_state(
        current_obs=current_obs,
        obs_values=list(range(4)),
        action_values=list(range(3)),
        delay=3,
    )

    worker._build_replan_policy_obs(state)
    worker._build_replan_policy_obs(state)

    assert [call["inference_delay"] for call in worker.wm_adapter.calls] == [2, 3]
    assert [call["image"][0, 0, 0] for call in worker.wm_adapter.calls] == [1, 0]
    np.testing.assert_allclose(worker.wm_adapter.calls[0]["action"][:, 0], [1, 2])
    np.testing.assert_allclose(worker.wm_adapter.calls[1]["action"][:, 0], [0, 1, 2])
