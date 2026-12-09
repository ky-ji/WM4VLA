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

import collections
import os
import pathlib
import sys
from argparse import Namespace

import numpy as np
from wm4vla_rlinf.adapters.subprocess_world_model import SubprocessMetaWorldWorldModel

from toolkits.eval_scripts_openpi.metaworld_eval import (
    build_wm4vla_policy_image,
    build_wm4vla_world_model,
    derive_seed,
    seed_random_generators,
)


class _RecordingWorldModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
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


def _build_args(**overrides):
    values = {
        "wm4vla_delay_steps": 1,
        "wm4vla_world_model_class": f"{__name__}._RecordingWorldModel",
        "wm4vla_world_model_init_kwargs_json": None,
        "wm4vla_checkpoint_path": None,
        "wm4vla_distill_wm_root": None,
        "wm4vla_lightvae_pth": None,
        "wm4vla_lightx2v_root": None,
        "wm4vla_t5_emb_path": None,
        "wm4vla_data_root": None,
        "wm4vla_image_size": None,
        "wm4vla_fps": None,
        "wm4vla_max_delay": None,
        "wm4vla_num_steps": None,
        "wm4vla_device": None,
    }
    values.update(overrides)
    return Namespace(**values)


def test_openpi_wm4vla_uses_real_image_during_warmup():
    world_model = _RecordingWorldModel()
    current_image = np.full((2, 2, 3), 7, dtype=np.uint8)
    image_history = collections.deque([current_image.copy()], maxlen=4)
    action_history = collections.deque(maxlen=3)

    policy_image = build_wm4vla_policy_image(
        current_image=current_image,
        image_history=image_history,
        action_history=action_history,
        delay_steps=3,
        world_model=world_model,
        task_description="push the puck",
        seed=11,
    )

    assert world_model.calls == []
    np.testing.assert_array_equal(policy_image, current_image)


def test_openpi_wm4vla_passes_delay_window_to_world_model():
    world_model = _RecordingWorldModel()
    image_history = collections.deque(
        [np.full((2, 2, 3), value, dtype=np.uint8) for value in range(4)],
        maxlen=4,
    )
    action_history = collections.deque(
        [np.full((4,), value, dtype=np.float32) for value in range(3)],
        maxlen=3,
    )

    policy_image = build_wm4vla_policy_image(
        current_image=np.full((2, 2, 3), 8, dtype=np.uint8),
        image_history=image_history,
        action_history=action_history,
        delay_steps=3,
        world_model=world_model,
        task_description="push the puck",
        seed=11,
    )

    assert policy_image[0, 0, 0] == 99
    assert len(world_model.calls) == 1
    call = world_model.calls[0]
    assert call["image"][0, 0, 0] == 0
    assert call["inference_delay"] == 3
    assert call["task_description"] == "push the puck"
    assert call["seed"] == 11
    assert call["action"].shape == (3, 4)
    np.testing.assert_allclose(call["action"][:, 0], np.arange(3, dtype=np.float32))


def test_evaluation_seed_derivation_is_reproducible_and_unique():
    seeds = {
        derive_seed(7, task_id, trial_id, sample_id)
        for task_id in range(2)
        for trial_id in range(3)
        for sample_id in range(4)
    }

    assert len(seeds) == 24
    assert derive_seed(7, 1, 2, 3) == derive_seed(7, 1, 2, 3)
    assert derive_seed(7, 1, 2, 3) != derive_seed(8, 1, 2, 3)


def test_seed_random_generators_replays_numpy_and_torch():
    import torch

    seed_random_generators(123)
    numpy_sample = np.random.rand(3)
    torch_sample = torch.rand(3)
    seed_random_generators(123)

    np.testing.assert_array_equal(np.random.rand(3), numpy_sample)
    assert torch.equal(torch.rand(3), torch_sample)


def test_openpi_wm4vla_custom_adapter_does_not_require_checkpoint():
    args = _build_args(wm4vla_world_model_init_kwargs_json='{"foo": 3}')

    world_model = build_wm4vla_world_model(args)

    assert isinstance(world_model, _RecordingWorldModel)
    assert world_model.kwargs == {"foo": 3}


def test_subprocess_world_model_adapter_round_trips_arrays(tmp_path):
    fake_module = tmp_path / "fake_wm.py"
    fake_module.write_text(
        "\n".join(
            [
                "import numpy as np",
                "",
                "class FakeWM:",
                "    def __init__(self, value=77):",
                "        self.value = int(value)",
                "",
                "    def predict_for_eval(self, image, action, inference_delay, task_description='', seed=0):",
                "        assert np.asarray(action).shape == (2, 4)",
                "        assert inference_delay == 2",
                "        assert task_description == 'push the puck'",
                "        assert seed == 12",
                "        return np.full_like(image, self.value)",
            ]
        )
    )
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    src_root = repo_root / "wm4vla_rlinf" / "src"
    server_path = (
        repo_root / "wm4vla_rlinf" / "scripts" / "wm4vla_world_model_server.py"
    )
    pythonpath = os.pathsep.join(
        [str(tmp_path), str(src_root), os.environ.get("PYTHONPATH", "")]
    )
    world_model = SubprocessMetaWorldWorldModel(
        python=sys.executable,
        server_path=str(server_path),
        inner_class_path="fake_wm.FakeWM",
        inner_init_kwargs={"value": 123},
        env={"PYTHONPATH": pythonpath},
        startup_timeout=20,
    )
    try:
        pred = world_model.predict_for_eval(
            image=np.zeros((2, 2, 3), dtype=np.uint8),
            action=np.zeros((2, 4), dtype=np.float32),
            inference_delay=2,
            task_description="push the puck",
            seed=12,
        )
    finally:
        world_model.close()

    assert pred.shape == (2, 2, 3)
    assert pred.dtype == np.uint8
    assert pred[0, 0, 0] == 123


def test_subprocess_world_model_adapter_restarts_after_cuda_error(tmp_path):
    state_path = tmp_path / "state.txt"
    fake_module = tmp_path / "fake_wm_retry.py"
    fake_module.write_text(
        "\n".join(
            [
                "import pathlib",
                "import numpy as np",
                "",
                f"STATE_PATH = pathlib.Path({str(state_path)!r})",
                "",
                "class FakeRetryWM:",
                "    def predict_for_eval(self, image, action, inference_delay, task_description='', seed=0):",
                "        calls = int(STATE_PATH.read_text() if STATE_PATH.exists() else '0')",
                "        STATE_PATH.write_text(str(calls + 1))",
                "        if calls == 0:",
                "            raise RuntimeError('CUDA error: unspecified launch failure')",
                "        return np.full_like(image, 45)",
            ]
        )
    )
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    src_root = repo_root / "wm4vla_rlinf" / "src"
    server_path = (
        repo_root / "wm4vla_rlinf" / "scripts" / "wm4vla_world_model_server.py"
    )
    pythonpath = os.pathsep.join(
        [str(tmp_path), str(src_root), os.environ.get("PYTHONPATH", "")]
    )
    world_model = SubprocessMetaWorldWorldModel(
        python=sys.executable,
        server_path=str(server_path),
        inner_class_path="fake_wm_retry.FakeRetryWM",
        env={"PYTHONPATH": pythonpath},
        startup_timeout=20,
        max_request_retries=1,
    )
    try:
        pred = world_model.predict_for_eval(
            image=np.zeros((2, 2, 3), dtype=np.uint8),
            action=np.zeros((2, 4), dtype=np.float32),
            inference_delay=2,
        )
    finally:
        world_model.close()

    assert pred[0, 0, 0] == 45
    assert state_path.read_text() == "2"
