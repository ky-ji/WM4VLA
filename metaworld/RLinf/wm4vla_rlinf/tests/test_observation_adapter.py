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

import numpy as np
import torch

from wm4vla_rlinf.adapters.observation import (
    batch_images_to_numpy,
    build_metaworld_policy_obs,
)


def test_build_metaworld_policy_obs_replaces_only_main_images():
    obs = {
        "main_images": torch.zeros((2, 4, 4, 3), dtype=torch.uint8),
        "states": torch.ones((2, 4), dtype=torch.float32),
        "task_descriptions": ["push", "pick"],
    }
    replacement_images = [
        np.full((4, 4, 3), 7, dtype=np.uint8),
        np.full((4, 4, 3), 9, dtype=np.uint8),
    ]

    policy_obs = build_metaworld_policy_obs(obs, replacement_images)

    assert torch.equal(policy_obs["states"], obs["states"])
    assert policy_obs["task_descriptions"] == obs["task_descriptions"]
    assert policy_obs["main_images"].dtype == obs["main_images"].dtype
    assert policy_obs["main_images"][0, 0, 0, 0].item() == 7
    assert policy_obs["main_images"][1, 0, 0, 0].item() == 9


def test_batch_images_to_numpy_returns_per_env_images():
    images = torch.arange(2 * 3 * 4 * 1, dtype=torch.uint8).reshape(2, 3, 4, 1)

    per_env = batch_images_to_numpy(images)

    assert len(per_env) == 2
    assert per_env[0].shape == (3, 4, 1)
    assert per_env[1][0, 0, 0] == images[1, 0, 0, 0].item()
