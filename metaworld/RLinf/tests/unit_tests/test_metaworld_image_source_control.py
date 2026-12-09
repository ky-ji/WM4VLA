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

"""Test image controls without importing GPU/simulator dependencies."""

import ast
import collections
import json
import logging
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def evaluator():
    path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "toolkits/eval_scripts_openpi/metaworld_eval.py"
    )
    source = ast.parse(path.read_text())
    names = {
        "derive_seed",
        "build_policy_input",
        "build_wm4vla_policy_image",
        "main",
    }
    functions = [
        node
        for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in functions} == names
    namespace = {
        "np": np,
        "collections": collections,
        "json": json,
        "pathlib": pathlib,
    }
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return SimpleNamespace(**namespace, namespace=namespace)


class RecordingWorldModel:
    def __init__(self):
        self.calls = []

    def predict_for_eval(self, **kwargs):
        self.calls.append(kwargs)
        return np.full_like(kwargs["image"], 200)


@pytest.mark.parametrize(
    "source,expected_pixel",
    [
        ("stale", 10),
        ("forecast", 200),
        ("oracle", 30),
    ],
)
def test_image_source_keeps_forecast_call_and_executed_prefix(
    evaluator, source, expected_pixel
):
    images = collections.deque(
        [np.full((4, 4, 3), value, dtype=np.uint8) for value in [10, 20, 30]]
    )
    actions = collections.deque([np.full(4, value) for value in [0, 1, 2]])
    wm = RecordingWorldModel()
    result = evaluator.build_wm4vla_policy_image(
        images[-1],
        images,
        actions,
        2,
        wm,
        "task",
        123,
        image_source=source,
    )
    assert np.all(result == expected_pixel)
    assert len(wm.calls) == 1
    call = wm.calls[0]
    np.testing.assert_array_equal(call["image"], images[0])
    np.testing.assert_array_equal(call["action"], [[1] * 4, [2] * 4])
    assert call["action"].dtype == np.float32
    assert call["inference_delay"] == 2
    assert call["task_description"] == "task"
    assert call["seed"] == 123


@pytest.mark.parametrize("source", ["forecast", "stale", "oracle"])
@pytest.mark.parametrize("image_count,action_count", [(2, 2), (3, 1)])
def test_all_modes_share_history_fallback(evaluator, source, image_count, action_count):
    current = np.ones((4, 4, 3), dtype=np.uint8)
    wm = RecordingWorldModel()
    result = evaluator.build_wm4vla_policy_image(
        current,
        [current] * image_count,
        [np.zeros(4)] * action_count,
        2,
        wm,
        "task",
        123,
        image_source=source,
    )
    assert result is current
    assert wm.calls == []


def test_default_forecast_and_zero_delay_remain_compatible(evaluator):
    current = np.ones((4, 4, 3), dtype=np.uint8)
    wm = RecordingWorldModel()
    result = evaluator.build_wm4vla_policy_image(
        current,
        [current] * 3,
        [np.zeros(4)] * 2,
        2,
        wm,
        "task",
        123,
    )
    assert np.all(result == 200)
    wm.calls.clear()
    result = evaluator.build_wm4vla_policy_image(current, [], [], 0, wm, "task", 123)
    assert result is current
    assert wm.calls == []


def test_oracle_cannot_skip_required_world_model(evaluator):
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="world model is required"):
        evaluator.build_wm4vla_policy_image(
            image,
            [image] * 3,
            [np.zeros(4)] * 2,
            2,
            None,
            "task",
            123,
            image_source="oracle",
        )


class ToyEnv:
    def __init__(self):
        self.env = self
        self.model = SimpleNamespace(cam_pos=np.zeros((3, 3)))
        self.steps = 0
        self.actions = []
        self.closed = False

    def reset(self, seed):
        self.reset_seed = seed
        return np.zeros(4), {}

    def step(self, action):
        self.steps += 1
        self.actions.append(np.asarray(action).copy())
        return (
            np.full(4, self.steps, dtype=np.float32),
            0,
            False,
            False,
            {
                "success": int(self.steps >= 21),
            },
        )

    def render(self):
        return np.full((4, 4, 3), self.steps, dtype=np.uint8)

    def close(self):
        self.closed = True


@pytest.mark.parametrize(
    "source,expected_pixels",
    [
        ("stale", [15, 15, 17]),
        ("forecast", [15, 200, 200]),
        ("oracle", [15, 17, 19]),
    ],
)
def test_closed_loop_only_switches_image_and_writes_paired_outcome(
    evaluator,
    tmp_path,
    source,
    expected_pixels,
):
    env = ToyEnv()
    wm = RecordingWorldModel()
    policy_calls = []

    def infer(batch):
        policy_calls.append(
            {
                key: value.copy() if isinstance(value, np.ndarray) else value
                for key, value in batch.items()
            }
        )
        return {"actions": np.full((2, 4), 0.25, dtype=np.float32)}

    namespace = evaluator.namespace
    namespace.update(
        setup_logger=lambda *args: logging.getLogger("image-control-test"),
        seed_random_generators=lambda seed: None,
        setup_policy=lambda args: SimpleNamespace(infer=infer),
        build_wm4vla_world_model=lambda args: wm,
        gym=SimpleNamespace(make=lambda *args, **kwargs: env),
        env_list=["test-task"],
        task_description_dict={"test-task": "move target"},
        difficulty_to_tasks={"easy": ["test-task"]},
    )
    output = tmp_path / "episodes.jsonl"
    args = SimpleNamespace(
        seed=0,
        exp_name="test",
        log_dir=str(tmp_path),
        vlash_delay_steps=0,
        wm4vla_delay_steps=2,
        wm4vla_seed=None,
        policy_image_source=source,
        episode_results_path=str(output),
        num_trials_per_task=1,
        max_steps=6,
        action_chunk=2,
        vlash_state_source="current_state",
        num_save_videos=0,
    )
    namespace["main"](args)
    assert len(policy_calls) == 3
    assert [
        int(call["observation/image"][0, 0, 0]) for call in policy_calls
    ] == expected_pixels
    for call, state in zip(policy_calls, [15, 17, 19], strict=True):
        np.testing.assert_array_equal(call["observation/state"], [state] * 4)
        assert call["prompt"] == "move target"
    assert len(wm.calls) == 2
    assert [int(call["image"][0, 0, 0]) for call in wm.calls] == [15, 17]
    for call in wm.calls:
        np.testing.assert_array_equal(call["action"], np.full((2, 4), 0.25))
    assert env.steps == 21
    assert env.closed
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["episode_seed"] == env.reset_seed
    assert rows[0]["success"] == 1
    assert rows[0]["forecast_horizon"] == 2
    assert rows[0]["policy_image_source"] == source
