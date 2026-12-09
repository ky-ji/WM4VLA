from __future__ import annotations

from collections import deque

import numpy as np

from wm4vla_rlinf.latency.observation import (
    build_delayed_policy_image,
    truncate_execution_chunk,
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


def test_build_delayed_policy_image_selects_matching_history_window():
    model = _RecordingWorldModel()
    images = deque(
        [np.full((2, 2, 3), value, dtype=np.uint8) for value in range(4)],
        maxlen=4,
    )
    actions = deque(
        [np.full((4,), value, dtype=np.float32) for value in range(3)],
        maxlen=3,
    )

    result = build_delayed_policy_image(
        current_image=np.full((2, 2, 3), 8, dtype=np.uint8),
        image_history=images,
        action_history=actions,
        delay_steps=2,
        world_model=model,
        task_description="push the puck",
        seed=11,
    )

    assert result.image[0, 0, 0] == 99
    assert result.delay == 2
    assert result.used_world_model is True
    assert result.reason == "predicted"
    assert model.calls[0]["image"][0, 0, 0] == 1
    np.testing.assert_allclose(model.calls[0]["action"][:, 0], [1, 2])


def test_build_delayed_policy_image_reports_warmup():
    current = np.full((2, 2, 3), 7, dtype=np.uint8)
    model = _RecordingWorldModel()

    result = build_delayed_policy_image(
        current_image=current,
        image_history=deque([current.copy()], maxlen=4),
        action_history=deque(maxlen=3),
        delay_steps=3,
        world_model=model,
    )

    np.testing.assert_array_equal(result.image, current)
    assert result.used_world_model is False
    assert result.reason == "insufficient_history"
    assert model.calls == []


def test_build_delayed_policy_image_bypasses_zero_delay():
    current = np.full((2, 2, 3), 7, dtype=np.uint8)

    result = build_delayed_policy_image(
        current_image=current,
        image_history=deque([current.copy()], maxlen=1),
        action_history=deque(maxlen=1),
        delay_steps=0,
        world_model=None,
    )

    np.testing.assert_array_equal(result.image, current)
    assert result.delay == 0
    assert result.used_world_model is False
    assert result.reason == "delay_zero"


def test_truncate_execution_chunk_handles_numpy_policy_output():
    actions = np.arange(2 * 8 * 4, dtype=np.float32).reshape(2, 8, 4)

    result = truncate_execution_chunk(actions, execution_steps=5)

    assert result.shape == (2, 5, 4)
    np.testing.assert_array_equal(result, actions[:, :5])


def test_truncate_execution_chunk_rejects_invalid_shapes():
    with np.testing.assert_raises_regex(ValueError, "shape"):
        truncate_execution_chunk(np.zeros((8, 4)), execution_steps=5)
