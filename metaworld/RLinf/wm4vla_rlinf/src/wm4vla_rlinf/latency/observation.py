"""History alignment for world-model visual latency compensation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DelayedPolicyImage:
    """Image replacement and auditable reason for one replan."""

    image: np.ndarray
    delay: int
    used_world_model: bool
    reason: str


def truncate_execution_chunk(
    actions: np.ndarray,
    *,
    execution_steps: int,
) -> np.ndarray:
    """Keep only the action prefix that the environment will execute."""

    array = np.asarray(actions)
    execution_steps = int(execution_steps)
    if array.ndim < 3:
        raise ValueError(
            f"Policy actions must have shape [batch,time,...], got {array.shape}"
        )
    if execution_steps < 1:
        raise ValueError("execution_steps must be positive")
    return np.ascontiguousarray(array[:, :execution_steps])


def build_delayed_policy_image(
    *,
    current_image: np.ndarray,
    image_history: Sequence[np.ndarray],
    action_history: Sequence[np.ndarray],
    delay_steps: int,
    world_model: Any | None,
    task_description: str = "",
    seed: int = 0,
) -> DelayedPolicyImage:
    """Build a time-aligned policy image from recorded observations and actions."""

    delay_steps = int(delay_steps)
    if delay_steps < 0:
        raise ValueError(f"delay_steps must be non-negative, got {delay_steps}")
    current = np.asarray(current_image)
    if delay_steps == 0:
        return DelayedPolicyImage(
            image=current,
            delay=0,
            used_world_model=False,
            reason="delay_zero",
        )
    if len(image_history) <= delay_steps or len(action_history) < delay_steps:
        return DelayedPolicyImage(
            image=current,
            delay=delay_steps,
            used_world_model=False,
            reason="insufficient_history",
        )
    if world_model is None:
        raise RuntimeError("World model is required for positive-delay prediction.")

    conditioning_image = np.asarray(image_history[-(delay_steps + 1)])
    conditioning_actions = np.stack(
        list(action_history)[-delay_steps:], axis=0
    ).astype(np.float32, copy=True)
    prediction = np.asarray(
        world_model.predict_for_eval(
            image=conditioning_image,
            action=conditioning_actions,
            inference_delay=delay_steps,
            task_description=task_description,
            seed=int(seed),
        )
    )
    if prediction.shape != current.shape:
        raise ValueError(
            "World-model prediction shape must match the current image: "
            f"{prediction.shape} != {current.shape}"
        )
    return DelayedPolicyImage(
        image=prediction,
        delay=delay_steps,
        used_world_model=True,
        reason="predicted",
    )


__all__ = [
    "DelayedPolicyImage",
    "build_delayed_policy_image",
    "truncate_execution_chunk",
]
