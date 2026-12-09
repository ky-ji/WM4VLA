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

"""Policy-agnostic WM4VLA evaluation helpers."""

from __future__ import annotations

import importlib
import json
import os
from typing import Any

import numpy as np

DEFAULT_METAWORLD_WORLD_MODEL_CLASS = (
    "wm4vla_rlinf.adapters.metaworld_distilled_lightvae."
    "MetaWorldDistilledLightVAEWorldModel"
)


def load_class(class_path: str) -> type[Any]:
    """Load a class from a dotted Python path."""
    module_name, sep, attr_name = class_path.rpartition(".")
    if not sep:
        raise ValueError(
            "World-model class must be a dotted path like 'my_package.MyWorldModel'."
        )
    module = importlib.import_module(module_name)
    cls = getattr(module, attr_name)
    if not callable(cls):
        raise TypeError(f"{class_path!r} is not callable.")
    return cls


def parse_json_mapping(value: str | None, flag_name: str) -> dict[str, Any]:
    """Parse an optional JSON object supplied on the command line."""
    if value in (None, ""):
        return {}
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise TypeError(f"{flag_name} must decode to a JSON object.")
    return parsed


def _maybe_set(mapping: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        mapping.setdefault(key, value)


def build_wm4vla_world_model(args):
    """Build the configured MetaWorld world model from argparse-style values."""
    if int(args.wm4vla_delay_steps) <= 0:
        return None

    class_path = args.wm4vla_world_model_class or DEFAULT_METAWORLD_WORLD_MODEL_CLASS
    init_kwargs = parse_json_mapping(
        args.wm4vla_world_model_init_kwargs_json,
        "--wm4vla_world_model_init_kwargs_json",
    )

    checkpoint_path = args.wm4vla_checkpoint_path or os.environ.get(
        "WM_CHECKPOINT_PATH"
    )
    _maybe_set(init_kwargs, "checkpoint_path", checkpoint_path)
    _maybe_set(init_kwargs, "distill_wm_root", args.wm4vla_distill_wm_root)
    _maybe_set(init_kwargs, "lightvae_pth", args.wm4vla_lightvae_pth)
    _maybe_set(init_kwargs, "lightx2v_root", args.wm4vla_lightx2v_root)
    _maybe_set(init_kwargs, "t5_emb_path", args.wm4vla_t5_emb_path)
    _maybe_set(init_kwargs, "data_root", args.wm4vla_data_root)
    _maybe_set(init_kwargs, "image_size", args.wm4vla_image_size)
    _maybe_set(init_kwargs, "fps", args.wm4vla_fps)
    _maybe_set(init_kwargs, "max_delay", args.wm4vla_max_delay)
    _maybe_set(init_kwargs, "num_steps", args.wm4vla_num_steps)
    _maybe_set(init_kwargs, "device", args.wm4vla_device)

    if (
        class_path == DEFAULT_METAWORLD_WORLD_MODEL_CLASS
        and "checkpoint_path" not in init_kwargs
    ):
        raise ValueError(
            "WM4VLA evaluation requires --wm4vla_checkpoint_path or "
            "WM_CHECKPOINT_PATH when using the default distilled LightVAE adapter."
        )

    return load_class(class_path)(**init_kwargs)


def build_wm4vla_policy_image(
    current_image: np.ndarray,
    image_history,
    action_history,
    delay_steps: int,
    world_model,
    task_description: str,
    seed: int,
    image_source: str = "forecast",
) -> np.ndarray:
    """Predict the current policy image from a delayed observation window.

    When ``image_source`` is ``"stale"`` or ``"oracle"``, the forecaster still
    runs whenever history is sufficient, and the conditioning or current real
    image is returned respectively for matched control experiments.
    """
    if image_source not in {"forecast", "stale", "oracle"}:
        raise ValueError(f"Unknown policy image source: {image_source!r}.")
    if delay_steps <= 0:
        return current_image
    if len(image_history) <= delay_steps or len(action_history) < delay_steps:
        return current_image
    if world_model is None:
        raise RuntimeError("WM4VLA world model is required when delay_steps > 0.")

    conditioning_image = image_history[-(delay_steps + 1)]
    conditioning_actions = np.stack(list(action_history)[-delay_steps:], axis=0).astype(
        np.float32, copy=True
    )
    forecast_image = np.asarray(
        world_model.predict_for_eval(
            image=conditioning_image,
            action=conditioning_actions,
            inference_delay=delay_steps,
            task_description=task_description,
            seed=seed,
        )
    )
    if image_source == "stale":
        return conditioning_image
    if image_source == "oracle":
        return current_image
    return forecast_image


__all__ = [
    "DEFAULT_METAWORLD_WORLD_MODEL_CLASS",
    "build_wm4vla_policy_image",
    "build_wm4vla_world_model",
    "load_class",
    "parse_json_mapping",
]
