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

"""World-model adapter contract for WM4VLA MetaWorld evaluation."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from wm4vla_rlinf.latency import build_delay_schedule

if TYPE_CHECKING:
    from omegaconf import DictConfig


class MetaWorldWorldModelAdapter(Protocol):
    """Interface consumed by the delayed replanning eval worker.

    Implementations are expected to predict the current camera image from a
    historical image and the action prefix executed during the delay window.
    """

    def predict_for_eval(
        self,
        image: np.ndarray,
        action: np.ndarray,
        inference_delay: int,
        task_description: str = "",
        seed: int = 0,
    ) -> np.ndarray:
        """Predict the image at the replan point.

        Args:
            image: Historical MetaWorld camera image, shaped ``[H, W, C]``.
            action: Executed action prefix, shaped ``[inference_delay, 4]``.
            inference_delay: Number of executed actions represented by
                ``action``.
            task_description: MetaWorld natural language task string.
            seed: Optional world-model sampling seed.

        Returns:
            Predicted MetaWorld camera image, shaped ``[H, W, C]``.
        """
        ...


class IdentityMetaWorldWorldModel:
    """No-op adapter for smoke tests and ``inference_delay=0`` checks."""

    def predict_for_eval(
        self,
        image: np.ndarray,
        action: np.ndarray,
        inference_delay: int,
        task_description: str = "",
        seed: int = 0,
    ) -> np.ndarray:
        del action, inference_delay, task_description, seed
        return np.asarray(image).copy()


def build_world_model_adapter(
    cfg: "DictConfig | Mapping[str, Any]",
) -> MetaWorldWorldModelAdapter | None:
    """Build the configured MetaWorld world-model adapter.

    The real MetaWorld WM backend is deliberately injected by dotted class path
    so this package does not need to know checkpoint-specific construction
    details.
    """

    wm_cfg = cfg.get("wm4vla", {})
    delay = int(wm_cfg.get("inference_delay", 0))
    schedule_cfg = wm_cfg.get("delay_schedule", None)
    if schedule_cfg is not None:
        schedule_config = _to_container(schedule_cfg)
        if not isinstance(schedule_config, dict):
            raise TypeError("wm4vla.delay_schedule must resolve to a mapping.")
        schedule_config.setdefault("seed", int(wm_cfg.get("seed", 0)))
        if schedule_config.get("kind", "fixed") == "fixed":
            schedule_config.setdefault("delay", delay)
        delay = max(delay, build_delay_schedule(schedule_config).max_delay)
    world_model_cfg = wm_cfg.get("world_model", {})

    if delay <= 0 and not bool(world_model_cfg.get("load_for_delay_zero", False)):
        return None

    class_path = world_model_cfg.get("class_path", None)
    if not class_path:
        if bool(world_model_cfg.get("allow_identity", False)):
            return IdentityMetaWorldWorldModel()
        raise ValueError(
            "wm4vla.inference_delay > 0 requires "
            "wm4vla.world_model.class_path, or set "
            "wm4vla.world_model.allow_identity=True for smoke tests."
        )

    kwargs = _to_container(world_model_cfg.get("init_kwargs", {}))
    if kwargs is None:
        kwargs = {}
    if not isinstance(kwargs, dict):
        raise TypeError("wm4vla.world_model.init_kwargs must resolve to a mapping.")

    cls = _load_class(str(class_path))
    return cls(**kwargs)


def _load_class(class_path: str) -> type[Any]:
    module_name, sep, attr_name = class_path.rpartition(".")
    if not sep:
        raise ValueError(
            "wm4vla.world_model.class_path must be a dotted path like "
            "'my_package.MyWorldModel'."
        )
    module = importlib.import_module(module_name)
    cls = getattr(module, attr_name)
    if not callable(cls):
        raise TypeError(f"{class_path!r} is not callable.")
    return cls


def _to_container(value: Any) -> Any:
    try:
        from omegaconf import OmegaConf
    except ImportError:
        return value

    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value
