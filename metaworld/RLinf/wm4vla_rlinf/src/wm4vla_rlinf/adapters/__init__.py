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

"""Adapters used by the standalone WM4VLA evaluation path."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from wm4vla_rlinf.adapters.metaworld_distilled_lightvae import (
        MetaWorldDistilledLightVAEWorldModel,
    )
    from wm4vla_rlinf.adapters.observation import (
        batch_images_to_numpy,
        build_metaworld_policy_obs,
        image_to_tensor_like,
    )
    from wm4vla_rlinf.adapters.subprocess_world_model import (
        SubprocessMetaWorldWorldModel,
    )
    from wm4vla_rlinf.adapters.world_model import (
        IdentityMetaWorldWorldModel,
        MetaWorldWorldModelAdapter,
        build_world_model_adapter,
    )


_ATTRIBUTE_MODULES = {
    "IdentityMetaWorldWorldModel": "wm4vla_rlinf.adapters.world_model",
    "MetaWorldDistilledLightVAEWorldModel": (
        "wm4vla_rlinf.adapters.metaworld_distilled_lightvae"
    ),
    "MetaWorldWorldModelAdapter": "wm4vla_rlinf.adapters.world_model",
    "SubprocessMetaWorldWorldModel": (
        "wm4vla_rlinf.adapters.subprocess_world_model"
    ),
    "batch_images_to_numpy": "wm4vla_rlinf.adapters.observation",
    "build_metaworld_policy_obs": "wm4vla_rlinf.adapters.observation",
    "build_world_model_adapter": "wm4vla_rlinf.adapters.world_model",
    "image_to_tensor_like": "wm4vla_rlinf.adapters.observation",
}


def __getattr__(name: str) -> Any:
    module_name = _ATTRIBUTE_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_ATTRIBUTE_MODULES})

__all__ = [
    "IdentityMetaWorldWorldModel",
    "MetaWorldDistilledLightVAEWorldModel",
    "MetaWorldWorldModelAdapter",
    "SubprocessMetaWorldWorldModel",
    "batch_images_to_numpy",
    "build_metaworld_policy_obs",
    "build_world_model_adapter",
    "image_to_tensor_like",
]
