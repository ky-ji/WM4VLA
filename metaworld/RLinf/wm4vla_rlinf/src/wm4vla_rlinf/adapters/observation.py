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

"""Observation helpers for WM4VLA MetaWorld evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def batch_images_to_numpy(images: torch.Tensor | np.ndarray) -> list[np.ndarray]:
    """Convert a batched image tensor/array into per-env numpy images."""

    if isinstance(images, torch.Tensor):
        array = images.detach().cpu().numpy()
    else:
        array = np.asarray(images)

    if array.ndim != 4:
        raise ValueError(
            f"Expected batched images with shape [B,H,W,C], got {array.shape}"
        )

    return [np.ascontiguousarray(array[idx]) for idx in range(array.shape[0])]


def image_to_tensor_like(image: np.ndarray, reference: torch.Tensor | np.ndarray):
    """Convert ``image`` to the dtype/device/layout used by ``reference``."""

    image_array = np.asarray(image)
    if isinstance(reference, torch.Tensor):
        tensor = torch.as_tensor(image_array, dtype=reference.dtype)
        return tensor.to(device=reference.device)
    return image_array.astype(reference.dtype, copy=False)


def build_metaworld_policy_obs(
    obs: dict[str, Any],
    replacement_images: list[np.ndarray],
) -> dict[str, Any]:
    """Return a policy obs batch with only ``main_images`` replaced."""

    if "main_images" not in obs:
        raise KeyError("MetaWorld observations must contain 'main_images'.")

    current_images = obs["main_images"]
    batch_size = _infer_batch_size(current_images)
    if len(replacement_images) != batch_size:
        raise ValueError(
            f"Expected {batch_size} replacement images, got {len(replacement_images)}."
        )

    policy_obs = dict(obs)
    if isinstance(current_images, torch.Tensor):
        converted = [
            image_to_tensor_like(image, current_images) for image in replacement_images
        ]
        policy_obs["main_images"] = torch.stack(converted, dim=0).contiguous()
    else:
        converted = [
            image_to_tensor_like(image, current_images) for image in replacement_images
        ]
        policy_obs["main_images"] = np.stack(converted, axis=0)

    return policy_obs


def _infer_batch_size(images: torch.Tensor | np.ndarray) -> int:
    if not hasattr(images, "shape") or len(images.shape) != 4:
        raise ValueError(
            "Expected images with shape [B,H,W,C], "
            f"got {getattr(images, 'shape', None)}"
        )
    return int(images.shape[0])
