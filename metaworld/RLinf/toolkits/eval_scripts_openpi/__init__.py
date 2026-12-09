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

import logging
import os
import pathlib
from typing import Any

import openpi.policies.policy as _policy
import openpi.shared.download as download
import openpi.transforms as transforms
import safetensors
import torch
from openpi.models_pytorch import pi0_pytorch
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config

from rlinf.models.embodiment.openpi.dataconfig import _CONFIGS_DICT
from wm4vla_rlinf.compat import (
    clone_mutable_kv_cache,
    require_exact_checkpoint_keys,
    require_pi05_transformers_replace,
)


_ORIGINAL_PI0_DENOISE_STEP = pi0_pytorch.PI0Pytorch.denoise_step


def _denoise_step_with_fresh_cache(
    self,
    state,
    prefix_pad_masks,
    past_key_values,
    x_t,
    timestep,
):
    """Prevent Transformers from growing the reusable OpenPI prefix cache."""
    return _ORIGINAL_PI0_DENOISE_STEP(
        self,
        state,
        prefix_pad_masks,
        clone_mutable_kv_cache(past_key_values),
        x_t,
        timestep,
    )


def setup_logger(exp_name, log_dir):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{exp_name}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        handlers=[logging.FileHandler(log_file, mode="w"), logging.StreamHandler()],
        force=True,
    )
    logger = logging.getLogger(__name__)
    return logger


def load_pytorch(train_config, weight_path: str):
    weight_path = str(weight_path)
    pi0_pytorch.PI0Pytorch.denoise_step = _denoise_step_with_fresh_cache
    if train_config.model.pi05:
        require_pi05_transformers_replace()
    model = pi0_pytorch.PI0Pytorch(config=train_config.model)
    if weight_path.endswith(".safetensors"):
        missing_keys, unexpected_keys = safetensors.torch.load_model(
            model, weight_path, strict=False
        )
    else:
        state_dict = torch.load(weight_path, map_location="cpu")
        incompatible = model.load_state_dict(state_dict, strict=False)
        missing_keys = incompatible.missing_keys
        unexpected_keys = incompatible.unexpected_keys
    require_exact_checkpoint_keys(missing_keys, unexpected_keys, weight_path)
    return model


def _resolve_weight_path(checkpoint_path: str) -> tuple[str, str]:
    checkpoint_path = str(download.maybe_download(str(checkpoint_path)))
    if os.path.isfile(checkpoint_path):
        return checkpoint_path, os.path.dirname(checkpoint_path)

    candidate_paths = [
        os.path.join(checkpoint_path, "model.safetensors"),
        os.path.join(checkpoint_path, "model_state_dict", "full_weights.pt"),
        os.path.join(checkpoint_path, "actor", "model_state_dict", "full_weights.pt"),
    ]
    for weight_path in candidate_paths:
        if os.path.exists(weight_path):
            return weight_path, checkpoint_path

    safetensor_paths = sorted(pathlib.Path(checkpoint_path).glob("*.safetensors"))
    if safetensor_paths:
        return str(safetensor_paths[0]), checkpoint_path

    raise FileNotFoundError(
        "Could not find a PyTorch OpenPI checkpoint. Expected one of: "
        "model.safetensors, model_state_dict/full_weights.pt, "
        "actor/model_state_dict/full_weights.pt, or a direct .pt/.safetensors file."
    )


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    norm_stats_dir: pathlib.Path | str | None = None,
    pytorch_device: str | None = None,
) -> _policy.Policy:
    """Create a policy from a trained checkpoint.

    Args:
        train_config: The training config to use to create the model.
        checkpoint_dir: The directory to load the model from.
        repack_transforms: Optional transforms that will be applied before any other transforms.
        sample_kwargs: The kwargs to pass to the `sample_actions` method. If not provided, the default
            kwargs will be used.
        default_prompt: The default prompt to use for the policy. Will inject the prompt into the input
            data if it doesn't already exist.
        norm_stats: The norm stats to use for the policy. If not provided, the norm stats will be loaded
            from the checkpoint directory.
        pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda", "cuda:0").
                      If None and is_pytorch=True, will use "cuda" if available, otherwise "cpu".

    Note:
        The function automatically detects whether the model is PyTorch-based by checking for the
        presence of "model.safensors" in the checkpoint directory.
    """
    repack_transforms = repack_transforms or transforms.Group()
    weight_path, checkpoint_dir = _resolve_weight_path(str(checkpoint_dir))
    is_pytorch = weight_path.endswith((".safetensors", ".pt", ".pth"))

    logging.info("Loading model...")
    if is_pytorch:
        model = load_pytorch(train_config, weight_path)
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    else:
        assert False, "Only PyTorch models are supported for now"
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        # We are loading the norm stats from the checkpoint instead of the config assets dir to make sure
        # that the policy is using the same normalization stats as the original training process.
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats_source = (
            download.maybe_download(str(norm_stats_dir))
            if norm_stats_dir is not None
            else checkpoint_dir
        )
        norm_stats = _checkpoints.load_norm_stats(
            norm_stats_source, data_config.asset_id
        )

    # Determine the device to use for PyTorch models
    if is_pytorch and pytorch_device is None:
        import torch

        if torch.cuda.is_available():
            pytorch_device = "cuda"
        elif hasattr(torch, "npu") and torch.npu.is_available():
            pytorch_device = "npu"
        else:
            pytorch_device = "cpu"

    return _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            ),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            ),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
        is_pytorch=is_pytorch,
        pytorch_device=pytorch_device if is_pytorch else None,
    )


# setup the policy
def setup_policy(args):
    config = _CONFIGS_DICT[args.config_name]
    policy = create_trained_policy(
        config,
        args.pretrained_path,
        sample_kwargs={"num_steps": args.num_steps},
        norm_stats_dir=getattr(args, "norm_stats_dir", None),
    )
    return policy
