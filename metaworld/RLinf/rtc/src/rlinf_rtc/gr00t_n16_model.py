"""RTC-guided flow sampling for the official GR00T N1.6 action head."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from rlinf_rtc.common import PrefixAttentionSchedule, get_prefix_weights


def validate_rtc_parameters(
    *,
    inference_delay: int,
    execute_horizon: int,
    effective_action_horizon: int,
    sampling_action_horizon: int,
    num_steps: int,
    max_guidance_weight: float,
) -> None:
    """Validate temporal and sampling constraints before model inference."""
    if inference_delay < 0:
        raise ValueError("inference_delay must be non-negative")
    if execute_horizon <= 0:
        raise ValueError("execute_horizon must be positive")
    if execute_horizon < inference_delay:
        raise ValueError(
            "RTC requires execute_horizon >= inference_delay, got "
            f"{execute_horizon} < {inference_delay}"
        )
    if effective_action_horizon <= 0:
        raise ValueError("effective_action_horizon must be positive")
    if effective_action_horizon > sampling_action_horizon:
        raise ValueError(
            "effective action horizon exceeds the GR00T sampling horizon: "
            f"{effective_action_horizon} > {sampling_action_horizon}"
        )
    if execute_horizon > effective_action_horizon:
        raise ValueError(
            f"execute_horizon={execute_horizon} exceeds effective model horizon "
            f"{effective_action_horizon}"
        )
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if max_guidance_weight < 0:
        raise ValueError("max_guidance_weight must be non-negative")


def _predict_velocity(
    action_head: Any,
    *,
    actions: Tensor,
    forward_time: Tensor,
    backbone_features: Tensor,
    state_features: Tensor,
    embodiment_id: Tensor,
    backbone_output: Any,
) -> Tensor:
    """Run one official N1.6 action-head velocity prediction."""
    batch_size = actions.shape[0]
    if forward_time.ndim == 2:
        # Training-time RTC uses a clean prefix and therefore needs one action
        # encoder time value per token.  GR00T's DiT still receives the batch
        # time below, matching its upstream global AdaNorm conditioning.
        timesteps = (forward_time * action_head.num_timestep_buckets).long()
        encoder = action_head.action_encoder
        action_features = encoder.W1(actions, embodiment_id)
        time_features = encoder.pos_encoding(timesteps).to(dtype=action_features.dtype)
        action_features = encoder.W2(
            torch.cat((action_features, time_features), dim=-1), embodiment_id
        )
        action_features = action_features * torch.sigmoid(action_features)
        action_features = encoder.W3(action_features, embodiment_id)
        # The DiT has one global AdaNorm time.  Use the postfix time (the last
        # token is always postfix because delay < horizon) while retaining
        # token-wise times in the action encoder.
        model_timesteps = timesteps[:, -1]
    else:
        timestep = int(float(forward_time) * action_head.num_timestep_buckets)
        timesteps = torch.full(
            (batch_size,),
            fill_value=timestep,
            device=actions.device,
            dtype=torch.long,
        )
        action_features = action_head.action_encoder(actions, timesteps, embodiment_id)
        model_timesteps = timesteps
    if action_head.config.add_pos_embed:
        position_ids = torch.arange(
            action_features.shape[1], dtype=torch.long, device=actions.device
        )
        action_features = action_features + action_head.position_embedding(
            position_ids
        ).unsqueeze(0)

    state_action_embeddings = torch.cat((state_features, action_features), dim=1)
    if action_head.config.use_alternate_vl_dit:
        model_output = action_head.model(
            hidden_states=state_action_embeddings,
            encoder_hidden_states=backbone_features,
            timestep=model_timesteps,
            image_mask=backbone_output.image_mask,
            backbone_attention_mask=backbone_output.backbone_attention_mask,
        )
    else:
        model_output = action_head.model(
            hidden_states=state_action_embeddings,
            encoder_hidden_states=backbone_features,
            timestep=model_timesteps,
        )
    prediction = action_head.action_decoder(model_output, embodiment_id)
    return prediction[:, -action_head.action_horizon :]


@torch.no_grad()
def sample_training_time_actions(
    action_head: Any,
    *,
    backbone_features: Tensor,
    state_features: Tensor,
    embodiment_id: Tensor,
    backbone_output: Any,
    previous_action_chunk: Tensor | np.ndarray,
    inference_delay: int,
    num_steps: int,
    noise: Tensor | np.ndarray | None = None,
) -> Tensor:
    """Sample a chunk using the prefix conditioning learned during training."""
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    sampling_horizon = int(action_head.config.action_horizon)
    action_dim = int(action_head.action_dim)
    if not 0 <= inference_delay < sampling_horizon:
        raise ValueError(
            "inference_delay must satisfy 0 <= delay < sampling horizon; got "
            f"{inference_delay} for {sampling_horizon}"
        )
    batch_size = backbone_features.shape[0]
    expected_shape = (batch_size, sampling_horizon, action_dim)
    previous_actions = torch.as_tensor(
        previous_action_chunk,
        dtype=backbone_features.dtype,
        device=backbone_features.device,
    )
    if previous_actions.ndim == 2:
        previous_actions = previous_actions.unsqueeze(0)
    if tuple(previous_actions.shape) != expected_shape:
        raise ValueError(
            f"previous_action_chunk must have shape {expected_shape}, got "
            f"{tuple(previous_actions.shape)}"
        )
    if noise is None:
        actions = torch.randn(
            expected_shape,
            dtype=backbone_features.dtype,
            device=backbone_features.device,
        )
    else:
        actions = torch.as_tensor(
            noise,
            dtype=backbone_features.dtype,
            device=backbone_features.device,
        )
        if tuple(actions.shape) != expected_shape:
            raise ValueError(
                f"noise must have shape {expected_shape}, got {tuple(actions.shape)}"
            )

    prefix_mask = (
        torch.arange(sampling_horizon, device=actions.device)[None, :] < inference_delay
    )
    delta_time = 1.0 / num_steps
    for step in range(num_steps):
        forward_time = step / float(num_steps)
        token_time = torch.full(
            (batch_size, sampling_horizon),
            forward_time,
            dtype=torch.float32,
            device=actions.device,
        )
        # GR00T's forward flow is noise -> clean, so t=1 denotes a clean
        # teacher-forced prefix.  Reinsert the prefix before every Euler step.
        token_time = torch.where(prefix_mask, torch.ones_like(token_time), token_time)
        actions = torch.where(prefix_mask[:, :, None], previous_actions, actions)
        velocity = _predict_velocity(
            action_head,
            actions=actions,
            forward_time=token_time,
            backbone_features=backbone_features,
            state_features=state_features,
            embodiment_id=embodiment_id,
            backbone_output=backbone_output,
        )
        actions = actions + delta_time * velocity
        actions = torch.where(prefix_mask[:, :, None], previous_actions, actions)
    return actions.float()


@torch.no_grad()
def sample_standard_actions(
    action_head: Any,
    *,
    backbone_features: Tensor,
    state_features: Tensor,
    embodiment_id: Tensor,
    backbone_output: Any,
    num_steps: int,
    noise: Tensor | np.ndarray | None = None,
) -> Tensor:
    """Sample an ordinary GR00T chunk while exposing its normalized tensor."""
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    sampling_horizon = int(action_head.config.action_horizon)
    action_dim = int(action_head.action_dim)
    batch_size = backbone_features.shape[0]
    shape = (batch_size, sampling_horizon, action_dim)
    if noise is None:
        actions = torch.randn(
            shape,
            dtype=backbone_features.dtype,
            device=backbone_features.device,
        )
    else:
        actions = torch.as_tensor(
            noise,
            dtype=backbone_features.dtype,
            device=backbone_features.device,
        )
        if tuple(actions.shape) != shape:
            raise ValueError(
                f"noise must have shape {shape}, got {tuple(actions.shape)}"
            )

    delta_time = 1.0 / num_steps
    for step in range(num_steps):
        forward_time = torch.tensor(
            step / float(num_steps), device=actions.device, dtype=torch.float32
        )
        velocity = _predict_velocity(
            action_head,
            actions=actions,
            forward_time=forward_time,
            backbone_features=backbone_features,
            state_features=state_features,
            embodiment_id=embodiment_id,
            backbone_output=backbone_output,
        )
        actions = actions + delta_time * velocity
    return actions.float()


@torch.no_grad()
def sample_realtime_actions(
    action_head: Any,
    *,
    backbone_features: Tensor,
    state_features: Tensor,
    embodiment_id: Tensor,
    backbone_output: Any,
    previous_action_chunk: Tensor | np.ndarray,
    inference_delay: int,
    execute_horizon: int,
    effective_action_horizon: int,
    prefix_attention_schedule: PrefixAttentionSchedule = "exp",
    max_guidance_weight: float = 5.0,
    num_steps: int,
    noise: Tensor | np.ndarray | None = None,
) -> Tensor:
    """Sample a normalized GR00T chunk with RTC endpoint VJP guidance."""
    sampling_horizon = int(action_head.config.action_horizon)
    action_dim = int(action_head.action_dim)
    validate_rtc_parameters(
        inference_delay=inference_delay,
        execute_horizon=execute_horizon,
        effective_action_horizon=effective_action_horizon,
        sampling_action_horizon=sampling_horizon,
        num_steps=num_steps,
        max_guidance_weight=max_guidance_weight,
    )

    batch_size = backbone_features.shape[0]
    expected_shape = (batch_size, sampling_horizon, action_dim)
    previous_actions = torch.as_tensor(
        previous_action_chunk,
        dtype=backbone_features.dtype,
        device=backbone_features.device,
    )
    if previous_actions.ndim == 2:
        previous_actions = previous_actions.unsqueeze(0)
    if tuple(previous_actions.shape) != expected_shape:
        raise ValueError(
            f"previous_action_chunk must have shape {expected_shape}, got "
            f"{tuple(previous_actions.shape)}"
        )

    if noise is None:
        actions = torch.randn(
            expected_shape,
            dtype=backbone_features.dtype,
            device=backbone_features.device,
        )
    else:
        actions = torch.as_tensor(
            noise,
            dtype=backbone_features.dtype,
            device=backbone_features.device,
        )
        if tuple(actions.shape) != expected_shape:
            raise ValueError(
                f"noise must have shape {expected_shape}, got {tuple(actions.shape)}"
            )

    overlap_horizon = effective_action_horizon - execute_horizon
    weights = get_prefix_weights(
        inference_delay,
        overlap_horizon,
        sampling_horizon,
        prefix_attention_schedule,
        device=actions.device,
        dtype=actions.dtype,
    )[None, :, None]
    delta_time = torch.tensor(1.0 / num_steps, device=actions.device)
    maximum_guidance = torch.tensor(max_guidance_weight, device=actions.device)

    for step in range(num_steps):
        forward_time = torch.tensor(
            step / float(num_steps), device=actions.device, dtype=torch.float32
        )
        with torch.enable_grad():
            differentiable_actions = actions.detach().clone().requires_grad_(True)
            velocity = _predict_velocity(
                action_head,
                actions=differentiable_actions,
                forward_time=forward_time,
                backbone_features=backbone_features,
                state_features=state_features,
                embodiment_id=embodiment_id,
                backbone_output=backbone_output,
            )
            clean_actions = differentiable_actions + (1 - forward_time) * velocity
            endpoint_error = (previous_actions - clean_actions) * weights
            correction = torch.autograd.grad(
                outputs=clean_actions,
                inputs=differentiable_actions,
                grad_outputs=endpoint_error,
                retain_graph=False,
                create_graph=False,
            )[0]

        inverse_r_squared = (forward_time.square() + (1 - forward_time).square()) / (
            1 - forward_time
        ).square()
        coefficient = torch.nan_to_num(
            (1 - forward_time) / forward_time,
            posinf=max_guidance_weight,
        )
        guidance = torch.minimum(coefficient * inverse_r_squared, maximum_guidance)
        corrected_velocity = velocity.detach() + guidance * correction.detach()
        actions = differentiable_actions.detach() + delta_time * corrected_velocity

    return actions.float()
