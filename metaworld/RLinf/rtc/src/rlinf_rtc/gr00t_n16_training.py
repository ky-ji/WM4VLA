"""Training-time RTC loss adapter for the official GR00T N1.6 action head.

The released GR00T package is intentionally left untouched.  The launcher in
``rtc/scripts`` installs :func:`patch_gr00t_training_time_rtc` before importing
the official fine-tuning entry point, so ordinary GR00T SFT checkpoints remain
compatible with the upstream trainer and checkpoint format.
"""

from __future__ import annotations

import os
from typing import Any, Literal

import torch
from torch import Tensor

DelayDistribution = Literal["uniform", "exponential"]


def validate_training_time_rtc_config(
    *,
    enabled: bool,
    max_delay: int,
    delay_distribution: str,
    action_horizon: int | None = None,
) -> None:
    """Validate the training-time RTC configuration.

    ``max_delay`` is an exclusive upper bound: ``5`` samples delays in
    ``[0, 5)``.  Keeping this convention identical to the Pi0.5 adapter avoids
    comparing runs with different delay distributions.
    """
    if max_delay < 0:
        raise ValueError(f"max_delay must be non-negative, got {max_delay}")
    if delay_distribution not in ("uniform", "exponential"):
        raise ValueError(
            "delay_distribution must be uniform or exponential, got "
            f"{delay_distribution!r}"
        )
    if enabled and max_delay == 0:
        raise ValueError("max_delay must be positive when training-time RTC is enabled")
    if action_horizon is not None and max_delay > action_horizon:
        raise ValueError(
            f"max_delay must not exceed action horizon {action_horizon}, got {max_delay}"
        )


def sample_training_time_rtc_delays(
    batch_size: int,
    max_delay: int,
    delay_distribution: DelayDistribution,
    *,
    device: torch.device | str,
) -> Tensor:
    """Sample one integer prefix length per training example."""
    if batch_size < 0:
        raise ValueError(f"batch_size must be non-negative, got {batch_size}")
    validate_training_time_rtc_config(
        enabled=True,
        max_delay=max_delay,
        delay_distribution=delay_distribution,
    )
    if delay_distribution == "uniform":
        return torch.randint(max_delay, (batch_size,), device=device)

    # Kinetix uses a softmax over descending integer weights.  The largest
    # prefix is intentionally the least likely one.
    weights = torch.arange(max_delay - 1, -1, -1, device=device, dtype=torch.float32)
    probabilities = torch.softmax(weights, dim=0)
    return torch.multinomial(probabilities, batch_size, replacement=True)


def prepare_training_time_rtc_flow(
    actions: Tensor,
    noise: Tensor,
    time: Tensor,
    delays: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Hard-condition the clean prefix and return token times and its mask.

    GR00T's flow convention uses ``t=0`` for noise and ``t=1`` for the clean
    action.  Therefore the RTC prefix receives token time ``1`` while the
    postfix keeps the sampled batch time.  The caller should mask the prefix
    out of the regression loss.
    """
    if actions.shape != noise.shape:
        raise ValueError(
            f"actions and noise must match, got {actions.shape} and {noise.shape}"
        )
    if actions.ndim != 3:
        raise ValueError(f"actions must have shape [B, H, D], got {actions.shape}")
    batch_size, horizon, _ = actions.shape
    if tuple(time.shape) != (batch_size,):
        raise ValueError(f"time must have shape [{batch_size}], got {time.shape}")
    if tuple(delays.shape) != (batch_size,):
        raise ValueError(f"delays must have shape [{batch_size}], got {delays.shape}")
    if torch.any(delays < 0) or torch.any(delays > horizon):
        raise ValueError(f"delays must be in [0, {horizon}], got {delays}")

    prefix_mask = (
        torch.arange(horizon, device=actions.device)[None, :] < delays[:, None]
    )
    token_time = time[:, None].expand(-1, horizon).clone()
    token_time = torch.where(prefix_mask, torch.ones_like(token_time), token_time)
    flow_actions = (1 - time[:, None, None]) * noise + time[:, None, None] * actions
    flow_actions = torch.where(prefix_mask[:, :, None], actions, flow_actions)
    return flow_actions, token_time, prefix_mask


def masked_postfix_mean(
    loss: Tensor, action_mask: Tensor, prefix_mask: Tensor
) -> Tensor:
    """Average elementwise loss over valid postfix action dimensions only."""
    if action_mask.shape != loss.shape:
        raise ValueError(
            f"action_mask must match loss, got {action_mask.shape} and {loss.shape}"
        )
    if prefix_mask.shape != loss.shape[:2]:
        raise ValueError(
            f"prefix_mask must have shape {loss.shape[:2]}, got {prefix_mask.shape}"
        )
    postfix_mask = action_mask * (~prefix_mask[:, :, None]).to(action_mask.dtype)
    return (loss * postfix_mask).sum() / postfix_mask.sum().clamp_min(1.0)


def _encode_actions_with_tokenwise_time(
    action_head: Any,
    actions: Tensor,
    timesteps: Tensor,
    embodiment_id: Tensor,
) -> Tensor:
    """Run GR00T's action encoder with one time value per action token."""
    encoder = action_head.action_encoder
    if timesteps.ndim != 2 or timesteps.shape[:2] != actions.shape[:2]:
        raise ValueError(
            "tokenwise timesteps must have shape [B, H], got "
            f"{timesteps.shape} for actions {actions.shape}"
        )
    action_features = encoder.W1(actions, embodiment_id)
    time_features = encoder.pos_encoding(timesteps).to(dtype=action_features.dtype)
    action_features = torch.cat((action_features, time_features), dim=-1)
    action_features = encoder.W2(action_features, embodiment_id)
    action_features = action_features * torch.sigmoid(action_features)
    return encoder.W3(action_features, embodiment_id)


def training_time_rtc_forward(
    action_head: Any, backbone_output: Any, action_input: Any
) -> dict[str, Tensor]:
    """Compute GR00T's flow loss with training-time RTC prefix conditioning."""
    action_head.set_frozen_modules_to_eval_mode()
    backbone_output = action_head.process_backbone_output(backbone_output)
    vl_embeds = backbone_output.backbone_features
    embodiment_id = action_input.embodiment_id
    state_features = action_head.state_encoder(action_input.state, embodiment_id)

    if action_head.state_dropout_prob > 0:
        do_dropout = (
            torch.rand(state_features.shape[0], device=state_features.device)
            < action_head.state_dropout_prob
        )[:, None, None].to(dtype=state_features.dtype)
        state_features = (
            state_features * (1 - do_dropout) + action_head.mask_token * do_dropout
        )
    if action_head.training and action_head.state_additive_noise_scale > 0:
        state_features = (
            state_features
            + torch.randn_like(state_features) * action_head.state_additive_noise_scale
        )

    actions = action_input.action
    noise = torch.randn_like(actions)
    base_time = action_head.sample_time(actions.shape[0], actions.device, actions.dtype)
    max_delay = int(os.environ.get("GR00T_TRAINING_TIME_RTC_MAX_DELAY", "0"))
    distribution = os.environ.get(
        "GR00T_TRAINING_TIME_RTC_DELAY_DISTRIBUTION", "exponential"
    )
    validate_training_time_rtc_config(
        enabled=True,
        max_delay=max_delay,
        delay_distribution=distribution,
        action_horizon=actions.shape[1],
    )
    delays = sample_training_time_rtc_delays(
        actions.shape[0], max_delay, distribution, device=actions.device
    )
    noisy_trajectory, token_time, prefix_mask = prepare_training_time_rtc_flow(
        actions, noise, base_time, delays
    )
    token_timesteps = (token_time * action_head.num_timestep_buckets).long()
    model_timesteps = (base_time * action_head.num_timestep_buckets).long()
    action_features = _encode_actions_with_tokenwise_time(
        action_head, noisy_trajectory, token_timesteps, embodiment_id
    )
    if action_head.config.add_pos_embed:
        pos_ids = torch.arange(
            action_features.shape[1], dtype=torch.long, device=vl_embeds.device
        )
        action_features = action_features + action_head.position_embedding(
            pos_ids
        ).unsqueeze(0)

    sa_embs = torch.cat((state_features, action_features), dim=1)
    if action_head.config.use_alternate_vl_dit:
        model_output, _ = action_head.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embeds,
            encoder_attention_mask=backbone_output.backbone_attention_mask,
            timestep=model_timesteps,
            return_all_hidden_states=True,
            image_mask=backbone_output.image_mask,
            backbone_attention_mask=backbone_output.backbone_attention_mask,
        )
    else:
        model_output, _ = action_head.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embeds,
            encoder_attention_mask=backbone_output.backbone_attention_mask,
            timestep=model_timesteps,
            return_all_hidden_states=True,
        )

    prediction = action_head.action_decoder(model_output, embodiment_id)
    prediction = prediction[:, -actions.shape[1] :]
    velocity_target = actions - noise
    action_loss = torch.nn.functional.mse_loss(
        prediction, velocity_target, reduction="none"
    )
    loss = masked_postfix_mean(action_loss, action_input.action_mask, prefix_mask)
    postfix_action_mask = action_input.action_mask * (~prefix_mask[:, :, None]).to(
        action_input.action_mask.dtype
    )
    return {
        "loss": loss,
        "action_loss": action_loss * postfix_action_mask,
        "action_mask": postfix_action_mask,
        "backbone_features": vl_embeds,
        "state_features": state_features,
    }


def patch_gr00t_training_time_rtc() -> None:
    """Patch the installed GR00T N1.6 action head when RTC is enabled."""
    enabled = os.environ.get("GR00T_TRAINING_TIME_RTC_ENABLED", "0") == "1"
    max_delay = int(os.environ.get("GR00T_TRAINING_TIME_RTC_MAX_DELAY", "0"))
    distribution = os.environ.get(
        "GR00T_TRAINING_TIME_RTC_DELAY_DISTRIBUTION", "exponential"
    )
    validate_training_time_rtc_config(
        enabled=enabled,
        max_delay=max_delay,
        delay_distribution=distribution,
    )
    if not enabled:
        return

    from gr00t.model.gr00t_n1d6 import gr00t_n1d6

    if getattr(gr00t_n1d6.Gr00tN1d6ActionHead, "_rlinf_training_time_rtc", False):
        return

    def forward(self, backbone_output, action_input):
        return training_time_rtc_forward(self, backbone_output, action_input)

    gr00t_n1d6.Gr00tN1d6ActionHead.forward = forward
    gr00t_n1d6.Gr00tN1d6ActionHead._rlinf_training_time_rtc = True


def patch_gr00t_training_scheduler() -> None:
    """Keep the LR schedule continuous across the SFT/RTC phase boundary."""
    total_steps = int(os.environ.get("GR00T_TRAINING_TOTAL_STEPS", "0"))
    if total_steps <= 0:
        return

    from gr00t.experiment.trainer import Gr00tTrainer

    if getattr(Gr00tTrainer, "_rlinf_total_steps_scheduler", False):
        return
    original_create_scheduler = Gr00tTrainer.create_scheduler

    def create_scheduler(self, num_training_steps, optimizer=None):
        del num_training_steps
        return original_create_scheduler(self, total_steps, optimizer)

    Gr00tTrainer.create_scheduler = create_scheduler
    Gr00tTrainer._rlinf_total_steps_scheduler = True


def patch_gr00t_explicit_resume() -> None:
    """Make the official trainer honor the phase checkpoint selected by the launcher."""
    resume_dir = os.environ.get("GR00T_RESUME_DIR", "")
    if not resume_dir:
        return

    from gr00t.experiment.trainer import Gr00tTrainer

    if getattr(Gr00tTrainer, "_rlinf_explicit_resume", False):
        return
    original_train = Gr00tTrainer.train

    def train(self, resume_from_checkpoint=None, **kwargs):
        del resume_from_checkpoint
        return original_train(self, resume_from_checkpoint=resume_dir, **kwargs)

    Gr00tTrainer.train = train
    Gr00tTrainer._rlinf_explicit_resume = True
