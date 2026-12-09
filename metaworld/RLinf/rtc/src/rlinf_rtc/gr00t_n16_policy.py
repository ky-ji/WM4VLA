"""GR00T N1.6 policy adapter exposing RTC-guided MetaWorld action chunks."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from rlinf_rtc.common import (
    PrefixAttentionSchedule,
    compose_execution_chunk,
    shift_chunk,
)
from rlinf_rtc.gr00t_n16_model import (
    sample_realtime_actions,
    sample_standard_actions,
    sample_training_time_actions,
    validate_rtc_parameters,
)


@dataclass(frozen=True)
class _PreparedContext:
    """Processed observation data shared by ordinary and RTC sampling."""

    backbone_features: Tensor
    state_features: Tensor
    embodiment_id: Tensor
    backbone_output: Any
    states: list[dict[str, np.ndarray]]


def _rec_to_dtype(value: Any, dtype: torch.dtype) -> Any:
    """Match the official policy's recursive floating-point dtype conversion."""
    if isinstance(value, torch.Tensor) and torch.is_floating_point(value):
        return value.to(dtype=dtype)
    if isinstance(value, dict) or hasattr(value, "items"):
        return {key: _rec_to_dtype(item, dtype) for key, item in value.items()}
    if isinstance(value, list):
        return [_rec_to_dtype(item, dtype) for item in value]
    return value


def _combine_metaworld_actions(actions: dict[str, Any]) -> np.ndarray:
    """Combine decoded GR00T action modalities into MetaWorld's 4D command."""
    missing = {"eef_delta", "gripper"} - set(actions)
    if missing:
        raise KeyError(f"GR00T action is missing keys: {sorted(missing)}")
    eef_delta = np.asarray(actions["eef_delta"], dtype=np.float32)
    gripper = np.asarray(actions["gripper"], dtype=np.float32)
    if eef_delta.ndim != 3 or eef_delta.shape[0] != 1 or eef_delta.shape[-1] != 3:
        raise ValueError(
            f"eef_delta must have shape [1, horizon, 3], got {eef_delta.shape}"
        )
    if gripper.ndim != 3 or gripper.shape[0] != 1 or gripper.shape[-1] != 1:
        raise ValueError(
            f"gripper must have shape [1, horizon, 1], got {gripper.shape}"
        )
    if eef_delta.shape[1] != gripper.shape[1]:
        raise ValueError(
            "GR00T action horizons do not match: "
            f"{eef_delta.shape[1]} != {gripper.shape[1]}"
        )
    return np.concatenate([eef_delta[0], gripper[0]], axis=-1)


class GR00TN16RTCPolicy:
    """Wrap the official GR00T policy with stateful inference-time RTC sampling."""

    def __init__(
        self,
        policy: Any,
        *,
        effective_action_horizon: int,
        inference_delay: int,
        execute_horizon: int,
        num_steps: int | None = None,
        prefix_attention_schedule: PrefixAttentionSchedule = "exp",
        max_guidance_weight: float = 5.0,
    ) -> None:
        self._policy = policy
        self._model = policy.model
        self._action_head = self._model.action_head
        self._effective_action_horizon = int(effective_action_horizon)
        self._inference_delay = int(inference_delay)
        self._execute_horizon = int(execute_horizon)
        self._num_steps = int(
            num_steps
            if num_steps is not None
            else self._action_head.num_inference_timesteps
        )
        self._prefix_attention_schedule = prefix_attention_schedule
        self._max_guidance_weight = float(max_guidance_weight)
        self._sampling_action_horizon = int(self._action_head.config.action_horizon)

        validate_rtc_parameters(
            inference_delay=self._inference_delay,
            execute_horizon=self._execute_horizon,
            effective_action_horizon=self._effective_action_horizon,
            sampling_action_horizon=self._sampling_action_horizon,
            num_steps=self._num_steps,
            max_guidance_weight=self._max_guidance_weight,
        )

        # RTC differentiates only with respect to the noisy action tensor.
        self._model.requires_grad_(False)
        self._model.eval()
        self._previous_normalized: np.ndarray | None = None
        self._previous_environment: np.ndarray | None = None

    @property
    def effective_action_horizon(self) -> int:
        """Return the processor-visible action horizon used for temporal alignment."""
        return self._effective_action_horizon

    @property
    def sampling_action_horizon(self) -> int:
        """Return the padded action horizon used inside the N1.6 flow model."""
        return self._sampling_action_horizon

    @property
    def num_steps(self) -> int:
        """Return the number of Euler flow steps used by this adapter."""
        return self._num_steps

    def reset(self) -> None:
        """Clear the previous plan at the start of an episode."""
        self._previous_normalized = None
        self._previous_environment = None

    def _prepare_context(self, observation: dict[str, Any]) -> _PreparedContext:
        """Apply official preprocessing and compute the frozen visual-language context."""
        from gr00t.data.types import MessageType

        self._policy.check_observation(observation)
        unbatched_observations = self._policy._unbatch_observation(observation)
        if len(unbatched_observations) != 1:
            raise ValueError(
                "GR00T MetaWorld RTC currently requires batch size 1, got "
                f"{len(unbatched_observations)}"
            )

        processed_inputs = []
        states = []
        for item in unbatched_observations:
            step_data = self._policy._to_vla_step_data(item)
            states.append(step_data.states)
            messages = [{"type": MessageType.EPISODE_STEP.value, "content": step_data}]
            processed_inputs.append(self._policy.processor(messages))

        collated_inputs = self._policy.collate_fn(processed_inputs)
        collated_inputs = _rec_to_dtype(collated_inputs, dtype=torch.bfloat16)
        with torch.no_grad():
            backbone_inputs, action_inputs = self._model.prepare_input(
                **collated_inputs
            )
            backbone_output = self._model.backbone(backbone_inputs)
            features = self._action_head._encode_features(
                backbone_output, action_inputs
            )
        return _PreparedContext(
            backbone_features=features.backbone_features,
            state_features=features.state_features,
            embodiment_id=action_inputs.embodiment_id,
            backbone_output=backbone_output,
            states=states,
        )

    def _decode_actions(
        self, normalized_actions: Tensor, states: list[dict[str, np.ndarray]]
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Decode normalized model actions and return both modality and 4D forms."""
        batched_states = {
            key: np.stack([state[key] for state in states], axis=0)
            for key in self._policy.modality_configs["state"].modality_keys
        }
        decoded = self._policy.processor.decode_action(
            normalized_actions.detach().float().cpu().numpy(),
            self._policy.embodiment_tag,
            batched_states,
        )
        decoded = {
            key: np.asarray(value, dtype=np.float32) for key, value in decoded.items()
        }
        environment_actions = _combine_metaworld_actions(decoded)
        if environment_actions.shape[0] != self._effective_action_horizon:
            raise ValueError(
                "decoded GR00T horizon does not match checkpoint processor contract: "
                f"{environment_actions.shape[0]} != {self._effective_action_horizon}"
            )
        if not np.isfinite(environment_actions).all():
            raise ValueError("GR00T returned a non-finite action")
        return decoded, environment_actions

    def _sample_standard(self, context: _PreparedContext) -> tuple[Tensor, np.ndarray]:
        normalized = sample_standard_actions(
            self._action_head,
            backbone_features=context.backbone_features,
            state_features=context.state_features,
            embodiment_id=context.embodiment_id,
            backbone_output=context.backbone_output,
            num_steps=self._num_steps,
        )
        _, environment = self._decode_actions(normalized, context.states)
        return normalized, environment

    def _sample_realtime(self, context: _PreparedContext) -> tuple[Tensor, np.ndarray]:
        if self._previous_normalized is None:
            raise RuntimeError(
                "RTC previous normalized action chunk is not initialized"
            )
        normalized = sample_realtime_actions(
            self._action_head,
            backbone_features=context.backbone_features,
            state_features=context.state_features,
            embodiment_id=context.embodiment_id,
            backbone_output=context.backbone_output,
            previous_action_chunk=self._previous_normalized,
            inference_delay=self._inference_delay,
            execute_horizon=self._execute_horizon,
            effective_action_horizon=self._effective_action_horizon,
            prefix_attention_schedule=self._prefix_attention_schedule,
            max_guidance_weight=self._max_guidance_weight,
            num_steps=self._num_steps,
        )
        _, environment = self._decode_actions(normalized, context.states)
        return normalized, environment

    def get_action(
        self, observation: dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Return the next executable RTC chunk through the official Policy API."""
        started_at = time.monotonic()
        context = self._prepare_context(observation)
        initialization_ms = 0.0
        if self._previous_normalized is None:
            initialization_started_at = time.monotonic()
            initial_normalized, initial_environment = self._sample_standard(context)
            initialization_ms = (time.monotonic() - initialization_started_at) * 1000
            self._previous_normalized = initial_normalized.cpu().numpy()
            self._previous_environment = initial_environment

        assert self._previous_environment is not None
        next_normalized, next_environment = self._sample_realtime(context)
        execution = compose_execution_chunk(
            self._previous_environment,
            next_environment,
            self._inference_delay,
            self._execute_horizon,
        )
        self._previous_normalized = shift_chunk(
            next_normalized.cpu().numpy(), self._execute_horizon, axis=1
        )
        self._previous_environment = shift_chunk(
            next_environment, self._execute_horizon
        )

        actions = {
            "eef_delta": execution[None, :, :3],
            "gripper": execution[None, :, 3:4],
        }
        info = {
            "rtc": {
                "inference_delay": self._inference_delay,
                "execute_horizon": self._execute_horizon,
                "effective_action_horizon": self._effective_action_horizon,
                "sampling_action_horizon": self._sampling_action_horizon,
                "num_steps": self._num_steps,
                "prefix_attention_schedule": self._prefix_attention_schedule,
                "max_guidance_weight": self._max_guidance_weight,
            },
            "policy_timing": {
                "infer_ms": (time.monotonic() - started_at) * 1000,
                "initialization_ms": initialization_ms,
            },
        }
        return actions, info


class GR00TN16TrainingTimeRTCPolicy(GR00TN16RTCPolicy):
    """GR00T policy adapter for checkpoints trained with prefix conditioning."""

    def _sample_realtime(self, context: _PreparedContext) -> tuple[Tensor, np.ndarray]:
        """Sample without VJP guidance, using the learned RTC prefix path."""
        if self._previous_normalized is None:
            raise RuntimeError(
                "RTC previous normalized action chunk is not initialized"
            )
        normalized = sample_training_time_actions(
            self._action_head,
            backbone_features=context.backbone_features,
            state_features=context.state_features,
            embodiment_id=context.embodiment_id,
            backbone_output=context.backbone_output,
            previous_action_chunk=self._previous_normalized,
            inference_delay=self._inference_delay,
            num_steps=self._num_steps,
        )
        _, environment = self._decode_actions(normalized, context.states)
        return normalized, environment
