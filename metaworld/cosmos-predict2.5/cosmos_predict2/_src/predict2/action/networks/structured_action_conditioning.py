# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structured, zero-initialized conditioning for DreamDojo union actions.

The legacy ActionChunk path consumes four flattened 384-dimensional union
action tokens.  This module adds an explicitly structured view of the same
input without changing that legacy path: it restores six ``[action, valid]``
slots, hard-masks invalid slots, and produces additive residuals whose output
heads are initialized to exactly zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
import torch.nn as nn

from wm4vla.configs.wm_conditioning import (
    DREAMDOJO_METAWORLD_ACTION_CHUNK_LEN,
    METAWORLD_ACTION_SLOT_DIM,
)


DREAMDOJO_UNION_TOKEN_COUNT: Final = 4
DREAMDOJO_UNION_ACTION_DIM: Final = 384
DREAMDOJO_STRUCTURED_SLICE_START: Final = 169
DREAMDOJO_STRUCTURED_SLICE_END: Final = 179
DREAMDOJO_STRUCTURED_SLOT_COUNT: Final = DREAMDOJO_METAWORLD_ACTION_CHUNK_LEN
DREAMDOJO_STRUCTURED_SLOT_DIM: Final = METAWORLD_ACTION_SLOT_DIM
DREAMDOJO_STRUCTURED_TOKEN_COUNT: Final = DREAMDOJO_STRUCTURED_SLOT_COUNT // 2

STRUCTURED_CONDITIONING_MODES: Final = frozenset(
    {
        "none",
        "delay_adaln",
        "action_adaln",
        "action_crossattn",
        "hybrid",
    }
)


@dataclass(frozen=True)
class StructuredConditioningResiduals:
    """Optional additive residuals emitted by a conditioning mode."""

    adaln_d: torch.Tensor | None = None
    adaln_3d: torch.Tensor | None = None
    crossattn_context: torch.Tensor | None = None


def restore_structured_action_slots(union_action: torch.Tensor) -> torch.Tensor:
    """Restore packed ``[B, 4, 384]`` union actions to ``[B, 6, 5]`` slots."""

    if not isinstance(union_action, torch.Tensor):
        raise TypeError(f"union_action must be a torch.Tensor, got {type(union_action).__name__}")
    expected_shape = (DREAMDOJO_UNION_TOKEN_COUNT, DREAMDOJO_UNION_ACTION_DIM)
    if union_action.ndim != 3 or tuple(union_action.shape[1:]) != expected_shape:
        raise ValueError(
            "union_action must have shape "
            f"[B, {DREAMDOJO_UNION_TOKEN_COUNT}, {DREAMDOJO_UNION_ACTION_DIM}], "
            f"got {tuple(union_action.shape)}"
        )
    if not torch.is_floating_point(union_action):
        raise TypeError(f"union_action must use a floating dtype, got {union_action.dtype}")

    stale_tail = union_action[
        ...,
        DREAMDOJO_STRUCTURED_TOKEN_COUNT:,
        DREAMDOJO_STRUCTURED_SLICE_START:DREAMDOJO_STRUCTURED_SLICE_END,
    ]
    if torch.count_nonzero(stale_tail).item() != 0:
        raise ValueError(
            "DreamDojo six-slot conditioning requires the fourth union action "
            "token reserved slice to be zero; found stale 8-slot action data"
        )

    paired_slots = union_action[
        ..., :DREAMDOJO_STRUCTURED_TOKEN_COUNT,
        DREAMDOJO_STRUCTURED_SLICE_START:DREAMDOJO_STRUCTURED_SLICE_END,
    ]
    return paired_slots.reshape(
        union_action.shape[0],
        DREAMDOJO_STRUCTURED_SLOT_COUNT,
        DREAMDOJO_STRUCTURED_SLOT_DIM,
    )


def add_residual_to_last_latent(base: torch.Tensor, residual: torch.Tensor | None) -> torch.Tensor:
    """Add ``[B, D]`` to only the final token of a ``[B, T, D]`` tensor."""

    if residual is None:
        return base
    if base.ndim != 3 or base.shape[1] < 1:
        raise ValueError(f"base must have non-empty shape [B, T, D], got {tuple(base.shape)}")
    expected_shape = (base.shape[0], base.shape[2])
    if residual.ndim != 2 or tuple(residual.shape) != expected_shape:
        raise ValueError(f"residual must have shape {expected_shape}, got {tuple(residual.shape)}")

    if base.shape[1] == 1:
        return base + residual.unsqueeze(1)
    return torch.cat([base[:, :-1], base[:, -1:] + residual.unsqueeze(1)], dim=1)


def add_residual_to_last_context_token(
    context: torch.Tensor, residual: torch.Tensor | None
) -> torch.Tensor:
    """Merge ``[B, C]`` into one existing final context token, preserving length."""

    return add_residual_to_last_latent(context, residual)


class StructuredActionConditioner(nn.Module):
    """Encode DreamDojo action slots and emit zero-initialized residuals.

    ``hybrid`` uses structured action features for both AdaLN and cross-attention.
    When an explicit delay scalar is supplied, its feature is additionally added
    to the hybrid AdaLN feature.  ``delay_adaln`` requires that scalar; the pure
    action modes do not consume it.
    """

    def __init__(
        self,
        *,
        model_dim: int,
        context_dim: int,
        hidden_dim: int = 256,
        mode: str = "none",
    ) -> None:
        super().__init__()
        if mode not in STRUCTURED_CONDITIONING_MODES:
            choices = ", ".join(sorted(STRUCTURED_CONDITIONING_MODES))
            raise ValueError(f"Unsupported structured conditioning mode {mode!r}; expected one of: {choices}")
        if model_dim <= 0 or context_dim <= 0 or hidden_dim <= 0:
            raise ValueError(
                "model_dim, context_dim, and hidden_dim must all be positive, "
                f"got {(model_dim, context_dim, hidden_dim)}"
            )

        self.mode = mode
        self.model_dim = model_dim
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim

        uses_action = mode in {"action_adaln", "action_crossattn", "hybrid"}
        uses_adaln = mode in {"delay_adaln", "action_adaln", "hybrid"}
        uses_crossattn = mode in {"action_crossattn", "hybrid"}
        uses_delay = mode in {"delay_adaln", "hybrid"}

        if uses_action:
            # Position is injected before the non-linearity so masked pooling
            # remains sensitive to which valid action occupies which slot.
            self.slot_input = nn.Linear(DREAMDOJO_STRUCTURED_SLOT_DIM, hidden_dim)
            self.slot_position_embedding = nn.Parameter(
                torch.empty(1, DREAMDOJO_STRUCTURED_SLOT_COUNT, hidden_dim)
            )
            self.slot_activation = nn.GELU(approximate="tanh")
            self.slot_output = nn.Linear(hidden_dim, hidden_dim)
            self.slot_norm = nn.LayerNorm(hidden_dim)
        else:
            self.slot_input = None
            self.register_parameter("slot_position_embedding", None)
            self.slot_activation = None
            self.slot_output = None
            self.slot_norm = None

        if uses_delay:
            self.delay_encoder = nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.GELU(approximate="tanh"),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
        else:
            self.delay_encoder = None

        if uses_adaln:
            self.adaln_d_head = nn.Linear(hidden_dim, model_dim)
            self.adaln_3d_head = nn.Linear(hidden_dim, model_dim * 3)
        else:
            self.adaln_d_head = None
            self.adaln_3d_head = None

        if uses_crossattn:
            self.crossattn_context_head = nn.Linear(hidden_dim, context_dim)
        else:
            self.crossattn_context_head = None

        self.reset_parameters()

    @staticmethod
    def _zero_linear(layer: nn.Linear) -> None:
        nn.init.zeros_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)

    def reset_parameters(self) -> None:
        """Initialize encoders normally and every additive output head to zero."""

        if self.slot_input is not None:
            assert self.slot_position_embedding is not None
            assert self.slot_output is not None
            assert self.slot_norm is not None
            self.slot_input.reset_parameters()
            nn.init.normal_(self.slot_position_embedding, std=0.02)
            self.slot_output.reset_parameters()
            self.slot_norm.reset_parameters()

        if self.delay_encoder is not None:
            for layer in self.delay_encoder:
                if hasattr(layer, "reset_parameters"):
                    layer.reset_parameters()

        if self.adaln_d_head is not None:
            self._zero_linear(self.adaln_d_head)
        if self.adaln_3d_head is not None:
            self._zero_linear(self.adaln_3d_head)
        if self.crossattn_context_head is not None:
            self._zero_linear(self.crossattn_context_head)

    def encode_action(self, union_action: torch.Tensor) -> torch.Tensor:
        """Return one order-sensitive, hard-masked feature per batch item."""

        if self.slot_input is None or self.slot_output is None or self.slot_norm is None:
            raise RuntimeError(f"Mode {self.mode!r} does not use structured action features")
        assert self.slot_activation is not None
        assert self.slot_position_embedding is not None

        slots = restore_structured_action_slots(union_action)
        valid_mask = slots[..., -1] > 0.5
        masked_slots = torch.where(valid_mask.unsqueeze(-1), slots, torch.zeros_like(slots))

        slot_features = self.slot_input(masked_slots)
        slot_features = slot_features + self.slot_position_embedding.type_as(slot_features)
        slot_features = self.slot_activation(slot_features)
        slot_features = self.slot_norm(self.slot_output(slot_features))
        slot_features = torch.where(
            valid_mask.unsqueeze(-1), slot_features, torch.zeros_like(slot_features)
        )

        valid_count = valid_mask.sum(dim=1, keepdim=True).clamp_min(1).to(slot_features.dtype)
        return slot_features.sum(dim=1) / valid_count

    def encode_delay(self, delay_scalar: torch.Tensor, *, batch_size: int) -> torch.Tensor:
        """Encode one explicit scalar per batch item."""

        if self.delay_encoder is None:
            raise RuntimeError(f"Mode {self.mode!r} does not use explicit delay features")
        if not isinstance(delay_scalar, torch.Tensor):
            raise TypeError(f"delay_scalar must be a torch.Tensor, got {type(delay_scalar).__name__}")
        if not torch.is_floating_point(delay_scalar):
            raise TypeError(f"delay_scalar must use a floating dtype, got {delay_scalar.dtype}")
        if delay_scalar.ndim < 1 or delay_scalar.shape[0] != batch_size:
            raise ValueError(
                f"delay_scalar must have batch dimension {batch_size}, got {tuple(delay_scalar.shape)}"
            )
        if delay_scalar.numel() != batch_size:
            raise ValueError(
                "delay_scalar must contain exactly one scalar per batch item, "
                f"got {tuple(delay_scalar.shape)}"
            )
        return self.delay_encoder(delay_scalar.reshape(batch_size, 1))

    def forward(
        self,
        union_action: torch.Tensor,
        delay_scalar: torch.Tensor | None = None,
    ) -> StructuredConditioningResiduals:
        if self.mode == "none":
            return StructuredConditioningResiduals()

        # Validate the union-action contract for every active mode, including
        # delay-only ablations, so configuration/data mismatches fail closed.
        slots = restore_structured_action_slots(union_action)
        batch_size = slots.shape[0]

        action_feature = None
        if self.mode in {"action_adaln", "action_crossattn", "hybrid"}:
            action_feature = self.encode_action(union_action)

        adaln_feature = None
        if self.mode == "delay_adaln":
            if delay_scalar is None:
                raise ValueError("delay_scalar is required for delay_adaln mode")
            adaln_feature = self.encode_delay(delay_scalar, batch_size=batch_size)
        elif self.mode in {"action_adaln", "hybrid"}:
            assert action_feature is not None
            adaln_feature = action_feature
            if self.mode == "hybrid" and delay_scalar is not None:
                adaln_feature = adaln_feature + self.encode_delay(
                    delay_scalar, batch_size=batch_size
                )

        adaln_d = None
        adaln_3d = None
        if adaln_feature is not None:
            assert self.adaln_d_head is not None
            assert self.adaln_3d_head is not None
            adaln_d = self.adaln_d_head(adaln_feature)
            adaln_3d = self.adaln_3d_head(adaln_feature)

        crossattn_context = None
        if self.mode in {"action_crossattn", "hybrid"}:
            assert action_feature is not None
            assert self.crossattn_context_head is not None
            crossattn_context = self.crossattn_context_head(action_feature)

        return StructuredConditioningResiduals(
            adaln_d=adaln_d,
            adaln_3d=adaln_3d,
            crossattn_context=crossattn_context,
        )


__all__ = [
    "DREAMDOJO_STRUCTURED_SLOT_COUNT",
    "DREAMDOJO_STRUCTURED_SLOT_DIM",
    "DREAMDOJO_UNION_ACTION_DIM",
    "DREAMDOJO_UNION_TOKEN_COUNT",
    "STRUCTURED_CONDITIONING_MODES",
    "StructuredActionConditioner",
    "StructuredConditioningResiduals",
    "add_residual_to_last_context_token",
    "add_residual_to_last_latent",
    "restore_structured_action_slots",
]
