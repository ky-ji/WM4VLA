"""Model-independent utilities for Real-Time Chunking evaluation."""

from __future__ import annotations

import math
from typing import Literal, TypeAlias

import numpy as np
import torch
from torch import Tensor

PrefixAttentionSchedule: TypeAlias = Literal["linear", "exp", "ones", "zeros"]


def get_prefix_weights(
    start: int,
    end: int,
    total: int,
    schedule: PrefixAttentionSchedule,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build RTC overlap weights for the shifted old and newly sampled chunks."""
    if total <= 0:
        raise ValueError(f"total must be positive, got {total}")
    if start < 0 or end < 0:
        raise ValueError(f"start and end must be non-negative, got {start}, {end}")
    if end > total:
        raise ValueError(f"end must not exceed total, got {end} > {total}")

    start = min(start, end)
    positions = torch.arange(total, device=device, dtype=dtype)
    if schedule == "ones":
        weights = torch.ones(total, device=device, dtype=dtype)
    elif schedule == "zeros":
        weights = (torch.arange(total, device=device) < start).to(dtype=dtype)
    elif schedule in ("linear", "exp"):
        denominator = max(end - start + 1, 1)
        weights = torch.clamp(
            (start - 1 - positions) / denominator + 1,
            min=0,
            max=1,
        )
        if schedule == "exp":
            weights = weights * torch.expm1(weights) / (math.e - 1)
    else:
        raise ValueError(f"Invalid prefix attention schedule: {schedule}")

    return torch.where(
        torch.arange(total, device=device) >= end,
        torch.zeros_like(weights),
        weights,
    )


def compose_execution_chunk(
    previous_actions: np.ndarray,
    next_actions: np.ndarray,
    inference_delay: int,
    execute_horizon: int,
) -> np.ndarray:
    """Compose the unavoidable delayed prefix and the new RTC suffix."""
    previous_actions = np.asarray(previous_actions)
    next_actions = np.asarray(next_actions)
    if previous_actions.shape != next_actions.shape:
        raise ValueError(
            "previous and next chunks must match, got "
            f"{previous_actions.shape} and {next_actions.shape}"
        )
    if previous_actions.ndim != 2:
        raise ValueError(
            f"action chunks must have shape [horizon, dim], got {previous_actions.shape}"
        )
    if not 0 <= inference_delay <= execute_horizon <= previous_actions.shape[0]:
        raise ValueError(
            "expected 0 <= inference_delay <= execute_horizon <= action horizon, got "
            f"{inference_delay}, {execute_horizon}, {previous_actions.shape[0]}"
        )
    return np.concatenate(
        [
            previous_actions[:inference_delay],
            next_actions[inference_delay:execute_horizon],
        ],
        axis=0,
    ).astype(np.float32, copy=False)


def shift_chunk(
    chunk: np.ndarray, execute_horizon: int, *, axis: int = 0
) -> np.ndarray:
    """Shift a sampled chunk into the next replanning frame and zero-pad its tail."""
    chunk = np.asarray(chunk)
    axis = axis % chunk.ndim
    horizon = chunk.shape[axis]
    if not 0 < execute_horizon <= horizon:
        raise ValueError(
            f"execute_horizon must be in [1, {horizon}], got {execute_horizon}"
        )

    remaining = np.take(chunk, np.arange(execute_horizon, horizon), axis=axis)
    padding_shape = list(chunk.shape)
    padding_shape[axis] = execute_horizon
    padding = np.zeros(padding_shape, dtype=chunk.dtype)
    return np.concatenate([remaining, padding], axis=axis)
