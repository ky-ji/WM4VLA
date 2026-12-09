"""Deterministic sample selection for causal-temporal manifests."""

from __future__ import annotations

import hashlib

import numpy as np


def select_validation_indices(
    num_episodes: int,
    *,
    val_ratio: float = 0.1,
    split_seed: int = 0,
) -> tuple[int, ...]:
    """Match the episode-level validation split used by the WM evaluator."""

    num_episodes = int(num_episodes)
    if num_episodes < 1:
        raise ValueError("num_episodes must be positive")
    val_ratio = float(val_ratio)
    if not 0.0 < val_ratio <= 1.0:
        raise ValueError("val_ratio must be in (0, 1]")
    permutation = np.random.default_rng(int(split_seed)).permutation(num_episodes)
    count = max(1, int(num_episodes * val_ratio))
    return tuple(sorted(int(index) for index in permutation[:count]))


def sample_window_starts(
    *,
    episode_length: int,
    maximum_delay: int,
    samples_per_episode: int,
    seed: int,
    episode_index: int,
) -> tuple[int, ...]:
    """Choose reproducible windows without coupling different episodes."""

    episode_length = int(episode_length)
    maximum_delay = int(maximum_delay)
    samples_per_episode = int(samples_per_episode)
    if maximum_delay < 1:
        raise ValueError("maximum_delay must be positive")
    if samples_per_episode < 1:
        raise ValueError("samples_per_episode must be positive")
    num_valid = episode_length - maximum_delay
    if num_valid <= 0:
        return ()
    digest = hashlib.blake2b(
        f"{int(seed)}\x1f{int(episode_index)}\x1fwindow".encode(),
        digest_size=8,
    ).digest()
    episode_seed = int.from_bytes(digest, byteorder="big", signed=False)
    generator = np.random.default_rng(episode_seed)
    count = min(samples_per_episode, num_valid)
    starts = generator.choice(num_valid, size=count, replace=False)
    return tuple(sorted(int(start) for start in starts))


__all__ = ["sample_window_starts", "select_validation_indices"]
