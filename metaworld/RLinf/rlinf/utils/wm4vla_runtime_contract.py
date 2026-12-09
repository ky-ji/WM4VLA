"""Lightweight fail-closed runtime checks for canonical WM4VLA SFT."""

from __future__ import annotations

import os
import re

from omegaconf import DictConfig, OmegaConf


def validate_wm4vla_seed_contract(cfg: DictConfig) -> None:
    sealed_seed = os.environ.get("WM4VLA_SEED")
    if (
        sealed_seed is None
        or re.fullmatch(r"(?:0|[1-9][0-9]*)", sealed_seed) is None
    ):
        raise ValueError(
            "Canonical WM4VLA SFT requires an explicit non-negative integer "
            f"WM4VLA_SEED, got {sealed_seed!r}."
        )
    actor_seed = int(cfg.actor.seed)
    if actor_seed != int(sealed_seed):
        raise ValueError(
            "Canonical WM4VLA actor.seed differs from the sealed launch seed: "
            f"actor.seed={actor_seed}, WM4VLA_SEED={sealed_seed}."
        )
    python_hash_seed = os.environ.get("PYTHONHASHSEED")
    if python_hash_seed != sealed_seed:
        raise ValueError(
            "Canonical WM4VLA PYTHONHASHSEED must equal WM4VLA_SEED before "
            f"Python starts; got {python_hash_seed!r} and {sealed_seed!r}."
        )


def validate_wm4vla_worker_topology(
    cfg: DictConfig,
    *,
    actual_world_size: int,
    actual_gradient_accumulation: int,
) -> None:
    """Compare the live FSDP worker topology with the declared contract."""

    wm_cfg = OmegaConf.select(cfg, "actor.model.wm4vla_train")
    if (
        wm_cfg is None
        or not wm_cfg.get("enabled", False)
        or not wm_cfg.get("canonical_mode", False)
    ):
        return
    expected_world_size = int(wm_cfg.get("expected_world_size", -1))
    expected_accumulation = int(
        wm_cfg.get("expected_gradient_accumulation", -1)
    )
    actual_world_size = int(actual_world_size)
    actual_gradient_accumulation = int(actual_gradient_accumulation)
    if actual_world_size != expected_world_size:
        raise ValueError(
            "Canonical WM4VLA live FSDP world size differs from the declared "
            f"contract: actual={actual_world_size}, expected={expected_world_size}."
        )
    if actual_gradient_accumulation != expected_accumulation:
        raise ValueError(
            "Canonical WM4VLA live gradient accumulation differs from the "
            "declared contract: "
            f"actual={actual_gradient_accumulation}, "
            f"expected={expected_accumulation}."
        )
