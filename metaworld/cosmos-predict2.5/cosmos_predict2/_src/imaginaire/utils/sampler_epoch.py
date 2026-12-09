# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic epoch handling for map-style distributed dataloaders.

The Imaginaire trainers are optimizer-step based, while ``DistributedSampler``
is epoch based.  Recreating a dataloader iterator without advancing the
sampler epoch silently replays the epoch-0 permutation forever.  These small
helpers keep that state explicit and also reconstruct the sampler position
when resuming at an optimizer-step checkpoint.
"""

from __future__ import annotations

from collections.abc import Iterable
import os
from typing import Any, Mapping


SAMPLER_RESUME_POLICY = "phase_local_sampler_reset"
_CURSOR_KEYS = {
    "resume_policy",
    "phase_id",
    "phase_start_step",
    "optimizer_step",
    "grad_accum_steps",
    "batches_per_epoch",
    "sampler_epoch",
    "microbatch_offset",
}


def phase_contract_from_env(
    env: Mapping[str, str] | None = None,
    *,
    required: bool = False,
) -> dict[str, Any] | None:
    """Read the explicit WM4VLA curriculum-phase resume contract.

    The contract is optional for generic Cosmos jobs, but all canonical
    WM4VLA launchers set all three variables.  A partial contract is always an
    error because silently falling back would make a resume non-reproducible.
    """

    source = os.environ if env is None else env
    names = {
        "resume_policy": "WM4VLA_SAMPLER_RESUME_POLICY",
        "phase_id": "WM4VLA_SAMPLER_PHASE_ID",
        "phase_start_step": "WM4VLA_SAMPLER_PHASE_START_STEP",
    }
    present = {key: name in source and source[name] != "" for key, name in names.items()}
    if not any(present.values()):
        if required:
            raise RuntimeError(
                "WM4VLA sampler resume contract is required but no phase variables were set"
            )
        return None
    if not all(present.values()):
        missing = [names[key] for key, is_present in present.items() if not is_present]
        raise RuntimeError(f"incomplete WM4VLA sampler resume contract; missing {missing}")

    policy = source[names["resume_policy"]]
    if policy != SAMPLER_RESUME_POLICY:
        raise RuntimeError(
            f"WM4VLA_SAMPLER_RESUME_POLICY must be {SAMPLER_RESUME_POLICY!r}, got {policy!r}"
        )
    phase_id = source[names["phase_id"]]
    try:
        phase_start_step = int(source[names["phase_start_step"]])
    except ValueError as exc:
        raise RuntimeError("WM4VLA_SAMPLER_PHASE_START_STEP must be an integer") from exc
    if phase_start_step < 0:
        raise RuntimeError("WM4VLA_SAMPLER_PHASE_START_STEP must be non-negative")
    return {
        "resume_policy": policy,
        "phase_id": phase_id,
        "phase_start_step": phase_start_step,
    }


def data_position_from_optimizer_step(
    optimizer_step: int,
    grad_accum_steps: int,
    batches_per_epoch: int,
    *,
    phase_start_step: int = 0,
) -> tuple[int, int]:
    """Return ``(sampler_epoch, microbatch_offset)`` for a checkpoint.

    Checkpoints are written only after an optimizer step, so exactly
    ``optimizer_step * grad_accum_steps`` microbatches have been consumed.
    This remains correct when an accumulation window spans an epoch boundary.
    """

    if phase_start_step < 0:
        raise ValueError("phase_start_step must be non-negative")
    if optimizer_step < phase_start_step:
        raise ValueError("optimizer_step must not precede phase_start_step")
    if grad_accum_steps <= 0:
        raise ValueError("grad_accum_steps must be positive")
    if batches_per_epoch <= 0:
        raise ValueError("batches_per_epoch must be positive")

    consumed_microbatches = (optimizer_step - phase_start_step) * grad_accum_steps
    return divmod(consumed_microbatches, batches_per_epoch)


def build_data_cursor(
    *,
    optimizer_step: int,
    phase_contract: Mapping[str, Any],
    grad_accum_steps: int,
    batches_per_epoch: int,
) -> dict[str, Any]:
    """Build the exact phase-local cursor persisted beside each DCP shard."""

    phase_start_step = phase_contract.get("phase_start_step")
    policy = phase_contract.get("resume_policy")
    phase_id = phase_contract.get("phase_id")
    if policy != SAMPLER_RESUME_POLICY:
        raise ValueError(f"unsupported sampler resume policy: {policy!r}")
    if not isinstance(phase_id, str) or not phase_id:
        raise ValueError("phase_id must be a non-empty string")
    if not isinstance(phase_start_step, int) or isinstance(phase_start_step, bool):
        raise ValueError("phase_start_step must be an integer")
    epoch, offset = data_position_from_optimizer_step(
        optimizer_step,
        grad_accum_steps,
        batches_per_epoch,
        phase_start_step=phase_start_step,
    )
    return {
        "resume_policy": policy,
        "phase_id": phase_id,
        "phase_start_step": phase_start_step,
        "optimizer_step": optimizer_step,
        "grad_accum_steps": grad_accum_steps,
        "batches_per_epoch": batches_per_epoch,
        "sampler_epoch": epoch,
        "microbatch_offset": offset,
    }


def _validate_saved_cursor(cursor: Mapping[str, Any]) -> dict[str, Any]:
    if set(cursor) != _CURSOR_KEYS:
        raise RuntimeError(
            f"saved data cursor keys must be exactly {sorted(_CURSOR_KEYS)}, got {sorted(cursor)}"
        )
    normalized = dict(cursor)
    try:
        rebuilt = build_data_cursor(
            optimizer_step=normalized["optimizer_step"],
            phase_contract=normalized,
            grad_accum_steps=normalized["grad_accum_steps"],
            batches_per_epoch=normalized["batches_per_epoch"],
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"invalid saved data cursor: {exc}") from exc
    if rebuilt != normalized:
        raise RuntimeError("saved data cursor is internally inconsistent")
    return normalized


def resolve_resume_position(
    *,
    optimizer_step: int,
    phase_contract: Mapping[str, Any],
    grad_accum_steps: int,
    batches_per_epoch: int,
    loaded_cursor: Mapping[str, Any] | None,
) -> tuple[int, int, str]:
    """Resolve the first sampler position after process restart.

    Same-phase crash recovery restores the exact saved cursor.  A curriculum
    transition may reuse model/optimizer/RNG state from the preceding phase,
    but deliberately resets the *new* phase sampler to epoch 0 / offset 0.
    """

    current = build_data_cursor(
        optimizer_step=optimizer_step,
        phase_contract=phase_contract,
        grad_accum_steps=grad_accum_steps,
        batches_per_epoch=batches_per_epoch,
    )
    if loaded_cursor is None:
        if optimizer_step != current["phase_start_step"]:
            raise RuntimeError(
                "a non-initial phase or mid-phase resume requires a rank-local saved cursor"
            )
        return 0, 0, "fresh_phase"

    saved = _validate_saved_cursor(loaded_cursor)
    if saved["optimizer_step"] != optimizer_step:
        raise RuntimeError(
            "saved cursor optimizer step does not match the restored trainer iteration"
        )
    if saved["resume_policy"] != current["resume_policy"]:
        raise RuntimeError("saved and current sampler resume policies differ")

    if saved["phase_id"] == current["phase_id"]:
        for key in ("phase_start_step", "grad_accum_steps", "batches_per_epoch"):
            if saved[key] != current[key]:
                raise RuntimeError(f"same-phase resume changed {key}")
        return saved["sampler_epoch"], saved["microbatch_offset"], "same_phase_resume"

    if optimizer_step != current["phase_start_step"]:
        raise RuntimeError(
            "phase transition is legal only at the declared new phase_start_step"
        )
    return 0, 0, "phase_transition_reset"


def _candidate_samplers(dataloader) -> Iterable[object]:
    sampler = getattr(dataloader, "sampler", None)
    if sampler is not None:
        yield sampler

    batch_sampler = getattr(dataloader, "batch_sampler", None)
    batch_sampler_sampler = getattr(batch_sampler, "sampler", None)
    if batch_sampler_sampler is not None and batch_sampler_sampler is not sampler:
        yield batch_sampler_sampler


def set_dataloader_epoch(dataloader, epoch: int) -> bool:
    """Call ``set_epoch`` on every sampler exposed by a dataloader.

    Returns whether at least one sampler was advanced.  The function is
    intentionally duck-typed so it can be unit-tested without initializing a
    distributed process group.
    """

    if epoch < 0:
        raise ValueError("epoch must be non-negative")

    advanced = False
    for sampler in _candidate_samplers(dataloader):
        set_epoch = getattr(sampler, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)
            advanced = True
    return advanced


def skip_microbatches(dataloader_iter, count: int) -> None:
    """Advance an iterator to the exact resume cursor.

    Iterating (instead of slicing sampler indices) also replays dataset-side
    random draws, which is important for WM4VLA's random delay sampling when
    ``num_workers=0`` in the canonical setup.
    """

    if count < 0:
        raise ValueError("count must be non-negative")
    for skipped in range(count):
        try:
            next(dataloader_iter)
        except StopIteration as exc:
            raise RuntimeError(
                f"Dataloader ended while restoring resume cursor: skipped {skipped} of {count} microbatches"
            ) from exc
