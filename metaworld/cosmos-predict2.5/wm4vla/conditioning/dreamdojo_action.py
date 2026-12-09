"""Deterministic MetaWorld action packing for DreamDojo-2B.

DreamDojo represents actions with a 384-dimensional union-action vector.  The
range ``[169, 220)`` is reserved for additional embodiments.  One DreamDojo
token stores two consecutive WM4VLA action slots in the first ten dimensions
of that reserved range; no source value is discarded or combined.  Six active
slots occupy the first three DreamDojo tokens and the fourth token stays zero.
"""

from __future__ import annotations

import numpy as np

from wm4vla.configs.wm_conditioning import (
    DREAMDOJO_METAWORLD_ACTION_CHUNK_LEN,
    METAWORLD_ACTION_SLOT_DIM,
)


METAWORLD_ACTION_SLOT_COUNT = DREAMDOJO_METAWORLD_ACTION_CHUNK_LEN

DREAMDOJO_ACTION_TOKEN_COUNT = 4
DREAMDOJO_UNION_ACTION_DIM = 384
DREAMDOJO_RESERVED_ACTION_START = 169
DREAMDOJO_RESERVED_ACTION_END = 220

SOURCE_SLOTS_PER_DREAMDOJO_TOKEN = 2
SOURCE_SLOT_CAPACITY = DREAMDOJO_ACTION_TOKEN_COUNT * SOURCE_SLOTS_PER_DREAMDOJO_TOKEN
EVEN_SLOT_OFFSET = DREAMDOJO_RESERVED_ACTION_START
ODD_SLOT_OFFSET = EVEN_SLOT_OFFSET + METAWORLD_ACTION_SLOT_DIM
PACKED_ACTION_END = ODD_SLOT_OFFSET + METAWORLD_ACTION_SLOT_DIM


if not 0 < METAWORLD_ACTION_SLOT_COUNT <= SOURCE_SLOT_CAPACITY:
    raise RuntimeError("MetaWorld slots exceed DreamDojo action-token capacity")
if PACKED_ACTION_END > DREAMDOJO_RESERVED_ACTION_END:
    raise RuntimeError("Packed MetaWorld actions exceed DreamDojo's reserved union-action slice")


def adapt_metaworld_action_to_dreamdojo(action: np.ndarray) -> np.ndarray:
    """Pack ``[..., 6, 5]`` MetaWorld actions into ``[..., 4, 384]``.

    For the first three target tokens, source slot ``2*i`` is copied to
    ``[169:174]`` and source slot ``2*i+1`` is copied to ``[174:179]``.  Every
    other union action coordinate is zero.  Leading batch dimensions are
    preserved.

    Args:
        action: A finite ``numpy.ndarray`` with dtype ``float32`` and trailing
            shape ``[6, 5]``.

    Returns:
        A new contiguous float32 array with trailing shape ``[4, 384]``.

    Raises:
        TypeError: If ``action`` is not a NumPy float32 array.
        ValueError: If its trailing shape is not ``[6, 5]`` or it contains a
            NaN or infinity.
    """

    if not isinstance(action, np.ndarray):
        raise TypeError(f"action must be a numpy.ndarray, got {type(action).__name__}")
    if action.dtype != np.float32:
        raise TypeError(f"action must have dtype float32, got {action.dtype}")

    expected_shape = (METAWORLD_ACTION_SLOT_COUNT, METAWORLD_ACTION_SLOT_DIM)
    if action.ndim < 2 or action.shape[-2:] != expected_shape:
        raise ValueError(f"action must have trailing shape {expected_shape}, got {action.shape}")
    if not np.isfinite(action).all():
        raise ValueError("action must contain only finite values")

    leading_shape = action.shape[:-2]
    padded_action = np.zeros(
        leading_shape + (SOURCE_SLOT_CAPACITY, METAWORLD_ACTION_SLOT_DIM),
        dtype=np.float32,
    )
    padded_action[..., :METAWORLD_ACTION_SLOT_COUNT, :] = action
    paired_action = padded_action.reshape(
        leading_shape
        + (
            DREAMDOJO_ACTION_TOKEN_COUNT,
            SOURCE_SLOTS_PER_DREAMDOJO_TOKEN,
            METAWORLD_ACTION_SLOT_DIM,
        )
    )
    packed = np.zeros(
        leading_shape + (DREAMDOJO_ACTION_TOKEN_COUNT, DREAMDOJO_UNION_ACTION_DIM),
        dtype=np.float32,
    )
    packed[..., EVEN_SLOT_OFFSET:ODD_SLOT_OFFSET] = paired_action[..., 0, :]
    packed[..., ODD_SLOT_OFFSET:PACKED_ACTION_END] = paired_action[..., 1, :]
    return packed


__all__ = [
    "DREAMDOJO_ACTION_TOKEN_COUNT",
    "DREAMDOJO_RESERVED_ACTION_END",
    "DREAMDOJO_RESERVED_ACTION_START",
    "DREAMDOJO_UNION_ACTION_DIM",
    "METAWORLD_ACTION_SLOT_COUNT",
    "METAWORLD_ACTION_SLOT_DIM",
    "adapt_metaworld_action_to_dreamdojo",
]
