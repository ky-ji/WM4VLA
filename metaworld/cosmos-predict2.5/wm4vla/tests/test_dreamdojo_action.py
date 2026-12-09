"""Tests for deterministic MetaWorld-to-DreamDojo action packing."""

from __future__ import annotations

import numpy as np
import pytest

from wm4vla.conditioning.dreamdojo_action import (
    DREAMDOJO_ACTION_TOKEN_COUNT,
    DREAMDOJO_RESERVED_ACTION_END,
    DREAMDOJO_RESERVED_ACTION_START,
    DREAMDOJO_UNION_ACTION_DIM,
    METAWORLD_ACTION_SLOT_COUNT,
    adapt_metaworld_action_to_dreamdojo,
)


def test_adapter_packs_each_consecutive_slot_pair_without_loss() -> None:
    action = np.arange(METAWORLD_ACTION_SLOT_COUNT * 5, dtype=np.float32).reshape(
        METAWORLD_ACTION_SLOT_COUNT, 5
    )

    packed = adapt_metaworld_action_to_dreamdojo(action)

    assert packed.shape == (DREAMDOJO_ACTION_TOKEN_COUNT, DREAMDOJO_UNION_ACTION_DIM)
    assert packed.dtype == np.float32
    for slot_index in range(METAWORLD_ACTION_SLOT_COUNT):
        token_index = slot_index // 2
        start = 169 + (slot_index % 2) * 5
        np.testing.assert_array_equal(
            packed[token_index, start : start + 5],
            action[slot_index],
        )
    np.testing.assert_array_equal(packed[3], 0.0)


def test_adapter_leaves_every_unmapped_union_coordinate_zero() -> None:
    action = np.ones((METAWORLD_ACTION_SLOT_COUNT, 5), dtype=np.float32)

    packed = adapt_metaworld_action_to_dreamdojo(action)

    np.testing.assert_array_equal(packed[..., :169], 0.0)
    np.testing.assert_array_equal(packed[..., 179:DREAMDOJO_RESERVED_ACTION_END], 0.0)
    np.testing.assert_array_equal(packed[..., DREAMDOJO_RESERVED_ACTION_END:], 0.0)
    np.testing.assert_array_equal(packed[:3, DREAMDOJO_RESERVED_ACTION_START:179], 1.0)
    np.testing.assert_array_equal(packed[3], 0.0)


def test_adapter_preserves_multiple_leading_batch_dimensions() -> None:
    action = np.arange(2 * 3 * METAWORLD_ACTION_SLOT_COUNT * 5, dtype=np.float32).reshape(
        2, 3, METAWORLD_ACTION_SLOT_COUNT, 5
    )

    packed = adapt_metaworld_action_to_dreamdojo(action)

    assert packed.shape == (2, 3, 4, 384)
    np.testing.assert_array_equal(packed[..., :3, 169:174], action[..., 0::2, :])
    np.testing.assert_array_equal(packed[..., :3, 174:179], action[..., 1::2, :])
    np.testing.assert_array_equal(packed[..., 3, :], 0.0)


@pytest.mark.parametrize(
    "shape",
    [
        (6,),
        (5, 5),
        (6, 4),
        (1, 6, 5, 1),
    ],
)
def test_adapter_rejects_invalid_trailing_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="trailing shape"):
        adapt_metaworld_action_to_dreamdojo(np.zeros(shape, dtype=np.float32))


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_adapter_rejects_non_finite_values(bad_value: float) -> None:
    action = np.zeros((METAWORLD_ACTION_SLOT_COUNT, 5), dtype=np.float32)
    action[3, 2] = bad_value

    with pytest.raises(ValueError, match="finite"):
        adapt_metaworld_action_to_dreamdojo(action)


def test_adapter_rejects_non_float32_dtype() -> None:
    with pytest.raises(TypeError, match="dtype float32"):
        adapt_metaworld_action_to_dreamdojo(
            np.zeros((METAWORLD_ACTION_SLOT_COUNT, 5), dtype=np.float64)
        )


def test_adapter_rejects_non_numpy_input() -> None:
    with pytest.raises(TypeError, match="numpy.ndarray"):
        adapt_metaworld_action_to_dreamdojo(
            [[0.0] * 5] * METAWORLD_ACTION_SLOT_COUNT  # type: ignore[arg-type]
        )
