from __future__ import annotations

from wm4vla_rlinf.benchmarks.manifest import (
    sample_window_starts,
    select_validation_indices,
)


def test_validation_selection_is_deterministic_and_nonempty():
    first = select_validation_indices(20, val_ratio=0.1, split_seed=7)
    second = select_validation_indices(20, val_ratio=0.1, split_seed=7)

    assert first == second
    assert len(first) == 2
    assert first == tuple(sorted(first))
    assert select_validation_indices(1, val_ratio=0.1, split_seed=7) == (0,)


def test_window_sampling_respects_largest_required_delay():
    starts = sample_window_starts(
        episode_length=10,
        maximum_delay=4,
        samples_per_episode=3,
        seed=11,
        episode_index=5,
    )

    assert len(starts) == 3
    assert starts == tuple(sorted(starts))
    assert all(0 <= start < 6 for start in starts)
    assert sample_window_starts(
        episode_length=4,
        maximum_delay=4,
        samples_per_episode=3,
        seed=11,
        episode_index=5,
    ) == ()

