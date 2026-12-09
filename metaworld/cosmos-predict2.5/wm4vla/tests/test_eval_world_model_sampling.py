from pathlib import Path

import pytest

from wm4vla.scripts.eval_world_model import limit_episode_samples, parse_args


def _episode_samples() -> list[tuple]:
    return [
        (Path(f"task_{index}.parquet"), index, index, [10, 20])
        for index in range(5)
    ]


def test_global_sample_limit_is_exact_balanced_and_deterministic() -> None:
    first = limit_episode_samples(_episode_samples(), max_samples=6, seed=42)
    second = limit_episode_samples(_episode_samples(), max_samples=6, seed=42)

    assert first == second
    assert sum(len(item[3]) for item in first) == 6
    assert len(first) == 3
    assert all(len(item[3]) == 2 for item in first)
    assert [item[1] for item in first] == sorted(item[1] for item in first)


def test_global_sample_limit_rejects_non_positive_values() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        limit_episode_samples(_episode_samples(), max_samples=0, seed=42)


def test_eval_cli_accepts_an_exact_global_sample_target() -> None:
    args = parse_args(
        [
            "--ckpt",
            "/models/model_ema_bf16.pt",
            "--samples-per-episode",
            "2",
            "--max-samples",
            "500",
            "--require-exact-samples",
        ]
    )

    assert args.samples_per_episode == 2
    assert args.max_samples == 500
    assert args.require_exact_samples is True
