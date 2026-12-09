from __future__ import annotations

from types import SimpleNamespace

import torch

from wm4vla.models.dreamdojo_rectified_flow import (
    DreamDojoMetaWorldActionVideo2WorldModelRectifiedFlow,
)


class _Stats(torch.nn.Module):
    def __init__(self, value: int) -> None:
        super().__init__()
        self.register_buffer("accum_video_sample_counter", torch.tensor(value, dtype=torch.int64))
        self.register_buffer("accum_image_sample_counter", torch.tensor(value + 1, dtype=torch.int64))
        self.register_buffer("accum_iteration", torch.tensor(value + 2, dtype=torch.int64))
        self.register_buffer("accum_train_in_hours", torch.tensor(float(value + 3)))


def _harness(*, reset: bool = True):
    return SimpleNamespace(
        config=SimpleNamespace(reset_foundation_training_stats=reset),
        net=_Stats(100),
        net_ema=_Stats(200),
        _TRAINING_STAT_BUFFER_NAMES=(
            "accum_video_sample_counter",
            "accum_image_sample_counter",
            "accum_iteration",
            "accum_train_in_hours",
        ),
    )


def _reset(model, iteration: int) -> None:
    DreamDojoMetaWorldActionVideo2WorldModelRectifiedFlow._reset_foundation_training_stats_if_fresh(
        model, iteration
    )


def test_foundation_stats_are_zeroed_once_at_fresh_iteration_zero() -> None:
    model = _harness()
    _reset(model, 0)

    for network in (model.net, model.net_ema):
        assert int(network.accum_video_sample_counter) == 0
        assert int(network.accum_image_sample_counter) == 0
        assert int(network.accum_iteration) == 0
        assert float(network.accum_train_in_hours) == 0.0

    model.net.accum_video_sample_counter += 128
    _reset(model, 0)
    assert int(model.net.accum_video_sample_counter) == 128


def test_resume_iteration_preserves_checkpoint_stats() -> None:
    model = _harness()
    _reset(model, 2_000)

    assert int(model.net.accum_video_sample_counter) == 100
    assert int(model.net_ema.accum_video_sample_counter) == 200


def test_reset_can_be_disabled_explicitly() -> None:
    model = _harness(reset=False)
    _reset(model, 0)

    assert int(model.net.accum_video_sample_counter) == 100
    assert int(model.net_ema.accum_video_sample_counter) == 200
