from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from wm4vla.scripts.benchmark_vlash_shared_delay_mask import (
    _aggregate_paired_speedups,
    _validate_parity,
)


def test_aggregate_paired_speedups_reports_median_and_range() -> None:
    independent = [
        {"milliseconds_per_iteration": 12.0},
        {"milliseconds_per_iteration": 9.0},
        {"milliseconds_per_iteration": 20.0},
    ]
    packed = [
        {"milliseconds_per_iteration": 6.0},
        {"milliseconds_per_iteration": 6.0},
        {"milliseconds_per_iteration": 10.0},
    ]

    result = _aggregate_paired_speedups(independent, packed)

    assert [pair["speedup"] for pair in result["pairs"]] == [2.0, 1.5, 2.0]
    assert result["median_speedup"] == 2.0
    assert result["min_speedup"] == 1.5
    assert result["max_speedup"] == 2.0
    assert result["median_time_reduction_fraction"] == 0.5


def test_aggregate_paired_speedups_rejects_unpaired_samples() -> None:
    with pytest.raises(ValueError, match="equal lengths"):
        _aggregate_paired_speedups(
            [{"milliseconds_per_iteration": 1.0}],
            [],
        )


def test_parity_checks_future_only_and_rejects_zero_gradients() -> None:
    class EquivalentLayouts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(0.75))

        def _outputs(
            self,
            prefix: torch.Tensor,
            futures: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            shared_prefix = prefix.mean(dim=1, keepdim=True)[:, None]
            future_output = self.scale * (futures + shared_prefix)
            return self.scale * prefix, future_output

        def independent_flex(
            self,
            prefix: torch.Tensor,
            futures: torch.Tensor,
            **_kwargs,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            prefix_output, future_output = self._outputs(prefix, futures)
            return (
                prefix_output[:, None].expand(
                    -1,
                    futures.shape[1],
                    -1,
                    -1,
                ),
                future_output,
            )

        def packed_flex(
            self,
            prefix: torch.Tensor,
            futures: torch.Tensor,
            **_kwargs,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return self._outputs(prefix, futures)

    torch.manual_seed(7)
    result = _validate_parity(
        EquivalentLayouts(),
        prefix=torch.randn(2, 3, 4),
        futures=torch.randn(2, 3, 2, 4),
        independent_block_mask=None,
        packed_block_mask=None,
        flex_op=lambda *_args, **_kwargs: None,
        atol=1.0e-6,
        rtol=1.0e-6,
    )

    assert result["pass"]
    assert set(result["loss_parity"]) == {
        "future_only",
        "logical_all_tokens",
    }
    future_only = result["loss_parity"]["future_only"]
    assert future_only["pass"]
    assert future_only["outputs"]["future"]["pass"]
    assert all(check["pass"] for check in future_only["gradients"].values())
    zero_guard = future_only["zero_gradient_guard"]
    assert zero_guard["pass"]
    assert zero_guard["all_zero_candidate_rejected"]
    assert zero_guard["known_nonzero_reference_l2"] > 0.0
