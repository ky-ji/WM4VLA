# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts for independently ablating action and horizon conditioning."""

import copy
from types import SimpleNamespace

import pytest
import torch

from cosmos_predict2._src.imaginaire.lazy_config import instantiate
from cosmos_predict2._src.interactive.configs.registry_defaults.net_ac import (
    COSMOS_V1_2B_ACTION_CONDITIONED_NET,
)
from cosmos_predict2._src.predict2.action.configs.action_conditioned.net import (
    COSMOS_V1_2B_NET_MININET,
)
from cosmos_predict2._src.predict2.action.networks.action_conditioned_minimal_v1_lvg_dit import (
    ActionConditionedMinimalV1LVGDiT,
)
from cosmos_predict2._src.predict2.networks.minimal_v4_dit import SACConfig


def test_action_condition_is_skipped_independently() -> None:
    action = torch.randn(2, 6, 5)
    expected = torch.randn(2, 6, 8)
    calls = []

    def encode(value: torch.Tensor) -> torch.Tensor:
        calls.append(value)
        return expected

    disabled = SimpleNamespace(
        use_action_condition=False,
        _encode_action_prefix=encode,
    )
    enabled = SimpleNamespace(
        use_action_condition=True,
        _encode_action_prefix=encode,
    )

    assert ActionConditionedMinimalV1LVGDiT._get_action_context(disabled, action) is None
    assert calls == []
    actual = ActionConditionedMinimalV1LVGDiT._get_action_context(enabled, action)
    assert actual is expected
    assert len(calls) == 1
    assert calls[0] is action


def test_horizon_condition_is_skipped_independently() -> None:
    delay = torch.tensor([[0.5], [1.0]])
    delay_embedding = torch.randn(2, 1, 8)
    delay_adaln = torch.randn(2, 1, 24)
    calls = []

    def embed_delay(value: torch.Tensor) -> torch.Tensor:
        calls.append(("delay", value))
        return delay_embedding

    def embed_adaln(value: torch.Tensor) -> torch.Tensor:
        calls.append(("adaln", value))
        return delay_adaln

    disabled = SimpleNamespace(
        use_horizon_condition=False,
        delay_embedder_B_D=embed_delay,
        delay_embedder_B_3D=embed_adaln,
    )
    enabled = SimpleNamespace(
        use_horizon_condition=True,
        delay_embedder_B_D=embed_delay,
        delay_embedder_B_3D=embed_adaln,
    )

    assert ActionConditionedMinimalV1LVGDiT._get_horizon_embeddings(
        disabled, delay
    ) == (None, None)
    assert calls == []
    actual_delay, actual_adaln = (
        ActionConditionedMinimalV1LVGDiT._get_horizon_embeddings(enabled, delay)
    )
    assert actual_delay is delay_embedding
    assert actual_adaln is delay_adaln
    assert [name for name, _ in calls] == ["delay", "adaln"]
    assert all(value.shape == (2, 1, 1) for _, value in calls)


def test_condition_flags_default_on_in_training_and_distill_configs() -> None:
    for config in (
        COSMOS_V1_2B_NET_MININET,
        COSMOS_V1_2B_ACTION_CONDITIONED_NET,
    ):
        assert config.use_action_condition is True
        assert config.use_horizon_condition is True


def _instantiate_tiny_network(*, action: bool, horizon: bool):
    config = copy.deepcopy(COSMOS_V1_2B_NET_MININET)
    config.max_img_h = 16
    config.max_img_w = 16
    config.max_frames = 8
    config.model_channels = 64
    config.num_blocks = 1
    config.num_heads = 4
    config.adaln_lora_dim = 16
    config.action_dim = 5
    config.num_action_per_chunk = 6
    config.sac_config = SACConfig(mode="none")
    config.use_action_condition = action
    config.use_horizon_condition = horizon
    return instantiate(config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="network construction requires CUDA")
def test_ablation_flags_do_not_change_checkpoint_contract() -> None:
    baseline = _instantiate_tiny_network(action=True, horizon=True)
    no_action = _instantiate_tiny_network(action=False, horizon=True)
    no_horizon = _instantiate_tiny_network(action=True, horizon=False)

    baseline_state = baseline.state_dict()
    for ablation in (no_action, no_horizon):
        ablation_state = ablation.state_dict()
        assert baseline_state.keys() == ablation_state.keys()
        assert {
            key: value.shape for key, value in baseline_state.items()
        } == {
            key: value.shape for key, value in ablation_state.items()
        }
        incompatible = ablation.load_state_dict(baseline_state, strict=True)
        assert incompatible.missing_keys == []
        assert incompatible.unexpected_keys == []
