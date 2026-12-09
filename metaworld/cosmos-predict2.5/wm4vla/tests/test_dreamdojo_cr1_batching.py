from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from cosmos_predict2._src.predict2.action.networks.action_conditioned_minimal_v1_lvg_dit import (
    ActionConditionedMinimalV1LVGDiT,
    DreamDojoActionConditionedMinimalV1LVGDiT,
)
from wm4vla.configs.data_registry import (
    _collate_dreamdojo_cr1_batch,
    _collate_paired_view_batch,
)


class _RecordingProjection(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.GELU(),
        )
        self.input_shape: tuple[int, ...] | None = None
        self.last_output: torch.Tensor | None = None

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        self.input_shape = tuple(value.shape)
        self.last_output = self.projection(value)
        return self.last_output


def _uninitialized_net(net_type):
    net = net_type.__new__(net_type)
    nn.Module.__init__(net)
    return net


def test_dreamdojo_collate_keeps_shared_cr1_singleton() -> None:
    shared = torch.randn(1, 5, 11, dtype=torch.bfloat16)
    batch = [{"t5_text_embeddings": shared} for _ in range(4)]

    dreamdojo = _collate_dreamdojo_cr1_batch(batch)
    generic = _collate_paired_view_batch(batch)

    assert dreamdojo["t5_text_embeddings"] is shared
    assert dreamdojo["t5_text_embeddings"].shape == (1, 5, 11)
    assert generic["t5_text_embeddings"].shape == (4, 5, 11)


def test_dreamdojo_collate_rejects_nonshared_cr1() -> None:
    shared = torch.randn(1, 5, 11, dtype=torch.bfloat16)
    batch = [
        {"t5_text_embeddings": shared},
        {"t5_text_embeddings": shared.clone()},
    ]

    with pytest.raises(ValueError, match="shared DreamDojo CR1 embedding differs"):
        _collate_dreamdojo_cr1_batch(batch)


def test_dreamdojo_projects_singleton_before_batch_expand() -> None:
    net = _uninitialized_net(DreamDojoActionConditionedMinimalV1LVGDiT)
    net.use_crossattn_projection = True
    projection = _RecordingProjection(in_features=11, out_features=7)
    net.crossattn_proj = projection
    singleton = torch.randn(1, 5, 11)

    projected = net._project_crossattn_for_batch(singleton, batch_size=4)

    assert projection.input_shape == (1, 5, 11)
    assert projected.shape == (4, 5, 7)
    assert projected.stride(0) == 0
    assert projection.last_output is not None
    for batch_index in range(4):
        torch.testing.assert_close(projected[batch_index], projection.last_output[0])


def test_dreamdojo_singleton_projection_has_full_batch_gradient_parity() -> None:
    torch.manual_seed(7)
    batch_size = 4
    singleton = torch.randn(1, 5, 11, requires_grad=True)
    repeated = singleton.detach().repeat(batch_size, 1, 1).requires_grad_()
    loss_weights = torch.randn(batch_size, 5, 7)

    full_batch_net = _uninitialized_net(DreamDojoActionConditionedMinimalV1LVGDiT)
    full_batch_net.use_crossattn_projection = True
    full_batch_net.crossattn_proj = _RecordingProjection(in_features=11, out_features=7)
    singleton_net = _uninitialized_net(DreamDojoActionConditionedMinimalV1LVGDiT)
    singleton_net.use_crossattn_projection = True
    singleton_net.crossattn_proj = copy.deepcopy(full_batch_net.crossattn_proj)

    full_batch_output = full_batch_net._project_crossattn_for_batch(
        repeated, batch_size=batch_size
    )
    singleton_output = singleton_net._project_crossattn_for_batch(
        singleton, batch_size=batch_size
    )
    torch.testing.assert_close(singleton_output, full_batch_output)

    (full_batch_output * loss_weights).sum().backward()
    (singleton_output * loss_weights).sum().backward()

    assert repeated.grad is not None
    assert singleton.grad is not None
    torch.testing.assert_close(singleton.grad, repeated.grad.sum(dim=0, keepdim=True))
    for singleton_parameter, full_batch_parameter in zip(
        singleton_net.crossattn_proj.parameters(),
        full_batch_net.crossattn_proj.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(singleton_parameter.grad, full_batch_parameter.grad)


def test_crossattn_singleton_broadcast_is_dreamdojo_only() -> None:
    singleton = torch.randn(1, 5, 11)
    dreamdojo = _uninitialized_net(DreamDojoActionConditionedMinimalV1LVGDiT)
    dreamdojo.use_crossattn_projection = False
    base = _uninitialized_net(ActionConditionedMinimalV1LVGDiT)
    base.use_crossattn_projection = False

    assert dreamdojo._project_crossattn_for_batch(singleton, batch_size=4).shape == (
        4,
        5,
        11,
    )
    with pytest.raises(ValueError, match="cross-attention batch must equal video batch"):
        base._project_crossattn_for_batch(singleton, batch_size=4)


def test_dreamdojo_rejects_ambiguous_cr1_batch() -> None:
    net = _uninitialized_net(DreamDojoActionConditionedMinimalV1LVGDiT)
    net.use_crossattn_projection = False

    with pytest.raises(ValueError, match="DreamDojo CR1 batch must be 1 or 4"):
        net._project_crossattn_for_batch(torch.randn(2, 5, 11), batch_size=4)
