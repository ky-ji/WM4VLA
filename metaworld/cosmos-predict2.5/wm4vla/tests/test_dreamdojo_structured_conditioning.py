"""CPU tests for DreamDojo's zero-init structured conditioning path."""

from __future__ import annotations

import pytest
import torch

from cosmos_predict2._src.predict2.action.networks.structured_action_conditioning import (
    DREAMDOJO_STRUCTURED_SLOT_COUNT,
    StructuredActionConditioner,
    add_residual_to_last_context_token,
    add_residual_to_last_latent,
    restore_structured_action_slots,
)


def _pack_slots(slots: torch.Tensor) -> torch.Tensor:
    union_action = torch.zeros(slots.shape[0], 4, 384, dtype=slots.dtype)
    union_action[..., :3, 169:179] = slots.reshape(slots.shape[0], 3, 10)
    return union_action


def _example_slots(batch_size: int = 2) -> torch.Tensor:
    slots = torch.zeros(batch_size, DREAMDOJO_STRUCTURED_SLOT_COUNT, 5)
    slots[..., :4] = torch.arange(
        batch_size * DREAMDOJO_STRUCTURED_SLOT_COUNT * 4, dtype=torch.float32
    ).reshape(
        batch_size, DREAMDOJO_STRUCTURED_SLOT_COUNT, 4
    ) / 10.0
    slots[..., -1] = 1.0
    return slots


def test_restore_structured_slots_in_original_order() -> None:
    slots = _example_slots()

    restored = restore_structured_action_slots(_pack_slots(slots))

    torch.testing.assert_close(restored, slots, rtol=0.0, atol=0.0)
    assert restored.shape == (2, DREAMDOJO_STRUCTURED_SLOT_COUNT, 5)


def test_restore_rejects_stale_eight_slot_union_tail() -> None:
    union_action = _pack_slots(_example_slots(batch_size=1))
    union_action[:, 3, 173] = 1.0

    with pytest.raises(ValueError, match="stale 8-slot"):
        restore_structured_action_slots(union_action)


@pytest.mark.parametrize(
    ("mode", "expects_adaln", "expects_crossattn"),
    [
        ("delay_adaln", True, False),
        ("action_adaln", True, False),
        ("action_crossattn", False, True),
        ("hybrid", True, True),
    ],
)
def test_active_modes_emit_exact_zero_residuals_at_initialization(
    mode: str,
    expects_adaln: bool,
    expects_crossattn: bool,
) -> None:
    conditioner = StructuredActionConditioner(
        model_dim=12,
        context_dim=7,
        hidden_dim=16,
        mode=mode,
    )
    outputs = conditioner(_pack_slots(_example_slots()), torch.tensor([0.1, 0.4]))

    assert (outputs.adaln_d is not None) is expects_adaln
    assert (outputs.adaln_3d is not None) is expects_adaln
    assert (outputs.crossattn_context is not None) is expects_crossattn
    if outputs.adaln_d is not None:
        assert outputs.adaln_d.shape == (2, 12)
        assert torch.count_nonzero(outputs.adaln_d).item() == 0
    if outputs.adaln_3d is not None:
        assert outputs.adaln_3d.shape == (2, 36)
        assert torch.count_nonzero(outputs.adaln_3d).item() == 0
    if outputs.crossattn_context is not None:
        assert outputs.crossattn_context.shape == (2, 7)
        assert torch.count_nonzero(outputs.crossattn_context).item() == 0


def test_none_mode_has_no_parameters_or_residuals() -> None:
    conditioner = StructuredActionConditioner(
        model_dim=12,
        context_dim=7,
        hidden_dim=16,
        mode="none",
    )

    outputs = conditioner(torch.empty(1, 1, 1))

    assert list(conditioner.parameters()) == []
    assert outputs.adaln_d is None
    assert outputs.adaln_3d is None
    assert outputs.crossattn_context is None


def test_invalid_slot_garbage_cannot_change_action_encoding() -> None:
    torch.manual_seed(7)
    conditioner = StructuredActionConditioner(
        model_dim=12,
        context_dim=7,
        hidden_dim=16,
        mode="action_adaln",
    )
    clean_slots = _example_slots(batch_size=1)
    clean_slots[:, [1, 3, 5], -1] = 0.0
    dirty_slots = clean_slots.clone()
    dirty_slots[:, [1, 3, 5], :4] = torch.tensor(
        [
            [torch.nan, torch.inf, -torch.inf, -99.0],
            [-3.0e30, 2.0e25, -7.0, 11.0],
            [8.0e18, -6.0e19, 5.0, -4.0],
        ]
    )

    clean_feature = conditioner.encode_action(_pack_slots(clean_slots))
    dirty_feature = conditioner.encode_action(_pack_slots(dirty_slots))

    torch.testing.assert_close(dirty_feature, clean_feature, rtol=0.0, atol=0.0)


def test_slot_encoding_is_order_sensitive() -> None:
    torch.manual_seed(13)
    conditioner = StructuredActionConditioner(
        model_dim=12,
        context_dim=7,
        hidden_dim=32,
        mode="action_crossattn",
    )
    original_slots = _example_slots(batch_size=1)
    swapped_slots = original_slots.clone()
    swapped_slots[:, [1, 5]] = swapped_slots[:, [5, 1]]

    original_feature = conditioner.encode_action(_pack_slots(original_slots))
    swapped_feature = conditioner.encode_action(_pack_slots(swapped_slots))

    assert not torch.allclose(original_feature, swapped_feature, rtol=1.0e-6, atol=1.0e-7)


@pytest.mark.parametrize(
    ("mode", "head_name", "output_name"),
    [
        ("delay_adaln", "adaln_d_head", "adaln_d"),
        ("action_adaln", "adaln_3d_head", "adaln_3d"),
        ("action_crossattn", "crossattn_context_head", "crossattn_context"),
        ("hybrid", "crossattn_context_head", "crossattn_context"),
    ],
)
def test_gradient_reaches_each_zero_initialized_head(
    mode: str,
    head_name: str,
    output_name: str,
) -> None:
    torch.manual_seed(19)
    conditioner = StructuredActionConditioner(
        model_dim=12,
        context_dim=7,
        hidden_dim=16,
        mode=mode,
    )
    outputs = conditioner(_pack_slots(_example_slots()), torch.tensor([0.2, 0.5]))
    output = getattr(outputs, output_name)
    assert output is not None

    output.sum().backward()

    head = getattr(conditioner, head_name)
    assert head is not None
    assert head.weight.grad is not None
    assert torch.count_nonzero(head.weight.grad).item() > 0


def test_reset_parameters_restores_all_output_heads_to_exact_zero() -> None:
    conditioner = StructuredActionConditioner(
        model_dim=12,
        context_dim=7,
        hidden_dim=16,
        mode="hybrid",
    )
    assert conditioner.adaln_d_head is not None
    assert conditioner.adaln_3d_head is not None
    assert conditioner.crossattn_context_head is not None
    with torch.no_grad():
        conditioner.adaln_d_head.weight.fill_(1.0)
        conditioner.adaln_3d_head.bias.fill_(1.0)
        conditioner.crossattn_context_head.weight.fill_(1.0)

    conditioner.reset_parameters()

    for head in (
        conditioner.adaln_d_head,
        conditioner.adaln_3d_head,
        conditioner.crossattn_context_head,
    ):
        for parameter in head.parameters():
            assert torch.count_nonzero(parameter).item() == 0


def test_meta_materialization_reset_keeps_legacy_checkpoint_residual_zero() -> None:
    with torch.device("meta"):
        conditioner = StructuredActionConditioner(
            model_dim=12,
            context_dim=7,
            hidden_dim=16,
            mode="hybrid",
        )
    conditioner.to_empty(device="cpu")

    # Mirrors ActionChunk.init_weights() after the full model's meta to_empty.
    conditioner.reset_parameters()
    outputs = conditioner(_pack_slots(_example_slots()), torch.tensor([0.2, 0.5]))

    assert outputs.adaln_d is not None
    assert outputs.adaln_3d is not None
    assert outputs.crossattn_context is not None
    assert torch.count_nonzero(outputs.adaln_d).item() == 0
    assert torch.count_nonzero(outputs.adaln_3d).item() == 0
    assert torch.count_nonzero(outputs.crossattn_context).item() == 0


def test_residual_helpers_change_only_existing_final_tokens() -> None:
    latent = torch.randn(2, 3, 6)
    latent_residual = torch.randn(2, 6)
    context = torch.randn(2, 5, 4)
    context_residual = torch.randn(2, 4)

    changed_latent = add_residual_to_last_latent(latent, latent_residual)
    changed_context = add_residual_to_last_context_token(context, context_residual)

    assert changed_latent.shape == latent.shape
    assert changed_context.shape == context.shape
    torch.testing.assert_close(changed_latent[:, :-1], latent[:, :-1], rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        changed_latent[:, -1], latent[:, -1] + latent_residual, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(changed_context[:, :-1], context[:, :-1], rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        changed_context[:, -1],
        context[:, -1] + context_residual,
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("shape", [(4, 384), (2, 5, 384), (2, 4, 383), (2, 4, 384, 1)])
def test_restore_rejects_invalid_union_action_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="shape"):
        restore_structured_action_slots(torch.zeros(shape))


def test_constructor_rejects_invalid_mode() -> None:
    with pytest.raises(ValueError, match="Unsupported structured conditioning mode"):
        StructuredActionConditioner(
            model_dim=12,
            context_dim=7,
            hidden_dim=16,
            mode="unknown",
        )


def test_delay_mode_rejects_missing_or_non_scalar_delay() -> None:
    conditioner = StructuredActionConditioner(
        model_dim=12,
        context_dim=7,
        hidden_dim=16,
        mode="delay_adaln",
    )
    action = _pack_slots(_example_slots())

    with pytest.raises(ValueError, match="required"):
        conditioner(action)
    with pytest.raises(ValueError, match="one scalar"):
        conditioner(action, torch.zeros(2, 2))


def test_residual_helpers_reject_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="residual must have shape"):
        add_residual_to_last_latent(torch.zeros(2, 3, 4), torch.zeros(2, 5))
    with pytest.raises(ValueError, match="non-empty"):
        add_residual_to_last_context_token(torch.zeros(2, 0, 4), torch.zeros(2, 4))
