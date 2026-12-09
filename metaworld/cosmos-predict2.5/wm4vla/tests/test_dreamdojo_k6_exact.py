from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from cosmos_predict2._src.predict2.action.networks.action_conditioned_minimal_v1_lvg_dit import (
    DreamDojoActionConditionedMinimalV1LVGDiT,
)
from cosmos_predict2._src.predict2.action.networks.dreamdojo_vlash_attention import (
    FULL_SELF_ATTENTION_MODE,
    VLASH_K6_SHARED_ACTION_EXACT_V1,
    VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1,
    VLASHK6SharedActionCrossAttentionOp,
    VLASHK6SharedPrefixFlexAttentionOp,
    vlash_k6_shared_prefix_mask,
)
from cosmos_predict2._src.predict2.networks.minimal_v4_dit import SACConfig, VideoSize


def test_k6_tree_mask_has_only_source_and_same_future_visibility() -> None:
    tokens_per_frame = 2
    sequence = 7 * tokens_per_frame
    query = torch.arange(sequence)[:, None]
    key = torch.arange(sequence)[None, :]
    mask = vlash_k6_shared_prefix_mask(
        query,
        key,
        tokens_per_frame=tokens_per_frame,
    )

    for query_frame in range(7):
        visible_frames = {
            key_frame
            for key_frame in range(7)
            if bool(mask[query_frame * tokens_per_frame, key_frame * tokens_per_frame])
        }
        expected = {0} if query_frame == 0 else {0, query_frame}
        assert visible_frames == expected


def _tiny_kwargs(mode: str) -> dict:
    return dict(
        max_img_h=8,
        max_img_w=8,
        max_frames=8,
        in_channels=2,
        out_channels=2,
        patch_spatial=2,
        patch_temporal=1,
        model_channels=64,
        num_blocks=1,
        num_heads=4,
        concat_padding_mask=True,
        pos_emb_cls="rope3d",
        pos_emb_learnable=True,
        pos_emb_interpolation="crop",
        use_adaln_lora=True,
        adaln_lora_dim=8,
        atten_backend="minimal_a2a",
        extra_per_block_abs_pos_emb=False,
        rope_h_extrapolation_ratio=1.0,
        rope_w_extrapolation_ratio=1.0,
        rope_t_extrapolation_ratio=1.0,
        rope_enable_fps_modulation=False,
        sac_config=SACConfig(mode="block_wise"),
        action_dim=5,
        num_action_per_chunk=6,
        crossattn_emb_channels=32,
        use_crossattn_projection=False,
        self_attention_mode=mode,
    )


def _materialize(mode: str) -> DreamDojoActionConditionedMinimalV1LVGDiT:
    with torch.device("meta"):
        net = DreamDojoActionConditionedMinimalV1LVGDiT(**_tiny_kwargs(mode))
    net.to_empty(device="cuda")
    net.init_weights()
    with torch.no_grad():
        for block in net.blocks:
            for modulation in (
                block.adaln_modulation_self_attn,
                block.adaln_modulation_cross_attn,
                block.adaln_modulation_mlp,
            ):
                nn.init.normal_(modulation[-1].weight, std=0.02)
        for embedder in (net.delay_embedder_B_D, net.delay_embedder_B_3D):
            nn.init.normal_(embedder.fc2.weight, std=0.02)
            nn.init.normal_(embedder.fc2.bias, std=0.02)
    return net.to(dtype=torch.bfloat16).eval()


def _union_action(raw_slots: torch.Tensor, valid_through: int) -> torch.Tensor:
    slots = raw_slots.clone()
    slots[..., -1] = (
        torch.arange(6, device=slots.device) < valid_through
    ).to(slots.dtype)
    union = torch.zeros(
        slots.shape[0], 4, 384, device=slots.device, dtype=slots.dtype
    )
    union[:, :3, 169:179] = slots.reshape(slots.shape[0], 3, 10)
    return union


def _forward(
    net: DreamDojoActionConditionedMinimalV1LVGDiT,
    x: torch.Tensor,
    action: torch.Tensor,
    delay: torch.Tensor,
    context: torch.Tensor,
) -> torch.Tensor:
    return net(
        x,
        torch.full(
            (x.shape[0], 1), 0.25, device=x.device, dtype=x.dtype
        ),
        context,
        condition_video_input_mask_B_C_T_H_W=torch.zeros(
            x.shape[0], 1, x.shape[2], x.shape[3], x.shape[4],
            device=x.device, dtype=x.dtype,
        ),
        padding_mask=torch.zeros(
            x.shape[0], x.shape[3], x.shape[4], device=x.device, dtype=x.dtype
        ),
        action=action,
        delay_scalar=delay,
    )


@pytest.mark.gpus(1)
def test_k6_full_forward_and_gradients_match_six_k1_iso_branches() -> None:
    torch.manual_seed(101)
    k1 = _materialize(VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1)
    k6 = _materialize(VLASH_K6_SHARED_ACTION_EXACT_V1)
    k6.load_state_dict(k1.state_dict(), strict=True)
    assert tuple(k6.state_dict()) == tuple(k1.state_dict())
    assert isinstance(k6.blocks[0].self_attn.attn_op, VLASHK6SharedPrefixFlexAttentionOp)
    assert isinstance(k6.blocks[0].cross_attn.attn_op, VLASHK6SharedActionCrossAttentionOp)

    source = torch.randn(1, 2, 1, 8, 8, device="cuda", dtype=torch.bfloat16)
    futures = torch.randn(1, 2, 6, 8, 8, device="cuda", dtype=torch.bfloat16)
    packed_x = torch.cat((source, futures), dim=2).requires_grad_(True)
    raw_slots = torch.randn(1, 6, 5, device="cuda", dtype=torch.bfloat16)
    full_action = _union_action(raw_slots, 6).requires_grad_(True)
    delays = torch.linspace(
        0, 1, 6, device="cuda", dtype=torch.bfloat16
    ).view(1, 6, 1).requires_grad_(True)
    context = torch.randn(1, 5, 32, device="cuda", dtype=torch.bfloat16)

    k6_output = _forward(k6, packed_x, full_action, delays, context)
    reference_outputs = []
    reference_inputs = []
    reference_actions = []
    reference_delays = []
    for delay in range(1, 7):
        branch_x = torch.cat((source, futures[:, :, delay - 1 : delay]), dim=2)
        branch_x = branch_x.detach().clone().requires_grad_(True)
        branch_action = _union_action(raw_slots, delay).requires_grad_(True)
        branch_delay = torch.tensor(
            [[(delay - 1) / 5]],
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        reference_outputs.append(
            _forward(k1, branch_x, branch_action, branch_delay, context)
        )
        reference_inputs.append(branch_x)
        reference_actions.append(branch_action)
        reference_delays.append(branch_delay)

    for delay, reference in enumerate(reference_outputs, start=1):
        torch.testing.assert_close(
            k6_output[:, :, 0], reference[:, :, 0], rtol=2e-2, atol=2e-2
        )
        torch.testing.assert_close(
            k6_output[:, :, delay], reference[:, :, 1], rtol=2e-2, atol=2e-2
        )

    k6_loss = k6_output[:, :, 1:].float().square().mean()
    reference_loss = sum(
        output[:, :, 1].float().square().mean() for output in reference_outputs
    ) / 6
    k6_loss.backward()
    reference_loss.backward()

    expected_source_grad = sum(value.grad[:, :, :1] for value in reference_inputs)
    expected_source_grad = expected_source_grad / 6
    torch.testing.assert_close(
        packed_x.grad[:, :, :1], expected_source_grad, rtol=7e-2, atol=3e-2
    )
    for delay, branch_x in enumerate(reference_inputs, start=1):
        torch.testing.assert_close(
            packed_x.grad[:, :, delay : delay + 1],
            branch_x.grad[:, :, 1:2] / 6,
            rtol=7e-2,
            atol=3e-2,
        )

    valid_coordinates = (173, 178)
    expected_action_grad = sum(action.grad for action in reference_actions) / 6
    action_coordinate_mask = torch.ones_like(full_action.grad, dtype=torch.bool)
    action_coordinate_mask[:, :3, list(valid_coordinates)] = False
    torch.testing.assert_close(
        full_action.grad[action_coordinate_mask],
        expected_action_grad[action_coordinate_mask],
        rtol=8e-2,
        atol=3e-2,
    )
    expected_delay_grad = torch.cat([delay.grad for delay in reference_delays], dim=1) / 6
    torch.testing.assert_close(
        delays.grad.squeeze(-1), expected_delay_grad, rtol=8e-2, atol=3e-2
    )

    k1_parameters = dict(k1.named_parameters())
    for name, parameter in k6.named_parameters():
        if parameter.grad is None and k1_parameters[name].grad is None:
            continue
        assert parameter.grad is not None and k1_parameters[name].grad is not None, name
        torch.testing.assert_close(
            parameter.grad,
            k1_parameters[name].grad,
            rtol=1e-1,
            atol=4e-2,
            msg=lambda message, parameter_name=name: f"{parameter_name}: {message}",
        )


@pytest.mark.gpus(1)
def test_k6_full_model_isolates_future_branches() -> None:
    torch.manual_seed(107)
    net = _materialize(VLASH_K6_SHARED_ACTION_EXACT_V1)
    x = torch.randn(1, 2, 7, 8, 8, device="cuda", dtype=torch.bfloat16)
    raw_slots = torch.randn(1, 6, 5, device="cuda", dtype=torch.bfloat16)
    action = _union_action(raw_slots, 6)
    delay = torch.linspace(0, 1, 6, device="cuda", dtype=torch.bfloat16).view(
        1, 6, 1
    )
    context = torch.randn(1, 5, 32, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        baseline = _forward(net, x, action, delay, context)
        changed_x = x.clone()
        changed_x[:, :, 4] += 0.5
        changed = _forward(net, changed_x, action, delay, context)

    for frame in (0, 1, 2, 3, 5, 6):
        torch.testing.assert_close(
            changed[:, :, frame], baseline[:, :, frame], rtol=0.0, atol=0.0
        )
    assert not torch.equal(changed[:, :, 4], baseline[:, :, 4])


@pytest.mark.gpus(1)
def test_k6_attention_ops_handle_production_shape_forward_backward() -> None:
    torch.manual_seed(109)
    video_size = VideoSize(T=7, H=16, W=16)
    sequence = 7 * 16 * 16
    heads = 16
    head_dim = 128
    q = torch.randn(
        1, sequence, heads, head_dim, device="cuda", dtype=torch.float32,
        requires_grad=True,
    )
    k = torch.randn_like(q, dtype=torch.float32, requires_grad=True)
    v = torch.randn_like(q, dtype=torch.bfloat16, requires_grad=True)
    self_output = VLASHK6SharedPrefixFlexAttentionOp()(q, k, v, video_size=video_size)

    context_length = 512 + 12
    cross_k = torch.randn(
        1, context_length, heads, head_dim, device="cuda", dtype=torch.float32,
        requires_grad=True,
    )
    cross_v = torch.randn_like(cross_k, dtype=torch.bfloat16, requires_grad=True)
    cross_output = VLASHK6SharedActionCrossAttentionOp(action_context_tokens=6)(
        q, cross_k, cross_v, video_size=video_size
    )
    assert self_output.shape == cross_output.shape == (1, sequence, heads * head_dim)
    loss = self_output.float().square().mean() + cross_output.float().square().mean()
    loss.backward()
    for tensor in (q, k, v, cross_k, cross_v):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_k6_mode_fails_closed_without_blockwise_checkpointing() -> None:
    with pytest.raises(ValueError, match="requires sac_config.mode=block_wise"):
        DreamDojoActionConditionedMinimalV1LVGDiT(
            self_attention_mode=VLASH_K6_SHARED_ACTION_EXACT_V1,
            sac_config=SACConfig(mode="mm_only"),
        )


def test_full_mode_constant_remains_unchanged() -> None:
    assert FULL_SELF_ATTENTION_MODE == "full"
