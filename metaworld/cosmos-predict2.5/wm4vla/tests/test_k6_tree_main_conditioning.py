# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the Cosmos-main K6 Tree ablation.

The CPU tests deliberately focus on the defining no-PAD Tree contracts:

* Tree self-attention isolates all future branches.
* Joint cross-attention exposes only the real action prefix ``A1..Ad``.
* Rectified-flow noise, time, and loss remain independent across futures.
* The opt-in experiment is wired for ``[O, F1, ..., F6]`` and CP=1.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from cosmos_predict2._src.imaginaire.lazy_config import instantiate
from cosmos_predict2._src.predict2.action.configs.action_conditioned.net import (
    COSMOS_V1_2B_NET_MININET,
)
from cosmos_predict2._src.predict2.action.networks.action_conditioned_minimal_v1_lvg_dit import (
    _pack_k6_tree_delay_embedding,
    _pack_k6_tree_timesteps,
)
from cosmos_predict2._src.predict2.action.networks.wm4vla_tree_attention import (
    WM4VLAK6ActionPrefixCrossAttentionOp,
    WM4VLATreeJointFlexAttentionOp,
    wm4vla_k6_action_prefix_cross_mask,
    wm4vla_tree_joint_mask,
)
from cosmos_predict2._src.predict2.conditioner import DataType
from cosmos_predict2._src.predict2.networks.minimal_v4_dit import SACConfig
from wm4vla.configs.k6_tree_registry import (
    COSMOS_V1_2B_K6_TREE_MAIN_CONDITIONING,
)
from wm4vla.models.k6_tree_main_conditioning import (
    K6_TREE_BRANCHES,
    K6TreeMainConditioningConfig,
    K6TreeMainConditioningRectifiedFlow,
)


def test_tree_self_mask_truth_table() -> None:
    """O sees O; every Fd sees only O and itself."""

    tokens_per_frame = 3
    frames = K6_TREE_BRANCHES + 1
    sequence_length = frames * tokens_per_frame
    query_index = torch.arange(sequence_length)[:, None]
    key_index = torch.arange(sequence_length)[None, :]

    visibility = wm4vla_tree_joint_mask(
        query_index,
        key_index,
        tokens_per_frame=tokens_per_frame,
    )

    expected = torch.zeros(sequence_length, sequence_length, dtype=torch.bool)
    for query_token in range(sequence_length):
        query_frame = query_token // tokens_per_frame
        visible_frames = {0, query_frame}
        for key_token in range(sequence_length):
            expected[query_token, key_token] = (
                key_token // tokens_per_frame in visible_frames
            )

    torch.testing.assert_close(visibility, expected)
    assert visibility[:tokens_per_frame].sum().item() == tokens_per_frame**2
    for delay in range(1, frames):
        branch_rows = visibility[
            delay * tokens_per_frame : (delay + 1) * tokens_per_frame
        ]
        assert branch_rows.sum().item() == 2 * tokens_per_frame**2


def test_tree_self_mask_rejects_nonpositive_frame_size() -> None:
    with pytest.raises(ValueError, match="tokens_per_frame must be positive"):
        wm4vla_tree_joint_mask(
            torch.tensor(0),
            torch.tensor(0),
            tokens_per_frame=0,
        )


def test_global_sampler_timestep_keeps_shared_source_at_zero() -> None:
    global_time = torch.tensor([[19.0], [23.0]])

    packed = _pack_k6_tree_timesteps(
        global_time,
        branches=K6_TREE_BRANCHES,
    )

    assert packed.shape == (2, K6_TREE_BRANCHES + 1)
    torch.testing.assert_close(packed[:, 0], torch.zeros(2))
    torch.testing.assert_close(
        packed[:, 1:],
        global_time.expand(-1, K6_TREE_BRANCHES),
    )


def test_packed_training_timesteps_force_shared_source_to_zero() -> None:
    timesteps = torch.arange(14, dtype=torch.float32).reshape(2, 7) + 1

    packed = _pack_k6_tree_timesteps(
        timesteps,
        branches=K6_TREE_BRANCHES,
    )

    torch.testing.assert_close(packed[:, 0], torch.zeros(2))
    torch.testing.assert_close(packed[:, 1:], timesteps[:, 1:])


def test_k6_delay_embedding_zeros_shared_source_and_preserves_every_future() -> None:
    delay_embedding = torch.arange(
        2 * K6_TREE_BRANCHES * 4,
        dtype=torch.float32,
    ).reshape(2, K6_TREE_BRANCHES, 4)

    packed = _pack_k6_tree_delay_embedding(
        delay_embedding,
        branches=K6_TREE_BRANCHES,
    )

    assert packed.shape == (2, K6_TREE_BRANCHES + 1, 4)
    torch.testing.assert_close(packed[:, 0], torch.zeros(2, 4))
    torch.testing.assert_close(packed[:, 1:], delay_embedding)


def test_k6_cross_visibility_truth_table_on_cpu() -> None:
    """O sees base; Fd sees base plus only A1..Ad, with no PAD columns."""

    branches = K6_TREE_BRANCHES
    base_tokens = 2
    tokens_per_frame = 3
    query_tokens = (branches + 1) * tokens_per_frame
    context_tokens = base_tokens + branches
    actual = wm4vla_k6_action_prefix_cross_mask(
        torch.arange(query_tokens)[:, None],
        torch.arange(context_tokens)[None, :],
        tokens_per_frame=tokens_per_frame,
        base_context_tokens=base_tokens,
        action_context_tokens=branches,
    )

    expected = torch.zeros_like(actual)
    expected[:tokens_per_frame, :base_tokens] = True
    action_start = base_tokens
    for delay in range(1, branches + 1):
        branch_rows = slice(
            delay * tokens_per_frame,
            (delay + 1) * tokens_per_frame,
        )
        expected[branch_rows, :base_tokens] = True
        expected[branch_rows, action_start : action_start + delay] = True

    torch.testing.assert_close(actual, expected)
    visible_per_frame = [
        int(actual[frame * tokens_per_frame].sum())
        for frame in range(branches + 1)
    ]
    assert visible_per_frame == [base_tokens + delay for delay in range(branches + 1)]


@pytest.mark.gpus(1)
def test_tree_flex_attention_matches_dense_reference_forward_backward() -> None:
    torch.manual_seed(0)
    frames, height, width = K6_TREE_BRANCHES + 1, 2, 2
    sequence_length = frames * height * width
    shape = (1, sequence_length, 2, 16)
    flex_inputs = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(3)
    ]
    dense_inputs = [value.detach().clone().requires_grad_(True) for value in flex_inputs]
    video_size = SimpleNamespace(T=frames, H=height, W=width)

    actual = WM4VLATreeJointFlexAttentionOp()(
        *flex_inputs,
        video_size=video_size,
    )
    query_index = torch.arange(sequence_length, device="cuda")[:, None]
    key_index = torch.arange(sequence_length, device="cuda")[None, :]
    dense_mask = wm4vla_tree_joint_mask(
        query_index,
        key_index,
        tokens_per_frame=height * width,
    )[None, None]
    expected = F.scaled_dot_product_attention(
        dense_inputs[0].transpose(1, 2),
        dense_inputs[1].transpose(1, 2),
        dense_inputs[2].transpose(1, 2),
        attn_mask=dense_mask,
    ).transpose(1, 2).contiguous().flatten(2)

    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)
    actual.float().square().mean().backward()
    expected.float().square().mean().backward()
    for actual_input, expected_input in zip(flex_inputs, dense_inputs, strict=True):
        torch.testing.assert_close(
            actual_input.grad,
            expected_input.grad,
            rtol=0.08,
            atol=0.01,
        )


@pytest.mark.gpus(1)
def test_k6_cross_attention_matches_dense_reference_forward_backward() -> None:
    torch.manual_seed(1)
    branches, base_tokens, height, width = K6_TREE_BRANCHES, 3, 2, 2
    tokens_per_frame = height * width
    query_length = (branches + 1) * tokens_per_frame
    context_length = base_tokens + branches
    query_shape = (1, query_length, 2, 16)
    context_shape = (1, context_length, 2, 16)
    actual_inputs = [
        torch.randn(query_shape, device="cuda", dtype=torch.bfloat16, requires_grad=True),
        torch.randn(context_shape, device="cuda", dtype=torch.bfloat16, requires_grad=True),
        torch.randn(context_shape, device="cuda", dtype=torch.bfloat16, requires_grad=True),
    ]
    reference_inputs = [
        value.detach().clone().requires_grad_(True) for value in actual_inputs
    ]

    actual = WM4VLAK6ActionPrefixCrossAttentionOp(
        action_context_tokens=branches
    )(
        *actual_inputs,
        video_size=SimpleNamespace(T=branches + 1, H=height, W=width),
    )

    visibility = torch.zeros(
        query_length,
        context_length,
        device="cuda",
        dtype=torch.bool,
    )
    visibility[:tokens_per_frame, :base_tokens] = True
    action_start = base_tokens
    for delay in range(1, branches + 1):
        branch_rows = slice(delay * tokens_per_frame, (delay + 1) * tokens_per_frame)
        visibility[branch_rows, :base_tokens] = True
        visibility[branch_rows, action_start : action_start + delay] = True
    expected = F.scaled_dot_product_attention(
        reference_inputs[0].transpose(1, 2),
        reference_inputs[1].transpose(1, 2),
        reference_inputs[2].transpose(1, 2),
        attn_mask=visibility[None, None],
    ).transpose(1, 2).contiguous().flatten(2)

    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)
    actual.float().square().mean().backward()
    expected.float().square().mean().backward()
    for actual_input, expected_input in zip(
        actual_inputs,
        reference_inputs,
        strict=True,
    ):
        torch.testing.assert_close(
            actual_input.grad,
            expected_input.grad,
            rtol=0.08,
            atol=0.01,
        )


@pytest.mark.gpus(1)
def test_k6_cross_attention_production_shape_forward_backward_is_finite() -> None:
    torch.manual_seed(2)
    branches = K6_TREE_BRANCHES
    height = width = 16
    query_length = (branches + 1) * height * width
    context_length = 512 + branches
    query = torch.randn(
        1,
        query_length,
        16,
        128,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    key = torch.randn(
        1,
        context_length,
        16,
        128,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    value = torch.randn_like(key, requires_grad=True)

    output = WM4VLAK6ActionPrefixCrossAttentionOp(
        action_context_tokens=branches
    )(
        query,
        key,
        value,
        video_size=SimpleNamespace(T=branches + 1, H=height, W=width),
    )

    assert output.shape == (1, query_length, 16 * 128)
    assert output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()
    output.float().square().mean().backward()
    for tensor in (query, key, value):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def _reference_pack_future(
    value: torch.Tensor,
    *,
    batch: int,
    branches: int,
) -> torch.Tensor:
    """Independent reference for ``(B*K,C,1,H,W) -> (B,C,K,H,W)``."""

    _, channels, _, height, width = value.shape
    return (
        value.reshape(batch, branches, channels, 1, height, width)
        .permute(0, 2, 1, 3, 4, 5)
        .squeeze(3)
        .contiguous()
    )


def test_pack_independent_future_draws_preserves_branch_order() -> None:
    batch, channels, height, width = 2, 2, 2, 1
    branches = K6_TREE_BRANCHES
    x0 = torch.arange(
        batch * channels * (branches + 1) * height * width,
        dtype=torch.float32,
    ).reshape(batch, channels, branches + 1, height, width)
    future_shape = (batch * branches, channels, 1, height, width)
    num_future_values = torch.tensor(future_shape).prod().item()
    future_noise = torch.arange(num_future_values, dtype=torch.float32).reshape(
        future_shape
    )
    future_xt = future_noise + 100
    future_velocity = future_noise + 200
    future_timesteps = torch.arange(batch * branches, dtype=torch.float32) + 1
    future_sigmas = future_timesteps / 100

    (
        packed_noise,
        packed_xt,
        packed_velocity,
        packed_timesteps,
        packed_sigmas,
    ) = K6TreeMainConditioningRectifiedFlow.pack_independent_future_draws(
        x0,
        future_noise,
        future_xt,
        future_velocity,
        future_timesteps,
        future_sigmas,
        branches=branches,
    )

    source = x0[:, :, :1]
    zero_source = torch.zeros_like(source)
    torch.testing.assert_close(
        packed_noise,
        torch.cat(
            (
                zero_source,
                _reference_pack_future(
                    future_noise, batch=batch, branches=branches
                ),
            ),
            dim=2,
        ),
    )
    torch.testing.assert_close(
        packed_xt,
        torch.cat(
            (
                source,
                _reference_pack_future(
                    future_xt, batch=batch, branches=branches
                ),
            ),
            dim=2,
        ),
    )
    torch.testing.assert_close(
        packed_velocity,
        torch.cat(
            (
                -source,
                _reference_pack_future(
                    future_velocity, batch=batch, branches=branches
                ),
            ),
            dim=2,
        ),
    )
    torch.testing.assert_close(
        packed_timesteps,
        torch.cat(
            (
                torch.zeros(batch, 1),
                future_timesteps.reshape(batch, branches),
            ),
            dim=1,
        ),
    )
    torch.testing.assert_close(
        packed_sigmas,
        torch.cat(
            (
                torch.zeros(batch, 1),
                future_sigmas.reshape(batch, branches),
            ),
            dim=1,
        ),
    )


def test_pack_independent_future_draws_rejects_shared_time_vector() -> None:
    branches = K6_TREE_BRANCHES
    x0 = torch.zeros(1, 1, branches + 1, 1, 1)
    future = torch.zeros(branches, 1, 1, 1, 1)

    with pytest.raises(ValueError, match="timestep count"):
        K6TreeMainConditioningRectifiedFlow.pack_independent_future_draws(
            x0,
            future,
            future,
            future,
            torch.zeros(1),
            torch.zeros(branches),
            branches=branches,
        )


def test_unpack_tree_latents_reconstructs_six_exact_k1_pairs() -> None:
    branches = K6_TREE_BRANCHES
    latent = torch.arange(
        2 * 3 * (branches + 1) * 2 * 1,
        dtype=torch.float32,
    ).reshape(2, 3, branches + 1, 2, 1)

    clips = K6TreeMainConditioningRectifiedFlow.unpack_tree_latents(
        latent,
        branches=branches,
    )

    assert clips.shape == (2 * branches, 3, 2, 2, 1)
    clips = clips.reshape(2, branches, 3, 2, 2, 1)
    for delay in range(branches):
        torch.testing.assert_close(clips[:, delay, :, 0], latent[:, :, 0])
        torch.testing.assert_close(
            clips[:, delay, :, 1],
            latent[:, :, delay + 1],
        )


def test_independent_future_loss_equals_mean_of_six_ordinary_t2_losses() -> None:
    batch, channels, height, width = 2, 2, 2, 1
    branches = K6_TREE_BRANCHES
    shape = (batch, channels, branches + 1, height, width)
    prediction = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(
        shape
    )
    target = torch.flip(prediction, dims=(2,)) / 7
    # The conditional source is replaced exactly by the model.  Deliberately
    # make its residual huge to verify this helper evaluates only six futures.
    prediction[:, :, 0] = 10_000
    target[:, :, 0] = -10_000
    weights = torch.arange(1, batch * branches + 1, dtype=torch.float32).reshape(
        batch, branches
    )

    actual = K6TreeMainConditioningRectifiedFlow.independent_future_loss(
        prediction,
        target,
        weights,
        branches=branches,
    )

    ordinary_t2_losses = []
    for batch_index in range(batch):
        for branch_index in range(branches):
            future_residual = (
                prediction[batch_index, :, branch_index + 1]
                - target[batch_index, :, branch_index + 1]
            )
            zero_source_residual = torch.zeros_like(future_residual)
            t2_residual = torch.stack(
                (zero_source_residual, future_residual), dim=1
            )
            ordinary_t2_losses.append(
                weights[batch_index, branch_index] * t2_residual.square().mean()
            )
    expected = torch.stack(ordinary_t2_losses).mean()

    torch.testing.assert_close(actual, expected)


def _valid_k6_config(**overrides) -> K6TreeMainConditioningConfig:
    values = dict(
        state_t=K6_TREE_BRANCHES + 1,
        min_num_conditional_frames=1,
        max_num_conditional_frames=1,
        conditional_frames_probs=None,
    )
    values.update(overrides)
    return K6TreeMainConditioningConfig(**values)


def test_k6_config_contract() -> None:
    config = _valid_k6_config()

    assert config.k6_tree_branches == 6
    assert config.state_t == 7
    assert config.min_num_conditional_frames == 1
    assert config.max_num_conditional_frames == 1
    assert config.conditional_frames_probs is None
    assert config.independent_future_time is True


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"k6_tree_branches": 5}, "exactly 6 branches"),
        ({"state_t": 6}, "requires state_t=7"),
        ({"min_num_conditional_frames": 0}, "exactly one shared"),
        ({"max_num_conditional_frames": 2}, "exactly one shared"),
        ({"independent_future_time": False}, "independent future"),
    ],
)
def test_k6_config_rejects_noncomparable_modes(override: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _valid_k6_config(**override)


def _instantiate_tiny_network(config_template, *, sac_mode: str = "none"):
    config = copy.deepcopy(config_template)
    config.max_img_h = 16
    config.max_img_w = 16
    config.max_frames = 8
    config.model_channels = 64
    config.num_blocks = 1
    config.num_heads = 4
    config.adaln_lora_dim = 16
    config.action_dim = 5
    config.num_action_per_chunk = K6_TREE_BRANCHES
    config.sac_config = SACConfig(mode=sac_mode)
    return instantiate(config)


@pytest.mark.gpus(1)
def test_k6_action_context_is_pad_invariant_and_has_zero_pad_gradient() -> None:
    tree = _instantiate_tiny_network(
        COSMOS_V1_2B_K6_TREE_MAIN_CONDITIONING,
        sac_mode="block_wise",
    ).to(device="cuda")
    action = torch.randn(2, K6_TREE_BRANCHES, 5, device="cuda")
    action[..., -1] = 1

    baseline = tree._encode_action_prefix(action).detach().clone()
    assert baseline.shape[:2] == (2, K6_TREE_BRANCHES)
    assert isinstance(
        tree.blocks[0].cross_attn.attn_op,
        WM4VLAK6ActionPrefixCrossAttentionOp,
    )

    with torch.no_grad():
        tree.action_context_pad_token.add_(1000)
    changed = tree._encode_action_prefix(action)
    torch.testing.assert_close(changed, baseline, rtol=0.0, atol=0.0)

    tree.zero_grad(set_to_none=True)
    tree._encode_action_prefix(action).float().square().mean().backward()
    pad_gradient = tree.action_context_pad_token.grad
    assert pad_gradient is None or torch.count_nonzero(pad_gradient) == 0


@pytest.mark.gpus(1)
def test_k6_action_context_rejects_any_pad_slot() -> None:
    tree = _instantiate_tiny_network(
        COSMOS_V1_2B_K6_TREE_MAIN_CONDITIONING,
        sac_mode="block_wise",
    ).to(device="cuda")
    action = torch.randn(1, K6_TREE_BRANCHES, 5, device="cuda")
    action[..., -1] = 1
    action[:, -1, -1] = 0

    with pytest.raises(ValueError, match="all six action slots"):
        tree._encode_action_prefix(action)


@pytest.mark.gpus(1)
def test_main_checkpoint_keys_strict_load_into_parameter_free_k6_tree() -> None:
    main = _instantiate_tiny_network(COSMOS_V1_2B_NET_MININET)
    tree = _instantiate_tiny_network(
        COSMOS_V1_2B_K6_TREE_MAIN_CONDITIONING,
        sac_mode="block_wise",
    )

    main_state = main.state_dict()
    tree_state = tree.state_dict()
    assert main_state.keys() == tree_state.keys()
    incompatible = tree.load_state_dict(main_state, strict=True)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []


@pytest.mark.gpus(1)
def test_tiny_k6_blockwise_checkpoint_forward_backward() -> None:
    tree = _instantiate_tiny_network(
        COSMOS_V1_2B_K6_TREE_MAIN_CONDITIONING,
        sac_mode="block_wise",
    ).to(device="cuda")
    tree.train()
    action = torch.randn(1, K6_TREE_BRANCHES, 5, device="cuda")
    action[..., -1] = 1
    timesteps = torch.arange(7, device="cuda", dtype=torch.float32).unsqueeze(0)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = tree(
            x_B_C_T_H_W=torch.randn(
                1,
                16,
                7,
                4,
                4,
                device="cuda",
                dtype=torch.bfloat16,
            ),
            timesteps_B_T=timesteps,
            crossattn_emb=torch.randn(
                1,
                8,
                1024,
                device="cuda",
                dtype=torch.bfloat16,
            ),
            condition_video_input_mask_B_C_T_H_W=torch.zeros(
                1,
                1,
                7,
                4,
                4,
                device="cuda",
                dtype=torch.bfloat16,
            ),
            fps=torch.full((1,), 80.0, device="cuda"),
            padding_mask=torch.zeros(
                1,
                1,
                4,
                4,
                device="cuda",
                dtype=torch.bfloat16,
            ),
            data_type=DataType.VIDEO,
            action=action,
            delay_scalar=torch.linspace(
                1 / 6,
                1,
                K6_TREE_BRANCHES,
                device="cuda",
            ).reshape(1, K6_TREE_BRANCHES, 1),
        )

    assert output.shape == (1, 16, 7, 4, 4)
    assert torch.isfinite(output).all()
    output.float().square().mean().backward()
    assert any(parameter.grad is not None for parameter in tree.parameters())
    for delay_embedder in (tree.delay_embedder_B_D, tree.delay_embedder_B_3D):
        gradient = delay_embedder.fc2.weight.grad
        assert gradient is not None
        assert torch.isfinite(gradient).all()


def test_k6_experiment_wiring_invariants() -> None:
    from wm4vla.configs.experiments import (
        ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning as experiment,
    )

    assert experiment.model.config.state_t == 7
    assert experiment.model.config.k6_tree_branches == 6
    assert experiment.model.config.independent_future_time is True
    assert experiment.model.config.min_num_conditional_frames == 1
    assert experiment.model.config.max_num_conditional_frames == 1
    assert experiment.model.config.conditional_frames_probs is None
    assert experiment.model.config.net.k6_tree_branches == 6
    assert experiment.model.config.net.sac_config.mode == "block_wise"
    assert experiment.model_parallel.context_parallel_size == 1
    assert experiment.dataloader_train.batch_size == 1

    overrides = {
        key: value
        for default in experiment.defaults
        if isinstance(default, Mapping)
        for key, value in default.items()
        if key.startswith("override /")
    }
    assert overrides == {
        "override /model": (
            "k6_tree_main_conditioned_video2world_fsdp_rectified_flow"
        ),
        "override /net": "cosmos_v1_2B_k6_tree_main_conditioning",
        "override /conditioner": "action_conditioned_video_conditioner",
        "override /data_train": "metaworld_mt50_256_k6_tree_train",
        "override /data_val": "metaworld_mt50_256_k6_tree_val",
    }
