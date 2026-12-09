from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cosmos_predict2._src.imaginaire.utils.config_helper import override
from cosmos_predict2._src.predict2.action.configs.action_conditioned.net import (
    COSMOS_V1_2B_NET_MININET_DREAMDOJO_CROSSATTN,
)
from cosmos_predict2._src.predict2.action.networks.action_conditioned_minimal_v1_lvg_dit import (
    DreamDojoActionConditionedMinimalV1LVGDiT,
)
from cosmos_predict2._src.predict2.action.networks.dreamdojo_vlash_attention import (
    FULL_SELF_ATTENTION_MODE,
    VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1,
    VLASH_PREFIX_CAUSAL_FLEX_V1,
    VLASHConditioningIsolatedCrossAttentionOp,
    VLASHPrefixCausalFlexAttentionOp,
    install_dreamdojo_self_attention_mode,
    vlash_conditioning_isolation_mask,
    vlash_prefix_causal_mask,
)
from cosmos_predict2._src.predict2.networks.minimal_v4_dit import Attention, SACConfig, VideoSize
from wm4vla.configs.action_conditioned.config import make_config


def test_vlash_prefix_causal_mask_has_expected_t2_visibility() -> None:
    tokens_per_frame = 3
    query_index = torch.arange(2 * tokens_per_frame)[:, None]
    key_index = torch.arange(2 * tokens_per_frame)[None, :]

    actual = vlash_prefix_causal_mask(
        query_index,
        key_index,
        tokens_per_frame=tokens_per_frame,
    )
    expected = torch.tensor(
        [
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_vlash_conditioning_isolation_mask_is_query_aware() -> None:
    tokens_per_frame = 3
    context_length = 10
    action_context_tokens = 6
    query_index = torch.arange(2 * tokens_per_frame)[:, None]
    key_index = torch.arange(context_length)[None, :]

    actual = vlash_conditioning_isolation_mask(
        query_index,
        key_index,
        tokens_per_frame=tokens_per_frame,
        context_length=context_length,
        action_context_tokens=action_context_tokens,
    )
    expected = torch.ones(2 * tokens_per_frame, context_length, dtype=torch.bool)
    expected[:tokens_per_frame, -action_context_tokens:] = False
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_dreamdojo_net_config_defaults_to_full_attention_and_is_overridable() -> None:
    assert COSMOS_V1_2B_NET_MININET_DREAMDOJO_CROSSATTN.self_attention_mode == FULL_SELF_ATTENTION_MODE
    config = override(
        make_config(),
        [
            "--",
            "experiment=dreamdojo_2b_metaworld_mt50_256_external_lightvae",
            f"model.config.net.self_attention_mode={VLASH_PREFIX_CAUSAL_FLEX_V1}",
            "model.config.net.sac_config.mode=block_wise",
        ],
    )
    assert config.model.config.net.self_attention_mode == VLASH_PREFIX_CAUSAL_FLEX_V1
    assert config.model.config.net.sac_config.mode == "block_wise"

    iso_config = override(
        make_config(),
        [
            "--",
            "experiment=dreamdojo_2b_metaworld_mt50_256_external_lightvae",
            f"model.config.net.self_attention_mode={VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1}",
            "model.config.net.sac_config.mode=block_wise",
        ],
    )
    assert (
        iso_config.model.config.net.self_attention_mode
        == VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1
    )


@pytest.mark.parametrize(
    "mode", [VLASH_PREFIX_CAUSAL_FLEX_V1, VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1]
)
def test_vlash_mode_fails_closed_without_block_wise_checkpointing(mode: str) -> None:
    with pytest.raises(ValueError, match="requires sac_config.mode=block_wise"):
        DreamDojoActionConditionedMinimalV1LVGDiT(
            self_attention_mode=mode,
            sac_config=SACConfig(mode="mm_only"),
        )


def test_vlash_operator_installation_has_no_state_dict_entries() -> None:
    class ToyAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.projection = nn.Linear(4, 4, bias=False)
            self.attn_op = nn.Identity()

    class ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = ToyAttention()

    class ToyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([ToyBlock(), ToyBlock()])

    net = ToyNet()
    state_keys_before = tuple(net.state_dict())
    install_dreamdojo_self_attention_mode(net, VLASH_PREFIX_CAUSAL_FLEX_V1)

    assert all(isinstance(block.self_attn.attn_op, VLASHPrefixCausalFlexAttentionOp) for block in net.blocks)
    assert tuple(net.state_dict()) == state_keys_before


def test_full_mode_installation_is_an_exact_no_op() -> None:
    class ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Linear(4, 4)
            self.cross_attn = nn.Linear(4, 4)

    class ToyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([ToyBlock()])

    net = ToyNet()
    state_before = {name: tensor.detach().clone() for name, tensor in net.state_dict().items()}
    self_attention_before = net.blocks[0].self_attn
    cross_attention_before = net.blocks[0].cross_attn

    install_dreamdojo_self_attention_mode(net, FULL_SELF_ATTENTION_MODE)

    assert net.blocks[0].self_attn is self_attention_before
    assert net.blocks[0].cross_attn is cross_attention_before
    for name, expected in state_before.items():
        torch.testing.assert_close(net.state_dict()[name], expected, rtol=0.0, atol=0.0)


def test_k1_iso_operator_installation_has_no_state_dict_entries() -> None:
    class ToyAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.projection = nn.Linear(4, 4, bias=False)
            self.attn_op = nn.Identity()

    class ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = ToyAttention()
            self.cross_attn = ToyAttention()

    class ToyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([ToyBlock(), ToyBlock()])

    net = ToyNet()
    state_keys_before = tuple(net.state_dict())
    install_dreamdojo_self_attention_mode(
        net,
        VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1,
        action_context_tokens=6,
    )

    assert all(
        isinstance(block.self_attn.attn_op, VLASHPrefixCausalFlexAttentionOp)
        for block in net.blocks
    )
    assert all(
        isinstance(
            block.cross_attn.attn_op,
            VLASHConditioningIsolatedCrossAttentionOp,
        )
        for block in net.blocks
    )
    assert tuple(net.state_dict()) == state_keys_before


def test_vlash_operator_rejects_context_parallel_larger_than_one() -> None:
    operator = VLASHPrefixCausalFlexAttentionOp()
    with pytest.raises(RuntimeError, match="context parallel size 1"):
        operator.set_context_parallel_group(None, [0, 1], None)

    cross_operator = VLASHConditioningIsolatedCrossAttentionOp(
        action_context_tokens=6
    )
    with pytest.raises(RuntimeError, match="context parallel size 1"):
        cross_operator.set_context_parallel_group(None, [0, 1], None)


def test_attention_passes_video_size_to_opt_in_operator() -> None:
    class CaptureVideoSize(nn.Module):
        requires_video_size = True

        def __init__(self) -> None:
            super().__init__()
            self.seen = None

        def forward(self, q, k, v, *, video_size):
            del k, v
            self.seen = video_size
            return q.flatten(2)

    attention = Attention.__new__(Attention)
    nn.Module.__init__(attention)
    attention.attn_op = CaptureVideoSize()
    attention.output_proj = nn.Identity()
    attention.output_dropout = nn.Identity()
    q = torch.randn(1, 8, 2, 4)
    video_size = VideoSize(T=2, H=2, W=2)

    output = attention.compute_attention(q, q, q, video_size=video_size)

    assert attention.attn_op.seen == video_size
    assert output.shape == (1, 8, 8)


@pytest.mark.gpus(1)
def test_vlash_flex_attention_matches_independent_reference_forward_and_gradients() -> None:
    _assert_vlash_flex_attention_matches_independent_reference()


@pytest.mark.gpus(1)
def test_vlash_flex_attention_normalizes_wan_mixed_dtype_and_keeps_gradients() -> None:
    video_size = VideoSize(T=2, H=2, W=4)
    shape = (1, 16, 2, 16)
    q = torch.randn(shape, device="cuda", dtype=torch.float32, requires_grad=True)
    k = torch.randn(shape, device="cuda", dtype=torch.float32, requires_grad=True)
    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    output = VLASHPrefixCausalFlexAttentionOp()(q, k, v, video_size=video_size)

    assert output.dtype == torch.bfloat16
    output.float().square().mean().backward()
    for tensor in (q, k, v):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


@pytest.mark.gpus(1)
def test_k1_iso_cross_attention_has_exact_prefix_action_gradient_barrier() -> None:
    video_size = VideoSize(T=2, H=2, W=4)
    query_shape = (1, 16, 2, 16)
    cr1_tokens = 512
    action_tokens = 6
    context_shape = (1, cr1_tokens + action_tokens, 2, 16)
    q = torch.randn(
        query_shape, device="cuda", dtype=torch.float32, requires_grad=True
    )
    k = torch.randn(
        context_shape, device="cuda", dtype=torch.float32, requires_grad=True
    )
    v = torch.randn(
        context_shape, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    operator = VLASHConditioningIsolatedCrossAttentionOp(
        action_context_tokens=action_tokens
    )

    output = operator(q, k, v, video_size=video_size)
    q_reference = q.to(torch.bfloat16).transpose(1, 2)
    k_reference = k.to(torch.bfloat16).transpose(1, 2)
    v_reference = v.transpose(1, 2)
    prefix_reference = F.scaled_dot_product_attention(
        q_reference[:, :, :8],
        k_reference[:, :, :cr1_tokens],
        v_reference[:, :, :cr1_tokens],
    )
    future_reference = F.scaled_dot_product_attention(
        q_reference[:, :, 8:],
        k_reference,
        v_reference,
    )
    reference = (
        torch.cat((prefix_reference, future_reference), dim=2)
        .transpose(1, 2)
        .contiguous()
        .flatten(2)
    )
    torch.testing.assert_close(output, reference, rtol=1e-2, atol=1e-2)

    prefix_gradients = torch.autograd.grad(
        output[:, :8].float().square().mean(),
        (q, k, v),
        retain_graph=True,
    )
    torch.testing.assert_close(
        prefix_gradients[1][:, -action_tokens:],
        torch.zeros_like(prefix_gradients[1][:, -action_tokens:]),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        prefix_gradients[2][:, -action_tokens:],
        torch.zeros_like(prefix_gradients[2][:, -action_tokens:]),
        rtol=0.0,
        atol=0.0,
    )
    assert torch.count_nonzero(prefix_gradients[1][:, :-action_tokens]).item() > 0

    future_gradients = torch.autograd.grad(
        output[:, 8:].float().square().mean(),
        (q, k, v),
    )
    for gradient in future_gradients:
        assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(future_gradients[1][:, -action_tokens:]).item() > 0
    assert torch.count_nonzero(future_gradients[2][:, -action_tokens:]).item() > 0


@pytest.mark.gpus(1)
def test_k1_iso_split_sdpa_handles_production_attention_shape() -> None:
    """Regress the L20 shape that exhausted FlexAttention shared memory."""

    video_size = VideoSize(T=2, H=16, W=16)
    batch = 1
    heads = 16
    head_dim = 128
    cr1_tokens = 512
    action_tokens = 6
    q = torch.randn(
        batch,
        512,
        heads,
        head_dim,
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    k = torch.randn(
        batch,
        cr1_tokens + action_tokens,
        heads,
        head_dim,
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    v = torch.randn_like(k, dtype=torch.bfloat16, requires_grad=True)

    output = VLASHConditioningIsolatedCrossAttentionOp(
        action_context_tokens=action_tokens
    )(q, k, v, video_size=video_size)

    assert output.shape == (batch, 512, heads * head_dim)
    assert output.dtype == torch.bfloat16
    output.float().square().mean().backward()
    for tensor in (q, k, v):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def _tiny_dreamdojo_kwargs(*, self_attention_mode: str) -> dict:
    return dict(
        max_img_h=8,
        max_img_w=8,
        max_frames=2,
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
        self_attention_mode=self_attention_mode,
    )


@pytest.mark.gpus(1)
def test_tiny_dreamdojo_vlash_forward_backward_preserves_checkpoint_schema() -> None:
    with torch.device("meta"):
        full_net = DreamDojoActionConditionedMinimalV1LVGDiT(
            **_tiny_dreamdojo_kwargs(self_attention_mode=FULL_SELF_ATTENTION_MODE)
        )
        vlash_net = DreamDojoActionConditionedMinimalV1LVGDiT(
            **_tiny_dreamdojo_kwargs(self_attention_mode=VLASH_PREFIX_CAUSAL_FLEX_V1)
        )
        iso_net = DreamDojoActionConditionedMinimalV1LVGDiT(
            **_tiny_dreamdojo_kwargs(
                self_attention_mode=VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1
            )
        )
    assert tuple(vlash_net.state_dict()) == tuple(full_net.state_dict())
    assert tuple(iso_net.state_dict()) == tuple(full_net.state_dict())
    for name, full_tensor in full_net.state_dict().items():
        assert iso_net.state_dict()[name].shape == full_tensor.shape
    assert isinstance(vlash_net.blocks[0].self_attn.attn_op, VLASHPrefixCausalFlexAttentionOp)
    assert isinstance(
        iso_net.blocks[0].cross_attn.attn_op,
        VLASHConditioningIsolatedCrossAttentionOp,
    )

    vlash_net.to_empty(device="cuda")
    vlash_net.init_weights()
    vlash_net.to(dtype=torch.bfloat16)

    x = torch.randn(1, 2, 2, 8, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    action = torch.zeros(1, 4, 384, device="cuda", dtype=torch.bfloat16)
    action[:, :3, 169:179] = torch.randn(1, 3, 10, device="cuda", dtype=torch.bfloat16)
    action[:, :3, 173] = 1.0
    action[:, :3, 178] = 1.0
    output = vlash_net(
        x,
        torch.ones(1, 2, device="cuda", dtype=torch.bfloat16),
        torch.randn(1, 5, 32, device="cuda", dtype=torch.bfloat16),
        condition_video_input_mask_B_C_T_H_W=torch.zeros(1, 1, 2, 8, 8, device="cuda", dtype=torch.bfloat16),
        padding_mask=torch.zeros(1, 8, 8, device="cuda", dtype=torch.bfloat16),
        action=action,
        delay_scalar=torch.ones(1, 1, device="cuda", dtype=torch.bfloat16),
    )
    assert output.shape == x.shape
    assert torch.isfinite(output).all()
    output.float().square().mean().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def _make_valid_union_action(*, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    slots = torch.randn(
        1,
        6,
        5,
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    slots[..., -1] = 1.0
    union_action = torch.zeros(
        1, 4, 384, device="cuda", dtype=torch.bfloat16
    )
    union_action[:, :3, 169:179] = slots.reshape(1, 3, 10)
    return union_action


def _materialize_nonzero_k1_iso_net() -> DreamDojoActionConditionedMinimalV1LVGDiT:
    with torch.device("meta"):
        net = DreamDojoActionConditionedMinimalV1LVGDiT(
            **_tiny_dreamdojo_kwargs(
                self_attention_mode=VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1
            )
        )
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


@pytest.mark.gpus(1)
def test_k1_iso_full_model_has_exact_prefix_conditioning_barriers() -> None:
    torch.manual_seed(23)
    net = _materialize_nonzero_k1_iso_net()
    x = torch.randn(1, 2, 2, 8, 8, device="cuda", dtype=torch.bfloat16)
    action = _make_valid_union_action(seed=29)
    delay = torch.tensor([[2.0]], device="cuda", dtype=torch.bfloat16)
    # Production rectified-flow training supplies one diffusion timestep per
    # clip; the network broadcasts it across the two latent frames.
    timesteps = torch.tensor([[0.25]], device="cuda", dtype=torch.bfloat16)
    context = torch.randn(1, 5, 32, device="cuda", dtype=torch.bfloat16)
    condition_mask = torch.zeros(
        1, 1, 2, 8, 8, device="cuda", dtype=torch.bfloat16
    )
    padding_mask = torch.zeros(1, 8, 8, device="cuda", dtype=torch.bfloat16)

    def run(
        input_x: torch.Tensor,
        input_action: torch.Tensor,
        input_delay: torch.Tensor,
    ) -> torch.Tensor:
        return net(
            input_x,
            timesteps,
            context,
            condition_video_input_mask_B_C_T_H_W=condition_mask,
            padding_mask=padding_mask,
            action=input_action,
            delay_scalar=input_delay,
        )

    with torch.no_grad():
        baseline = run(x, action, delay)
        action_perturbed = run(x, _make_valid_union_action(seed=31), delay)
        delay_perturbed = run(
            x,
            action,
            torch.tensor([[6.0]], device="cuda", dtype=torch.bfloat16),
        )
        future_x = x.clone()
        future_x[:, :, 1] = future_x[:, :, 1] + 0.5
        future_perturbed = run(future_x, action, delay)

    for perturbed in (action_perturbed, delay_perturbed, future_perturbed):
        torch.testing.assert_close(
            perturbed[:, :, 0], baseline[:, :, 0], rtol=0.0, atol=0.0
        )
    assert not torch.equal(action_perturbed[:, :, 1], baseline[:, :, 1])
    assert not torch.equal(delay_perturbed[:, :, 1], baseline[:, :, 1])
    assert not torch.equal(future_perturbed[:, :, 1], baseline[:, :, 1])

    grad_x = x.detach().clone().requires_grad_(True)
    grad_action = action.detach().clone().requires_grad_(True)
    grad_delay = delay.detach().clone().requires_grad_(True)
    output = run(grad_x, grad_action, grad_delay)
    prefix_gradients = torch.autograd.grad(
        output[:, :, 0].float().square().mean(),
        (grad_x, grad_action, grad_delay),
    )
    torch.testing.assert_close(
        prefix_gradients[0][:, :, 1],
        torch.zeros_like(prefix_gradients[0][:, :, 1]),
        rtol=0.0,
        atol=0.0,
    )
    for gradient in prefix_gradients[1:]:
        torch.testing.assert_close(
            gradient, torch.zeros_like(gradient), rtol=0.0, atol=0.0
        )

    future_x = x.detach().clone().requires_grad_(True)
    future_action = action.detach().clone().requires_grad_(True)
    future_delay = delay.detach().clone().requires_grad_(True)
    future_output = run(future_x, future_action, future_delay)
    future_gradients = torch.autograd.grad(
        future_output[:, :, 1].float().square().mean(),
        (future_x, future_action, future_delay),
    )
    for gradient in future_gradients:
        assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(future_gradients[0][:, :, 1]).item() > 0
    assert torch.count_nonzero(future_gradients[1]).item() > 0
    assert torch.count_nonzero(future_gradients[2]).item() > 0


def _assert_vlash_flex_attention_matches_independent_reference() -> None:
    torch.manual_seed(17)
    device = torch.device("cuda")
    video_size = VideoSize(T=2, H=2, W=4)
    batch, sequence, heads, head_dim = 2, 16, 2, 16
    inputs = [
        torch.randn(
            batch,
            sequence,
            heads,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        for _ in range(3)
    ]
    probe = torch.randn(
        batch,
        sequence,
        heads * head_dim,
        device=device,
        dtype=torch.bfloat16,
    )

    q_flex, k_flex, v_flex = [tensor.detach().clone().requires_grad_(True) for tensor in inputs]
    flex_output = VLASHPrefixCausalFlexAttentionOp()(
        q_flex,
        k_flex,
        v_flex,
        video_size=video_size,
    )
    flex_gradients = torch.autograd.grad((flex_output * probe).sum(), (q_flex, k_flex, v_flex))

    q_ref, k_ref, v_ref = [tensor.detach().clone().requires_grad_(True) for tensor in inputs]
    q_ref = q_ref.transpose(1, 2)
    k_ref = k_ref.transpose(1, 2)
    v_ref = v_ref.transpose(1, 2)
    prefix_tokens = video_size.H * video_size.W
    prefix_output = F.scaled_dot_product_attention(
        q_ref[:, :, :prefix_tokens],
        k_ref[:, :, :prefix_tokens],
        v_ref[:, :, :prefix_tokens],
    )
    future_output = F.scaled_dot_product_attention(
        q_ref[:, :, prefix_tokens:],
        k_ref,
        v_ref,
    )
    reference_output = torch.cat((prefix_output, future_output), dim=2).transpose(1, 2).contiguous().flatten(2)
    reference_gradients = torch.autograd.grad(
        (reference_output * probe).sum(),
        (q_ref, k_ref, v_ref),
    )
    reference_gradients = tuple(gradient.transpose(1, 2) for gradient in reference_gradients)

    torch.testing.assert_close(flex_output, reference_output, rtol=1e-2, atol=1e-2)
    for actual, expected in zip(flex_gradients, reference_gradients, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
