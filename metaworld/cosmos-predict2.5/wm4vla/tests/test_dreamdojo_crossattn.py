from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from cosmos_predict2._src.imaginaire.utils.config_helper import override
from cosmos_predict2._src.predict2.action.configs.action_conditioned.net import (
    COSMOS_V1_2B_NET_MININET_DREAMDOJO_CROSSATTN,
)
from cosmos_predict2._src.predict2.action.networks.action_conditioned_minimal_v1_lvg_dit import (
    ActionConditionedMinimalV1LVGDiT,
    DreamDojoActionConditionedMinimalV1LVGDiT,
    Mlp,
)
from cosmos_predict2._src.predict2.networks.minimal_v4_dit import SACConfig
from wm4vla.conditioning.dreamdojo_action import (
    DREAMDOJO_UNION_ACTION_DIM,
    DREAMDOJO_ACTION_TOKEN_COUNT,
)
from wm4vla.configs.action_conditioned.config import make_config
from wm4vla.configs.wm_conditioning import (
    DREAMDOJO_METAWORLD_ACTION_CHUNK_LEN,
    DREAMDOJO_METAWORLD_TRAIN_DELAY_MAX,
    DREAMDOJO_METAWORLD_TRAIN_DELAY_MIN,
    METAWORLD_ACTION_CHUNK_LEN,
    METAWORLD_TRAIN_DELAY_MAX,
    METAWORLD_TRAIN_DELAY_MIN,
)


def _uninitialized_dreamdojo_net() -> DreamDojoActionConditionedMinimalV1LVGDiT:
    net = DreamDojoActionConditionedMinimalV1LVGDiT.__new__(
        DreamDojoActionConditionedMinimalV1LVGDiT
    )
    nn.Module.__init__(net)
    # Tests using this helper deliberately bypass __init__, which normally
    # records the selected attention mode before action encoding is used.
    net._self_attention_mode = "full"
    return net


def test_registered_net_selects_dreamdojo_cross_attention_adapter() -> None:
    assert (
        COSMOS_V1_2B_NET_MININET_DREAMDOJO_CROSSATTN["_target_"]
        is DreamDojoActionConditionedMinimalV1LVGDiT
    )


def test_dreamdojo_delay_contract_is_isolated_from_original_metaworld() -> None:
    assert (
        DREAMDOJO_METAWORLD_TRAIN_DELAY_MIN,
        DREAMDOJO_METAWORLD_TRAIN_DELAY_MAX,
        DREAMDOJO_METAWORLD_ACTION_CHUNK_LEN,
    ) == (1, 6, 6)
    assert (
        METAWORLD_TRAIN_DELAY_MIN,
        METAWORLD_TRAIN_DELAY_MAX,
        METAWORLD_ACTION_CHUNK_LEN,
    ) == (5, 8, 8)


def test_composed_experiment_resolves_cross_attention_and_six_slot_data() -> None:
    config = override(
        make_config(),
        [
            "--",
            "experiment=dreamdojo_2b_metaworld_mt50_256_external_lightvae",
        ],
    )

    assert (
        config.model.config.net["_target_"]
        is DreamDojoActionConditionedMinimalV1LVGDiT
    )
    assert config.model.config.net.action_dim == 5
    assert config.model.config.net.num_action_per_chunk == 6
    for dataloader in (config.dataloader_train, config.dataloader_val):
        assert dataloader.dataset.max_delay == 6
        assert dataloader.dataset.supported_delay_min == 1
        assert dataloader.dataset.sampled_delay_min == 1
        assert dataloader.dataset.sampled_delay_max == 6


@pytest.mark.gpus(1)
def test_meta_materialization_initializes_new_conditioning_modules() -> None:
    with torch.device("meta"):
        net = DreamDojoActionConditionedMinimalV1LVGDiT(
            max_img_h=8,
            max_img_w=8,
            max_frames=2,
            in_channels=2,
            out_channels=2,
            patch_spatial=2,
            patch_temporal=1,
            model_channels=64,
            num_blocks=0,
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
            sac_config=SACConfig(),
            action_dim=5,
            num_action_per_chunk=6,
            crossattn_emb_channels=32,
            use_crossattn_projection=False,
        )
    # Transformer Engine pins the base t_embedding_norm weight to CUDA even
    # inside torch.device("meta").  The modules added by this patch must still
    # obey DreamDojo's meta -> to_empty materialization contract.
    conditioning_parameters = [
        parameter
        for name, parameter in net.named_parameters()
        if name.startswith(("action_", "delay_embedder_"))
    ]
    assert conditioning_parameters
    assert all(parameter.is_meta for parameter in conditioning_parameters)

    net.to_empty(device="cuda")
    net.init_weights()

    for name, parameter in net.named_parameters():
        assert torch.isfinite(parameter).all(), name
    for embedder in (net.delay_embedder_B_D, net.delay_embedder_B_3D):
        torch.testing.assert_close(
            embedder.fc2.weight,
            torch.zeros_like(embedder.fc2.weight),
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            embedder.fc2.bias,
            torch.zeros_like(embedder.fc2.bias),
            rtol=0.0,
            atol=0.0,
        )

    union_action = torch.zeros(2, 4, 384, device="cuda")
    union_action[:, :3, 169:179] = torch.randn(2, 3, 10, device="cuda")
    union_action[:, :3, 173] = 1.0
    union_action[:, :3, 178] = 1.0
    context = net._encode_action_prefix(union_action)
    assert context.shape == (2, 6, 32)
    assert torch.isfinite(context).all()


def test_adapter_restores_six_slots_before_upstream_encoder(monkeypatch) -> None:
    expected = torch.arange(2 * 6 * 5, dtype=torch.float32).reshape(2, 6, 5)
    union_action = torch.zeros(
        2,
        DREAMDOJO_ACTION_TOKEN_COUNT,
        DREAMDOJO_UNION_ACTION_DIM,
        dtype=torch.float32,
    )
    union_action[:, :3, 169:179] = expected.reshape(2, 3, 10)

    monkeypatch.setattr(
        ActionConditionedMinimalV1LVGDiT,
        "_encode_action_prefix",
        lambda _self, slots: slots,
    )
    restored = _uninitialized_dreamdojo_net()._encode_action_prefix(union_action)

    torch.testing.assert_close(restored, expected, rtol=0.0, atol=0.0)


def test_delay_output_heads_are_zero_after_dreamdojo_reset() -> None:
    net = _uninitialized_dreamdojo_net()
    net.action_slot_embedder = Mlp(5, 8, 4)
    net.action_context_proj = Mlp(4, 8, 16)
    net.delay_embedder_B_D = Mlp(1, 8, 4)
    net.delay_embedder_B_3D = Mlp(1, 8, 12)
    net.action_position_embedding = nn.Parameter(torch.empty(1, 6, 4))
    net.action_context_norm = nn.LayerNorm(16)
    net.action_context_type_embedding = nn.Parameter(torch.empty(1, 1, 16))
    net.action_context_pad_token = nn.Parameter(torch.empty(1, 1, 16))

    net._reset_action_conditioning_parameters()

    for embedder in (net.delay_embedder_B_D, net.delay_embedder_B_3D):
        torch.testing.assert_close(
            embedder.fc2.weight,
            torch.zeros_like(embedder.fc2.weight),
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            embedder.fc2.bias,
            torch.zeros_like(embedder.fc2.bias),
            rtol=0.0,
            atol=0.0,
        )
        assert torch.isfinite(embedder.fc1.weight).all()


def test_dreamdojo_adapter_rejects_legacy_eight_slot_contract() -> None:
    with pytest.raises(ValueError, match="requires"):
        DreamDojoActionConditionedMinimalV1LVGDiT(
            action_dim=5,
            num_action_per_chunk=8,
        )
