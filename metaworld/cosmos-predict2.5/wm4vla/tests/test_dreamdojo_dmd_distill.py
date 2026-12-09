from cosmos_predict2._src.imaginaire.lazy_config import LazyDict
from cosmos_predict2._src.imaginaire.utils.config_helper import override
from cosmos_predict2._src.interactive.configs.registry_predict2p5 import make_config
from cosmos_predict2._src.interactive.configs.registry_defaults.net_ac import (
    COSMOS_V1_2B_DREAMDOJO_ACTION_CROSSATTN_NET,
)
from cosmos_predict2._src.interactive.configs.registry_experiment.experiments_dmd2_ac_predict2p5 import (
    dmd2_trigflow_distill_dreamdojo_metaworld_mt50_256,
)
from cosmos_predict2._src.interactive.methods.distribution_matching.dmd2 import DMD2Model
from cosmos_predict2._src.predict2.action.networks.action_conditioned_minimal_v1_lvg_dit import (
    DreamDojoActionConditionedMinimalV1LVGDiT,
)


def test_dmd_net_uses_exact_dreamdojo_architecture():
    net = COSMOS_V1_2B_DREAMDOJO_ACTION_CROSSATTN_NET
    assert net["_target_"] is DreamDojoActionConditionedMinimalV1LVGDiT
    assert net.self_attention_mode == "full"
    assert net.model_channels == 2048
    assert net.num_blocks == 28
    assert net.get("use_wan_fp32_strategy", False) is False


def test_dreamdojo_dmd_experiment_contract():
    experiment = dmd2_trigflow_distill_dreamdojo_metaworld_mt50_256
    assert {
        "override /data_train": "metaworld_mt50_256_dreamdojo_distill_train"
    } in experiment["defaults"]
    assert {
        "override /data_val": "metaworld_mt50_256_dreamdojo_distill_val"
    } in experiment["defaults"]

    model = experiment["model"]["config"]
    assert model["state_t"] == 2
    assert model["multiply_noise_by_video_len"] is False
    assert model["teacher_guidance"] == 0
    assert model["student_update_freq"] == 5
    assert model["warmup_steps"] == 1
    assert model["text_encoder_config"] is None

    for name in ("net", "net_teacher", "net_fake_score"):
        net = model[name]
        assert net["action_dim"] == 5
        assert net["num_action_per_chunk"] == 6
        assert net["self_attention_mode"] == "full"
        assert net["use_crossattn_projection"] is True
        assert net["crossattn_proj_in_channels"] == 100352
        assert net["crossattn_emb_channels"] == 1024
        assert net["rope_h_extrapolation_ratio"] == 1.0
        assert net["rope_w_extrapolation_ratio"] == 1.0
        assert net["rope_t_extrapolation_ratio"] == 1.0


def test_phase_specific_scheduler_configs_are_independent():
    scheduler = LazyDict(
        dict(
            warm_up_steps=[1],
            cycle_lengths=[400_000],
        )
    )
    student = DMD2Model._scheduler_config_with_cycle_length(
        scheduler,
        cycle_length=4,
        scheduler_name="student",
    )
    fake_score = DMD2Model._scheduler_config_with_cycle_length(
        scheduler,
        cycle_length=16,
        scheduler_name="fake-score",
    )

    assert scheduler.cycle_lengths == [400_000]
    assert student.cycle_lengths == [4]
    assert fake_score.cycle_lengths == [16]
    assert student is not scheduler
    assert fake_score is not scheduler


def test_registry_composes_dreamdojo_dmd_launch_overrides():
    config = make_config()
    config = override(
        config,
        [
            "--",
            "experiment=dmd2_trigflow_distill_dreamdojo_metaworld_mt50_256",
            "trainer.max_iter=20",
            "scheduler.warm_up_steps=[1]",
            "model.config.student_lr_scheduler_cycle_length=4",
            "model.config.fake_score_lr_scheduler_cycle_length=16",
            "dataloader_train.batch_size=16",
            "dataloader_train.dataset.sampled_delay_min=1",
            "dataloader_train.dataset.sampled_delay_max=6",
            "tokenizer=wan2pt1_lightvae_tokenizer",
            "++model.config.tokenizer.vae_pth=/tmp/lightvae.safetensors",
            "++model.config.tokenizer.use_batched_vae=true",
            "++model.config.tokenizer.lightx2v_root=/tmp/LightX2V",
        ],
    )
    assert (
        config.model.config.net["_target_"]
        is DreamDojoActionConditionedMinimalV1LVGDiT
    )
    assert (
        config.model.config.net_teacher["_target_"]
        is DreamDojoActionConditionedMinimalV1LVGDiT
    )
    assert (
        config.model.config.net_fake_score["_target_"]
        is DreamDojoActionConditionedMinimalV1LVGDiT
    )
    assert config.model.config.student_lr_scheduler_cycle_length == 4
    assert config.model.config.fake_score_lr_scheduler_cycle_length == 16
    assert config.dataloader_train.batch_size == 16
    assert config.dataloader_train.dataset.sampled_delay_min == 1
    assert config.dataloader_train.dataset.sampled_delay_max == 6
