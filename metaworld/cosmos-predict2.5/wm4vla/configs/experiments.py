"""wm4vla experiment configurations for skip-dynamics world model training.

Extracted from cosmos_predict2/experiments/base/action.py.
Registers wm4vla experiments into Hydra ConfigStore:
  - ac_libero_lerobot_256_pixels_2b  (LIBERO LeRobot, 256×256, paired 5-frame views)
  - ac_libero_lerobot_256_pixels_2b_task0   (single-task ablation)
  - ac_libero_lerobot_256_pixels_2b_task01  (two-task ablation)
  - ac_pi_libero_256_pixels_2b_all          (physical-intelligence/libero, all 40 tasks)
  - ac_pi_libero_256_pixels_2b_10           (Libero-10 benchmark)
  - ac_pi_libero_256_pixels_2b_goal         (Libero-Goal benchmark)
  - ac_pi_libero_256_pixels_2b_object       (Libero-Object benchmark)
  - ac_pi_libero_256_pixels_2b_spatial      (Libero-Spatial benchmark)
  - ac_metaworld_mt50_256_pixels_2b         (MetaWorld MT50, single-view 5-frame)
  - ac_metaworld_mt50_256_pixels_2b_task0   (MetaWorld task 0 ablation)
"""

import copy
import os

from hydra.core.config_store import ConfigStore

from cosmos_predict2._src.imaginaire.lazy_config import LazyDict
from cosmos_predict2.config import MODEL_CHECKPOINTS, ModelKey
from wm4vla.configs.wm_conditioning import (
    ACTION_CHUNK_LEN,
    DREAMDOJO_METAWORLD_ACTION_CHUNK_LEN,
    LIBERO_ACTION_SLOT_DIM,
    METAWORLD_ACTION_CHUNK_LEN,
    METAWORLD_ACTION_SLOT_DIM,
)

DEFAULT_CHECKPOINT = MODEL_CHECKPOINTS[ModelKey()]
DEFAULT_LOAD_PATH = os.environ.get("COSMOS_PREDICT2_DEFAULT_LOAD_PATH", "")
DREAMDOJO_2B_PRETRAIN_PATH = os.environ.get("DREAMDOJO_2B_PRETRAIN_PATH", "")

# Shared trainer callback settings (disable S3 upload).
_CALLBACKS_NO_S3 = dict(
    heart_beat=dict(save_s3=False),
    iter_speed=dict(hit_thres=100, save_s3=False),
    device_monitor=dict(save_s3=False),
    wandb=dict(save_s3=False),
    wandb_10x=dict(save_s3=False),
    dataloader_speed=dict(save_s3=False),
)

_CHECKPOINT_BASE = dict(
    save_iter=500,
    load_path=DEFAULT_LOAD_PATH,
    load_training_state=False,
    strict_resume=False,
    load_from_object_store=dict(enabled=False),
    save_to_object_store=dict(enabled=False),
)


# ── LIBERO LeRobot paired-view short-video (256×256, 5 frames, state_t=2) ──

def _libero_lerobot_256_base(
    data_train: str,
    data_val: str,
    job_name: str,
    action_slot_dim: int = LIBERO_ACTION_SLOT_DIM,
    action_chunk_len: int = ACTION_CHUNK_LEN,
    sample_every_n: int = 500,
) -> LazyDict:
    """Factory for wm4vla 256x256 action-conditioned world-model experiments."""
    return LazyDict(
        dict(
            defaults=[
                DEFAULT_CHECKPOINT.experiment,
                {"override /model": "action_conditioned_video2world_fsdp_rectified_flow"},
                {"override /net": "cosmos_v1_2B_action_conditioned"},
                {"override /conditioner": "action_conditioned_video_conditioner"},
                {"override /data_train": data_train},
                {"override /data_val": data_val},
                "_self_",
            ],
            job=dict(
                project="cosmos_predict2_action_conditioned",
                group="cosmos_predict_v2p5",
                name=job_name,
            ),
            optimizer=dict(
                lr=2 ** (-14.5),
                weight_decay=0.1,
                betas=[0.9, 0.999],
                eps=1e-8,
                optim_type="adamw",
                fused=True,
            ),
            scheduler=dict(
                f_start=[1e-6],
                f_max=[0.99],
                f_min=[0.4],
                warm_up_steps=[100],
                cycle_lengths=[400_000],
            ),
            checkpoint=_CHECKPOINT_BASE,
            trainer=dict(
                logging_iter=5,
                straggler_detection=dict(enabled=False),
                callbacks=dict(
                    grad_clip=dict(clip_norm=0.1),
                    every_n_sample_reg=dict(
                        every_n=sample_every_n, do_x0_prediction=False,
                        guidance=[0, 3, 7], fps=10, save_s3=False,
                    ),
                    every_n_sample_ema=dict(
                        every_n=sample_every_n, do_x0_prediction=False,
                        guidance=[0, 3, 7], fps=10, save_s3=False,
                    ),
                    **_CALLBACKS_NO_S3,
                ),
            ),
            model_parallel=dict(context_parallel_size=1),
            model=dict(
                config=dict(
                    precision="bfloat16",
                    ema=dict(enabled=True, rate=0.1, iteration_shift=0),
                    shift=5,
                    use_dynamic_shift=False,
                    train_time_distribution="logitnormal",
                    train_time_weight="reweighting",
                    min_num_conditional_frames=1,
                    max_num_conditional_frames=1,
                    conditional_frames_probs=None,
                    conditional_frame_timestep=-1.0,
                    state_t=2,
                    text_encoder_config=None,
                    net=dict(
                        action_dim=action_slot_dim,
                        num_action_per_chunk=action_chunk_len,
                        use_crossattn_projection=False,
                    ),
                ),
            ),
            dataloader_train=dict(batch_size=2),
        ),
        flags={"allow_objects": True},
    )


ac_libero_lerobot_256_pixels_2b = _libero_lerobot_256_base(
    data_train="lerobot_libero_dual_cam_256_train",
    data_val="lerobot_libero_dual_cam_256_val",
    job_name="2b_libero_object_lerobot_256_skip_dynamics_dual_cam_b32",
)

ac_libero_lerobot_256_pixels_2b_task0 = _libero_lerobot_256_base(
    data_train="lerobot_libero_dual_cam_256_task0_train",
    data_val="lerobot_libero_dual_cam_256_task0_val",
    job_name="2b_libero_10_lerobot_256_skip_dynamics_dual_cam_task0",
    sample_every_n=2_000,
)

ac_libero_lerobot_256_pixels_2b_task01 = _libero_lerobot_256_base(
    data_train="lerobot_libero_dual_cam_256_task01_train",
    data_val="lerobot_libero_dual_cam_256_task01_val",
    job_name="2b_libero_lerobot_256_skip_dynamics_dual_cam_task01",
    sample_every_n=2_000,
)

ac_pi_libero_256_pixels_2b_all = _libero_lerobot_256_base(
    data_train="pi_libero_all_256_train",
    data_val="pi_libero_all_256_val",
    job_name="2b_pi_libero_256_skip_dynamics_dual_cam_all",
)

ac_pi_libero_256_pixels_2b_10 = _libero_lerobot_256_base(
    data_train="pi_libero_10_256_train",
    data_val="pi_libero_10_256_val",
    job_name="2b_pi_libero_256_skip_dynamics_dual_cam_10",
)

ac_pi_libero_256_pixels_2b_goal = _libero_lerobot_256_base(
    data_train="pi_libero_goal_256_train",
    data_val="pi_libero_goal_256_val",
    job_name="2b_pi_libero_256_skip_dynamics_dual_cam_goal",
)

ac_pi_libero_256_pixels_2b_object = _libero_lerobot_256_base(
    data_train="pi_libero_object_256_train",
    data_val="pi_libero_object_256_val",
    job_name="2b_pi_libero_256_skip_dynamics_dual_cam_object",
)

ac_pi_libero_256_pixels_2b_spatial = _libero_lerobot_256_base(
    data_train="pi_libero_spatial_256_train",
    data_val="pi_libero_spatial_256_val",
    job_name="2b_pi_libero_256_skip_dynamics_dual_cam_spatial",
)

ac_metaworld_mt50_256_pixels_2b = _libero_lerobot_256_base(
    data_train="metaworld_mt50_256_train",
    data_val="metaworld_mt50_256_val",
    job_name="2b_metaworld_mt50_256_skip_dynamics_single_cam",
    action_slot_dim=METAWORLD_ACTION_SLOT_DIM,
    action_chunk_len=METAWORLD_ACTION_CHUNK_LEN,
)

ac_metaworld_mt50_256_pixels_2b_task0 = _libero_lerobot_256_base(
    data_train="metaworld_mt50_256_task0_train",
    data_val="metaworld_mt50_256_task0_val",
    job_name="2b_metaworld_mt50_256_skip_dynamics_single_cam_task0",
    action_slot_dim=METAWORLD_ACTION_SLOT_DIM,
    action_chunk_len=METAWORLD_ACTION_CHUNK_LEN,
    sample_every_n=2_000,
)


# ── MetaWorld K6 shared-source Tree joint-attention ablation ────────────────

ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning = copy.deepcopy(
    ac_metaworld_mt50_256_pixels_2b
)
ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning.defaults = [
    DEFAULT_CHECKPOINT.experiment,
    {
        "override /model": (
            "k6_tree_main_conditioned_video2world_fsdp_rectified_flow"
        )
    },
    {"override /net": "cosmos_v1_2B_k6_tree_main_conditioning"},
    {"override /conditioner": "action_conditioned_video_conditioner"},
    {"override /data_train": "metaworld_mt50_256_k6_tree_train"},
    {"override /data_val": "metaworld_mt50_256_k6_tree_val"},
    "_self_",
]
ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning.job.name = (
    "2b_metaworld_mt50_256_k6_tree_main_conditioning"
)
ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning.model.config.state_t = 7
ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning.model.config.min_num_conditional_frames = 1
ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning.model.config.max_num_conditional_frames = 1
ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning.model.config.conditional_frames_probs = None
ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning.model.config.k6_tree_branches = 6
ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning.model.config.independent_future_time = True
ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning.model.config.net.k6_tree_branches = 6
ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning.model.config.net.sac_config = dict(
    mode="block_wise"
)
ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning.model_parallel.context_parallel_size = 1
ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning.dataloader_train.batch_size = 1


# ── DreamDojo world-model transfer experiments ──────────────────────────────

dreamdojo_2b_metaworld_mt50_256_external_lightvae = LazyDict(
    dict(
        defaults=[
            DEFAULT_CHECKPOINT.experiment,
            {"override /model": "dreamdojo_metaworld_video2world_fsdp_rectified_flow"},
            {"override /net": "cosmos_v1_2B_dreamdojo_action_crossattn"},
            {"override /conditioner": "action_conditioned_video_conditioner"},
            {"override /data_train": "metaworld_mt50_256_dreamdojo_exact128_train"},
            {"override /data_val": "metaworld_mt50_256_dreamdojo_val"},
            "_self_",
        ],
        job=dict(
            project="wm4vla_dreamdojo_action_conditioned",
            group="dreamdojo_2b_external_lightvae_crossattn",
            name="dreamdojo_2b_metaworld_mt50_256_delay1_6_crossattn",
        ),
        optimizer=dict(
            lr=2 ** (-14.5),
            weight_decay=0.1,
            betas=[0.9, 0.999],
            eps=1e-8,
            optim_type="adamw",
            fused=True,
        ),
        scheduler=dict(
            f_start=[1e-6],
            f_max=[0.99],
            f_min=[0.4],
            warm_up_steps=[100],
            cycle_lengths=[400_000],
        ),
        checkpoint={
            **_CHECKPOINT_BASE,
            "load_path": DREAMDOJO_2B_PRETRAIN_PATH,
            "save_iter": 1_000,
        },
        trainer=dict(
            max_iter=10_000,
            grad_accum_iter=1,
            logging_iter=5,
            run_validation=False,
            straggler_detection=dict(enabled=False),
            callbacks=dict(
                grad_clip=dict(clip_norm=0.1),
                every_n_sample_reg=dict(every_n=10_000, save_s3=False),
                every_n_sample_ema=dict(every_n=10_000, save_s3=False),
                **_CALLBACKS_NO_S3,
            ),
        ),
        model_parallel=dict(context_parallel_size=1),
        model=dict(
            config=dict(
                fsdp_shard_size=7,
                exact_global_batch_size=128,
                expected_data_parallel_world_size=21,
                precision="bfloat16",
                ema=dict(enabled=True, rate=0.1, iteration_shift=0),
                shift=5,
                use_dynamic_shift=False,
                train_time_distribution="logitnormal",
                train_time_weight="reweighting",
                min_num_conditional_frames=1,
                max_num_conditional_frames=1,
                conditional_frames_probs=None,
                conditional_frame_timestep=-1.0,
                state_t=2,
                text_encoder_config=None,
                net=dict(
                    action_dim=METAWORLD_ACTION_SLOT_DIM,
                    num_action_per_chunk=DREAMDOJO_METAWORLD_ACTION_CHUNK_LEN,
                    use_crossattn_projection=True,
                    crossattn_proj_in_channels=100352,
                ),
            ),
        ),
        dataloader_train=dict(
            global_batch_size=128,
            expected_world_size=21,
            num_workers=0,
        ),
        dataloader_val=dict(batch_size=1, num_workers=0),
    ),
    flags={"allow_objects": True},
)


dreamdojo_2b_metaworld_mt50_256_k6_exact = copy.deepcopy(
    dreamdojo_2b_metaworld_mt50_256_external_lightvae
)
dreamdojo_2b_metaworld_mt50_256_k6_exact.defaults = [
    DEFAULT_CHECKPOINT.experiment,
    {"override /model": "dreamdojo_metaworld_video2world_fsdp_rectified_flow"},
    {"override /net": "cosmos_v1_2B_dreamdojo_action_crossattn"},
    {"override /conditioner": "action_conditioned_video_conditioner"},
    {"override /data_train": "metaworld_mt50_256_dreamdojo_k6_exact7_train"},
    {"override /data_val": "metaworld_mt50_256_dreamdojo_k6_val"},
    "_self_",
]
dreamdojo_2b_metaworld_mt50_256_k6_exact.job.name = (
    "dreamdojo_2b_metaworld_mt50_256_k6_shared_action_exact"
)
dreamdojo_2b_metaworld_mt50_256_k6_exact.model.config.state_t = 7
dreamdojo_2b_metaworld_mt50_256_k6_exact.model.config.shared_delay_k6_exact = True
dreamdojo_2b_metaworld_mt50_256_k6_exact.model.config.shared_delay_k6_branches = 6
dreamdojo_2b_metaworld_mt50_256_k6_exact.model.config.exact_global_batch_size = 7
dreamdojo_2b_metaworld_mt50_256_k6_exact.model.config.expected_data_parallel_world_size = 7
dreamdojo_2b_metaworld_mt50_256_k6_exact.model.config.fsdp_shard_size = 7
dreamdojo_2b_metaworld_mt50_256_k6_exact.model.config.net.self_attention_mode = (
    "vlash_k6_shared_action_exact_v1"
)
dreamdojo_2b_metaworld_mt50_256_k6_exact.model.config.net["sac_config"] = dict(
    mode="block_wise"
)
dreamdojo_2b_metaworld_mt50_256_k6_exact.dataloader_train.global_batch_size = 7
dreamdojo_2b_metaworld_mt50_256_k6_exact.dataloader_train.expected_world_size = 7


# ── Registration ─────────────────────────────────────────────────────────────

_WM4VLA_EXPERIMENTS = [
    ac_libero_lerobot_256_pixels_2b,
    ac_libero_lerobot_256_pixels_2b_task0,
    ac_libero_lerobot_256_pixels_2b_task01,
    ac_pi_libero_256_pixels_2b_all,
    ac_pi_libero_256_pixels_2b_10,
    ac_pi_libero_256_pixels_2b_goal,
    ac_pi_libero_256_pixels_2b_object,
    ac_pi_libero_256_pixels_2b_spatial,
    ac_metaworld_mt50_256_pixels_2b,
    ac_metaworld_mt50_256_pixels_2b_task0,
    ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning,
    dreamdojo_2b_metaworld_mt50_256_external_lightvae,
    dreamdojo_2b_metaworld_mt50_256_k6_exact,
]


def register_wm4vla_experiments():
    """Register all wm4vla experiment configs into Hydra ConfigStore."""
    cs = ConfigStore.instance()
    for _item in _WM4VLA_EXPERIMENTS:
        experiment_name = [
            name.lower()
            for name, value in globals().items()
            if value is _item and not name.startswith("_")
        ][0]
        cs.store(
            group="experiment",
            package="_global_",
            name=experiment_name,
            node=_item,
        )
