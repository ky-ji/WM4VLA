#!/usr/bin/env python
"""Evaluate inference- or training-time RTC with a GR00T N1.6 checkpoint."""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
from dataclasses import dataclass

_RLINF_ROOT = pathlib.Path(__file__).resolve().parents[2]
_RTC_SRC = _RLINF_ROOT / "rtc" / "src"
for path in (_RLINF_ROOT, _RTC_SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from rlinf_rtc.gr00t_n16_model import validate_rtc_parameters  # noqa: E402
from rlinf_rtc.gr00t_n16_policy import (  # noqa: E402
    GR00TN16RTCPolicy,
    GR00TN16TrainingTimeRTCPolicy,
)

from toolkits.eval_scripts_gr00t.metaworld_eval import (  # noqa: E402
    ALL_TASKS,
    EvaluationConfig,
    evaluate_policy,
    setup_logger,
    setup_policy,
    validate_checkpoint_contract,
    validate_config,
)


@dataclass(frozen=True)
class RTCEvaluationConfig(EvaluationConfig):
    """MetaWorld protocol plus the RTC parameters persisted in results.json."""

    inference_delay: int = 4
    execute_horizon: int = 5
    policy_num_steps: int = 4
    prefix_attention_schedule: str = "exp"
    max_guidance_weight: float = 5.0
    rtc_mode: str = "inference_time"


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone GR00T RTC evaluation parser."""
    parser = argparse.ArgumentParser(
        description="Evaluate GR00T N1.6 with RTC on MetaWorld MT50."
    )
    parser.add_argument("--model-path", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tasks", nargs="*", default=[])
    parser.add_argument("--num-trials-per-task", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--settle-steps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera-id", type=int, default=2)
    parser.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--clip-actions", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--flip-image", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--stop-on-success", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--num-save-videos", type=int, default=10)
    parser.add_argument("--video-temp-subsample", type=int, default=10)
    parser.add_argument("--video-fps", type=int, default=25)
    parser.add_argument("--inference-delay", type=int, default=4)
    parser.add_argument("--execute-horizon", type=int, default=5)
    parser.add_argument("--num-steps", type=int, default=4)
    parser.add_argument(
        "--rtc-mode",
        choices=["inference_time", "training_time"],
        default="inference_time",
        help="Use VJP guidance or the prefix-conditioning path learned in training.",
    )
    parser.add_argument(
        "--prefix-attention-schedule",
        choices=["exp", "linear", "ones", "zeros"],
        default="exp",
    )
    parser.add_argument("--max-guidance-weight", type=float, default=5.0)
    return parser


def main() -> None:
    """Load the N1.6 checkpoint and run RTC-guided online evaluation."""
    args = build_parser().parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

    effective_action_horizon = validate_checkpoint_contract(args.model_path.resolve())
    config = RTCEvaluationConfig(
        model_path=args.model_path.resolve(),
        output_dir=args.output_dir.resolve(),
        device=args.device,
        tasks=tuple(args.tasks),
        num_trials_per_task=args.num_trials_per_task,
        max_steps=args.max_steps,
        action_chunk=args.execute_horizon,
        settle_steps=args.settle_steps,
        seed=args.seed,
        camera_id=args.camera_id,
        strict=args.strict,
        clip_actions=args.clip_actions,
        flip_image=args.flip_image,
        stop_on_success=args.stop_on_success,
        num_save_videos=args.num_save_videos,
        video_temp_subsample=args.video_temp_subsample,
        video_fps=args.video_fps,
        inference_delay=args.inference_delay,
        execute_horizon=args.execute_horizon,
        policy_num_steps=args.num_steps,
        prefix_attention_schedule=args.prefix_attention_schedule,
        max_guidance_weight=args.max_guidance_weight,
        rtc_mode=args.rtc_mode,
    )
    validate_config(config)

    logger = setup_logger(config.output_dir)
    logger.info("Loading GR00T N1.6 policy from %s", config.model_path)
    base_policy = setup_policy(config)
    sampling_action_horizon = int(base_policy.model.action_head.config.action_horizon)
    validate_rtc_parameters(
        inference_delay=config.inference_delay,
        execute_horizon=config.execute_horizon,
        effective_action_horizon=effective_action_horizon,
        sampling_action_horizon=sampling_action_horizon,
        num_steps=config.policy_num_steps,
        max_guidance_weight=config.max_guidance_weight,
    )
    policy_cls = (
        GR00TN16TrainingTimeRTCPolicy
        if config.rtc_mode == "training_time"
        else GR00TN16RTCPolicy
    )
    policy = policy_cls(
        base_policy,
        effective_action_horizon=effective_action_horizon,
        inference_delay=config.inference_delay,
        execute_horizon=config.execute_horizon,
        num_steps=config.policy_num_steps,
        prefix_attention_schedule=config.prefix_attention_schedule,
        max_guidance_weight=config.max_guidance_weight,
    )
    logger.info(
        "RTC protocol: mode=%s tasks=%d trials/task=%d max_steps=%d delay=%d "
        "execute_horizon=%d effective_horizon=%d sampling_horizon=%d "
        "flow_steps=%d schedule=%s max_guidance=%.3f seed=%d",
        config.rtc_mode,
        len(config.tasks) if config.tasks else len(ALL_TASKS),
        config.num_trials_per_task,
        config.max_steps,
        config.inference_delay,
        config.execute_horizon,
        policy.effective_action_horizon,
        policy.sampling_action_horizon,
        policy.num_steps,
        config.prefix_attention_schedule,
        config.max_guidance_weight,
        config.seed,
    )
    evaluate_policy(config, policy, logger)


if __name__ == "__main__":
    main()
