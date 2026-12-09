#!/usr/bin/env python
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Evaluate a GR00T N1.6 checkpoint with online MetaWorld MT50 rollouts."""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import pathlib
import random
import sys
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_WM4VLA_SRC_ROOT = _REPO_ROOT / "wm4vla_rlinf" / "src"
if _WM4VLA_SRC_ROOT.is_dir() and str(_WM4VLA_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_WM4VLA_SRC_ROOT))
_METAWORLD_CONFIG_PATH = (
    _REPO_ROOT / "rlinf" / "envs" / "metaworld" / "metaworld_config.json"
)

with _METAWORLD_CONFIG_PATH.open(encoding="utf-8") as config_file:
    _METAWORLD_CONFIG = json.load(config_file)

TASK_DESCRIPTIONS: dict[str, str] = _METAWORLD_CONFIG["TASK_DESCRIPTIONS"]
TASK_NAME_TO_ID: dict[str, int] = _METAWORLD_CONFIG["TASK_NAME_TO_ID"]
DIFFICULTY_TO_TASKS: dict[str, list[str]] = _METAWORLD_CONFIG["DIFFICULTY_TO_TASKS"]
ALL_TASKS = list(TASK_DESCRIPTIONS)


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration for a reproducible MetaWorld success-rate evaluation."""

    model_path: pathlib.Path
    output_dir: pathlib.Path
    device: str = "cuda:0"
    tasks: tuple[str, ...] = ()
    num_trials_per_task: int = 10
    max_steps: int = 160
    action_chunk: int = 5
    settle_steps: int = 15
    seed: int = 0
    camera_id: int = 2
    strict: bool = True
    clip_actions: bool = True
    flip_image: bool = True
    stop_on_success: bool = True
    num_save_videos: int = 10
    video_temp_subsample: int = 10
    video_fps: int = 25
    wm4vla_delay_steps: int = 0
    policy_state_action_delay_steps: int | None = None
    wm4vla_seed: int = 0
    wm4vla_world_model_class: str | None = None
    wm4vla_checkpoint_path: str | None = None


def validate_config(config: EvaluationConfig) -> None:
    """Validate evaluation arguments before loading a model or environment."""
    if not config.model_path.is_dir():
        raise FileNotFoundError(f"Model checkpoint does not exist: {config.model_path}")
    if config.num_trials_per_task <= 0:
        raise ValueError("num_trials_per_task must be positive")
    if config.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if config.action_chunk <= 0:
        raise ValueError("action_chunk must be positive")
    if config.settle_steps < 0:
        raise ValueError("settle_steps must be non-negative")
    if config.num_save_videos < 0:
        raise ValueError("num_save_videos must be non-negative")
    if config.video_temp_subsample <= 0:
        raise ValueError("video_temp_subsample must be positive")
    if config.wm4vla_delay_steps < 0:
        raise ValueError("wm4vla_delay_steps must be non-negative")
    if (
        config.policy_state_action_delay_steps is not None
        and config.policy_state_action_delay_steps < 0
    ):
        raise ValueError("policy_state_action_delay_steps must be non-negative")
    unknown_tasks = sorted(set(config.tasks) - set(ALL_TASKS))
    if unknown_tasks:
        raise ValueError(f"Unknown MetaWorld tasks: {unknown_tasks}")


def validate_checkpoint_contract(model_path: pathlib.Path) -> int:
    """Validate the saved MetaWorld processor contract and return its horizon."""
    processor_path = model_path / "processor_config.json"
    statistics_path = model_path / "statistics.json"
    for required_path in (processor_path, statistics_path, model_path / "config.json"):
        if not required_path.is_file():
            raise FileNotFoundError(
                f"GR00T checkpoint file is missing: {required_path}"
            )

    with processor_path.open(encoding="utf-8") as config_file:
        processor_config = json.load(config_file)
    modality_configs = processor_config.get("processor_kwargs", {}).get(
        "modality_configs", {}
    )
    new_embodiment = modality_configs.get("new_embodiment")
    if not isinstance(new_embodiment, dict):
        raise ValueError("Checkpoint has no new_embodiment processor configuration")

    expected_keys = {
        "video": ["front"],
        "state": ["eef_position", "gripper"],
        "action": ["eef_delta", "gripper"],
        "language": ["annotation.human.action.task_description"],
    }
    for modality, expected in expected_keys.items():
        actual = new_embodiment.get(modality, {}).get("modality_keys")
        if actual != expected:
            raise ValueError(
                f"Unexpected {modality} keys in checkpoint: {actual}; "
                f"expected {expected}"
            )

    action_horizon = len(new_embodiment["action"].get("delta_indices", []))
    if action_horizon <= 0:
        raise ValueError("Checkpoint action horizon is empty")

    with statistics_path.open(encoding="utf-8") as statistics_file:
        statistics = json.load(statistics_file)
    if "new_embodiment" not in statistics:
        raise ValueError("Checkpoint has no new_embodiment normalization statistics")
    return action_horizon


def build_policy_observation(
    image: np.ndarray,
    state: np.ndarray,
    task_description: str,
) -> dict[str, Any]:
    """Convert one MetaWorld observation to the GR00T Policy API contract."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(
            "MetaWorld image must be uint8 HWC RGB; "
            f"got dtype={image.dtype}, shape={image.shape}"
        )
    state = np.asarray(state, dtype=np.float32).reshape(-1)
    if state.size < 4:
        raise ValueError(
            f"MetaWorld state must contain at least 4 values: {state.shape}"
        )
    if not task_description:
        raise ValueError("Task description must not be empty")

    return {
        "video": {
            "front": np.ascontiguousarray(image)[None, None],
        },
        "state": {
            "eef_position": np.ascontiguousarray(state[:3])[None, None],
            "gripper": np.ascontiguousarray(state[3:4])[None, None],
        },
        "language": {
            "annotation.human.action.task_description": [[task_description]],
        },
    }


def combine_action_chunk(actions: dict[str, Any]) -> np.ndarray:
    """Combine GR00T's two action streams into native 4D MetaWorld actions."""
    missing = {"eef_delta", "gripper"} - set(actions)
    if missing:
        raise KeyError(f"GR00T action is missing keys: {sorted(missing)}")

    eef_delta = np.asarray(actions["eef_delta"], dtype=np.float32)
    gripper = np.asarray(actions["gripper"], dtype=np.float32)
    if eef_delta.ndim != 3 or eef_delta.shape[0] != 1 or eef_delta.shape[2] != 3:
        raise ValueError(
            f"eef_delta must have shape [1, horizon, 3], got {eef_delta.shape}"
        )
    if gripper.ndim != 3 or gripper.shape[0] != 1 or gripper.shape[2] != 1:
        raise ValueError(
            f"gripper must have shape [1, horizon, 1], got {gripper.shape}"
        )
    if eef_delta.shape[1] != gripper.shape[1]:
        raise ValueError(
            "GR00T action horizons do not match: "
            f"{eef_delta.shape[1]} != {gripper.shape[1]}"
        )

    action_chunk = np.concatenate([eef_delta[0], gripper[0]], axis=-1)
    if not np.isfinite(action_chunk).all():
        raise ValueError("GR00T returned a non-finite action")
    return np.ascontiguousarray(action_chunk, dtype=np.float32)


def infer_action_chunk(
    policy: Any,
    image: np.ndarray,
    state: np.ndarray,
    task_description: str,
) -> np.ndarray:
    """Run one GR00T inference call and return a 4D action chunk."""
    observation = build_policy_observation(image, state, task_description)
    actions, _info = policy.get_action(observation)
    return combine_action_chunk(actions)


def setup_policy(config: EvaluationConfig) -> Any:
    """Load a trained GR00T checkpoint through the official Policy API."""
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy import Gr00tPolicy

    return Gr00tPolicy(
        model_path=str(config.model_path),
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
        device=config.device,
        strict=config.strict,
    )


def create_metaworld_env(env_name: str, camera_id: int) -> Any:
    """Create one headless MT1 environment with the SFT camera geometry."""
    import gymnasium as gym
    import metaworld

    if not getattr(metaworld, "_has_registered_mw_envs", False):
        if "Meta-World/MT1" not in gym.registry:
            metaworld.register_mw_envs()
        metaworld._has_registered_mw_envs = True

    env = gym.make(
        "Meta-World/MT1",
        env_name=env_name,
        render_mode="rgb_array",
        camera_id=camera_id,
        disable_env_checker=True,
    )
    env.unwrapped.model.cam_pos[camera_id] = [0.75, 0.075, 0.7]
    return env


def setup_logger(output_dir: pathlib.Path) -> logging.Logger:
    """Create console and file logging for one evaluation run."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"gr00t_metaworld.{output_dir.resolve()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(output_dir / "evaluation.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def _selected_tasks(config: EvaluationConfig) -> tuple[str, ...]:
    return config.tasks or tuple(ALL_TASKS)


def _policy_state_action_delay_steps(config: EvaluationConfig) -> int:
    """Return the action delay used for GR00T's policy-state input slot."""
    if config.policy_state_action_delay_steps is not None:
        return config.policy_state_action_delay_steps
    return config.wm4vla_delay_steps


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _clip_action(action: np.ndarray, env: Any) -> np.ndarray:
    action_space = getattr(env, "action_space", None)
    if action_space is None:
        return action
    return np.clip(action, action_space.low, action_space.high).astype(
        np.float32, copy=False
    )


def _write_video(
    frames: list[np.ndarray],
    path: pathlib.Path,
    temporal_subsample: int,
    source_fps: int,
) -> None:
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(
        path,
        frames[::temporal_subsample],
        fps=max(1, round(source_fps / temporal_subsample)),
        codec="libx264",
        out_pixel_format="yuv420p",
    )


def _build_summary(
    config: EvaluationConfig,
    task_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    total_successes = sum(result["successes"] for result in task_results.values())
    total_episodes = sum(result["episodes"] for result in task_results.values())
    task_rates = [result["success_rate"] for result in task_results.values()]
    difficulty_results = {}
    for difficulty, difficulty_tasks in DIFFICULTY_TO_TASKS.items():
        rates = [
            task_results[task]["success_rate"]
            for task in difficulty_tasks
            if task in task_results
        ]
        if rates:
            difficulty_results[difficulty] = {
                "num_tasks": len(rates),
                "success_rate": sum(rates) / len(rates),
            }

    protocol = asdict(config)
    protocol["model_path"] = str(config.model_path)
    protocol["output_dir"] = str(config.output_dir)
    protocol["tasks"] = list(_selected_tasks(config))
    policy_state_action_delay = _policy_state_action_delay_steps(config)
    policy_state_source = (
        "source_action_a_t_minus_d"
        if policy_state_action_delay > 0
        else "current_state"
    )
    protocol["policy_state_source"] = policy_state_source
    protocol["policy_state_action_delay_steps"] = policy_state_action_delay
    # Keep the legacy field for consumers of the WM4VLA results format.
    protocol["wm4vla_policy_state_source"] = policy_state_source
    return {
        "protocol": protocol,
        "task_results": task_results,
        "difficulty_results": difficulty_results,
        "overall": {
            "successes": total_successes,
            "episodes": total_episodes,
            "micro_success_rate": (
                total_successes / total_episodes if total_episodes else 0.0
            ),
            "macro_success_rate": (
                sum(task_rates) / len(task_rates) if task_rates else 0.0
            ),
        },
    }


def _write_summary(config: EvaluationConfig, summary: dict[str, Any]) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = config.output_dir / "results.json"
    temporary_path = result_path.with_suffix(".json.tmp")
    with temporary_path.open("w", encoding="utf-8") as result_file:
        json.dump(summary, result_file, indent=2)
        result_file.write("\n")
    temporary_path.replace(result_path)


def evaluate_policy(
    config: EvaluationConfig,
    policy: Any,
    logger: logging.Logger,
    *,
    env_factory: Callable[[str, int], Any] = create_metaworld_env,
    world_model: Any = None,
) -> dict[str, Any]:
    """Run online rollouts and return per-task and aggregate success rates."""
    if config.wm4vla_delay_steps > 0 and world_model is None:
        raise ValueError("world_model is required when wm4vla_delay_steps > 0")

    from wm4vla_rlinf.evaluation import build_wm4vla_policy_image

    task_results: dict[str, dict[str, Any]] = {}
    total_episodes = 0
    policy_state_action_delay = _policy_state_action_delay_steps(config)

    for env_name in _selected_tasks(config):
        description = TASK_DESCRIPTIONS[env_name]
        logger.info("Evaluating %s: %s", env_name, description)
        env = env_factory(env_name, config.camera_id)
        task_result: dict[str, Any] = {
            "description": description,
            "successes": 0,
            "episodes": 0,
            "success_rate": 0.0,
            "trials": [],
        }
        task_results[env_name] = task_result

        try:
            for trial_id in range(config.num_trials_per_task):
                trial_seed = config.seed + TASK_NAME_TO_ID[env_name] * 1000 + trial_id
                _seed_everything(trial_seed)
                reset = getattr(policy, "reset", None)
                if callable(reset):
                    reset()
                observation, _reset_info = env.reset(seed=trial_seed)
                for _ in range(config.settle_steps):
                    observation, _, terminated, truncated, _ = env.step(
                        np.zeros(4, dtype=np.float32)
                    )
                    if terminated or truncated:
                        raise RuntimeError(
                            f"{env_name} terminated while settling at seed {trial_seed}"
                        )

                success = False
                terminated = False
                truncated = False
                steps_executed = 0
                action_plan: collections.deque[np.ndarray] = collections.deque()
                image_history: collections.deque[np.ndarray] = collections.deque(
                    maxlen=max(config.wm4vla_delay_steps + 1, 1)
                )
                action_history: collections.deque[np.ndarray] = collections.deque(
                    maxlen=max(
                        config.wm4vla_delay_steps,
                        policy_state_action_delay,
                        1,
                    )
                )
                save_video = total_episodes < config.num_save_videos
                frames: list[np.ndarray] = []

                for step in range(config.max_steps):
                    image = np.asarray(env.render())
                    if config.flip_image:
                        image = image[::-1, ::-1]
                    image = np.ascontiguousarray(image, dtype=np.uint8)
                    image_history.append(image.copy())
                    current_state = np.asarray(observation[:4], dtype=np.float32).copy()
                    if save_video:
                        frames.append(image.copy())

                    if not action_plan:
                        policy_image = build_wm4vla_policy_image(
                            current_image=image,
                            image_history=image_history,
                            action_history=action_history,
                            delay_steps=config.wm4vla_delay_steps,
                            world_model=world_model,
                            task_description=description,
                            seed=config.wm4vla_seed,
                        )
                        delay_context_ready = (
                            policy_state_action_delay > 0
                            and len(action_history) >= policy_state_action_delay
                        )
                        policy_state = (
                            action_history[-policy_state_action_delay]
                            if delay_context_ready
                            else (
                                np.zeros_like(current_state)
                                if policy_state_action_delay > 0
                                else current_state
                            )
                        )
                        action_chunk = infer_action_chunk(
                            policy,
                            np.ascontiguousarray(policy_image, dtype=np.uint8),
                            np.ascontiguousarray(policy_state, dtype=np.float32),
                            description,
                        )
                        if len(action_chunk) < config.action_chunk:
                            raise ValueError(
                                "GR00T returned fewer actions than requested: "
                                f"{len(action_chunk)} < {config.action_chunk}"
                            )
                        action_plan.extend(action_chunk[: config.action_chunk])

                    action = np.asarray(action_plan.popleft(), dtype=np.float32)
                    if config.clip_actions:
                        action = _clip_action(action, env)
                    observation, _, terminated, truncated, info = env.step(action)
                    action_history.append(action.copy())
                    steps_executed = step + 1
                    success = success or bool(info.get("success", 0))
                    if (success and config.stop_on_success) or terminated or truncated:
                        break

                success_value = int(success)
                task_result["successes"] += success_value
                task_result["episodes"] += 1
                task_result["success_rate"] = (
                    task_result["successes"] / task_result["episodes"]
                )
                task_result["trials"].append(
                    {
                        "trial_id": trial_id,
                        "seed": trial_seed,
                        "success": bool(success),
                        "steps": steps_executed,
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                    }
                )
                total_episodes += 1

                summary = _build_summary(config, task_results)
                _write_summary(config, summary)

                if save_video and frames:
                    suffix = "success" if success else "failure"
                    video_path = (
                        config.output_dir
                        / "videos"
                        / f"{env_name}_{trial_id:02d}_{suffix}.mp4"
                    )
                    try:
                        _write_video(
                            frames,
                            video_path,
                            config.video_temp_subsample,
                            config.video_fps,
                        )
                    except Exception as exc:
                        logger.warning("Could not write video %s: %s", video_path, exc)
                logger.info(
                    "%s trial %s/%s: success=%s, steps=%s, running=%s/%s",
                    env_name,
                    trial_id + 1,
                    config.num_trials_per_task,
                    bool(success),
                    steps_executed,
                    task_result["successes"],
                    task_result["episodes"],
                )
        finally:
            env.close()

        logger.info(
            "%s success rate: %s/%s = %.2f%%",
            env_name,
            task_result["successes"],
            task_result["episodes"],
            100 * task_result["success_rate"],
        )

    summary = _build_summary(config, task_results)
    _write_summary(config, summary)
    overall = summary["overall"]
    logger.info(
        "Total success rate: %s/%s = %.2f%%; macro task average = %.2f%%",
        overall["successes"],
        overall["episodes"],
        100 * overall["micro_success_rate"],
        100 * overall["macro_success_rate"],
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the standalone evaluator."""
    parser = argparse.ArgumentParser(
        description="Evaluate GR00T N1.6 success rate on MetaWorld MT50."
    )
    parser.add_argument("--model-path", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tasks", nargs="*", default=[])
    parser.add_argument("--num-trials-per-task", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--action-chunk", type=int, default=5)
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
    parser.add_argument("--wm4vla-delay-steps", type=int, default=0)
    parser.add_argument(
        "--policy-state-action-delay-steps",
        type=int,
        default=None,
        help=(
            "Feed a[t-D] into GR00T's state slot with the requested D. "
            "Defaults to --wm4vla-delay-steps for WM4VLA compatibility."
        ),
    )
    parser.add_argument("--wm4vla-seed", type=int, default=0)
    parser.add_argument("--wm4vla-world-model-class", default=None)
    parser.add_argument("--wm4vla-world-model-init-kwargs-json", default=None)
    parser.add_argument("--wm4vla-checkpoint-path", default=None)
    parser.add_argument("--wm4vla-distill-wm-root", default=None)
    parser.add_argument("--wm4vla-lightvae-pth", default=None)
    parser.add_argument("--wm4vla-lightx2v-root", default=None)
    parser.add_argument("--wm4vla-t5-emb-path", default=None)
    parser.add_argument("--wm4vla-data-root", default=None)
    parser.add_argument("--wm4vla-image-size", type=int, default=256)
    parser.add_argument("--wm4vla-fps", type=float, default=80.0)
    parser.add_argument("--wm4vla-max-delay", type=int, default=8)
    parser.add_argument("--wm4vla-num-steps", type=int, default=1)
    parser.add_argument("--wm4vla-device", default="cuda:0")
    return parser


def main() -> None:
    """Load a checkpoint and run the requested online evaluation."""
    args = build_parser().parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
    config = EvaluationConfig(
        model_path=args.model_path.resolve(),
        output_dir=args.output_dir.resolve(),
        device=args.device,
        tasks=tuple(args.tasks),
        num_trials_per_task=args.num_trials_per_task,
        max_steps=args.max_steps,
        action_chunk=args.action_chunk,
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
        wm4vla_delay_steps=args.wm4vla_delay_steps,
        policy_state_action_delay_steps=args.policy_state_action_delay_steps,
        wm4vla_seed=args.wm4vla_seed,
        wm4vla_world_model_class=args.wm4vla_world_model_class,
        wm4vla_checkpoint_path=args.wm4vla_checkpoint_path,
    )
    validate_config(config)
    action_horizon = validate_checkpoint_contract(config.model_path)
    if config.action_chunk > action_horizon:
        raise ValueError(
            f"action_chunk {config.action_chunk} exceeds model horizon {action_horizon}"
        )

    logger = setup_logger(config.output_dir)
    logger.info("Loading GR00T policy from %s", config.model_path)
    policy_state_action_delay = _policy_state_action_delay_steps(config)
    policy_state_source = (
        f"a[t-{policy_state_action_delay}]"
        if policy_state_action_delay > 0
        else "s[t]"
    )
    logger.info(
        "Protocol: tasks=%s, trials/task=%s, max_steps=%s, "
        "model_horizon=%s, executed_chunk=%s, wm_delay=%s, policy_state=%s",
        len(_selected_tasks(config)),
        config.num_trials_per_task,
        config.max_steps,
        action_horizon,
        config.action_chunk,
        config.wm4vla_delay_steps,
        policy_state_source,
    )
    policy = setup_policy(config)
    from wm4vla_rlinf.evaluation import build_wm4vla_world_model

    world_model = build_wm4vla_world_model(args)
    try:
        evaluate_policy(config, policy, logger, world_model=world_model)
    finally:
        close = getattr(world_model, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    main()
