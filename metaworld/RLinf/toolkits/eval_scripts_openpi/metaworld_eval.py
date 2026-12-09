# Copyright 2025 The RLinf Authors.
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

import collections
import json
import os
import pathlib
import random
import sys

import gymnasium as gym
import imageio
import metaworld
import numpy as np
import torch

from toolkits.eval_scripts_openpi import setup_logger, setup_policy

if not getattr(metaworld, "_has_registered_mw_envs", False):
    if "Meta-World/MT1" not in gym.registry:
        metaworld.register_mw_envs()
    metaworld._has_registered_mw_envs = True
os.environ["MUJOCO_GL"] = "egl"

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_WM4VLA_SRC_ROOT = _REPO_ROOT / "wm4vla_rlinf" / "src"
if _WM4VLA_SRC_ROOT.is_dir() and str(_WM4VLA_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_WM4VLA_SRC_ROOT))

from wm4vla_rlinf.evaluation import (  # noqa: E402
    build_wm4vla_policy_image,
    build_wm4vla_world_model,
)


def derive_seed(base_seed: int, *coordinates: int) -> int:
    """Derive a stable uint32 seed for one component of an evaluation run."""
    seed_sequence = np.random.SeedSequence(
        [int(base_seed) & 0xFFFFFFFF]
        + [int(coordinate) & 0xFFFFFFFF for coordinate in coordinates]
    )
    return int(seed_sequence.generate_state(1, dtype=np.uint32)[0])


def seed_random_generators(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_prompt_from_json(json_path, env_name):
    with open(json_path, "r") as f:
        prompt_data = json.load(f)
    return prompt_data.get(env_name, "")


PROMPT_JSON_PATH = _REPO_ROOT / "rlinf" / "envs" / "metaworld" / "metaworld_config.json"
with open(PROMPT_JSON_PATH, "r") as f:
    config_data = json.load(f)
task_description_dict = config_data.get("TASK_DESCRIPTIONS", {})
difficulty_to_tasks = config_data.get("DIFFICULTY_TO_TASKS", {})
env_list = list(task_description_dict.keys())


def build_policy_input(
    current_image,
    current_state,
    image_history,
    previous_action,
    delay_steps,
    state_source,
):
    if delay_steps <= 0:
        return current_image, current_state

    delayed_image = (
        image_history[-(delay_steps + 1)]
        if len(image_history) > delay_steps
        else current_image
    )

    if state_source == "current_state" or previous_action is None:
        state = current_state
    else:
        state = np.asarray(previous_action, dtype=current_state.dtype)

    return delayed_image, state


def main(args):
    seed_random_generators(args.seed)

    # Setup logging
    logger = setup_logger(args.exp_name, args.log_dir)
    if args.policy_image_source != "forecast" and args.wm4vla_delay_steps <= 0:
        raise ValueError(
            "Stale/oracle image controls require --wm4vla_delay_steps > 0."
        )
    episode_results_path = (
        pathlib.Path(args.episode_results_path) if args.episode_results_path else None
    )
    if episode_results_path is not None:
        episode_results_path.parent.mkdir(parents=True, exist_ok=True)
        # Never silently append duplicate trials to a previous evaluation.
        with episode_results_path.open("x", encoding="utf-8"):
            pass
    logger.info("VLA image source: %s", args.policy_image_source)
    if args.vlash_delay_steps > 0 and args.wm4vla_delay_steps > 0:
        raise ValueError(
            "Use either --vlash_delay_steps or --wm4vla_delay_steps, not both."
        )
    if args.vlash_delay_steps > 0:
        logger.info(
            "VLASH eval enabled: delay_steps=%s, state_source=%s",
            args.vlash_delay_steps,
            args.vlash_state_source,
        )
    if args.wm4vla_delay_steps > 0:
        wm4vla_base_seed = args.seed if args.wm4vla_seed is None else args.wm4vla_seed
        logger.info(
            "WM4VLA eval enabled: delay_steps=%s, base_seed=%s",
            args.wm4vla_delay_steps,
            wm4vla_base_seed,
        )
    else:
        wm4vla_base_seed = args.seed
    logger.info("Evaluation seed: %s", args.seed)

    # policy setup
    logger.info("policy setup start")
    policy = setup_policy(args)
    logger.info("policy setup done")
    logger.info("world model setup start")
    wm4vla_world_model = build_wm4vla_world_model(args)
    logger.info("world model setup done")

    total_episodes = 0
    total_successes = 0
    results_per_task = {}

    for task_id, env_name in enumerate(env_list):
        logger.info(f"Start evaluating: {env_name}")
        logger.info(f"任务描述 (Prompt): {task_description_dict[env_name]}")
        env = gym.make(
            "Meta-World/MT1",
            env_name=env_name,
            render_mode="rgb_array",
            camera_id=2,
            disable_env_checker=True,
        )
        # Set camera position if necessary
        env.env.env.env.env.env.env.model.cam_pos[2] = [0.75, 0.075, 0.7]

        task_successes = 0
        for trial_id in range(args.num_trials_per_task):
            episode_seed = derive_seed(args.seed, task_id, trial_id)
            seed_random_generators(episode_seed)
            frames = []
            observation, info = env.reset(seed=episode_seed)
            dummy_action = [0.0] * 4
            for _ in range(15):  # wait for objects to settle
                observation, _, _, _, _ = env.step(dummy_action)

            success = 0
            action_plan = collections.deque()
            max_delay_steps = max(args.vlash_delay_steps, args.wm4vla_delay_steps)
            image_history = collections.deque(maxlen=max_delay_steps + 1)
            action_history = collections.deque(maxlen=max(args.wm4vla_delay_steps, 1))
            previous_action = None
            wm_sample_id = 0

            for step in range(args.max_steps):
                image = env.render()
                image = image[::-1, ::-1]
                image_history.append(image.copy())
                # Plan actions only if empty
                if not action_plan:
                    current_state = observation[:4]
                    policy_image, policy_state = build_policy_input(
                        image,
                        current_state,
                        image_history,
                        previous_action,
                        args.vlash_delay_steps,
                        args.vlash_state_source,
                    )
                    if args.wm4vla_delay_steps > 0:
                        wm_seed = derive_seed(
                            wm4vla_base_seed,
                            task_id,
                            trial_id,
                            wm_sample_id,
                        )
                        policy_image = build_wm4vla_policy_image(
                            image,
                            image_history,
                            action_history,
                            args.wm4vla_delay_steps,
                            wm4vla_world_model,
                            task_description_dict[env_name],
                            wm_seed,
                            image_source=args.policy_image_source,
                        )
                        wm_sample_id += 1
                        policy_state = current_state
                    batch = {
                        "observation/image": policy_image,
                        "observation/state": policy_state,
                        "prompt": task_description_dict[env_name],
                    }
                    action_chunk_result = policy.infer(batch)["actions"]
                    assert len(action_chunk_result) >= args.action_chunk, (
                        f"We want to replan every {args.action_chunk} steps, but policy only predicts {len(action_chunk_result)} steps."
                    )
                    action_plan.extend(action_chunk_result[: args.action_chunk])
                action = action_plan.popleft()
                previous_action = np.asarray(action).copy()
                observation, reward, terminated, truncated, info = env.step(action)
                action_history.append(previous_action)
                frames.append(image)
                if info.get("success", 0) or terminated or truncated:
                    success = int(info.get("success", 0))
                    # break  # end on success or termination

            # If episode succeeded, accumulate
            task_successes += success
            total_successes += success
            total_episodes += 1
            if episode_results_path is not None:
                episode_result = {
                    "task": env_name,
                    "task_id": task_id,
                    "trial_id": trial_id,
                    "run_seed": args.seed,
                    "episode_seed": episode_seed,
                    "success": success,
                    "policy_image_source": args.policy_image_source,
                    "forecast_horizon": args.wm4vla_delay_steps,
                }
                with episode_results_path.open("a", encoding="utf-8") as output:
                    output.write(json.dumps(episode_result) + "\n")

            # Save video only for first N episodes
            if total_episodes <= args.num_save_videos:
                suffix = "success" if success else "failure"
                out_path = (
                    pathlib.Path(f"{args.log_dir}/{args.exp_name}/")
                    / f"{env_name}_{trial_id}_{suffix}.mp4"
                )
                out_path.parent.mkdir(parents=True, exist_ok=True)
                imageio.mimwrite(
                    out_path,
                    [np.asarray(x) for x in frames[:: args.video_temp_subsample]],
                    fps=25 // args.video_temp_subsample,
                )

        env.close()
        task_success_rate = task_successes / args.num_trials_per_task
        results_per_task[env_name] = task_success_rate
        logger.info(
            f"Task: {env_name}, Successes: {task_successes}/{args.num_trials_per_task}, Success Rate: {task_success_rate:.2%}"
        )

    total_success_rate = total_successes / total_episodes if total_episodes > 0 else 0.0
    logger.info("\n===============")
    logger.info("Per-Task Success Rate:")
    for env_name, sr in results_per_task.items():
        logger.info(f"{env_name}: {sr:.2%}")

    # Calculate success rate by difficulty
    logger.info("\n===============")
    logger.info("Success Rate by Difficulty:")
    difficulty_rates = {}
    for difficulty, tasks in difficulty_to_tasks.items():
        task_rates = [
            results_per_task.get(task, 0.0)
            for task in tasks
            if task in results_per_task
        ]
        if task_rates:
            avg_rate = sum(task_rates) / len(task_rates)
            difficulty_rates[difficulty] = avg_rate
            logger.info(
                f"{difficulty}: {avg_rate:.2%} (averaged over {len(task_rates)} tasks)"
            )

    # Calculate overall average across all difficulties
    if difficulty_rates:
        overall_avg = sum(difficulty_rates.values()) / len(difficulty_rates)
        logger.info(
            f"\nOverall Average Success Rate (across all difficulties): {overall_avg:.2%}"
        )

    logger.info(
        f"\nTotal Success Rate: {total_successes}/{total_episodes} = {total_success_rate:.2%}"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log_dir",
        type=str,
        default="logs",
        help="Directory to save log files",
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default="metaworld_32",
        help="Experiment name used for naming log files and video save directories",
    )
    parser.add_argument(
        "--config_name",
        type=str,
        default="pi0_metaworld",
        help="Config name, options: 'pi0_metaworld' or 'pi05_metaworld', used to select the corresponding model configuration",
    )
    parser.add_argument(
        "--pretrained_path",
        type=str,
        default=None,
        help="Path to the pretrained model weights file. If None, uses the default pretrained model. Only PyTorch models are supported for now",
    )
    parser.add_argument(
        "--norm_stats_dir",
        type=str,
        default=None,
        help="Directory that contains normalization stats, e.g. <dir>/lerobot/metaworld_mt50/norm_stats.json. Defaults to pretrained_path.",
    )
    parser.add_argument(
        "--num_trials_per_task",
        type=int,
        default=10,
        help="Number of trials per task",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=160,
        help="Maximum number of steps per episode. If a task is not completed within this number of steps, it is considered failed",
    )
    parser.add_argument(
        "--action_chunk",
        type=int,
        default=5,
        help="Action chunk size: the length of action sequence predicted by the policy each time. Actions are replanned every N steps",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=5,
        help="Number of steps to sample from the policy",
    )
    parser.add_argument(
        "--vlash_delay_steps",
        type=int,
        default=0,
        help="VLASH image delay in environment steps. 0 preserves regular OpenPI evaluation.",
    )
    parser.add_argument(
        "--vlash_state_source",
        type=str,
        choices=["previous_action", "current_state"],
        default="previous_action",
        help="State input used when --vlash_delay_steps > 0.",
    )
    parser.add_argument(
        "--wm4vla_delay_steps",
        type=int,
        default=0,
        help=(
            "WM4VLA visual latency in executed environment actions. 0 disables "
            "world-model image replacement."
        ),
    )
    parser.add_argument(
        "--policy_image_source",
        choices=["forecast", "stale", "oracle"],
        default="forecast",
        help=(
            "Image-only WM4VLA control: forecast, delayed real source (stale), "
            "or real target-time render (oracle). All retain WM computation, "
            "the configured horizon, current state, and warm-up fallback."
        ),
    )
    parser.add_argument(
        "--episode_results_path",
        type=str,
        default=None,
        help="Optional new JSONL file for paired per-episode success records.",
    )
    parser.add_argument(
        "--wm4vla_world_model_class",
        type=str,
        default=None,
        help=(
            "Dotted world-model adapter class. Defaults to the distilled "
            "LightVAE MetaWorld adapter."
        ),
    )
    parser.add_argument(
        "--wm4vla_world_model_init_kwargs_json",
        type=str,
        default=None,
        help="Extra JSON object passed to the WM4VLA world-model adapter.",
    )
    parser.add_argument(
        "--wm4vla_checkpoint_path",
        type=str,
        default=None,
        help="Distilled WM checkpoint path. Defaults to WM_CHECKPOINT_PATH.",
    )
    parser.add_argument(
        "--wm4vla_distill_wm_root",
        type=str,
        default=None,
        help="Root of the distilled WM repository.",
    )
    parser.add_argument(
        "--wm4vla_lightvae_pth",
        type=str,
        default=None,
        help="LightVAE safetensors path.",
    )
    parser.add_argument(
        "--wm4vla_lightx2v_root",
        type=str,
        default=None,
        help="LightX2V repository root.",
    )
    parser.add_argument(
        "--wm4vla_t5_emb_path",
        type=str,
        default=None,
        help="MetaWorld T5 embedding pickle path.",
    )
    parser.add_argument(
        "--wm4vla_data_root",
        type=str,
        default=None,
        help="MetaWorld dataset root used to locate T5 embeddings by default.",
    )
    parser.add_argument(
        "--wm4vla_image_size",
        type=int,
        default=None,
        help="World-model input image size. Defaults to adapter value.",
    )
    parser.add_argument(
        "--wm4vla_fps",
        type=float,
        default=None,
        help="World-model FPS metadata. Defaults to adapter value.",
    )
    parser.add_argument(
        "--wm4vla_max_delay",
        type=int,
        default=None,
        help="Maximum delay supported by the world model. Defaults to adapter value.",
    )
    parser.add_argument(
        "--wm4vla_num_steps",
        type=int,
        default=None,
        help="World-model sampling steps. This is separate from policy --num_steps.",
    )
    parser.add_argument(
        "--wm4vla_device",
        type=str,
        default=None,
        help="Device used by the world model, e.g. cuda:0.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help=(
            "Run-level evaluation seed. It controls environment initialization, "
            "policy sampling, and, by default, world-model sampling."
        ),
    )
    parser.add_argument(
        "--wm4vla_seed",
        type=int,
        default=None,
        help=(
            "Optional world-model base-seed override. By default --seed controls "
            "world-model sampling as well."
        ),
    )
    parser.add_argument(
        "--num_save_videos",
        type=int,
        default=10,
        help="Number of videos to save. Only saves rollout videos for the first N episodes to disk",
    )
    parser.add_argument(
        "--video_temp_subsample",
        type=int,
        default=10,
        help="Video temporal subsampling rate. Saves every Nth frame to the video to reduce file size",
    )
    args = parser.parse_args()
    main(args)
