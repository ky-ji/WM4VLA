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

"""Step-level MetaWorld eval worker for WM4VLA delayed replanning."""

from __future__ import annotations

import dataclasses
from collections import defaultdict, deque
from typing import Any

import numpy as np
import torch

from rlinf.data.embodied_io_struct import EnvOutput
from rlinf.envs.action_utils import prepare_actions
from rlinf.envs.wrappers import RecordVideo
from rlinf.scheduler import Channel
from rlinf.workers.env.env_worker import EnvWorker
from wm4vla_rlinf.adapters import (
    MetaWorldWorldModelAdapter,
    batch_images_to_numpy,
    build_metaworld_policy_obs,
    build_world_model_adapter,
)
from wm4vla_rlinf.latency import build_delay_schedule, truncate_execution_chunk


@dataclasses.dataclass
class _ObservationSnapshot:
    step_idx: int
    image: np.ndarray


@dataclasses.dataclass
class _StageEvalState:
    current_obs: dict[str, Any]
    obs_history: list[deque[_ObservationSnapshot]]
    action_history: list[deque[np.ndarray]]
    action_queues: list[deque[np.ndarray]]
    step_idx: np.ndarray
    replan_idx: np.ndarray


class Wm4vlaEvalEnvWorker(EnvWorker):
    """Eval worker that applies WM4VLA image replacement before replanning.

    The base RLinf env eval path steps one whole action chunk at a time. WM4VLA
    needs the intermediate observations and executed actions inside that chunk,
    so this worker keeps the eval loop at step granularity while preserving the
    same env<->rollout channel protocol.
    """

    def init_worker(self):
        super().init_worker()
        self._validate_wm4vla_cfg()
        self._wm4vla_delay_schedule = self._build_delay_schedule()
        self.wm_adapter: MetaWorldWorldModelAdapter | None = build_world_model_adapter(
            self.cfg
        )

    def evaluate(self, input_channel: Channel, rollout_channel: Channel):
        eval_metrics = defaultdict(list)
        stage_states: dict[int, _StageEvalState] = {}

        for eval_rollout_epoch in range(self.cfg.algorithm.eval_rollout_epoch):
            if not self.cfg.env.eval.auto_reset or eval_rollout_epoch == 0:
                stage_states = self._reset_eval_stages()
                for stage_id, state in stage_states.items():
                    self._send_policy_obs(rollout_channel, stage_id, state)

            for replan_idx in range(self.n_eval_chunk_steps):
                for stage_id in range(self.stage_num):
                    state = stage_states[stage_id]
                    raw_chunk_actions = self.recv_chunk_actions(
                        input_channel, mode="eval"
                    )
                    env_output, env_info = self._execute_replan_chunk(
                        raw_chunk_actions=raw_chunk_actions,
                        stage_id=stage_id,
                        state=state,
                    )

                    for key, value in env_info.items():
                        eval_metrics[key].append(value)

                    is_last_replan = replan_idx == self.n_eval_chunk_steps - 1
                    is_last_epoch = (
                        eval_rollout_epoch
                        == self.cfg.algorithm.eval_rollout_epoch - 1
                    )
                    if self.cfg.env.eval.auto_reset:
                        if is_last_epoch and is_last_replan:
                            continue
                    elif is_last_replan:
                        continue

                    state.current_obs = env_output.obs
                    self._send_policy_obs(rollout_channel, stage_id, state)

            self.finish_rollout(mode="eval")

        for stage_id in range(self.stage_num):
            if self.cfg.env.eval.get("enable_offload", False) and hasattr(
                self.eval_env_list[stage_id], "offload"
            ):
                self.eval_env_list[stage_id].offload()

        return {
            key: torch.cat(value, dim=0).contiguous().cpu()
            for key, value in eval_metrics.items()
        }

    def _validate_wm4vla_cfg(self) -> None:
        if self.cfg.env.eval.env_type != "metaworld":
            raise ValueError(
                "wm4vla_rlinf currently supports only env.eval.env_type=metaworld."
            )
        replan_steps = self._replan_steps
        model_chunks = int(self.cfg.actor.model.num_action_chunks)
        if replan_steps != model_chunks:
            raise ValueError(
                "First WM4VLA eval implementation requires "
                "wm4vla.replan_steps == actor.model.num_action_chunks "
                f"({replan_steps} != {model_chunks})."
            )
        if int(self.cfg.actor.model.action_dim) != 4:
            raise ValueError("MetaWorld WM4VLA eval expects actor.model.action_dim=4.")
        if self._inference_delay < 0:
            raise ValueError("wm4vla.inference_delay must be >= 0.")

    @property
    def _wm_cfg(self):
        return self.cfg.get("wm4vla", {})

    @property
    def _inference_delay(self) -> int:
        return int(self._wm_cfg.get("inference_delay", 0))

    def _build_delay_schedule(self):
        schedule_cfg = self._wm_cfg.get("delay_schedule", None)
        if schedule_cfg is None:
            schedule_config = {
                "kind": "fixed",
                "delay": self._inference_delay,
                "seed": self._wm_seed,
            }
        else:
            try:
                from omegaconf import OmegaConf

                if OmegaConf.is_config(schedule_cfg):
                    schedule_cfg = OmegaConf.to_container(schedule_cfg, resolve=True)
            except ImportError:
                pass
            schedule_config = dict(schedule_cfg)
            schedule_config.setdefault("seed", self._wm_seed)
            if schedule_config.get("kind", "fixed") == "fixed":
                schedule_config.setdefault("delay", self._inference_delay)
        return build_delay_schedule(schedule_config)

    def _get_delay_schedule(self):
        schedule = getattr(self, "_wm4vla_delay_schedule", None)
        if schedule is None:
            schedule = self._build_delay_schedule()
            self._wm4vla_delay_schedule = schedule
        return schedule

    @property
    def _max_inference_delay(self) -> int:
        return int(self._get_delay_schedule().max_delay)

    @property
    def _replan_steps(self) -> int:
        return int(
            self._wm_cfg.get("replan_steps", self.cfg.actor.model.num_action_chunks)
        )

    @property
    def _wm_seed(self) -> int:
        return int(self._wm_cfg.get("seed", 0))

    def _reset_eval_stages(self) -> dict[int, _StageEvalState]:
        stage_states = {}
        for stage_id in range(self.stage_num):
            self.eval_env_list[stage_id].is_start = True
            self.eval_prev_done[stage_id] = torch.zeros(
                self.eval_num_envs_per_stage, dtype=torch.bool
            )
            extracted_obs, _infos = self.eval_env_list[stage_id].reset()
            state = self._new_stage_state(extracted_obs)
            stage_states[stage_id] = state
        return stage_states

    def _new_stage_state(self, obs: dict[str, Any]) -> _StageEvalState:
        batch_size = self._batch_size(obs)
        max_history = max(8, self._max_inference_delay + 1)
        max_actions = max(8, self._max_inference_delay)
        state = _StageEvalState(
            current_obs=obs,
            obs_history=[deque(maxlen=max_history) for _ in range(batch_size)],
            action_history=[deque(maxlen=max_actions) for _ in range(batch_size)],
            action_queues=[deque() for _ in range(batch_size)],
            step_idx=np.zeros(batch_size, dtype=np.int64),
            replan_idx=np.zeros(batch_size, dtype=np.int64),
        )
        self._append_observation_history(state, obs)
        return state

    def _send_policy_obs(
        self,
        rollout_channel: Channel,
        stage_id: int,
        state: _StageEvalState,
    ) -> None:
        policy_obs = self._build_replan_policy_obs(state)
        env_output = EnvOutput(obs=policy_obs, final_obs=None)
        env_batch = env_output.to_dict()
        self.send_env_batch(
            rollout_channel,
            {"obs": env_batch["obs"], "final_obs": env_batch["final_obs"]},
            mode="eval",
        )
        self.log_info(
            f"WM4VLA sent policy obs for stage={stage_id}, "
            f"schedule_max_delay={self._max_inference_delay}."
        )

    def _build_replan_policy_obs(self, state: _StageEvalState) -> dict[str, Any]:
        current_images = batch_images_to_numpy(state.current_obs["main_images"])
        delay_schedule = self._get_delay_schedule()
        if delay_schedule.max_delay > 0 and self.wm_adapter is None:
            raise RuntimeError("WM adapter is required when inference_delay > 0.")

        task_descriptions = state.current_obs.get(
            "task_descriptions", [""] * len(current_images)
        )
        if task_descriptions is None:
            task_descriptions = [""] * len(current_images)
        elif isinstance(task_descriptions, str):
            task_descriptions = [task_descriptions] * len(current_images)
        replacement_images = []
        for env_idx, real_image in enumerate(current_images):
            delay = delay_schedule.next_delay(
                env_index=env_idx,
                replan_index=int(state.replan_idx[env_idx]),
            )
            state.replan_idx[env_idx] += 1
            if delay == 0:
                replacement_images.append(real_image)
                continue
            if (
                len(state.obs_history[env_idx]) >= delay + 1
                and len(state.action_history[env_idx]) >= delay
            ):
                conditioning_obs = state.obs_history[env_idx][-(delay + 1)]
                cond_actions = np.stack(
                    list(state.action_history[env_idx])[-delay:], axis=0
                ).astype(np.float32, copy=True)
                pred_image = self.wm_adapter.predict_for_eval(
                    image=conditioning_obs.image,
                    action=cond_actions,
                    inference_delay=delay,
                    task_description=str(task_descriptions[env_idx]),
                    seed=self._wm_seed,
                )
                replacement_images.append(np.asarray(pred_image))
            else:
                replacement_images.append(real_image)

        return build_metaworld_policy_obs(state.current_obs, replacement_images)

    def _execute_replan_chunk(
        self,
        raw_chunk_actions: torch.Tensor,
        stage_id: int,
        state: _StageEvalState,
    ) -> tuple[EnvOutput, dict[str, Any]]:
        chunk_actions = prepare_actions(
            raw_chunk_actions=raw_chunk_actions,
            env_type=self.cfg.env.eval.env_type,
            model_type=self.cfg.actor.model.model_type,
            num_action_chunks=self.cfg.actor.model.num_action_chunks,
            action_dim=self.cfg.actor.model.action_dim,
            policy=self.cfg.actor.model.get("policy_setup", None),
            wm_env_type=self.cfg.env.eval.get("wm_env_type", None),
        )
        chunk_actions = truncate_execution_chunk(
            chunk_actions,
            execution_steps=self._replan_steps,
        )
        if chunk_actions.shape[1] < self._replan_steps:
            raise ValueError(
                f"Policy returned {chunk_actions.shape[1]} actions, "
                f"but wm4vla.replan_steps={self._replan_steps}."
            )

        chunk_actions = np.asarray(chunk_actions[:, : self._replan_steps])
        self._fill_action_queues(state, chunk_actions)
        obs_list = []
        infos_list = []
        raw_terminations = []
        raw_truncations = []

        for _step_in_chunk in range(self._replan_steps):
            actions = self._pop_queued_actions(state)
            self._append_action_history(state, actions)
            extracted_obs, _reward, terminations, truncations, infos = (
                self._step_env_without_auto_reset(
                    self.eval_env_list[stage_id], actions
                )
            )
            obs_list.append(extracted_obs)
            infos_list.append(infos)
            raw_terminations.append(terminations)
            raw_truncations.append(truncations)
            state.current_obs = extracted_obs
            state.step_idx += 1
            self._append_observation_history(state, extracted_obs)

        raw_chunk_terminations = torch.stack(raw_terminations, dim=1)
        raw_chunk_truncations = torch.stack(raw_truncations, dim=1)
        past_terminations = raw_chunk_terminations.any(dim=1)
        past_truncations = raw_chunk_truncations.any(dim=1)
        past_dones = torch.logical_or(past_terminations, past_truncations)

        extracted_obs = obs_list[-1]
        infos = infos_list[-1]
        if past_dones.any() and self.cfg.env.eval.auto_reset:
            extracted_obs, infos = self._reset_done_envs(
                self.eval_env_list[stage_id],
                past_dones,
                extracted_obs,
                infos,
            )
            state.current_obs = extracted_obs
            self._clear_done_state(state, past_dones)
            self._append_observation_history(state, extracted_obs)

        if self.cfg.env.eval.auto_reset or self.cfg.env.eval.ignore_terminations:
            chunk_terminations = torch.zeros_like(raw_chunk_terminations)
            chunk_terminations[:, -1] = past_terminations
            chunk_truncations = torch.zeros_like(raw_chunk_truncations)
            chunk_truncations[:, -1] = past_truncations
        else:
            chunk_terminations = raw_chunk_terminations
            chunk_truncations = raw_chunk_truncations

        env_info = self._collect_eval_metrics(
            stage_id=stage_id,
            chunk_terminations=chunk_terminations,
            chunk_truncations=chunk_truncations,
            infos=infos,
        )
        final_obs = (
            infos["final_observation"]
            if isinstance(infos, dict) and "final_observation" in infos
            else None
        )
        env_output = EnvOutput(obs=extracted_obs, final_obs=final_obs)
        return env_output, env_info

    def _collect_eval_metrics(
        self,
        stage_id: int,
        chunk_terminations: torch.Tensor,
        chunk_truncations: torch.Tensor,
        infos: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        env_info = {}
        chunk_dones = torch.logical_or(chunk_terminations, chunk_truncations)
        current_dones = chunk_dones[:, -1]
        prev = self.eval_prev_done[stage_id]
        newly_done = current_dones & ~prev.to(current_dones.device)
        self.eval_prev_done[stage_id] = current_dones.clone()

        if newly_done.any():
            if "final_info" in infos:
                final_info = infos["final_info"]
                for key in final_info["episode"]:
                    env_info[key] = final_info["episode"][key][newly_done].cpu()
            elif "episode" in infos:
                for key in infos["episode"]:
                    env_info[key] = infos["episode"][key][newly_done].cpu()
        return env_info

    def _step_env_without_auto_reset(self, env, actions: np.ndarray):
        if isinstance(env, RecordVideo):
            result = env.env.step(actions, auto_reset=False)
            obs, reward, terminations, _truncations, infos = result
            env.add_new_frames(obs, infos, reward, terminations)
            return result
        return env.step(actions, auto_reset=False)

    def _reset_done_envs(
        self,
        env,
        past_dones: torch.Tensor,
        extracted_obs: dict[str, Any],
        infos: dict[str, Any],
    ):
        done_mask = past_dones.detach().cpu().numpy()
        target_env = env.env if isinstance(env, RecordVideo) else env
        reset_obs, reset_infos = target_env._handle_auto_reset(
            done_mask, extracted_obs, infos
        )
        if isinstance(env, RecordVideo):
            env.add_new_frames(reset_obs, reset_infos)
        return reset_obs, reset_infos

    def _append_observation_history(
        self, state: _StageEvalState, obs: dict[str, Any]
    ) -> None:
        images = batch_images_to_numpy(obs["main_images"])
        for env_idx, image in enumerate(images):
            state.obs_history[env_idx].append(
                _ObservationSnapshot(
                    step_idx=int(state.step_idx[env_idx]),
                    image=np.asarray(image).copy(),
                )
            )

    def _append_action_history(
        self, state: _StageEvalState, actions: np.ndarray
    ) -> None:
        for env_idx, action in enumerate(actions):
            state.action_history[env_idx].append(np.asarray(action).copy())

    def _fill_action_queues(
        self,
        state: _StageEvalState,
        chunk_actions: np.ndarray,
    ) -> None:
        for env_idx in range(chunk_actions.shape[0]):
            state.action_queues[env_idx].clear()
            for action in chunk_actions[env_idx]:
                state.action_queues[env_idx].append(np.asarray(action).copy())

    def _pop_queued_actions(self, state: _StageEvalState) -> np.ndarray:
        actions = []
        for env_idx, action_queue in enumerate(state.action_queues):
            if not action_queue:
                raise RuntimeError(f"Action queue for env {env_idx} is empty.")
            actions.append(action_queue.popleft())
        return np.asarray(actions, dtype=np.float32)

    def _clear_done_state(
        self, state: _StageEvalState, past_dones: torch.Tensor
    ) -> None:
        done_mask = past_dones.detach().cpu().numpy().astype(bool)
        for env_idx, is_done in enumerate(done_mask):
            if not is_done:
                continue
            state.obs_history[env_idx].clear()
            state.action_history[env_idx].clear()
            state.action_queues[env_idx].clear()
            state.step_idx[env_idx] = 0
            state.replan_idx[env_idx] = 0
            self._get_delay_schedule().reset(env_idx)

    @staticmethod
    def _batch_size(obs: dict[str, Any]) -> int:
        value = obs.get("main_images")
        if value is None:
            value = obs.get("states")
        if value is None:
            raise ValueError("Cannot infer MetaWorld obs batch size.")
        return int(value.shape[0])
