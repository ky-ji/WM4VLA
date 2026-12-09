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

import typing

from rlinf.scheduler import Channel
from rlinf.scheduler import WorkerGroupFuncResult as Handle
from rlinf.utils.distributed import ScopedTimer
from rlinf.utils.logging import get_logger
from rlinf.utils.metric_logger import MetricLogger
from rlinf.utils.metric_utils import compute_evaluate_metrics

if typing.TYPE_CHECKING:
    from omegaconf.dictconfig import DictConfig

    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


class EmbodiedEvalRunner:
    def __init__(
        self,
        cfg: "DictConfig",
        rollout: "MultiStepRolloutWorker",
        env: "EnvWorker",
        run_timer=None,
    ):
        self.cfg = cfg
        self.rollout = rollout
        self.env = env

        # Data channels
        self.env_channel = Channel.create("Env")
        self.rollout_channel = Channel.create("Rollout")

        # this timer checks if we should stop training
        self.run_timer = run_timer

        self.timer = ScopedTimer(reduction="max", sync_cuda=False)
        self.metric_logger = MetricLogger(cfg)

        self.logger = get_logger()

    def init_workers(self):
        rollout_handle = self.rollout.init_worker()
        env_handle = self.env.init_worker()

        rollout_handle.wait()
        env_handle.wait()

    def evaluate(self):
        env_handle: Handle = self.env.evaluate(
            input_channel=self.env_channel,
            rollout_channel=self.rollout_channel,
        )
        rollout_handle: Handle = self.rollout.evaluate(
            input_channel=self.rollout_channel,
            output_channel=self.env_channel,
        )
        env_results = env_handle.wait()
        rollout_handle.wait()
        eval_metrics_list = [results for results in env_results if results is not None]
        eval_metrics = compute_evaluate_metrics(eval_metrics_list)
        return eval_metrics

    def _get_metaworld_sequential_eval_cfg(self):
        return self.cfg.env.eval.get("metaworld_sequential_eval", None)

    def _metaworld_sequential_eval_enabled(self) -> bool:
        seq_cfg = self._get_metaworld_sequential_eval_cfg()
        return bool(seq_cfg is not None and seq_cfg.get("enabled", False))

    def _get_metaworld_sequential_task_ids(self) -> list[int]:
        seq_cfg = self._get_metaworld_sequential_eval_cfg()
        if seq_cfg is None:
            return []

        task_ids = seq_cfg.get("task_ids", None)
        if task_ids is not None:
            return [int(task_id) for task_id in task_ids]

        start_task_id = int(seq_cfg.get("start_task_id", 0))
        num_tasks = int(seq_cfg.get("num_tasks", 50))
        return list(range(start_task_id, start_task_id + num_tasks))

    @staticmethod
    def _metric_to_float(value) -> float:
        if hasattr(value, "item"):
            return float(value.item())
        return float(value)

    def _aggregate_task_metrics(self, task_metrics: list[dict]) -> dict:
        total_trajectories = 0
        weighted_sums: dict[str, float] = {}

        for metrics in task_metrics:
            num_trajectories = int(
                self._metric_to_float(metrics.get("num_trajectories", 0))
            )
            total_trajectories += num_trajectories
            for key, value in metrics.items():
                if key == "num_trajectories":
                    continue
                weighted_sums[key] = weighted_sums.get(key, 0.0) + (
                    self._metric_to_float(value) * num_trajectories
                )

        if total_trajectories == 0:
            return {"num_trajectories": 0, "num_tasks": len(task_metrics)}

        aggregated = {
            key: value / total_trajectories for key, value in weighted_sums.items()
        }
        aggregated["num_trajectories"] = total_trajectories
        aggregated["num_tasks"] = len(task_metrics)
        return aggregated

    def evaluate_metaworld_sequential_tasks(self):
        seq_cfg = self._get_metaworld_sequential_eval_cfg()
        task_ids = self._get_metaworld_sequential_task_ids()
        episodes_per_task = int(
            seq_cfg.get("episodes_per_task", self.cfg.env.eval.total_num_envs)
        )
        if int(self.cfg.env.eval.total_num_envs) != episodes_per_task:
            raise ValueError(
                "MetaWorld sequential eval expects env.eval.total_num_envs to "
                "equal env.eval.metaworld_sequential_eval.episodes_per_task. "
                f"Got env.eval.total_num_envs={self.cfg.env.eval.total_num_envs}, "
                f"episodes_per_task={episodes_per_task}."
            )
        task_metrics = []

        for task_idx, task_id in enumerate(task_ids):
            self.logger.info(
                "Evaluating MetaWorld task %s (%s/%s).",
                task_id,
                task_idx + 1,
                len(task_ids),
            )
            self.env.set_eval_metaworld_task(task_id).wait()
            metrics = self.evaluate()
            task_metrics.append(metrics)

            logged_metrics = {
                f"eval/task_{task_id:02d}/{key}": value
                for key, value in metrics.items()
            }
            self.logger.info(logged_metrics)
            self.metric_logger.log(step=task_idx, data=logged_metrics)

        return self._aggregate_task_metrics(task_metrics)

    def run(self):
        if self._metaworld_sequential_eval_enabled():
            eval_metrics = self.evaluate_metaworld_sequential_tasks()
        else:
            eval_metrics = self.evaluate()
        eval_metrics = {f"eval/{k}": v for k, v in eval_metrics.items()}
        self.logger.info(eval_metrics)
        self.metric_logger.log(step=0, data=eval_metrics)

        self.metric_logger.finish()
