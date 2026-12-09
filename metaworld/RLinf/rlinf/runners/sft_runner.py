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

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

from omegaconf.dictconfig import DictConfig
from tqdm import tqdm

from rlinf.runners.sft_checkpoint_policy import (
    PROBE_EXPERIMENT_STATUS,
    WM4VLASFTCheckpointPolicy,
    build_checkpoint_manifest,
    commit_staged_checkpoint,
    lineage_record,
    load_complete_checkpoint,
    retain_managed_checkpoints,
    update_checkpoint_pointers,
    write_checkpoint_manifest,
    write_storage_report,
)
from rlinf.scheduler import WorkerGroupFuncResult as Handle
from rlinf.utils.distributed import ScopedTimer
from rlinf.utils.metric_logger import MetricLogger
from rlinf.utils.runner_utils import EarlyStopController, check_progress

if TYPE_CHECKING:
    from rlinf.workers.reward.reward_worker import FSDPRewardWorker
    from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker

logger = logging.getLogger(__name__)


class SFTRunner:
    def __init__(
        self,
        cfg: DictConfig,
        actor: Union["FSDPSftWorker", "FSDPRewardWorker"],
        run_timer: Optional[ScopedTimer] = None,
    ) -> None:
        self.cfg = cfg
        self.actor = actor

        # this timer checks if we should stop training
        self.run_timer = run_timer

        self.consumed_samples = 0
        # the step here is GRPO step
        self.global_step = 0
        early_stop_cfg = cfg.runner.get("early_stop", None)
        self.early_stop = (
            EarlyStopController(early_stop_cfg) if early_stop_cfg is not None else None
        )

        # compute `max_steps`
        self.set_max_steps()
        self.checkpoint_policy = WM4VLASFTCheckpointPolicy.from_config(cfg)
        self._resume_lineage = None

        self.timer = ScopedTimer(reduction="max", sync_cuda=False)

        self.metric_logger = MetricLogger(cfg)

    def init_workers(self) -> None:
        # create worker in order to decrease the maximum memory usage
        self.actor.init_worker().wait()

        resume_dir = self.cfg.runner.get("resume_dir", None)
        if resume_dir is None:
            return

        if self.checkpoint_policy is not None:
            checkpoint = load_complete_checkpoint(resume_dir, cfg=self.cfg)
            resume_dir = str(checkpoint.path)
            self.global_step = int(checkpoint.manifest["optimizer_updates_completed"])
            self._resume_lineage = lineage_record(checkpoint)
        else:
            self.global_step = int(str(resume_dir).split("global_step_")[-1])

        actor_checkpoint_path = os.path.join(str(resume_dir), "actor")
        assert os.path.exists(actor_checkpoint_path), (
            f"resume_dir {actor_checkpoint_path} does not exist."
        )
        self.actor.load_checkpoint(actor_checkpoint_path).wait()

    def run(self) -> None:
        start_step = self.global_step
        global_pbar = tqdm(
            initial=start_step,
            total=self.max_steps,
            desc="Global Step",
            ncols=800,
        )
        for _step in range(start_step, self.max_steps):
            execution_stop_reached = False
            if hasattr(self.actor, "set_global_step"):
                # set global step
                self.actor.set_global_step(self.global_step)

            with self.timer("step"):
                actor_handle: Handle = self.actor.run_training()
                actor_metrics = actor_handle.wait()

                self.global_step += 1

                eval_model, save_model, _ = check_progress(
                    self.global_step,
                    self.max_steps,
                    self.cfg.runner.val_check_interval,
                    self.cfg.runner.save_interval,
                    1.0,
                    run_time_exceeded=False,
                )

                if save_model:
                    self._save_checkpoint()
                    policy = self.checkpoint_policy
                    execution_stop_reached = (
                        policy is not None
                        and policy.reaches_execution_stop(self.global_step)
                    )

                should_stop = False
                if eval_model:
                    eval_handle: Handle = self.actor.run_eval()
                    eval_metrics = eval_handle.wait()

                    if self.early_stop is not None:
                        should_stop, best_val_acc_improved = self.early_stop.update(
                            eval_metrics[0]
                        )
                        if best_val_acc_improved:
                            self._save_checkpoint(is_best=True)

            time_metrics = self.timer.consume_durations()
            time_metrics["training"] = actor_handle.consume_duration()
            if eval_model:
                time_metrics["evaluate"] = eval_handle.consume_duration()
            time_metrics = {f"time/{k}": v for k, v in time_metrics.items()}
            training_metrics = {f"train/{k}": v for k, v in actor_metrics[0].items()}
            self.metric_logger.log(time_metrics, _step)
            self.metric_logger.log(training_metrics, _step)

            logging_metrics = time_metrics
            logging_metrics.update(training_metrics)

            if eval_model:
                evaluate_metrics = {f"eval/{k}": v for k, v in eval_metrics[0].items()}
                logging_metrics.update(evaluate_metrics)
                self.metric_logger.log(evaluate_metrics, _step)

            global_pbar.set_postfix(logging_metrics, refresh=False)
            global_pbar.update(1)
            if execution_stop_reached:
                logger.warning(
                    "WM4VLA non-paper engineering probe exited normally after "
                    "the complete step-%s checkpoint. The optimizer/scheduler "
                    "trajectory target remains %s; resume from latest_resume.json.",
                    self.global_step,
                    self.max_steps,
                )
                break
            if should_stop:
                break

        if self.early_stop is not None and self.early_stop.best_val_acc > 0:
            logger.info(
                f"Early stopping triggered! Best val_acc: {self.early_stop.best_val_acc:.4f}"
            )
        self.metric_logger.finish()

    def run_eval(self) -> None:
        with self.timer("evaluate"):
            eval_handle: Handle = self.actor.run_eval()
            eval_metrics = eval_handle.wait()

        time_metrics = self.timer.consume_durations()
        time_metrics["evaluate"] = eval_handle.consume_duration()
        time_metrics = {f"time/{k}": v for k, v in time_metrics.items()}

        raw_eval = (
            eval_metrics[0]
            if isinstance(eval_metrics, (list, tuple)) and len(eval_metrics) > 0
            else {}
        )
        evaluate_metrics = {f"eval/{k}": v for k, v in raw_eval.items()}

        logging_metrics = {}
        logging_metrics.update(time_metrics)
        logging_metrics.update(evaluate_metrics)

        logger.info(f"Eval metrics: {evaluate_metrics}")
        self.metric_logger.finish()

    def _save_checkpoint(self, is_best: bool = False) -> None:
        if self.checkpoint_policy is not None:
            self._save_tiered_checkpoint(is_best=is_best)
            return

        checkpoint_root = os.path.join(
            self.cfg.runner.logger.log_path,
            self.cfg.runner.logger.experiment_name,
        )
        if is_best:
            base_output_dir = os.path.join(checkpoint_root, "checkpoints/best_model")
        else:
            base_output_dir = os.path.join(
                checkpoint_root,
                f"checkpoints/global_step_{self.global_step}",
            )
        actor_save_path = os.path.join(base_output_dir, "actor")
        os.makedirs(actor_save_path, exist_ok=True)
        self.actor.save_checkpoint(actor_save_path, self.global_step).wait()
        if is_best and self.early_stop is not None:
            logger.info(
                f"Saved best model (val_acc={self.early_stop.best_val_acc:.4f}) to {base_output_dir}"
            )

    def _save_tiered_checkpoint(self, *, is_best: bool) -> None:
        """Atomically save resume state and only predeclared eval weights."""

        if is_best:
            raise ValueError(
                "Canonical WM4VLA checkpoint selection is the predeclared final "
                "optimizer update; best-model checkpoints are forbidden."
            )
        policy = self.checkpoint_policy
        if policy is None:  # pragma: no cover - guarded by the caller
            raise RuntimeError("Tiered checkpoint policy was not initialized.")

        checkpoint_root = Path(
            self.cfg.runner.logger.log_path,
            self.cfg.runner.logger.experiment_name,
            "checkpoints",
        )
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        if policy.experiment_status == PROBE_EXPERIMENT_STATUS:
            paper_pointer = checkpoint_root / "paper_eval.json"
            if paper_pointer.exists() or paper_pointer.is_symlink():
                raise FileExistsError(
                    "Engineering-probe checkpoint root contains paper_eval.json; "
                    "paper and non-paper artifacts may not share a run directory."
                )
        final_path = checkpoint_root / f"global_step_{self.global_step}"
        stale_staging = sorted(
            checkpoint_root.glob(f".global_step_{self.global_step}.incomplete-*")
        )
        if stale_staging:
            raise FileExistsError(
                "A staged checkpoint from a prior failed save still exists; "
                f"inspect it before retrying: {stale_staging}."
            )
        if final_path.exists() or final_path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite checkpoint: {final_path}")
        staging_path = checkpoint_root / (
            f".global_step_{self.global_step}.incomplete-{os.getpid()}"
        )
        actor_save_path = staging_path / "actor"
        actor_save_path.mkdir(parents=True, exist_ok=False)

        full_weights = policy.saves_full_weights(self.global_step)
        paper_eval = policy.is_paper_eval(self.global_step)
        self.actor.save_checkpoint(
            str(actor_save_path), self.global_step, full_weights
        ).wait()
        manifest = build_checkpoint_manifest(
            staging_path,
            self.cfg,
            step=self.global_step,
            full_weights=full_weights,
            paper_eval=paper_eval,
            resume_lineage=self._resume_lineage,
        )
        write_checkpoint_manifest(staging_path / "checkpoint_manifest.json", manifest)
        checkpoint = commit_staged_checkpoint(staging_path, final_path)
        update_checkpoint_pointers(checkpoint_root, checkpoint)
        retained = retain_managed_checkpoints(
            checkpoint_root, policy, prevalidated=checkpoint
        )
        write_storage_report(checkpoint_root, prevalidated=checkpoint)
        logger.info(
            "Saved canonical WM4VLA checkpoint step=%s kind=%s retained=%s",
            self.global_step,
            manifest["checkpoint_kind"],
            [path.name for path in retained],
        )

    def set_max_steps(self) -> None:
        self.num_steps_per_epoch = 1
        optimizer_steps = self.cfg.runner.get("optimizer_steps", None)
        if optimizer_steps is not None:
            # SFT performs exactly one optimizer update per runner iteration.
            # Prefer this explicit, paper-facing contract over the legacy
            # ``max_epochs`` name, which never represented dataset epochs here.
            if isinstance(optimizer_steps, bool) or int(optimizer_steps) != float(
                optimizer_steps
            ):
                raise ValueError(
                    "runner.optimizer_steps must be a positive integer, got "
                    f"{optimizer_steps!r}"
                )
            self.max_steps = int(optimizer_steps)
            if self.max_steps <= 0:
                raise ValueError(
                    "runner.optimizer_steps must be a positive integer, got "
                    f"{optimizer_steps!r}"
                )

            legacy_max_steps = self.cfg.runner.get("max_steps", -1)
            if legacy_max_steps not in (-1, self.max_steps):
                raise ValueError(
                    "runner.max_steps conflicts with runner.optimizer_steps: "
                    f"{legacy_max_steps!r} != {self.max_steps}"
                )
            return

        self.max_steps = self.num_steps_per_epoch * self.cfg.runner.max_epochs

        if (max_steps := self.cfg.runner.get("max_steps", -1)) >= 0:
            self.max_steps = min(self.max_steps, max_steps)

    @property
    def epoch(self) -> int:
        return self.global_step // self.num_steps_per_epoch
