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

import json
import os
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.hybrid_engines.fsdp.fsdp_model_manager import (
    initialize_adamw_state_at_step_zero,
)
from rlinf.models.embodiment.openpi.wm4vla_provenance import (
    _safetensors_dtype_inventory,
)
from rlinf.runners.sft_checkpoint_policy import (
    WM4VLASFTCheckpointPolicy,
    load_complete_checkpoint,
    resolve_resume_checkpoint,
)
from rlinf.runners.sft_runner import SFTRunner
from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker


def _config(tmp_path: Path):
    return OmegaConf.create(
        {
            "runner": {
                "optimizer_steps": 30_000,
                "save_interval": 500,
                "logger": {
                    "log_path": str(tmp_path),
                    "experiment_name": "paper-seed-0",
                },
                "checkpoint_policy": {
                    "schema_version": 1,
                    "contract": "wm4vla-pi05-sft-tiered-v1",
                    "experiment_status": "paper",
                    "paper_registry_eligible": True,
                    "keep_last_resume": 2,
                    "full_weights_steps": [30_000],
                    "paper_eval_step": 30_000,
                    "atomic_directory_commit": True,
                    "fsync_before_commit": True,
                },
            },
            "actor": {
                "seed": 0,
                "micro_batch_size": 8,
                "global_batch_size": 32,
                "model": {
                    "wm4vla_train": {
                        "experiment_status": "paper",
                        "expected_world_size": 4,
                        "manifest_index_sha256": "a" * 64,
                        "base_policy_checkpoint_sha256": "b" * 64,
                        "expected_generation": {
                            "delay_min": 5,
                            "delay_max": 8,
                            "history_frames": 8,
                            "wm_internal_image_size": 256,
                            "seed": 0,
                        },
                        "expected_provenance": {
                            "code_git_commit": "c" * 40,
                            "dataset_snapshot_sha256": "d" * 64,
                            "lightvae_checkpoint_sha256": "e" * 64,
                            "teacher_checkpoint_sha256": "f" * 64,
                            "dmd2_checkpoint_sha256": "1" * 64,
                        },
                        "precision_contract": {
                            "source": "pinned_pi05_base_native_parameter_dtypes",
                            "checkpoint_file": "model.safetensors",
                            "tensor_count": 812,
                            "dtype_inventory": {
                                "BF16": {"tensors": 690, "elements": 3_497_036_912},
                                "F32": {"tensors": 122, "elements": 119_720_608},
                            },
                            "model_precision": None,
                            "fsdp_mixed_precision": {
                                "param_dtype": None,
                                "reduce_dtype": None,
                                "buffer_dtype": None,
                            },
                            "amp_autocast_enabled": False,
                            "grad_scaler_enabled": False,
                            "cuda_matmul_tf32": False,
                            "cudnn_tf32": False,
                        },
                        "numerics_contract": {
                            "deterministic_algorithms": True,
                            "deterministic_algorithms_warn_only": False,
                            "cudnn_benchmark": False,
                            "cudnn_deterministic": True,
                            "cublas_workspace_config": ":4096:8",
                        },
                    }
                },
                "optim": {
                    "lr": 2.5e-5,
                    "value_lr": 1.55e-4,
                    "adam_beta1": 0.9,
                    "adam_beta2": 0.95,
                    "adam_eps": 1.0e-8,
                    "weight_decay": 1.0e-10,
                    "clip_grad": 1.0,
                    "lr_warmup_steps": 1000,
                    "total_training_steps": 30_000,
                    "lr_scheduler": "cosine",
                    "num_cycles": 0.5,
                    "min_lr": 2.5e-6,
                },
            },
        }
    )


def _probe_config(tmp_path: Path):
    cfg = _config(tmp_path)
    cfg.runner.optimizer_steps = 100
    cfg.runner.save_interval = 20
    cfg.runner.probe_stop_after_updates = 20
    cfg.runner.logger.experiment_name = "nonpaper-probe-seed-0"
    policy = cfg.runner.checkpoint_policy
    policy.contract = "wm4vla-pi05-sft-engineering-probe-v1"
    policy.experiment_status = "non_paper_engineering_probe"
    policy.paper_registry_eligible = False
    policy.keep_last_resume = 2
    policy.full_weights_steps = [100]
    policy.paper_eval_step = None
    cfg.actor.model.wm4vla_train.experiment_status = "non_paper_engineering_probe"
    cfg.actor.optim.total_training_steps = 100
    return cfg


def _sample_equivalent_config(tmp_path: Path):
    cfg = _config(tmp_path)
    cfg.runner.optimizer_steps = 15_000
    cfg.runner.save_interval = 250
    cfg.runner.logger.experiment_name = "sample-equivalent-8gpu-seed-0"
    policy = cfg.runner.checkpoint_policy
    policy.contract = "wm4vla-pi05-sft-sample-equivalent-8gpu-v1"
    policy.experiment_status = "sample_equivalent_8gpu"
    policy.paper_registry_eligible = False
    policy.full_weights_steps = [15_000]
    policy.paper_eval_step = None
    wm_cfg = cfg.actor.model.wm4vla_train
    wm_cfg.experiment_status = "sample_equivalent_8gpu"
    wm_cfg.training_code_git_commit = "2" * 40
    wm_cfg.expected_world_size = 8
    wm_cfg.sample_equivalence_contract = {
        "reference_world_size": 4,
        "reference_per_device_batch": 8,
        "reference_optimizer_steps": 30_000,
        "reference_sample_presentations": 960_000,
        "world_size": 8,
        "per_device_batch": 8,
        "optimizer_steps": 15_000,
        "sample_presentations": 960_000,
    }
    cfg.actor.global_batch_size = 64
    cfg.actor.optim.lr_warmup_steps = 500
    cfg.actor.optim.total_training_steps = 15_000
    return cfg


class _CompletedHandle:
    def __init__(self, value=None):
        self.value = value

    def wait(self):
        return self.value

    def consume_duration(self):
        return 0.0


class _FakeActor:
    def __init__(self, world_size: int = 4):
        self.training_calls = 0
        self.loaded_checkpoint = None
        self.world_size = world_size

    def init_worker(self):
        return _CompletedHandle()

    def load_checkpoint(self, path: str):
        self.loaded_checkpoint = Path(path)
        return _CompletedHandle()

    def run_training(self):
        self.training_calls += 1
        return _CompletedHandle([{"loss": 1.0}])

    def set_global_step(self, step: int):
        self.worker_global_step = step

    def save_checkpoint(self, save_path: str, step: int, full_weights: bool):
        actor = Path(save_path)
        dcp = actor / "dcp_checkpoint"
        dcp.mkdir(parents=True)
        (dcp / ".metadata").write_bytes(f"metadata-{step}".encode())
        for rank in range(self.world_size):
            (dcp / f"__{rank}_0.distcp").write_bytes(
                f"resume-shard-{rank}-{step}".encode()
            )
            (actor / f"data_rng_state.rank_{rank:05d}.pt").write_bytes(
                f"rng-{rank}-{step}".encode()
            )
        if full_weights:
            weights = actor / "model_state_dict/full_weights.pt"
            weights.parent.mkdir()
            weights.write_bytes(f"full-weights-{step}".encode())
        return _CompletedHandle()


def _runner(tmp_path: Path) -> SFTRunner:
    runner = SFTRunner.__new__(SFTRunner)
    runner.cfg = _config(tmp_path)
    runner.actor = _FakeActor()
    runner.checkpoint_policy = WM4VLASFTCheckpointPolicy.from_config(runner.cfg)
    runner._resume_lineage = None
    return runner


def _sample_equivalent_runner(tmp_path: Path) -> SFTRunner:
    runner = SFTRunner.__new__(SFTRunner)
    runner.cfg = _sample_equivalent_config(tmp_path)
    runner.actor = _FakeActor(world_size=8)
    runner.checkpoint_policy = WM4VLASFTCheckpointPolicy.from_config(runner.cfg)
    runner._resume_lineage = None
    return runner


class _FakeTimerContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_value, traceback):
        return False


class _FakeTimer:
    def __call__(self, _name):
        return _FakeTimerContext()

    def consume_durations(self):
        return {"step": 0.0}


class _FakeMetricLogger:
    def __init__(self):
        self.finished = False

    def log(self, *_args):
        return None

    def finish(self):
        self.finished = True


def _probe_runner(tmp_path: Path, *, resume: bool) -> SFTRunner:
    runner = SFTRunner.__new__(SFTRunner)
    runner.cfg = _probe_config(tmp_path)
    runner.cfg.runner.val_check_interval = -1
    runner.actor = _FakeActor()
    runner.global_step = 0
    runner.max_steps = 100
    runner.num_steps_per_epoch = 1
    runner.checkpoint_policy = WM4VLASFTCheckpointPolicy.from_config(runner.cfg)
    runner._resume_lineage = None
    runner.timer = _FakeTimer()
    runner.metric_logger = _FakeMetricLogger()
    runner.early_stop = None
    runner.run_timer = None
    if resume:
        checkpoint_root = tmp_path / "nonpaper-probe-seed-0" / "checkpoints"
        runner.cfg.runner.resume_dir = str(checkpoint_root / "latest_resume.json")
        runner.init_workers()
    return runner


def test_tiered_policy_is_exact_and_fail_closed(tmp_path):
    cfg = _config(tmp_path)
    policy = WM4VLASFTCheckpointPolicy.from_config(cfg, required=True)

    assert policy.keep_last_resume == 2
    assert not policy.saves_full_weights(500)
    assert policy.saves_full_weights(30_000)

    cfg.runner.checkpoint_policy.keep_last_resume = 3
    with pytest.raises(ValueError, match="differs from the paper contract"):
        WM4VLASFTCheckpointPolicy.from_config(cfg, required=True)


def test_paper_policy_rejects_probe_values(tmp_path):
    cfg = _config(tmp_path)
    cfg.runner.optimizer_steps = 100
    cfg.runner.save_interval = 20
    cfg.runner.checkpoint_policy.full_weights_steps = [100]
    cfg.runner.checkpoint_policy.paper_eval_step = 100

    with pytest.raises(ValueError, match="differs from the paper contract"):
        WM4VLASFTCheckpointPolicy.from_config(cfg, required=True)


def test_probe_policy_is_fixed_nonpaper_contract(tmp_path):
    cfg = _probe_config(tmp_path)
    policy = WM4VLASFTCheckpointPolicy.from_config(cfg, required=True)

    assert policy.optimizer_steps == 100
    assert policy.reaches_execution_stop(20)
    assert not policy.is_paper_eval(100)
    assert not policy.paper_registry_eligible

    cfg.runner.checkpoint_policy.paper_registry_eligible = True
    with pytest.raises(ValueError, match="paper_registry_eligible=false"):
        WM4VLASFTCheckpointPolicy.from_config(cfg, required=True)


def test_sample_equivalent_policy_preserves_the_960k_sample_budget(tmp_path):
    cfg = _sample_equivalent_config(tmp_path)
    policy = WM4VLASFTCheckpointPolicy.from_config(cfg, required=True)

    assert policy.optimizer_steps * cfg.actor.global_batch_size == 960_000
    assert policy.save_interval * cfg.actor.global_batch_size == 16_000
    assert cfg.actor.optim.lr_warmup_steps * cfg.actor.global_batch_size == 32_000
    assert policy.saves_full_weights(15_000)
    assert not policy.is_paper_eval(15_000)
    assert not policy.paper_registry_eligible

    cfg.runner.optimizer_steps = 15_001
    with pytest.raises(ValueError, match="sample-equivalent checkpoint policy"):
        WM4VLASFTCheckpointPolicy.from_config(cfg, required=True)


def test_sample_equivalent_final_publishes_nonpaper_eval_pointer(tmp_path):
    runner = _sample_equivalent_runner(tmp_path)
    for step in (250, 500, 15_000):
        runner.global_step = step
        runner._save_tiered_checkpoint(is_best=False)

    checkpoints = (
        tmp_path / "sample-equivalent-8gpu-seed-0" / "checkpoints"
    )
    retained = sorted(path.name for path in checkpoints.glob("global_step_*"))
    assert retained == ["global_step_15000", "global_step_500"]
    final = load_complete_checkpoint(
        checkpoints / "latest_resume.json", cfg=runner.cfg
    )
    assert final.manifest["world_size"] == 8
    assert final.manifest["global_batch"] == 64
    assert final.manifest["checkpoint_kind"] == (
        "resume+sample_equivalent_eval"
    )
    assert final.manifest["paper_registry_eligible"] is False
    assert final.manifest["paper_eval_checkpoint"] is False
    evaluation = json.loads(
        (checkpoints / "evaluation.json").read_text(encoding="utf-8")
    )
    assert evaluation["kind"] == "sample_equivalent_eval"
    assert evaluation["checkpoint"] == "global_step_15000"
    assert not (checkpoints / "paper_eval.json").exists()


def test_probe_stops_after_complete_20_then_resumes_same_target_to_100(tmp_path):
    first = _probe_runner(tmp_path, resume=False)
    first.run()

    checkpoint_root = tmp_path / "nonpaper-probe-seed-0/checkpoints"
    step_20 = load_complete_checkpoint(
        checkpoint_root / "latest_resume.json", cfg=first.cfg
    )
    assert first.global_step == 20
    assert first.actor.training_calls == 20
    assert step_20.manifest["optimizer_updates_target"] == 100
    assert step_20.manifest["experiment_status"] == ("non_paper_engineering_probe")
    assert step_20.manifest["paper_registry_eligible"] is False
    assert (
        json.loads(
            (checkpoint_root / "engineering_probe_status.json").read_text(
                encoding="utf-8"
            )
        )["execution_state"]
        == "paused_after_complete_checkpoint"
    )
    assert not (checkpoint_root / "paper_eval.json").exists()

    resumed = _probe_runner(tmp_path, resume=True)
    assert resumed.global_step == 20
    assert resumed.actor.loaded_checkpoint == step_20.path / "actor"
    resumed.run()

    final = load_complete_checkpoint(
        checkpoint_root / "latest_resume.json", cfg=resumed.cfg
    )
    assert resumed.global_step == 100
    assert resumed.actor.training_calls == 80
    assert final.manifest["optimizer_updates_target"] == 100
    assert final.manifest["checkpoint_kind"] == (
        "resume+non_paper_engineering_probe_final"
    )
    assert final.manifest["has_full_weights"] is True
    assert final.manifest["paper_eval_checkpoint"] is False
    probe_final = json.loads(
        (checkpoint_root / "engineering_probe_final.json").read_text(encoding="utf-8")
    )
    assert probe_final["kind"] == "non_paper_engineering_probe_final"
    assert probe_final["paper_registry_eligible"] is False
    assert probe_final["execution_state"] == "complete"
    assert not (checkpoint_root / "paper_eval.json").exists()


def test_probe_resume_rejects_scientific_configuration_drift(tmp_path):
    runner = _probe_runner(tmp_path, resume=False)
    runner.global_step = 20
    runner._save_tiered_checkpoint(is_best=False)
    pointer = tmp_path / "nonpaper-probe-seed-0/checkpoints/latest_resume.json"

    runner.cfg.actor.optim.lr = 3.0e-5
    with pytest.raises(
        ValueError,
        match="scientific mismatch for optimizer_scheduler_contract",
    ):
        load_complete_checkpoint(pointer, cfg=runner.cfg)


def test_runner_keeps_two_resume_states_and_only_final_full_weights(tmp_path):
    runner = _runner(tmp_path)
    for step in (500, 1_000, 1_500, 30_000):
        runner.global_step = step
        runner._save_tiered_checkpoint(is_best=False)

    checkpoints = tmp_path / "paper-seed-0/checkpoints"
    retained = sorted(path.name for path in checkpoints.glob("global_step_*"))
    assert retained == ["global_step_1500", "global_step_30000"]
    assert not (
        checkpoints / "global_step_1500/actor/model_state_dict/full_weights.pt"
    ).exists()
    assert (
        checkpoints / "global_step_30000/actor/model_state_dict/full_weights.pt"
    ).is_file()
    assert resolve_resume_checkpoint(checkpoints / "latest_resume.json").name == (
        "global_step_30000"
    )
    paper_pointer = json.loads(
        (checkpoints / "paper_eval.json").read_text(encoding="utf-8")
    )
    assert paper_pointer["checkpoint"] == "global_step_30000"
    assert paper_pointer["full_weights"]["integrity"] == "sha256"
    storage = json.loads(
        (checkpoints / "checkpoint_storage.json").read_text(encoding="utf-8")
    )
    assert len(storage["retained"]) == 2


def test_checkpoint_inventory_detects_same_size_rng_substitution(tmp_path):
    runner = _runner(tmp_path)
    runner.global_step = 500
    runner._save_tiered_checkpoint(is_best=False)
    checkpoint = tmp_path / "paper-seed-0/checkpoints/global_step_500"
    rng = checkpoint / "actor/data_rng_state.rank_00000.pt"
    rng.write_bytes(b"x" * rng.stat().st_size)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_complete_checkpoint(checkpoint)


def test_checkpoint_inventory_detects_same_size_dcp_shard_substitution(tmp_path):
    runner = _runner(tmp_path)
    runner.global_step = 500
    runner._save_tiered_checkpoint(is_best=False)
    checkpoint = tmp_path / "paper-seed-0/checkpoints/global_step_500"
    shard = checkpoint / "actor/dcp_checkpoint/__0_0.distcp"
    shard.write_bytes(b"x" * shard.stat().st_size)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_complete_checkpoint(checkpoint)


def test_checkpoint_save_never_overwrites_a_completed_step(tmp_path):
    runner = _runner(tmp_path)
    runner.global_step = 500
    runner._save_tiered_checkpoint(is_best=False)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        runner._save_tiered_checkpoint(is_best=False)


def test_resume_rejects_changed_training_seed(tmp_path):
    runner = _runner(tmp_path)
    runner.global_step = 500
    runner._save_tiered_checkpoint(is_best=False)
    checkpoint = tmp_path / "paper-seed-0/checkpoints/global_step_500"

    load_complete_checkpoint(checkpoint, cfg=runner.cfg)
    runner.cfg.actor.seed = 1
    with pytest.raises(ValueError, match="scientific mismatch for actor_seed"):
        load_complete_checkpoint(checkpoint, cfg=runner.cfg)


def test_resume_pointer_is_bound_to_manifest_identity(tmp_path):
    runner = _runner(tmp_path)
    runner.global_step = 500
    runner._save_tiered_checkpoint(is_best=False)
    pointer_path = tmp_path / "paper-seed-0/checkpoints/latest_resume.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    pointer["checkpoint_manifest_sha256"] = "0" * 64
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")

    with pytest.raises(ValueError, match="manifest identity is stale"):
        load_complete_checkpoint(pointer_path)


def test_safetensors_header_inventory_is_shape_based(tmp_path):
    header = {
        "bf16": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
        "fp32": {"dtype": "F32", "shape": [4], "data_offsets": [12, 28]},
        "__metadata__": {"format": "pt"},
    }
    header_bytes = json.dumps(header).encode("utf-8")
    path = tmp_path / "model.safetensors"
    path.write_bytes(len(header_bytes).to_bytes(8, "little") + header_bytes)

    count, inventory = _safetensors_dtype_inventory(path)

    assert count == 2
    assert inventory == {
        "BF16": {"tensors": 1, "elements": 6},
        "F32": {"tensors": 1, "elements": 4},
    }


class _DisabledScaler:
    def is_enabled(self):
        return False


def _precision_worker():
    worker = FSDPVlaSftWorker.__new__(FSDPVlaSftWorker)
    worker.model = torch.nn.ParameterList(
        [
            torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16)),
            torch.nn.Parameter(torch.ones(3, dtype=torch.float32)),
        ]
    )
    worker.optimizer = torch.optim.AdamW(worker.model.parameters(), lr=0.0)
    initialize_adamw_state_at_step_zero(worker.optimizer)
    worker.grad_scaler = _DisabledScaler()
    worker._rank = 0
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return worker


def test_adamw_state_initialization_does_not_consume_bias_correction_step():
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    reference_parameter = torch.nn.Parameter(parameter.detach().clone())
    optimizer = torch.optim.AdamW(
        [parameter], lr=1.0e-3, betas=(0.9, 0.95), weight_decay=1.0e-10
    )
    reference_optimizer = torch.optim.AdamW(
        [reference_parameter],
        lr=1.0e-3,
        betas=(0.9, 0.95),
        weight_decay=1.0e-10,
    )

    initialize_adamw_state_at_step_zero(optimizer)

    state = optimizer.state[parameter]
    assert state["step"].item() == 0
    assert torch.count_nonzero(state["exp_avg"]).item() == 0
    assert torch.count_nonzero(state["exp_avg_sq"]).item() == 0
    assert parameter.grad is None

    gradient = torch.tensor([0.25, -0.75])
    parameter.grad = gradient.clone()
    reference_parameter.grad = gradient.clone()
    optimizer.step()
    reference_optimizer.step()

    assert optimizer.state[parameter]["step"].item() == 1
    assert reference_optimizer.state[reference_parameter]["step"].item() == 1
    assert torch.equal(parameter, reference_parameter)
    for expected_step in range(2, 6):
        parameter.grad = gradient.clone()
        reference_parameter.grad = gradient.clone()
        optimizer.step()
        reference_optimizer.step()
        assert optimizer.state[parameter]["step"].item() == expected_step
        assert torch.equal(parameter, reference_parameter)


def test_native_dtype_adamw_moments_are_accepted():
    worker = _precision_worker()

    worker._validate_runtime_precision_contract()

    assert set(worker._optimizer_dtype_inventory()) == {"bfloat16", "float32"}


def test_promoted_adamw_moment_fails_closed():
    worker = _precision_worker()
    parameter = next(iter(worker.optimizer.state))
    worker.optimizer.state[parameter]["exp_avg"] = worker.optimizer.state[parameter][
        "exp_avg"
    ].float()

    with pytest.raises(RuntimeError, match="native parameter dtype"):
        worker._validate_runtime_precision_contract()
