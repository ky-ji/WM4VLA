"""Runtime tests for exact rank-local DCP resume state (requires PyTorch)."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

COSMOS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(COSMOS_ROOT))

try:
    import numpy as np
    import torch

    from cosmos_predict2._src.imaginaire.utils import rank_local_resume
except ImportError:
    np = None
    torch = None
    rank_local_resume = None

try:
    from wm4vla.callbacks import checkpoint_retention
except Exception:
    checkpoint_retention = None

try:
    from cosmos_predict2._src.predict2.checkpointer import dcp as predict2_dcp
except Exception:
    predict2_dcp = None

try:
    from cosmos_predict2._src.interactive.checkpointer import dcp as interactive_dcp
except Exception:
    interactive_dcp = None

@unittest.skipIf(torch is None, "PyTorch runtime is required")
class RankLocalResumeTest(unittest.TestCase):
    @staticmethod
    def _cursor(step: int) -> dict[str, object]:
        epoch, offset = divmod(step, 7)
        return {
            "resume_policy": "phase_local_sampler_reset",
            "phase_id": "teacher_engineering_probe_v1_delay_5_8_start_0",
            "phase_start_step": 0,
            "optimizer_step": step,
            "grad_accum_steps": 1,
            "batches_per_epoch": 7,
            "sampler_epoch": epoch,
            "microbatch_offset": offset,
        }

    @staticmethod
    def _draws() -> dict[str, object]:
        result = {
            "python": [random.random() for _ in range(5)],
            "numpy": np.random.random(5).tolist(),
            "torch_cpu": torch.rand(5).tolist(),
        }
        if torch.cuda.is_available():
            result["torch_cuda"] = torch.rand(5, device="cuda").cpu().tolist()
        return result

    def test_uninterrupted_matches_new_process_after_cursor_skip_then_rng_restore(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            random.seed(101)
            np.random.seed(202)
            torch.manual_seed(303)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(404)
            # Simulate the draws consumed through optimizer step 20.
            self._draws()
            state = rank_local_resume.capture_rank_local_state(
                iteration=20,
                data_cursor=self._cursor(20),
                rank=0,
                world_size=1,
            )
            rank_local_resume.atomic_save_rank_local_state(root, state)
            rank_local_resume.write_rank_local_manifest(root, iteration=20, world_size=1)

            # Checkpointing is RNG-transparent in the DCP integration.
            rank_local_resume.restore_rank_local_rng(state)
            uninterrupted = self._draws()

            child = r'''
import json, random, sys
import numpy as np
import torch
from cosmos_predict2._src.imaginaire.utils.rank_local_resume import load_rank_local_state, restore_rank_local_rng

random.seed(9001); np.random.seed(9002); torch.manual_seed(9003)
if torch.cuda.is_available(): torch.cuda.manual_seed(9004)
state = load_rank_local_state(sys.argv[1], expected_iteration=20, rank=0, world_size=1)
# Iterator construction and discarded cursor batches may consume every RNG.
for _ in range(23):
    random.random(); np.random.random(); torch.rand(1)
    if torch.cuda.is_available(): torch.rand(1, device="cuda")
restore_rank_local_rng(state)
result = {
    "python": [random.random() for _ in range(5)],
    "numpy": np.random.random(5).tolist(),
    "torch_cpu": torch.rand(5).tolist(),
}
if torch.cuda.is_available(): result["torch_cuda"] = torch.rand(5, device="cuda").cpu().tolist()
print(json.dumps(result, sort_keys=True))
'''
            environment = os.environ.copy()
            environment["PYTHONPATH"] = os.pathsep.join(
                [str(COSMOS_ROOT), environment.get("PYTHONPATH", "")]
            )
            resumed = subprocess.run(
                [sys.executable, "-c", child, str(root)],
                env=environment,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertEqual(json.loads(resumed.stdout), uninterrupted)

    def test_four_rank_manifest_is_exact_and_tamper_evident(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            for rank in range(4):
                state = rank_local_resume.capture_rank_local_state(
                    iteration=20,
                    data_cursor=self._cursor(20),
                    rank=rank,
                    world_size=4,
                )
                rank_local_resume.atomic_save_rank_local_state(root, state)
            rank_local_resume.write_rank_local_manifest(root, iteration=20, world_size=4)
            manifest = rank_local_resume.validate_rank_local_manifest(
                root,
                expected_iteration=20,
                expected_world_size=4,
            )
            self.assertEqual(len(manifest["files"]), 4)
            with self.assertRaisesRegex(
                rank_local_resume.RankLocalResumeError,
                "overwrite",
            ):
                rank_local_resume.atomic_save_rank_local_state(root, state)

            rank_three = root / rank_local_resume.rank_state_filename(3)
            rank_three.write_bytes(rank_three.read_bytes() + b"tamper")
            with self.assertRaisesRegex(
                rank_local_resume.RankLocalResumeError,
                "hash/size mismatch",
            ):
                rank_local_resume.validate_rank_local_manifest(
                    root,
                    expected_iteration=20,
                    expected_world_size=4,
                )

    def test_rank_sidecar_binds_the_root_orchestrator_run_contract(self):
        contract = {
            "schema_version": 1,
            "contract": "wm4vla-cosmos-orchestrator-checkpoint-v1",
            "stage": "teacher_world_model",
            "run_id": "alignment-seed0",
            "run_seal_identity_sha256": "a" * 64,
            "protocol_sha256": "b" * 64,
            "hardware_profile_sha256": "c" * 64,
            "stage_config_sha256": "d" * 64,
            "git_commit": "e" * 40,
            "parent_artifacts": {"lightvae": "f" * 64},
        }
        with mock.patch.dict(
            os.environ,
            {
                rank_local_resume.ORCHESTRATOR_CONTRACT_ENV: json.dumps(
                    contract, sort_keys=True
                )
            },
        ):
            state = rank_local_resume.capture_rank_local_state(
                iteration=20,
                data_cursor=self._cursor(20),
                rank=0,
                world_size=1,
            )
        self.assertEqual(state["orchestrator_contract"], contract)
        self.assertEqual(
            rank_local_resume.validate_rank_local_state(
                state,
                expected_iteration=20,
                expected_rank=0,
                expected_world_size=1,
            )["orchestrator_contract"],
            contract,
        )
        extra_state = dict(state)
        extra_state["legacy_scheduler_position"] = 20
        with self.assertRaisesRegex(
            rank_local_resume.RankLocalResumeError,
            "state keys must be exactly",
        ):
            rank_local_resume.validate_rank_local_state(
                extra_state,
                expected_iteration=20,
                expected_rank=0,
                expected_world_size=1,
            )
        missing_state = dict(state)
        missing_state.pop("numpy_random_state")
        with self.assertRaisesRegex(
            rank_local_resume.RankLocalResumeError,
            "state keys must be exactly",
        ):
            rank_local_resume.validate_rank_local_state(
                missing_state,
                expected_iteration=20,
                expected_rank=0,
                expected_world_size=1,
            )
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            rank_local_resume.atomic_save_rank_local_state(root, state)
            rank_local_resume.write_rank_local_manifest(
                root, iteration=20, world_size=1
            )
            wrong_run = {**contract, "run_id": "different-run"}
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        rank_local_resume.ORCHESTRATOR_CONTRACT_ENV: json.dumps(
                            wrong_run, sort_keys=True
                        )
                    },
                ),
                self.assertRaisesRegex(
                    rank_local_resume.RankLocalResumeError,
                    "different orchestrator run/config/lineage",
                ),
            ):
                rank_local_resume.load_rank_local_state(
                    root,
                    expected_iteration=20,
                    rank=0,
                    world_size=1,
                )
        broken = dict(contract)
        broken["git_commit"] = "dirty"
        with (
            mock.patch.dict(
                os.environ,
                {
                    rank_local_resume.ORCHESTRATOR_CONTRACT_ENV: json.dumps(
                        broken, sort_keys=True
                    )
                },
            ),
            self.assertRaisesRegex(
                rank_local_resume.RankLocalResumeError, "git_commit"
            ),
        ):
            rank_local_resume.capture_rank_local_state(
                iteration=20,
                data_cursor=self._cursor(20),
                rank=0,
                world_size=1,
            )

    def test_trainers_restore_rng_only_after_data_cursor_positioning(self):
        trainers = [
            COSMOS_ROOT / "cosmos_predict2/_src/imaginaire/trainer.py",
            COSMOS_ROOT / "cosmos_predict2/_src/interactive/trainer/trainer_distillation.py",
        ]
        for trainer in trainers:
            source = trainer.read_text(encoding="utf-8")
            skip = source.index("skip_microbatches(dataloader_train_iter")
            restore = source.index(
                'getattr(self.checkpointer, "restore_rank_local_resume_state"',
                skip,
            )
            self.assertLess(skip, restore, trainer)

    def test_strict_dcp_planner_rejects_checkpoint_config_state_drift(self):
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
        from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner

        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint = Path(temporary_dir) / "state"
            dcp.save(
                {"model": {"weight": torch.ones(2)}},
                storage_writer=FileSystemWriter(str(checkpoint)),
            )
            drifted = {
                "model": {
                    "weight": torch.zeros(2),
                    "new_config_parameter": torch.zeros(1),
                }
            }
            with self.assertRaises(BaseException) as captured:
                dcp.load(
                    drifted,
                    storage_reader=FileSystemReader(str(checkpoint)),
                    planner=DefaultLoadPlanner(allow_partial_load=False),
                )
            self.assertIn("Missing key in checkpoint state_dict", str(captured.exception))

    @unittest.skipIf(predict2_dcp is None, "Predict2 DCP runtime is unavailable")
    def test_exact_resume_rejects_unexpected_checkpoint_keys_too(self):
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter

        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint = Path(temporary_dir) / "state"
            dcp.save(
                {"weight": torch.ones(2), "removed_config_parameter": torch.ones(1)},
                storage_writer=FileSystemWriter(str(checkpoint)),
            )
            modules = [predict2_dcp]
            if interactive_dcp is not None:
                modules.append(interactive_dcp)
            for module in modules:
                with (
                    self.subTest(module=module.__name__),
                    self.assertRaisesRegex(
                        RuntimeError, "unexpected_in_checkpoint"
                    ),
                ):
                    module._validate_exact_checkpoint_keys(
                        FileSystemReader(str(checkpoint)),
                        {"weight": torch.zeros(2)},
                        "model",
                    )

    @unittest.skipIf(checkpoint_retention is None, "Cosmos callback runtime is unavailable")
    def test_interrupted_nonlatest_save_is_audited_and_same_step_can_retry(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            job = Path(temporary_dir) / "job"
            checkpoints = job / "checkpoints"
            checkpoints.mkdir(parents=True)
            pointer = checkpoints / "latest_checkpoint.txt"
            pointer.write_text("iter_000000020\n", encoding="utf-8")
            target = checkpoints / "iter_000000100"
            (target / "model").mkdir(parents=True)
            (target / "model/.metadata").write_bytes(b"partial-model")
            (target / "optim").mkdir()
            (target / "trainer").mkdir()
            (target / "trainer/rank_local_state_rank_00000.pt").write_bytes(b"partial-rank")

            callback = checkpoint_retention.CheckpointRetentionCallback(
                stage="teacher",
                keep_last=1,
                preserve_steps=(),
                full_checkpoint_estimate_gib=44,
                ema_export_estimate_gib=5,
                storage_reserve_gib=20,
            )
            callback.config = SimpleNamespace(
                job=SimpleNamespace(path_local=str(job)),
                trainer=SimpleNamespace(max_iter=100),
            )
            with (
                mock.patch.object(checkpoint_retention.distributed, "barrier"),
                mock.patch.object(checkpoint_retention.distributed, "is_rank0", return_value=True),
                mock.patch.object(checkpoint_retention.distributed, "get_world_size", return_value=4),
            ):
                callback.on_save_checkpoint_start(None, iteration=100)
                # The retry sees a clean target and is permitted.
                callback.on_save_checkpoint_start(None, iteration=100)

            self.assertEqual(pointer.read_text(encoding="utf-8"), "iter_000000020\n")
            self.assertFalse(target.exists())
            self.assertEqual(list(checkpoints.glob(".orphan_quarantine_*")), [])
            report = json.loads(
                (job / "protocol/checkpoint_retention.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(report["orphan_recoveries"]), 1)
            self.assertEqual(report["orphan_recoveries"][0]["step"], 100)
            self.assertEqual(
                report["orphan_recoveries"][0]["status"],
                "removed_after_audit",
            )

    @unittest.skipIf(checkpoint_retention is None, "Cosmos callback runtime is unavailable")
    def test_latest_or_complete_target_is_never_auto_quarantined(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            job = Path(temporary_dir) / "job"
            checkpoints = job / "checkpoints"
            target = checkpoints / "iter_000000100"
            for key in ("model", "optim", "scheduler", "trainer"):
                (target / key).mkdir(parents=True, exist_ok=True)
                (target / key / ".metadata").write_bytes(b"looks-complete")
            callback = checkpoint_retention.CheckpointRetentionCallback(
                stage="teacher",
                keep_last=1,
                preserve_steps=(),
                full_checkpoint_estimate_gib=44,
                ema_export_estimate_gib=5,
                storage_reserve_gib=20,
            )
            callback.config = SimpleNamespace(
                job=SimpleNamespace(path_local=str(job)),
                trainer=SimpleNamespace(max_iter=100),
            )
            with (
                mock.patch.object(checkpoint_retention.distributed, "barrier"),
                mock.patch.object(checkpoint_retention.distributed, "is_rank0", return_value=True),
                mock.patch.object(checkpoint_retention.distributed, "get_world_size", return_value=4),
            ):
                with self.assertRaisesRegex(RuntimeError, "looks complete"):
                    callback.on_save_checkpoint_start(None, iteration=100)
                (checkpoints / "latest_checkpoint.txt").write_text(
                    "iter_000000100\n", encoding="utf-8"
                )
                with self.assertRaisesRegex(RuntimeError, "published as latest"):
                    callback.on_save_checkpoint_start(None, iteration=100)
            self.assertTrue(target.exists())


if __name__ == "__main__":
    unittest.main()
