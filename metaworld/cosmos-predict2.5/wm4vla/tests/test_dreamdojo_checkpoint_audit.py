from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed.checkpoint as dcp

from cosmos_predict2._src.imaginaire.utils import rank_local_resume
from wm4vla.scripts import verify_dreamdojo_training_checkpoint as audit_module
from wm4vla.scripts.verify_dreamdojo_training_checkpoint import (
    DreamDojoCheckpointAuditError,
    audit_checkpoint,
)


_TEST_CONDITIONING_SHAPES = {
    "action_position_embedding": (1,),
    "action_slot_embedder.fc1.weight": (1, 1),
    "action_context_proj.fc2.weight": (1, 1),
    "delay_embedder_B_D.fc2.weight": (1, 1),
    "delay_embedder_B_3D.fc2.weight": (1, 1),
}
_TEST_INIT_CHECKPOINT = "/sealed/checkpoints/iter_000002000"
_TEST_INIT_METADATA_SHA256 = "a" * 64


@pytest.fixture(autouse=True)
def _use_small_conditioning_contract(monkeypatch) -> None:
    monkeypatch.setattr(
        audit_module,
        "_EXPECTED_CONDITIONING_SHAPES",
        _TEST_CONDITIONING_SHAPES,
    )


def _save_dcp(path: Path, state: dict) -> None:
    dcp.save(state, checkpoint_id=str(path))


def _build_checkpoint(
    tmp_path: Path,
    *,
    step: int = 20,
    video_counter: int = 2560,
    total_steps: int = 10_000,
    run_mode: str = "full",
    conditioning_shapes: dict[str, tuple[int, ...]] | None = None,
    world_size: int = 2,
    topology_profile: str | None = None,
    master_addr: str | None = None,
) -> Path:
    run_root = tmp_path / "run"
    job = run_root / "project" / "group" / "job"
    checkpoints = job / "checkpoints"
    iteration = checkpoints / f"iter_{step:09d}"
    resolved_conditioning_shapes = (
        _TEST_CONDITIONING_SHAPES
        if conditioning_shapes is None
        else conditioning_shapes
    )
    regular_conditioning = {
        key: torch.ones(shape, dtype=torch.bfloat16)
        for key, shape in resolved_conditioning_shapes.items()
    }
    ema_conditioning = {
        key: torch.ones(shape, dtype=torch.float32)
        for key, shape in resolved_conditioning_shapes.items()
    }
    _save_dcp(
        iteration / "model",
        {
            "net": {
                "weight": torch.ones(2, dtype=torch.bfloat16),
                "accum_video_sample_counter": torch.tensor(video_counter, dtype=torch.int64),
                "accum_image_sample_counter": torch.tensor(0, dtype=torch.int64),
                "accum_iteration": torch.tensor(0, dtype=torch.int64),
                **regular_conditioning,
            },
            "net_ema": {
                "weight": torch.ones(2, dtype=torch.float32),
                "accum_video_sample_counter": torch.tensor(0, dtype=torch.int64),
                "accum_image_sample_counter": torch.tensor(0, dtype=torch.int64),
                "accum_iteration": torch.tensor(0, dtype=torch.int64),
                **ema_conditioning,
            },
        },
    )
    _save_dcp(
        iteration / "optim",
        {"state": {"0": torch.ones(1)}, "param_groups": [{"lr": 1.0}]},
    )
    _save_dcp(
        iteration / "scheduler",
        {
            "last_epoch": step,
            "_step_count": step + 1,
            "_get_lr_called_within_step": False,
            "_last_lr": [np.float64(1.0)],
            "base_lrs": [1.0],
        },
    )
    _save_dcp(iteration / "trainer", {"iteration": step})
    for role in ("model", "optim", "scheduler", "trainer"):
        (iteration / role / "__99_0.distcp").write_bytes(b"")

    trainer = iteration / "trainer"
    cursor = {
        "resume_policy": "phase_local_sampler_reset",
        "phase_id": "dreamdojo_2b_metaworld_delay_1_6_crossattn_start_0",
        "phase_start_step": 0,
        "optimizer_step": step,
        "grad_accum_steps": 1,
        "batches_per_epoch": 1294,
        "sampler_epoch": 0,
        "microbatch_offset": step,
    }
    for rank in range(world_size):
        state = rank_local_resume.capture_rank_local_state(
            iteration=step,
            data_cursor=cursor,
            rank=rank,
            world_size=world_size,
        )
        state["torch_cuda_rng_state"] = torch.arange(16, dtype=torch.uint8)
        state["cuda_device_index"] = rank
        rank_local_resume.atomic_save_rank_local_state(trainer, state)
    rank_local_resume.write_rank_local_manifest(
        trainer,
        iteration=step,
        world_size=world_size,
    )
    (checkpoints / "latest_checkpoint.txt").write_text(
        f"iter_{step:09d}\n", encoding="utf-8"
    )
    protocol = run_root / "protocol"
    protocol.mkdir(parents=True)
    contract = {
        "schema_version": 2,
        "run_mode": run_mode,
        "world_size": world_size,
        "global_batch_size": 128,
        "rank_local_batch_sizes": [
            128 // world_size + int(rank < 128 % world_size)
            for rank in range(world_size)
        ],
        "gradient_accumulation_steps": 1,
        "sampler_resume_policy": "phase_local_sampler_reset",
        "sampler_phase_start_step": 0,
        "optimizer_steps": total_steps,
        "sample_presentations": total_steps * 128,
        "sampler_phase_id": "dreamdojo_2b_metaworld_delay_1_6_crossattn_start_0",
        "wm4vla_commit": "d" * 40,
        "action_adapter": (
            "wm4vla [6,5] -> DreamDojo union action [4,384] reserved[169:179]"
        ),
        "action_conditioning": (
            "six per-slot context tokens concatenated to projected CR1"
        ),
        "action_context_tokens": 6,
        "delay_conditioning": (
            "explicit normalized scalar -> timestep embedding and AdaLN-LoRA"
        ),
        "delay_range": [1, 6],
    }
    if topology_profile == "l20_1_l20_3_l20_5_3x6":
        contract.update(
            {
                "topology_profile": topology_profile,
                "nodes": ["L20-1", "L20-3", "L20-5"],
                "gpus_per_node": 6,
                "gpu_assignments": [
                    "0,1,2,3,4,5",
                    "0,1,2,3,4,5",
                    "0,1,2,3,4,5",
                ],
                "fsdp_shard_size": 6,
                "master_host": "L20-1",
                "master_addr": master_addr,
                "self_attention_mode": "full",
                "sac_checkpoint_mode": "mm_only",
            }
        )
    if run_mode == "final-tune":
        migration_path = protocol / "checkpoint_migration_audit.json"
        migration_payload = {
            "status": "validated",
            "source_mode": "exact_legacy_actionchunk",
            "source_checkpoint": _TEST_INIT_CHECKPOINT,
            "source_metadata_sha256": _TEST_INIT_METADATA_SHA256,
            "target_network": (
                "DreamDojoActionConditionedMinimalV1LVGDiT(action_dim=5,slots=6)"
            ),
            "regular_ema_contract_identical": True,
        }
        migration_bytes = (
            json.dumps(migration_payload, indent=2, sort_keys=True) + "\n"
        ).encode()
        migration_path.write_bytes(migration_bytes)
        contract.update(
            {
                "initialization_checkpoint": _TEST_INIT_CHECKPOINT,
                "initialization_model_metadata_sha256": _TEST_INIT_METADATA_SHA256,
                "initialization_target_network": migration_payload["target_network"],
                "load_training_state": False,
                "learning_rate": 1.0e-5,
                "warmup_steps": 100,
                "trial_weights_reused": False,
                "checkpoint_migration_audit": str(migration_path),
                "checkpoint_migration_audit_sha256": hashlib.sha256(
                    migration_bytes
                ).hexdigest(),
            }
        )
    (protocol / "launch_contract.json").write_text(
        json.dumps(contract),
        encoding="utf-8",
    )
    return job


def test_audit_accepts_complete_exact_checkpoint(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    job = _build_checkpoint(tmp_path)

    report = audit_checkpoint(
        job,
        expected_step=20,
        expected_world_size=2,
        expected_global_batch_size=128,
        expected_phase_id="dreamdojo_2b_metaworld_delay_1_6_crossattn_start_0",
        expected_commit="d" * 40,
    )

    assert report["sample_presentations"] == 2560
    assert report["rank_local_sidecars"] == 2
    assert report["counters"]["net.accum_video_sample_counter"] == 2560


def test_audit_rejects_inexact_sample_counter(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    job = _build_checkpoint(tmp_path, video_counter=2559)

    with pytest.raises(DreamDojoCheckpointAuditError, match="expected 2560"):
        audit_checkpoint(
            job,
            expected_step=20,
            expected_world_size=2,
            expected_global_batch_size=128,
            expected_phase_id="dreamdojo_2b_metaworld_delay_1_6_crossattn_start_0",
            expected_commit="d" * 40,
        )


def test_audit_rejects_stale_latest_pointer(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    job = _build_checkpoint(tmp_path)
    (job / "checkpoints" / "latest_checkpoint.txt").write_text(
        "iter_000000019", encoding="utf-8"
    )

    with pytest.raises(DreamDojoCheckpointAuditError, match="latest checkpoint pointer"):
        audit_checkpoint(
            job,
            expected_step=20,
            expected_world_size=2,
            expected_global_batch_size=128,
            expected_phase_id="dreamdojo_2b_metaworld_delay_1_6_crossattn_start_0",
            expected_commit="d" * 40,
        )


def test_audit_accepts_smoke_contract_and_deep_storage(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    job = _build_checkpoint(tmp_path, total_steps=20, run_mode="smoke")

    report = audit_checkpoint(
        job,
        expected_step=20,
        expected_world_size=2,
        expected_global_batch_size=128,
        expected_phase_id="dreamdojo_2b_metaworld_delay_1_6_crossattn_start_0",
        expected_commit="d" * 40,
        expected_total_steps=20,
        expected_run_mode="smoke",
        verify_all_storage=True,
    )

    assert report["total_optimizer_steps"] == 20
    assert report["storage_validation"] == (
        "all-referenced-entries-decoded-and-metadata-matched"
    )


def test_audit_accepts_final_tune_contract(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    job = _build_checkpoint(tmp_path, run_mode="final-tune")

    report = audit_checkpoint(
        job,
        expected_step=20,
        expected_world_size=2,
        expected_global_batch_size=128,
        expected_phase_id="dreamdojo_2b_metaworld_delay_1_6_crossattn_start_0",
        expected_commit="d" * 40,
        expected_run_mode="final-tune",
        expected_initialization_checkpoint=_TEST_INIT_CHECKPOINT,
        expected_initialization_model_metadata_sha256=(
            _TEST_INIT_METADATA_SHA256
        ),
    )

    assert report["run_mode"] == "final-tune"


def test_audit_binds_alternative_18gpu_hosts_and_gpu_zero_through_five(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    master_addr = "10.20.30.40"
    job = _build_checkpoint(
        tmp_path,
        world_size=18,
        topology_profile="l20_1_l20_3_l20_5_3x6",
        master_addr=master_addr,
    )

    report = audit_checkpoint(
        job,
        expected_step=20,
        expected_world_size=18,
        expected_global_batch_size=128,
        expected_phase_id="dreamdojo_2b_metaworld_delay_1_6_crossattn_start_0",
        expected_commit="d" * 40,
        expected_topology_profile="l20_1_l20_3_l20_5_3x6",
        expected_master_addr=master_addr,
        expected_self_attention_mode="full",
        expected_sac_checkpoint_mode="mm_only",
    )
    assert report["topology_profile"] == "l20_1_l20_3_l20_5_3x6"

    contract_path = tmp_path / "run" / "protocol" / "launch_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["gpu_assignments"][0] = "0,1,2,3,4,6"
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    with pytest.raises(DreamDojoCheckpointAuditError, match="gpu_assignments"):
        audit_checkpoint(
            job,
            expected_step=20,
            expected_world_size=18,
            expected_global_batch_size=128,
            expected_phase_id="dreamdojo_2b_metaworld_delay_1_6_crossattn_start_0",
            expected_commit="d" * 40,
            expected_topology_profile="l20_1_l20_3_l20_5_3x6",
            expected_master_addr=master_addr,
            expected_self_attention_mode="full",
            expected_sac_checkpoint_mode="mm_only",
        )


def test_audit_rejects_rank_batch_contract_mismatch(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    job = _build_checkpoint(tmp_path)
    contract_path = tmp_path / "run" / "protocol" / "launch_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["rank_local_batch_sizes"] = [63, 65]
    contract_path.write_text(json.dumps(contract), encoding="utf-8")

    with pytest.raises(DreamDojoCheckpointAuditError, match="rank_local_batch_sizes"):
        audit_checkpoint(
            job,
            expected_step=20,
            expected_world_size=2,
            expected_global_batch_size=128,
            expected_phase_id="dreamdojo_2b_metaworld_delay_1_6_crossattn_start_0",
            expected_commit="d" * 40,
        )


def test_audit_rejects_conditioning_contract_drift(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    job = _build_checkpoint(tmp_path)
    contract_path = tmp_path / "run" / "protocol" / "launch_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["action_context_tokens"] = 8
    contract_path.write_text(json.dumps(contract), encoding="utf-8")

    with pytest.raises(
        DreamDojoCheckpointAuditError,
        match="action_context_tokens",
    ):
        audit_checkpoint(
            job,
            expected_step=20,
            expected_world_size=2,
            expected_global_batch_size=128,
            expected_phase_id="dreamdojo_2b_metaworld_delay_1_6_crossattn_start_0",
            expected_commit="d" * 40,
        )


def test_audit_rejects_legacy_action_conditioning_keys(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    job = _build_checkpoint(
        tmp_path,
        conditioning_shapes={"action_embedder_B_D.fc1.weight": (1, 1)},
    )

    with pytest.raises(
        DreamDojoCheckpointAuditError,
        match="conditioning key contract",
    ):
        audit_checkpoint(
            job,
            expected_step=20,
            expected_world_size=2,
            expected_global_batch_size=128,
            expected_phase_id="dreamdojo_2b_metaworld_delay_1_6_crossattn_start_0",
            expected_commit="d" * 40,
        )


def test_audit_rejects_tampered_final_migration_report(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    job = _build_checkpoint(tmp_path, run_mode="final-tune")
    migration_path = tmp_path / "run" / "protocol" / "checkpoint_migration_audit.json"
    migration_path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(DreamDojoCheckpointAuditError, match="SHA256"):
        audit_checkpoint(
            job,
            expected_step=20,
            expected_world_size=2,
            expected_global_batch_size=128,
            expected_phase_id="dreamdojo_2b_metaworld_delay_1_6_crossattn_start_0",
            expected_commit="d" * 40,
            expected_run_mode="final-tune",
            expected_initialization_checkpoint=_TEST_INIT_CHECKPOINT,
            expected_initialization_model_metadata_sha256=(
                _TEST_INIT_METADATA_SHA256
            ),
        )
