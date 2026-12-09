#!/usr/bin/env python3
"""Two-rank Gloo probe for the resume-audit collective failure contract."""

from __future__ import annotations

import json
import os

import torch.distributed as dist

from cosmos_predict2._src.imaginaire.trainer import ImaginaireTrainer


def main() -> None:
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size != 2:
        raise RuntimeError(f"probe requires exactly two ranks, got {world_size}")

    common = {
        "checkpoint": "/source/iter_000010000",
        "expected_iteration": 10_000,
        "expected_batches_per_epoch": 1294,
        "expected_world_size": 18,
    }
    result = ImaginaireTrainer._resume_audit_collective_stage(
        "probe_success",
        lambda: dict(common),
        require_identical_result=True,
    )
    if result != common:
        raise RuntimeError("collective success result changed")

    drift_rejected = False
    try:
        ImaginaireTrainer._resume_audit_collective_stage(
            "probe_contract_drift",
            lambda: {**common, "checkpoint": f"/rank-{rank}/iter_000010000"},
            require_identical_result=True,
        )
    except RuntimeError as exc:
        drift_rejected = "inconsistent contracts" in str(exc)
    if not drift_rejected:
        raise RuntimeError(f"rank {rank} did not reject cross-rank contract drift")

    rank_failure_rejected = False

    def fail_on_rank_one():
        if rank == 1:
            raise RuntimeError("injected rank-1 pre-load failure")
        return dict(common)

    try:
        ImaginaireTrainer._resume_audit_collective_stage(
            "probe_rank_failure",
            fail_on_rank_one,
        )
    except RuntimeError as exc:
        rank_failure_rejected = "injected rank-1 pre-load failure" in str(exc)
    if not rank_failure_rejected:
        raise RuntimeError(f"rank {rank} did not receive rank-1 failure")

    verdicts: list[dict | None] = [None] * world_size
    dist.all_gather_object(
        verdicts,
        {
            "rank": rank,
            "drift_rejected": drift_rejected,
            "rank_failure_rejected": rank_failure_rejected,
        },
    )
    if rank == 0:
        print(
            json.dumps(
                {
                    "status": "passed",
                    "backend": "gloo",
                    "world_size": world_size,
                    "verdicts": verdicts,
                },
                sort_keys=True,
            )
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
