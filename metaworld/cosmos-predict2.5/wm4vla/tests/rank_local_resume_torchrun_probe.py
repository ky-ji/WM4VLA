#!/usr/bin/env python3
"""Four-rank runtime probe for WM4VLA rank-local resume sidecars."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist

from cosmos_predict2._src.imaginaire.utils.rank_local_resume import (
    atomic_save_rank_local_state,
    capture_rank_local_state,
    load_rank_local_state,
    restore_rank_local_rng,
    write_rank_local_manifest,
)


def draws() -> dict[str, object]:
    result = {
        "python": [random.random() for _ in range(3)],
        "numpy": np.random.random(3).tolist(),
        "torch_cpu": torch.rand(3).tolist(),
    }
    if torch.cuda.is_available():
        result["torch_cuda"] = torch.rand(3, device="cuda").cpu().tolist()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    backend = "nccl" if torch.cuda.is_available() else "gloo"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=backend)
    rank, world_size = dist.get_rank(), dist.get_world_size()
    if world_size != 4:
        raise RuntimeError(f"probe requires exactly four ranks, got {world_size}")

    random.seed(1000 + rank)
    np.random.seed(2000 + rank)
    torch.manual_seed(3000 + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(4000 + rank)
    draws()
    cursor = {
        "resume_policy": "phase_local_sampler_reset",
        "phase_id": "teacher_engineering_probe_v1_delay_5_8_start_0",
        "phase_start_step": 0,
        "optimizer_step": 20,
        "grad_accum_steps": 1,
        "batches_per_epoch": 7,
        "sampler_epoch": 2,
        "microbatch_offset": 6,
    }
    state = capture_rank_local_state(iteration=20, data_cursor=cursor)
    output = Path(args.output)
    atomic_save_rank_local_state(output, state)
    dist.barrier()
    if rank == 0:
        write_rank_local_manifest(output, iteration=20, world_size=world_size)
    dist.barrier()

    loaded = load_rank_local_state(output, expected_iteration=20)
    if torch.cuda.is_available() and loaded["cuda_device_index"] != local_rank:
        raise RuntimeError(
            f"rank {rank} captured CUDA device {loaded['cuda_device_index']}, expected {local_rank}"
        )
    restore_rank_local_rng(state)
    expected = draws()
    for _ in range(19):
        draws()
    restore_rank_local_rng(loaded)
    actual = draws()
    if actual != expected:
        raise RuntimeError(f"rank {rank} RNG continuation mismatch")

    passed = torch.tensor([1], device="cuda" if torch.cuda.is_available() else "cpu")
    dist.all_reduce(passed, op=dist.ReduceOp.SUM)
    if rank == 0:
        print(
            json.dumps(
                {
                    "status": "passed",
                    "world_size": world_size,
                    "backend": backend,
                    "sidecar_files": world_size,
                    "iteration": 20,
                },
                sort_keys=True,
            )
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
