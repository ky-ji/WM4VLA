#!/usr/bin/env python3
"""Minimal eight-rank NCCL all-reduce gate for WM4VLA SFT."""

from __future__ import annotations

import json
import os

import torch
import torch.distributed as dist


def main() -> None:
    """Run one exact eight-rank NCCL collective and validate the result."""

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != 8:
        raise RuntimeError(f"expected eight ranks, got {world_size}")

    torch.cuda.set_device(local_rank)
    tensor = torch.tensor([float(rank + 1)], device=f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl")
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize(local_rank)
    expected = world_size * (world_size + 1) / 2
    actual = float(tensor.item())
    if actual != expected:
        raise RuntimeError(f"NCCL all-reduce mismatch: {actual} != {expected}")
    dist.barrier()
    if rank == 0:
        print(
            json.dumps(
                {
                    "cuda_device_count": torch.cuda.device_count(),
                    "nccl_all_reduce": actual,
                    "status": "pass",
                    "world_size": world_size,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
