#!/usr/bin/env python3
"""Write the immutable contract for a scaled Cosmos K6 launch."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def parse_bool(value: str) -> bool:
    normalized = value.lower()
    if normalized not in {"true", "false"}:
        raise argparse.ArgumentTypeError("expected true or false")
    return normalized == "true"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-mode", choices=("benchmark", "canary", "full"), required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--hosts", nargs="+", required=True)
    parser.add_argument("--gpu-assignment", required=True)
    parser.add_argument("--nnodes", type=int, required=True)
    parser.add_argument("--nproc-per-node", type=int, required=True)
    parser.add_argument("--fsdp-shard-size", type=int, required=True)
    parser.add_argument("--local-anchor-batch", type=int, required=True)
    parser.add_argument("--grad-accum", type=int, required=True)
    parser.add_argument("--max-iter", type=int, required=True)
    parser.add_argument("--checkpoint-interval", type=int, required=True)
    parser.add_argument("--sample-interval", type=int, required=True)
    parser.add_argument("--master-addr", required=True)
    parser.add_argument("--master-port", type=int, required=True)
    parser.add_argument("--sac-mode", choices=("block_wise", "mm_only", "none"), required=True)
    parser.add_argument("--use-torch-compile", type=parse_bool, required=True)
    parser.add_argument("--foundation", required=True)
    parser.add_argument("--foundation-sha256", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--t5", required=True)
    parser.add_argument("--lightvae", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    positive = {
        "nnodes": args.nnodes,
        "nproc_per_node": args.nproc_per_node,
        "fsdp_shard_size": args.fsdp_shard_size,
        "local_anchor_batch": args.local_anchor_batch,
        "grad_accum": args.grad_accum,
        "max_iter": args.max_iter,
        "checkpoint_interval": args.checkpoint_interval,
        "sample_interval": args.sample_interval,
        "master_port": args.master_port,
    }
    for name, value in positive.items():
        if value < 1:
            raise ValueError(f"{name} must be positive")
    if len(args.hosts) != args.nnodes:
        raise ValueError("host count must equal nnodes")
    gpu_indices = args.gpu_assignment.split(",")
    if len(gpu_indices) != args.nproc_per_node:
        raise ValueError("GPU assignment count must equal nproc_per_node")
    if len(set(gpu_indices)) != len(gpu_indices):
        raise ValueError("GPU assignment contains duplicates")

    world_size = args.nnodes * args.nproc_per_node
    if world_size % args.fsdp_shard_size:
        raise ValueError("world size must be divisible by fsdp_shard_size")
    branches = 6
    anchor_global_batch = world_size * args.local_anchor_batch * args.grad_accum
    future_global_batch = anchor_global_batch * branches
    strict_training_contract = args.run_mode in {"canary", "full"}
    if strict_training_contract and future_global_batch != 504:
        raise ValueError("canary/full future global batch must equal 504")

    payload = {
        "schema_version": 2,
        "run_id": args.run_id,
        "run_mode": args.run_mode,
        "model_system": "Cosmos Predict 2.5",
        "ablation": "K6 no-PAD action-prefix Tree with main delay injection",
        "source_commit": args.source_commit,
        "tree_implementation_base_commit": (
            "bed1a8c675fbb37263d6b0bf874d3f70b3d9c8fb"
        ),
        "forbidden_old_commit": "de1b8d2f93d9f421fae0bdf69056f1411293c014",
        "hosts": args.hosts,
        "gpu_assignments": [args.gpu_assignment] * args.nnodes,
        "nnodes": args.nnodes,
        "nproc_per_node": args.nproc_per_node,
        "world_size": world_size,
        "fsdp_shard_size": args.fsdp_shard_size,
        "fsdp_replicate_size": world_size // args.fsdp_shard_size,
        "context_parallel_size": 1,
        "master_addr": args.master_addr,
        "master_port": args.master_port,
        "optimizer_steps": args.max_iter,
        "checkpoint_interval": args.checkpoint_interval,
        "sample_interval": args.sample_interval,
        "local_anchor_batch": args.local_anchor_batch,
        "gradient_accumulation_steps": args.grad_accum,
        "optimizer_anchor_global_batch": anchor_global_batch,
        "tree_branches": branches,
        "optimizer_future_global_batch": future_global_batch,
        "requested_reference_global_batch": 8 * 64,
        "future_batch_delta": future_global_batch - 8 * 64,
        "strict_training_contract": strict_training_contract,
        "batch_comparability": (
            "504 future targets is the nearest constant equal-rank K6 batch to 512; "
            "it is 1.5625% lower and is never reported as exact 512"
            if strict_training_contract
            else "Performance-only B3 micro-step benchmark; not a training-batch-equivalent run"
        ),
        "delay_range": [1, 6],
        "fixed_delay": None,
        "sac_mode": args.sac_mode,
        "use_torch_compile": args.use_torch_compile,
        "foundation_checkpoint": args.foundation,
        "foundation_sha256": args.foundation_sha256,
        "dataset": args.dataset,
        "t5_embeddings": args.t5,
        "lightvae": args.lightvae,
        "sample_presentations_future": future_global_batch * args.max_iter,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"launch contract already exists: {args.output}")
    tmp = args.output.with_suffix(args.output.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
