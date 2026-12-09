#!/usr/bin/env python3
"""Write the immutable contract for a two-node Cosmos K6 training run."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-mode", choices=("canary", "full"), required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--max-iter", type=int, required=True)
    parser.add_argument("--checkpoint-interval", type=int, required=True)
    parser.add_argument("--master-addr", required=True)
    parser.add_argument("--master-port", type=int, required=True)
    parser.add_argument("--foundation", required=True)
    parser.add_argument("--foundation-sha256", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--t5", required=True)
    parser.add_argument("--lightvae", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    world_size = 12
    local_anchor_batch = 1
    grad_accum = 7
    branches = 6
    anchor_global_batch = world_size * local_anchor_batch * grad_accum
    future_global_batch = anchor_global_batch * branches
    payload = {
        "schema_version": 1,
        "run_id": args.run_id,
        "run_mode": args.run_mode,
        "model_system": "Cosmos Predict 2.5",
        "ablation": "K6 no-PAD action-prefix Tree with main delay injection",
        "source_commit": args.source_commit,
        "tree_implementation_base_commit": (
            "bed1a8c675fbb37263d6b0bf874d3f70b3d9c8fb"
        ),
        "forbidden_old_commit": "de1b8d2f93d9f421fae0bdf69056f1411293c014",
        "hosts": ["L20-2", "L20-3"],
        "gpu_assignments": ["0,1,2,3,4,5", "0,1,2,3,4,5"],
        "nnodes": 2,
        "nproc_per_node": 6,
        "world_size": world_size,
        "fsdp_shard_size": 6,
        "context_parallel_size": 1,
        "master_addr": args.master_addr,
        "master_port": args.master_port,
        "optimizer_steps": args.max_iter,
        "checkpoint_interval": args.checkpoint_interval,
        "local_anchor_batch": local_anchor_batch,
        "gradient_accumulation_steps": grad_accum,
        "optimizer_anchor_global_batch": anchor_global_batch,
        "tree_branches": branches,
        "optimizer_future_global_batch": future_global_batch,
        "requested_reference_global_batch": 8 * 64,
        "future_batch_delta": future_global_batch - 8 * 64,
        "batch_comparability": (
            "504 future targets is the nearest constant equal-rank K6 batch to 512; "
            "it is 1.5625% lower and is never reported as exact 512"
        ),
        "delay_range": [1, 6],
        "fixed_delay": None,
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
