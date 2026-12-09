#!/usr/bin/env python3
"""Fail-closed disk budget for bounded MetaWorld Cosmos checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile


GIB = 1024**3
ITERATION_DIR = re.compile(r"iter_(\d{9})$")
STORAGE_POLICY = {
    "teacher": {
        "full_resume_interval": 2000,
        "full_checkpoint_estimate_gib": 44,
        "ema_export_estimate_gib": 5,
        "storage_reserve_gib": 20,
        "measured_full_checkpoint_evidence_gib": 43.17,
    },
    "dmd2": {
        "full_resume_interval": 5000,
        "full_checkpoint_estimate_gib": 50,
        "ema_export_estimate_gib": 5,
        "storage_reserve_gib": 20,
        "measured_full_checkpoint_evidence_gib": 49.23,
    },
}
PROFILE_FINAL_STEPS = {
    "aaai_alignment_v1": {"teacher": 16000, "dmd2": 6000},
    "paper_v1": {"teacher": 30000, "dmd2": 30000},
    "engineering_probe_v1": {"teacher": 100, "dmd2": 100},
}
PROFILE_FULL_RESUME_INTERVALS = {
    "aaai_alignment_v1": {"teacher": 2000, "dmd2": 5000},
    "paper_v1": {"teacher": 2000, "dmd2": 5000},
    "engineering_probe_v1": {"teacher": 20, "dmd2": 20},
}


class StorageContractError(RuntimeError):
    pass


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    if value == "true":
        return True
    if value == "false":
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def preflight(args: argparse.Namespace) -> dict:
    if args.stage not in STORAGE_POLICY:
        raise StorageContractError(f"unsupported storage-contract stage: {args.stage!r}")
    if args.protocol_profile not in PROFILE_FINAL_STEPS:
        raise StorageContractError(
            f"unsupported storage-contract profile: {args.protocol_profile!r}"
        )
    if args.max_iter <= 0 or args.ema_export_interval <= 0 or args.full_interval <= 0:
        raise StorageContractError("iteration counts and checkpoint intervals must be positive")
    if args.keep_last != 1:
        raise StorageContractError("canonical checkpoint retention requires keep_last=1")
    for name in (
        "full_checkpoint_estimate_gib",
        "ema_export_estimate_gib",
        "storage_reserve_gib",
    ):
        if getattr(args, name) <= 0:
            raise StorageContractError(f"{name} must be positive")

    policy = dict(STORAGE_POLICY[args.stage])
    policy["full_resume_interval"] = PROFILE_FULL_RESUME_INTERVALS[
        args.protocol_profile
    ][args.stage]
    expected_final_step = PROFILE_FINAL_STEPS[args.protocol_profile][args.stage]
    if args.max_iter > expected_final_step:
        raise StorageContractError(
            f"{args.protocol_profile} {args.stage} max_iter cannot exceed {expected_final_step}"
        )
    observed_policy = {
        "full_resume_interval": args.full_interval,
        "full_checkpoint_estimate_gib": args.full_checkpoint_estimate_gib,
        "ema_export_estimate_gib": args.ema_export_estimate_gib,
        "storage_reserve_gib": args.storage_reserve_gib,
    }
    for key, expected in policy.items():
        if key == "measured_full_checkpoint_evidence_gib":
            continue
        if observed_policy[key] != expected:
            raise StorageContractError(
                f"canonical {args.stage} storage policy requires {key}={expected}, "
                f"got {observed_policy[key]}"
            )
    if args.ema_export_interval != expected_final_step:
        raise StorageContractError(
            f"canonical {args.protocol_profile} {args.stage} EMA interval must equal "
            f"the final step {expected_final_step}, got {args.ema_export_interval}"
        )

    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    expected_ema_steps = list(range(args.ema_export_interval, args.max_iter + 1, args.ema_export_interval))
    if args.export_at_train_end and (
        not expected_ema_steps or expected_ema_steps[-1] != args.max_iter
    ):
        expected_ema_steps.append(args.max_iter)
    existing_ema_paths = sorted(output_root.rglob("model_ema_bf16.pt"))
    existing_ema_steps: list[int] = []
    existing_ema_relative_paths: list[str] = []
    for path in existing_ema_paths:
        if not path.is_file() or path.is_symlink():
            raise StorageContractError(f"EMA export must be a regular file: {path}")
        match = ITERATION_DIR.fullmatch(path.parent.name)
        if not match:
            raise StorageContractError(f"EMA export is outside an iteration directory: {path}")
        existing_ema_steps.append(int(match.group(1)))
        existing_ema_relative_paths.append(path.relative_to(output_root).as_posix())
    if len(existing_ema_steps) != len(set(existing_ema_steps)):
        raise StorageContractError(
            f"duplicate EMA export steps found under output root: {existing_ema_steps}"
        )
    unexpected_steps = sorted(set(existing_ema_steps) - set(expected_ema_steps))
    if unexpected_steps:
        raise StorageContractError(
            f"stale or off-cadence EMA export steps found under output root: {unexpected_steps}"
        )
    expected_ema_exports = len(expected_ema_steps)
    existing_ema_exports = len(existing_ema_steps)
    remaining_ema_steps = sorted(set(expected_ema_steps) - set(existing_ema_steps))
    remaining_ema_exports = len(remaining_ema_steps)

    # Existing files are already reflected in filesystem free space. At the
    # instant a new full checkpoint completes, the old last-resume snapshot is
    # still present, so budget exactly one additional full snapshot before the
    # successful-save callback prunes the old heavy state.
    required_free_gib = (
        remaining_ema_exports * args.ema_export_estimate_gib
        + args.full_checkpoint_estimate_gib
        + args.storage_reserve_gib
    )
    usage = shutil.disk_usage(output_root)
    if usage.free < required_free_gib * GIB:
        raise StorageContractError(
            "Insufficient free space for bounded checkpoint contract: "
            f"available={usage.free / GIB:.2f} GiB, required={required_free_gib} GiB, "
            f"remaining_ema_exports={remaining_ema_exports}"
        )

    payload = {
        "schema_version": 1,
        "status": "validated",
        "stage": args.stage,
        "protocol_profile": args.protocol_profile,
        "profile_final_step": expected_final_step,
        "output_root": str(output_root),
        "max_iter": args.max_iter,
        "ema_export_interval": args.ema_export_interval,
        "ema_export_at_train_end": args.export_at_train_end,
        "full_resume_interval": args.full_interval,
        "keep_last_full_resume": args.keep_last,
        "full_checkpoint_estimate_gib": args.full_checkpoint_estimate_gib,
        "ema_export_estimate_gib": args.ema_export_estimate_gib,
        "storage_reserve_gib": args.storage_reserve_gib,
        "expected_ema_exports": expected_ema_exports,
        "expected_ema_steps": expected_ema_steps,
        "existing_ema_exports": existing_ema_exports,
        "existing_ema_steps": sorted(existing_ema_steps),
        "existing_ema_relative_paths": existing_ema_relative_paths,
        "remaining_ema_exports": remaining_ema_exports,
        "remaining_ema_steps": remaining_ema_steps,
        "required_free_gib": required_free_gib,
        "available_free_bytes": usage.free,
        "available_free_gib": usage.free / GIB,
        "measured_full_checkpoint_evidence_gib": policy[
            "measured_full_checkpoint_evidence_gib"
        ],
        "retention_semantics": (
            "retain latest complete resume state and declared paper/final state; "
            "prune only model/optim/scheduler/trainer from older iterations after successful save; "
            "retain all model_ema_bf16.pt exports"
        ),
    }
    report = Path(args.report).expanduser().resolve()
    _atomic_json(report, payload)
    print(
        f"[storage-contract] {args.stage} validated available={usage.free / GIB:.2f}GiB "
        f"required={required_free_gib}GiB report={report}"
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("teacher", "dmd2"), required=True)
    parser.add_argument(
        "--protocol-profile",
        choices=tuple(PROFILE_FINAL_STEPS),
        required=True,
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--max-iter", type=int, required=True)
    parser.add_argument("--ema-export-interval", type=int, required=True)
    parser.add_argument("--export-at-train-end", type=parse_bool, required=True)
    parser.add_argument("--full-interval", type=int, required=True)
    parser.add_argument("--keep-last", type=int, required=True)
    parser.add_argument("--full-checkpoint-estimate-gib", type=int, required=True)
    parser.add_argument("--ema-export-estimate-gib", type=int, required=True)
    parser.add_argument("--storage-reserve-gib", type=int, required=True)
    return parser


def main() -> int:
    try:
        preflight(build_parser().parse_args())
    except StorageContractError as exc:
        print(f"storage contract error: {exc}", file=__import__("sys").stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
