#!/usr/bin/env python3
"""Benchmark steady-state MetaWorld world-model generation latency.

The benchmark calls the same ``MetaWorldDistilledLightVAEWorldModel`` adapter
used by RLinf, but does not start Ray or a simulator. Inputs are synthetic and
fixed-shape, so this measures world-model generation rather than environment
or policy latency. CUDA synchronization brackets every measured request.

Examples:

  # Use the merged acceleration profile, excluding 20 warmups from 200 samples.
  python wm4vla/scripts/benchmark_accelerated_metaworld_wm.py \
      --mode accelerated --warmup 20 --iterations 200 \
      --checkpoint-path /path/to/model_ema_bf16.pt \
      --lightvae-pth /path/to/lightvae.safetensors \
      --output outputs/wm_latency_accelerated.json

  # Run eager and accelerated arms in isolated processes and compare them.
  python wm4vla/scripts/benchmark_accelerated_metaworld_wm.py \
      --mode compare --warmup 20 --iterations 200 \
      --checkpoint-path /path/to/model_ema_bf16.pt \
      --lightvae-pth /path/to/lightvae.safetensors \
      --output outputs/wm_latency_compare.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_COSMOS_ROOT = Path(__file__).resolve().parents[2]
_WORKSPACE_ROOT = _COSMOS_ROOT.parent
_RLINF_SRC = _WORKSPACE_ROOT / "RLinf" / "wm4vla_rlinf" / "src"
if str(_RLINF_SRC) not in sys.path:
    sys.path.insert(0, str(_RLINF_SRC))

from wm4vla_rlinf.adapters.metaworld_distilled_lightvae import (  # noqa: E402
    MetaWorldDistilledLightVAEWorldModel,
)

_ACCELERATED_PROFILE: dict[str, Any] = {
    "enabled": True,
    "compile_net": "reduce-overhead",
    "compile_fullgraph": True,
    "compile_dynamic": False,
    "compile_compatible_rmsnorm": True,
    "compile_compatible_rope": True,
    "precompute_rope_cos_sin": True,
    "disable_sac": True,
    "encode_conditional_prefix_only": True,
    "decode_first_prediction_only": True,
    "precompute_t5_prefix_kv": False,
    "fixed_t5_prompt": None,
    "single_step_fastpath": True,
    # The benchmark owns warmups so they are clearly separated from samples.
    "warmup_requests": 0,
    "verify_fastpaths": True,
    "strict_t5_embeddings": True,
    "debug_timing": False,
}


def _default_data_root() -> str | None:
    return os.environ.get("METAWORLD_DATA_ROOT")


def _default_t5_path(data_root: str | None) -> str | None:
    if value := os.environ.get("METAWORLD_T5_EMB_PATH"):
        return value
    if data_root:
        return str(Path(data_root) / "meta" / "t5_embeddings.pkl")
    return None


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=("accelerated", "eager", "compare"),
        default="accelerated",
        help="Acceleration arm, eager ablation, or isolated two-arm comparison.",
    )
    parser.add_argument(
        "--checkpoint-path",
        default=os.environ.get("WM_CHECKPOINT_PATH"),
        help="Distilled MetaWorld checkpoint (or WM_CHECKPOINT_PATH).",
    )
    parser.add_argument(
        "--experiment-name",
        default=os.environ.get("WM_EXPERIMENT_NAME", "dmd2_trigflow_distill_wm_metaworld_mt50_256"),
    )
    parser.add_argument(
        "--distill-wm-root",
        default=os.environ.get("DISTILL_WM_ROOT", str(_COSMOS_ROOT)),
    )
    parser.add_argument(
        "--lightvae-pth",
        default=os.environ.get("LIGHTVAE_PTH"),
        help="LightVAE weights (or LIGHTVAE_PTH).",
    )
    parser.add_argument(
        "--lightx2v-root",
        default=os.environ.get("LIGHTX2V_ROOT", str(_WORKSPACE_ROOT / "LightX2V")),
    )
    parser.add_argument("--data-root", default=_default_data_root())
    parser.add_argument(
        "--t5-emb-path",
        default=None,
        help="T5 cache; defaults to METAWORLD_T5_EMB_PATH or data-root/meta/.",
    )
    parser.add_argument("--image-size", type=int, default=int(os.environ.get("WM_IMAGE_SIZE", "256")))
    parser.add_argument("--fps", type=float, default=float(os.environ.get("METAWORLD_FPS", "80.0")))
    parser.add_argument("--action-dim", type=int, default=4)
    env_max_delay = os.environ.get("WM_MAX_DELAY")
    parser.add_argument(
        "--max-delay",
        type=int,
        default=int(env_max_delay) if env_max_delay else None,
        help="Action slots; inferred from checkpoint when WM_MAX_DELAY is unset.",
    )
    parser.add_argument("--delay", type=int, default=int(os.environ.get("INFERENCE_DELAY", "1")))
    parser.add_argument("--num-steps", type=int, default=int(os.environ.get("WM_NUM_STEPS", "1")))
    parser.add_argument("--device", default=os.environ.get("WM_DEVICE", "cuda:0"))
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Untimed requests used for graph capture and allocator stabilization.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=200,
        help="Number of synchronized steady-state requests to measure.",
    )
    parser.add_argument(
        "--task-description",
        default=None,
        help="Exact cached MetaWorld prompt; otherwise the first cache key is used.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON report path; defaults to a timestamped file in the current directory.",
    )
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    missing = [
        name
        for name, value in (
            ("--checkpoint-path / WM_CHECKPOINT_PATH", args.checkpoint_path),
            ("--lightvae-pth / LIGHTVAE_PTH", args.lightvae_pth),
        )
        if not value
    ]
    if missing:
        raise ValueError("Missing required benchmark path(s): " + ", ".join(missing))
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    if args.iterations <= 0:
        raise ValueError("--iterations must be positive")
    if args.image_size != 256:
        raise ValueError("The merged static acceleration contract requires --image-size 256")
    if args.action_dim != 4:
        raise ValueError("The MetaWorld action contract requires --action-dim 4")
    if args.max_delay is None or args.max_delay <= 1:
        raise ValueError("--max-delay must be greater than one")
    if not 1 <= args.delay <= args.max_delay:
        raise ValueError(f"--delay must be in [1, {args.max_delay}]")
    if args.mode == "accelerated" and args.num_steps != 1:
        raise ValueError("The merged single-step fastpath requires --num-steps 1")
    for name, value in (
        ("checkpoint", args.checkpoint_path),
        ("lightvae", args.lightvae_pth),
        ("distill_wm_root", args.distill_wm_root),
        ("lightx2v_root", args.lightx2v_root),
    ):
        if not Path(value).exists():
            raise FileNotFoundError(f"{name} path does not exist: {value}")
    if args.data_root and not Path(args.data_root).exists():
        raise FileNotFoundError(f"data-root path does not exist: {args.data_root}")


def _resolve_t5_path(args: argparse.Namespace) -> str | None:
    return args.t5_emb_path or _default_t5_path(args.data_root)


def _resolve_max_delay(args: argparse.Namespace) -> None:
    if not args.checkpoint_path:
        if args.max_delay is None:
            raise ValueError("Cannot infer --max-delay without --checkpoint-path / WM_CHECKPOINT_PATH")
        return
    path = Path(args.checkpoint_path)
    if not path.is_file():
        if args.max_delay is None:
            raise ValueError("Pass --max-delay explicitly when checkpoint-path is not a .pt file")
        return
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if isinstance(state, Mapping) and isinstance(state.get("model"), Mapping):
        state = state["model"]
    if not isinstance(state, Mapping):
        raise ValueError(f"Cannot inspect checkpoint state dict: {path}")
    slot_counts = {
        int(value.shape[1])
        for key, value in state.items()
        if str(key).endswith("action_position_embedding") and isinstance(value, torch.Tensor) and value.ndim == 3
    }
    if len(slot_counts) != 1:
        if args.max_delay is None:
            raise ValueError("Could not uniquely infer action slots from checkpoint; pass --max-delay")
        return
    checkpoint_slots = slot_counts.pop()
    if args.max_delay is None:
        args.max_delay = checkpoint_slots
        print(
            f"[benchmark] inferred max_delay={args.max_delay} from checkpoint metadata",
            flush=True,
        )
    elif args.max_delay != checkpoint_slots:
        raise ValueError(
            f"Checkpoint has {checkpoint_slots} action slots, but --max-delay="
            f"{args.max_delay}. Use --max-delay {checkpoint_slots}; this benchmark "
            "will not reshape model weights."
        )


def _select_prompt(args: argparse.Namespace, t5_path: str | None) -> str:
    if args.task_description is not None:
        return args.task_description
    if not t5_path:
        if args.mode == "accelerated":
            raise FileNotFoundError("Accelerated mode requires a T5 cache; pass --t5-emb-path or --data-root.")
        return ""
    path = Path(t5_path)
    if not path.is_file():
        raise FileNotFoundError(f"T5 embedding cache does not exist: {path}")
    with path.open("rb") as handle:
        cache = pickle.load(handle)
    if not isinstance(cache, dict) or not cache:
        raise ValueError(f"T5 embedding cache is empty or invalid: {path}")
    return str(next(iter(cache)))


def _make_inputs(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    image = np.full((args.image_size, args.image_size, 3), 127, dtype=np.uint8)
    action_values = np.linspace(
        -0.2,
        0.2,
        args.max_delay * args.action_dim,
        dtype=np.float32,
    )
    actions = action_values.reshape(args.max_delay, args.action_dim)
    return image, actions


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _environment_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        index = device.index if device.index is not None else torch.cuda.current_device()
        info.update(
            {
                "device_index": index,
                "device_name": torch.cuda.get_device_name(index),
                "device_capability": list(torch.cuda.get_device_capability(index)),
            }
        )
    return info


def _latency_stats(samples_ms: Sequence[float]) -> dict[str, float | int]:
    values = np.asarray(samples_ms, dtype=np.float64)
    return {
        "count": int(values.size),
        "mean_ms": float(values.mean()),
        "std_ms": float(values.std(ddof=0)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
        "p50_ms": float(np.percentile(values, 50)),
        "p90_ms": float(np.percentile(values, 90)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "throughput_requests_per_s": float(1000.0 / values.mean()),
    }


def _memory_stats(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {}
    return {
        "peak_allocated_mb": float(torch.cuda.max_memory_allocated(device) / 2**20),
        "peak_reserved_mb": float(torch.cuda.max_memory_reserved(device) / 2**20),
    }


def _build_adapter(args: argparse.Namespace) -> MetaWorldDistilledLightVAEWorldModel:
    t5_path = _resolve_t5_path(args)
    acceleration = dict(_ACCELERATED_PROFILE) if args.mode == "accelerated" else {"enabled": False}
    return MetaWorldDistilledLightVAEWorldModel(
        checkpoint_path=args.checkpoint_path,
        experiment_name=args.experiment_name,
        distill_wm_root=args.distill_wm_root,
        lightvae_pth=args.lightvae_pth,
        lightx2v_root=args.lightx2v_root,
        t5_emb_path=t5_path,
        data_root=args.data_root,
        image_size=args.image_size,
        fps=args.fps,
        action_dim=args.action_dim,
        max_delay=args.max_delay,
        num_steps=args.num_steps,
        device=args.device,
        posttrain_acceleration=acceleration,
        require_cuda=True,
    )


def _run_single(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    t5_path = _resolve_t5_path(args)
    prompt = _select_prompt(args, t5_path)
    image, actions = _make_inputs(args)
    device = torch.device(args.device)
    adapter = _build_adapter(args)

    print(
        f"[benchmark] mode={args.mode} warmup={args.warmup} iterations={args.iterations} prompt={prompt!r}",
        flush=True,
    )
    for index in range(args.warmup):
        adapter.predict_for_eval(
            image=image,
            action=actions,
            inference_delay=args.delay,
            task_description=prompt,
            seed=args.seed + index,
        )
    _synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    samples_ms: list[float] = []
    output_shape: tuple[int, ...] | None = None
    for index in range(args.iterations):
        _synchronize(device)
        started = time.perf_counter_ns()
        prediction = adapter.predict_for_eval(
            image=image,
            action=actions,
            inference_delay=args.delay,
            task_description=prompt,
            seed=args.seed + args.warmup + index,
        )
        _synchronize(device)
        samples_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)
        if output_shape is None:
            output_shape = tuple(int(dim) for dim in prediction.shape)
        if prediction.dtype != np.uint8:
            raise TypeError(f"World-model output must be uint8, got {prediction.dtype}")

    runtime = getattr(adapter, "_acceleration", None)
    config = getattr(runtime, "config", None)
    model_action_slots = int(getattr(adapter._model.net, "_num_action_slots", -1))
    report: dict[str, Any] = {
        "schema_version": 1,
        "mode": args.mode,
        "contract": {
            "image_size": args.image_size,
            "pixel_frames": 5,
            "batch_size": 1,
            "action_dim": args.action_dim,
            "max_delay": args.max_delay,
            "model_action_slots": model_action_slots,
            "inference_delay": args.delay,
            "fps": args.fps,
            "num_steps": args.num_steps,
            "task_description": prompt,
            "synthetic_inputs": True,
            "output_shape": list(output_shape or ()),
        },
        "warmup_requests": args.warmup,
        "timing_scope": "synchronized_end_to_end_adapter_request",
        "measured_requests": _latency_stats(samples_ms),
        "latency_samples_ms": samples_ms,
        "memory": _memory_stats(device),
        "environment": _environment_info(device),
        "paths": {
            "checkpoint": str(Path(args.checkpoint_path).expanduser()),
            "lightvae": str(Path(args.lightvae_pth).expanduser()),
            "t5_embeddings": t5_path,
            "distill_wm_root": str(Path(args.distill_wm_root).expanduser()),
        },
        "acceleration_config": dataclasses.asdict(config) if config else {},
        "acceleration_runtime_stats": getattr(runtime, "stats", {}),
    }
    return report


def _json_default(value: Any) -> str:
    return repr(value)


def _write_report(report: dict[str, Any], output: Path) -> None:
    output = output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    print(f"[benchmark] JSON report: {output}", flush=True)


def _arm_output(base: Path, arm: str) -> Path:
    if base.suffix:
        return base.with_name(f"{base.stem}.{arm}{base.suffix}")
    return base.with_name(f"{base.name}.{arm}.json")


def _single_argv(args: argparse.Namespace, mode: str, output: Path) -> list[str]:
    values: list[tuple[str, Any]] = [
        ("--mode", mode),
        ("--checkpoint-path", args.checkpoint_path),
        ("--experiment-name", args.experiment_name),
        ("--distill-wm-root", args.distill_wm_root),
        ("--lightvae-pth", args.lightvae_pth),
        ("--lightx2v-root", args.lightx2v_root),
        ("--image-size", args.image_size),
        ("--fps", args.fps),
        ("--action-dim", args.action_dim),
        ("--max-delay", args.max_delay),
        ("--delay", args.delay),
        ("--num-steps", args.num_steps),
        ("--device", args.device),
        ("--warmup", args.warmup),
        ("--iterations", args.iterations),
        ("--seed", args.seed),
        ("--output", output),
    ]
    if args.data_root:
        values.append(("--data-root", args.data_root))
    if args.t5_emb_path:
        values.append(("--t5-emb-path", args.t5_emb_path))
    if args.task_description is not None:
        values.append(("--task-description", args.task_description))
    argv: list[str] = []
    for key, value in values:
        argv.extend((key, str(value)))
    return argv


def _run_compare(args: argparse.Namespace, output: Path) -> dict[str, Any]:
    reports: dict[str, dict[str, Any]] = {}
    for arm in ("eager", "accelerated"):
        arm_output = _arm_output(output, arm)
        command = [sys.executable, str(Path(__file__).resolve())]
        command.extend(_single_argv(args, arm, arm_output))
        print(f"[benchmark] launching isolated {arm} process", flush=True)
        subprocess.run(command, check=True)
        with arm_output.open(encoding="utf-8") as handle:
            reports[arm] = json.load(handle)

    eager_stats = reports["eager"]["measured_requests"]
    accelerated_stats = reports["accelerated"]["measured_requests"]
    speedup: dict[str, float] = {}
    for field in ("mean_ms", "p50_ms", "p95_ms", "p99_ms"):
        speedup[field.replace("_ms", "_speedup")] = float(eager_stats[field] / accelerated_stats[field])
    return {
        "schema_version": 1,
        "mode": "compare",
        "arms": reports,
        "speedup_eager_over_accelerated": speedup,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    output = args.output or Path.cwd() / f"wm4vla_latency_{args.mode}_{timestamp}.json"
    try:
        _resolve_max_delay(args)
        if args.mode == "compare":
            report = _run_compare(args, output)
        else:
            report = _run_single(args)
        _write_report(report, output)
    except (
        FileNotFoundError,
        RuntimeError,
        subprocess.CalledProcessError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"[benchmark] ERROR: {exc}", file=sys.stderr)
        return 2

    if args.mode != "compare":
        stats = report["measured_requests"]
        print(
            "[benchmark] "
            f"mean={stats['mean_ms']:.3f}ms "
            f"p50={stats['p50_ms']:.3f}ms "
            f"p95={stats['p95_ms']:.3f}ms "
            f"p99={stats['p99_ms']:.3f}ms "
            f"throughput={stats['throughput_requests_per_s']:.2f} req/s",
            flush=True,
        )
    else:
        print(
            "[benchmark] eager/accelerated mean speedup: "
            f"{report['speedup_eager_over_accelerated']['mean_speedup']:.3f}x",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
