#!/usr/bin/env python3
"""PSNR/SSIM evaluation for the Cosmos Predict 2.5 K6 Tree model.

The K6 model predicts all six delays in one packed latent ``[O,F1,...,F6]``.
This evaluator therefore uses the joint-delay validation dataset and
``decode_tree_branches``; the ordinary K1 ``eval_world_model.py`` entry point
is not semantically valid for this checkpoint.

Examples:

  # One-process smoke evaluation.
  CUDA_VISIBLE_DEVICES=0 python wm4vla/scripts/eval_cosmos_k6_tree.py run \
      --ckpt /path/to/iter_000020000/model_ema_bf16.pt \
      --data-root /path/to/lerobot/metaworld_mt50 \
      --t5-emb-path /path/to/metaworld_t5_embeddings.pkl \
      --tokenizer-vae-pth /path/to/lightvae.safetensors \
      --lightx2v-root /path/to/LightX2V \
      --samples-per-episode 1 \
      --output /path/to/eval/smoke.json

  # Shard a formal evaluation across N GPU processes, then aggregate.
  CUDA_VISIBLE_DEVICES=0 python wm4vla/scripts/eval_cosmos_k6_tree.py run \
      ... --num-shards 28 --shard-index 0 --output shard-000.json
  python wm4vla/scripts/eval_cosmos_k6_tree.py aggregate \
      --inputs 'shard-*.json' --output result.json
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from PIL import Image

try:
    from skimage.metrics import structural_similarity as _ssim
except ImportError:  # pragma: no cover - checked explicitly at runtime
    _ssim = None


EXPERIMENT = "ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning"
CONFIG_FILE = "wm4vla/configs/action_conditioned/config.py"
DELAYS = tuple(range(1, 7))
EVALUATION_CONTRACT = "cosmos-predict2p5-k6-tree-psnr-ssim-v1"


class EvaluationError(RuntimeError):
    """Raised when an evaluation contract is invalid."""


def compute_psnr(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute RGB uint8 PSNR in dB."""

    if pred.shape != target.shape or pred.dtype != np.uint8 or target.dtype != np.uint8:
        raise EvaluationError("PSNR inputs must be same-shaped RGB uint8 arrays")
    mse = float(np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2))
    if mse == 0.0:
        return math.inf
    return float(10.0 * math.log10(255.0**2 / mse))


def compute_ssim(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute channel-aware RGB uint8 SSIM."""

    if _ssim is None:
        raise EvaluationError("scikit-image is required for SSIM")
    if pred.shape != target.shape or pred.dtype != np.uint8 or target.dtype != np.uint8:
        raise EvaluationError("SSIM inputs must be same-shaped RGB uint8 arrays")
    return float(_ssim(pred, target, channel_axis=-1, data_range=255))


def tensor_to_uint8(frame: torch.Tensor) -> np.ndarray:
    """Convert one CHW frame in [-1,1] to HWC uint8."""

    if frame.ndim != 3 or frame.shape[0] != 3:
        raise EvaluationError(f"decoded frame must be CHW RGB, got {tuple(frame.shape)}")
    image = ((frame.detach().float().cpu() + 1.0) / 2.0).clamp(0.0, 1.0)
    return (image * 255.0).to(torch.uint8).permute(1, 2, 0).numpy()


def select_eval_windows(
    windows: Sequence[tuple[Path, int, int]],
    *,
    samples_per_episode: int,
    seed: int,
) -> list[tuple[int, Path, int, int]]:
    """Select deterministic start frames while preserving the training val split.

    ``windows`` is the dataset's ordered ``(file, episode, start_t)`` table.
    Selection matches the ordinary evaluator's per-episode ``random.sample``
    protocol, but returns dataset indices so the exact K6 dataset path is used.
    """

    if samples_per_episode < 1:
        raise EvaluationError("samples_per_episode must be positive")
    grouped: dict[tuple[Path, int], list[tuple[int, int]]] = {}
    for dataset_index, (file_path, episode_index, start_t) in enumerate(windows):
        grouped.setdefault((Path(file_path), int(episode_index)), []).append(
            (dataset_index, int(start_t))
        )

    rng = random.Random(seed)
    selected: list[tuple[int, Path, int, int]] = []
    for (file_path, episode_index), candidates in grouped.items():
        chosen = rng.sample(candidates, min(samples_per_episode, len(candidates)))
        for dataset_index, start_t in sorted(chosen, key=lambda pair: pair[1]):
            selected.append((dataset_index, file_path, episode_index, start_t))
    return selected


def shard_windows(
    selected: Sequence[tuple[int, Path, int, int]],
    *,
    num_shards: int,
    shard_index: int,
) -> list[tuple[int, Path, int, int]]:
    if num_shards < 1:
        raise EvaluationError("num_shards must be positive")
    if not 0 <= shard_index < num_shards:
        raise EvaluationError("shard_index must satisfy 0 <= shard_index < num_shards")
    return list(selected[shard_index::num_shards])


def summarize_records(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return per-delay count, mean, sample stddev, and standard error."""

    grouped: dict[int, dict[str, list[float]]] = {
        delay: {"psnr_db": [], "ssim": []} for delay in DELAYS
    }
    for record in records:
        delay = int(record["delay"])
        if delay not in grouped:
            raise EvaluationError(f"record has invalid delay {delay}")
        grouped[delay]["psnr_db"].append(float(record["psnr_db"]))
        grouped[delay]["ssim"].append(float(record["ssim"]))

    summary: dict[str, dict[str, Any]] = {}
    for delay in DELAYS:
        psnr = np.asarray(grouped[delay]["psnr_db"], dtype=np.float64)
        ssim = np.asarray(grouped[delay]["ssim"], dtype=np.float64)
        if psnr.size == 0:
            continue

        def stats(values: np.ndarray) -> tuple[float | str, float | None, float | None]:
            if np.isnan(values).any() or np.isneginf(values).any():
                raise EvaluationError("metric records contain NaN or negative infinity")
            if np.isposinf(values).any():
                return "inf", None, None
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
            sem = std / math.sqrt(values.size)
            return mean, std, sem

        psnr_mean, psnr_std, psnr_sem = stats(psnr)
        ssim_mean, ssim_std, ssim_sem = stats(ssim)
        summary[f"d={delay}"] = {
            "n": int(psnr.size),
            "psnr_db": psnr_mean,
            "psnr_std": psnr_std,
            "psnr_sem": psnr_sem,
            "ssim": ssim_mean,
            "ssim_std": ssim_std,
            "ssim_sem": ssim_sem,
        }
    return summary


def sha256_file(path: Path, block_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _path_from_env(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


def _add_path_argument(
    parser: argparse.ArgumentParser,
    flag: str,
    *,
    env_name: str,
    help_text: str,
) -> None:
    default = _path_from_env(env_name)
    parser.add_argument(
        flag,
        type=Path,
        default=default,
        required=default is None,
        help=f"{help_text}; may also be set with {env_name}",
    )


def _task_index_from_key(key: Any) -> int:
    if not isinstance(key, list) or len(key) != 1 or not isinstance(key[0], str):
        raise EvaluationError(f"unexpected dataset key: {key!r}")
    for component in key[0].split("/"):
        if component.startswith("task") and component[4:].isdigit():
            return int(component[4:])
    raise EvaluationError(f"dataset key has no task index: {key[0]!r}")


def _target_frames(item: dict[str, Any]) -> list[np.ndarray]:
    video = item.get("video")
    expected_prefix = (1, 6, 3, 5)
    if not isinstance(video, torch.Tensor) or video.dtype != torch.uint8:
        raise EvaluationError("K6 dataset video must be uint8")
    if video.ndim != 6 or tuple(video.shape[:4]) != expected_prefix:
        raise EvaluationError(
            f"K6 dataset video must start with {expected_prefix}, got {tuple(video.shape)}"
        )
    targets = []
    for branch in range(6):
        target = video[0, branch, :, 1]
        for repeated_frame in range(2, 5):
            if not torch.equal(target, video[0, branch, :, repeated_frame]):
                raise EvaluationError("K6 target repeat frames differ")
        targets.append(target.permute(1, 2, 0).numpy().copy())
    return targets


def _model_batch(item: dict[str, Any]) -> dict[str, Any]:
    """Move the exact dataset batch to CUDA without changing uint8 video."""

    batch: dict[str, Any] = {}
    for key, value in item.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.cuda(non_blocking=True)
        else:
            batch[key] = value
    batch["num_conditional_frames"] = 1
    return batch


def _build_payload(
    *,
    args: argparse.Namespace,
    checkpoint_sha256: str,
    total_selected_windows: int,
    shard_windows_count: int,
    records: list[dict[str, Any]],
    elapsed_seconds: float,
    complete: bool,
) -> dict[str, Any]:
    return {
        "contract": EVALUATION_CONTRACT,
        "complete": complete,
        "meta": {
            "checkpoint": str(args.ckpt.resolve()),
            "checkpoint_sha256": checkpoint_sha256,
            "data_root": str(args.data_root.resolve()),
            "t5_emb_path": str(args.t5_emb_path.resolve()),
            "tokenizer_backend": "lightvae",
            "tokenizer_vae_pth": str(args.tokenizer_vae_pth.resolve()),
            "lightx2v_root": str(args.lightx2v_root.resolve()),
            "experiment": EXPERIMENT,
            "val_ratio": 0.1,
            "split_seed": 0,
            "sample_seed": args.seed,
            "sampler_seed": args.sampler_seed,
            "samples_per_episode": args.samples_per_episode,
            "num_steps": args.num_steps,
            "guidance": 0.0,
            "delays": list(DELAYS),
            "max_windows": args.max_windows,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "total_selected_windows": total_selected_windows,
            "shard_windows": shard_windows_count,
            "elapsed_seconds": elapsed_seconds,
            "hostname": os.uname().nodename,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "summary": summarize_records(records),
        "records": records,
    }


def _validate_paths(args: argparse.Namespace) -> None:
    for label in ("ckpt", "t5_emb_path", "tokenizer_vae_pth"):
        path = getattr(args, label)
        if not path.is_file():
            raise EvaluationError(f"{label} is not a file: {path}")
    for label in ("data_root", "lightx2v_root"):
        path = getattr(args, label)
        if not path.is_dir():
            raise EvaluationError(f"{label} is not a directory: {path}")
    if _ssim is None:
        raise EvaluationError("scikit-image is not installed; refusing to omit SSIM")
    if args.checkpoint_sha256 is not None and (
        len(args.checkpoint_sha256) != 64
        or any(character not in "0123456789abcdef" for character in args.checkpoint_sha256)
    ):
        raise EvaluationError("checkpoint_sha256 must be 64 lowercase hexadecimal characters")


def run_evaluation(args: argparse.Namespace) -> None:
    _validate_paths(args)
    if args.output.exists() and not args.resume:
        raise EvaluationError(f"output already exists (pass --resume): {args.output}")

    from wm4vla.datasets.dataset_metaworld import MetaWorldDataset
    from wm4vla.inference.video2world import Video2WorldInference

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    dataset = MetaWorldDataset(
        data_root=str(args.data_root),
        max_delay=6,
        sampled_delay_min=1,
        sampled_delay_max=6,
        delay_normalization_max=6,
        val_ratio=0.1,
        mode="val",
        seed=0,
        t5_emb_path=str(args.t5_emb_path),
        task_indices=args.task_indices,
        image_size=256,
        joint_delay_tree=True,
        strict_indexing=True,
    )
    windows = dataset.windows
    selected = select_eval_windows(
        windows,
        samples_per_episode=args.samples_per_episode,
        seed=args.seed,
    )
    shard = shard_windows(
        selected,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    if args.max_windows is not None:
        shard = shard[: args.max_windows]
    if not shard:
        raise EvaluationError("this shard has no selected validation windows")

    checkpoint_sha256 = args.checkpoint_sha256 or sha256_file(args.ckpt)
    experiment_opts = [
        "tokenizer=wan2pt1_lightvae_tokenizer",
        f"model.config.tokenizer.vae_pth={args.tokenizer_vae_pth}",
        f"model.config.tokenizer.lightx2v_root={args.lightx2v_root}",
    ]
    inference = Video2WorldInference(
        experiment_name=EXPERIMENT,
        ckpt_path=str(args.ckpt),
        s3_credential_path="",
        context_parallel_size=1,
        config_file=CONFIG_FILE,
        experiment_opts=experiment_opts,
    )
    model = inference.model.eval()
    if not hasattr(model, "decode_tree_branches"):
        raise EvaluationError("loaded checkpoint is not a K6 Tree model")

    records: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    if args.resume and args.output.exists():
        previous = json.loads(args.output.read_text())
        if previous.get("contract") != EVALUATION_CONTRACT:
            raise EvaluationError("existing output has a different evaluation contract")
        previous_meta = previous.get("meta", {})
        expected = {
            "checkpoint_sha256": checkpoint_sha256,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "samples_per_episode": args.samples_per_episode,
            "num_steps": args.num_steps,
            "sample_seed": args.seed,
            "sampler_seed": args.sampler_seed,
            "max_windows": args.max_windows,
        }
        if any(previous_meta.get(key) != value for key, value in expected.items()):
            raise EvaluationError("existing output metadata does not match this run")
        records = list(previous.get("records", []))
        completed_ids = {str(record["sample_id"]) for record in records}

    started = time.perf_counter()
    evaluated_windows = len(completed_ids) // len(DELAYS)
    for ordinal, (dataset_index, file_path, episode_index, start_t) in enumerate(shard):
        sample_id = f"ep{episode_index:06d}-t{start_t:06d}"
        if all(f"{sample_id}-d{delay}" in completed_ids for delay in DELAYS):
            continue

        item = dataset[dataset_index]
        expected_window = windows[dataset_index]
        if (
            Path(expected_window[0]) != file_path
            or int(expected_window[1]) != episode_index
            or int(expected_window[2]) != start_t
        ):
            raise EvaluationError("dataset window index drift")
        targets = _target_frames(item)
        task_index = _task_index_from_key(item.get("__key__"))
        batch = _model_batch(item)

        sample_started = time.perf_counter()
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=True
        ):
            latents = model.generate_samples_from_batch(
                batch,
                n_sample=1,
                guidance=0.0,
                seed=args.sampler_seed,
                is_negative_prompt=False,
                num_steps=args.num_steps,
            )
            decoded = model.decode_tree_branches(latents)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - sample_started
        if decoded.ndim != 6 or tuple(decoded.shape[:3]) != (1, 6, 3):
            raise EvaluationError(
                f"decoded K6 branches must be [1,6,3,T,H,W], got {tuple(decoded.shape)}"
            )

        rows = []
        for branch, delay in enumerate(DELAYS):
            pred = tensor_to_uint8(decoded[0, branch, :, 1])
            target = targets[branch]
            metric_id = f"{sample_id}-d{delay}"
            if metric_id in completed_ids:
                continue
            rows.append(
                {
                    "sample_id": metric_id,
                    "dataset_key": item["__key__"][0],
                    "episode_file": str(file_path),
                    "episode_index": episode_index,
                    "source_frame_index": start_t,
                    "target_frame_index": start_t + delay,
                    "task_index": task_index,
                    "delay": delay,
                    "psnr_db": (
                        "inf"
                        if math.isinf(psnr_db := compute_psnr(pred, target))
                        else psnr_db
                    ),
                    "ssim": compute_ssim(pred, target),
                    "sampler_seed": args.sampler_seed,
                }
            )
            if args.save_images:
                args.save_images.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.hstack((pred, target))).save(
                    args.save_images / f"{metric_id}-pred-vs-target.png"
                )
        records.extend(rows)
        completed_ids.update(row["sample_id"] for row in rows)
        evaluated_windows += 1
        means = summarize_records(rows)

        def format_psnr(value: float | str) -> str:
            return value if isinstance(value, str) else f"{value:.3f}"

        compact = " ".join(
            f"d{delay}:P={format_psnr(means[f'd={delay}']['psnr_db'])},"
            f"S={means[f'd={delay}']['ssim']:.4f}"
            for delay in DELAYS
        )
        print(
            f"[k6-eval] shard={args.shard_index}/{args.num_shards} "
            f"window={evaluated_windows}/{len(shard)} {sample_id} "
            f"elapsed={elapsed:.2f}s {compact}",
            flush=True,
        )

        if evaluated_windows % args.write_every == 0:
            payload = _build_payload(
                args=args,
                checkpoint_sha256=checkpoint_sha256,
                total_selected_windows=len(selected),
                shard_windows_count=len(shard),
                records=records,
                elapsed_seconds=time.perf_counter() - started,
                complete=False,
            )
            atomic_write_json(args.output, payload)
        del item, batch, targets, latents, decoded
        if ordinal % 10 == 9:
            torch.cuda.empty_cache()

    payload = _build_payload(
        args=args,
        checkpoint_sha256=checkpoint_sha256,
        total_selected_windows=len(selected),
        shard_windows_count=len(shard),
        records=records,
        elapsed_seconds=time.perf_counter() - started,
        complete=True,
    )
    atomic_write_json(args.output, payload)
    print_summary(payload["summary"])
    print(f"[k6-eval] wrote {args.output}", flush=True)


def _expand_inputs(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = [Path(path) for path in glob.glob(pattern)]
        paths.extend(matches if matches else [Path(pattern)])
    unique = sorted(set(path.resolve() for path in paths))
    if not unique:
        raise EvaluationError("no shard inputs matched")
    return unique


def aggregate(args: argparse.Namespace) -> None:
    paths = _expand_inputs(args.inputs)
    reports = [json.loads(path.read_text()) for path in paths]
    for path, report in zip(paths, reports, strict=True):
        if report.get("contract") != EVALUATION_CONTRACT or not report.get("complete"):
            raise EvaluationError(f"shard is incomplete or has wrong contract: {path}")

    reference = reports[0]["meta"]
    stable_fields = (
        "checkpoint_sha256",
        "data_root",
        "t5_emb_path",
        "tokenizer_vae_pth",
        "experiment",
        "sample_seed",
        "sampler_seed",
        "samples_per_episode",
        "num_steps",
        "num_shards",
        "max_windows",
    )
    for path, report in zip(paths[1:], reports[1:], strict=True):
        if any(report["meta"].get(field) != reference.get(field) for field in stable_fields):
            raise EvaluationError(f"shard metadata differs: {path}")
    if reference["max_windows"] is not None:
        raise EvaluationError("--max-windows is for smoke tests; capped shards cannot be aggregated")

    expected_shards = int(reference["num_shards"])
    shard_indices = [int(report["meta"]["shard_index"]) for report in reports]
    if sorted(shard_indices) != list(range(expected_shards)):
        raise EvaluationError(
            f"expected shard indices 0..{expected_shards - 1}, got {sorted(shard_indices)}"
        )
    records = [record for report in reports for record in report["records"]]
    sample_ids = [str(record["sample_id"]) for record in records]
    if len(sample_ids) != len(set(sample_ids)):
        raise EvaluationError("duplicate samples across shards")
    expected_records = int(reference["total_selected_windows"]) * len(DELAYS)
    if len(records) != expected_records:
        raise EvaluationError(
            f"expected {expected_records} metric records, got {len(records)}"
        )

    per_task: dict[str, dict[str, Any]] = {}
    task_records: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        task_records[int(record["task_index"])].append(record)
    for task_index, rows in sorted(task_records.items()):
        per_task[f"task{task_index}"] = summarize_records(rows)

    output = {
        "contract": EVALUATION_CONTRACT,
        "complete": True,
        "meta": {
            **{field: reference[field] for field in stable_fields},
            "checkpoint": reference["checkpoint"],
            "delays": list(DELAYS),
            "total_selected_windows": reference["total_selected_windows"],
            "source_shards": [str(path) for path in paths],
        },
        "summary": summarize_records(records),
        "summary_per_task": per_task,
        "records": sorted(
            records,
            key=lambda row: (
                int(row["episode_index"]),
                int(row["source_frame_index"]),
                int(row["delay"]),
            ),
        ),
    }
    atomic_write_json(args.output, output)
    print_summary(output["summary"])
    print(f"[k6-eval] aggregated {len(paths)} shards into {args.output}", flush=True)


def print_summary(summary: dict[str, dict[str, Any]]) -> None:
    print("delay       n    PSNR(dB)   PSNR_SEM       SSIM   SSIM_SEM")
    for delay in DELAYS:
        row = summary.get(f"d={delay}")
        if row is None:
            continue
        psnr = row["psnr_db"]
        psnr_text = f"{psnr:11.4f}" if isinstance(psnr, float) else f"{psnr:>11}"
        psnr_sem = row["psnr_sem"]
        psnr_sem_text = (
            f"{psnr_sem:10.4f}" if isinstance(psnr_sem, float) else f"{'-':>10}"
        )
        print(
            f"d={delay:<2} {row['n']:8d} {psnr_text} "
            f"{psnr_sem_text} {row['ssim']:10.6f} {row['ssim_sem']:10.6f}"
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="evaluate one GPU shard")
    run.add_argument("--ckpt", type=Path, required=True)
    run.add_argument(
        "--checkpoint-sha256",
        default=None,
        help="Preflight-verified checkpoint SHA256 (avoids rehashing on every GPU shard)",
    )
    _add_path_argument(
        run,
        "--data-root",
        env_name="METAWORLD_DATA_ROOT",
        help_text="MetaWorld LeRobot dataset root",
    )
    _add_path_argument(
        run,
        "--t5-emb-path",
        env_name="METAWORLD_T5_EMB_PATH",
        help_text="precomputed MetaWorld T5 embedding pickle",
    )
    _add_path_argument(
        run,
        "--tokenizer-vae-pth",
        env_name="LIGHTVAE_PTH",
        help_text="LightVAE checkpoint used by training",
    )
    _add_path_argument(
        run,
        "--lightx2v-root",
        env_name="LIGHTX2V_ROOT",
        help_text="LightX2V checkout root",
    )
    run.add_argument("--samples-per-episode", type=int, default=20)
    run.add_argument("--num-steps", type=int, default=35)
    run.add_argument("--seed", type=int, default=42, help="validation window sample seed")
    run.add_argument("--sampler-seed", type=int, default=42)
    run.add_argument("--task-indices", type=int, nargs="+", default=None)
    run.add_argument("--num-shards", type=int, default=1)
    run.add_argument("--shard-index", type=int, default=0)
    run.add_argument("--max-windows", type=int, default=None, help="smoke-test cap")
    run.add_argument("--write-every", type=int, default=5)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--save-images", type=Path, default=None)
    run.add_argument("--resume", action="store_true")
    run.set_defaults(func=run_evaluation)

    aggregate_parser = subparsers.add_parser("aggregate", help="merge all shard reports")
    aggregate_parser.add_argument("--inputs", nargs="+", required=True)
    aggregate_parser.add_argument("--output", type=Path, required=True)
    aggregate_parser.set_defaults(func=aggregate)
    args = parser.parse_args(argv)
    if getattr(args, "num_steps", 1) < 1:
        parser.error("--num-steps must be positive")
    if getattr(args, "write_every", 1) < 1:
        parser.error("--write-every must be positive")
    if getattr(args, "max_windows", None) is not None and args.max_windows < 1:
        parser.error("--max-windows must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    main()
