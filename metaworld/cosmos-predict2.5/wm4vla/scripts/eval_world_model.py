#!/usr/bin/env python3
"""eval_world_model.py

离线评估训练好的 PI-LIBERO / LIBERO / MetaWorld World Model（model_ema_bf16.pt）。

评估协议：
  - 数据集：默认使用 val split（seed=0, val_ratio=0.1）
  - 对 `physical-intelligence/libero` 的 benchmark / task 子集评估，
    会先过滤子集再 split，以对齐 `lerobot` 对应子集的评估集
  - 支持 `physical-intelligence/libero`（pi_libero）、LeRobot LIBERO、MetaWorld parquet schema
  - 支持按 benchmark（all / libero_10 / libero_goal / libero_object / libero_spatial）
    以及 task_indices 过滤
  - 支持按 task_indices 过滤，用于单任务快速评估
  - 默认评估 LIBERO d ∈ {0, 1, ..., 8}，MetaWorld d ∈ {5, ..., 12}，
    也可通过 --delays 指定
  - 每个 val episode 随机抽取 20 个 start_t
  - 指标：PSNR、SSIM（LIBERO: cam1 + cam2 分别统计，再求平均；MetaWorld: 单相机）
  - 可选：LPIPS（需要 pip install lpips）

视频帧布局（强配对 batch，5 帧，state_t=2）：
  Batch 0:
    Frame 0    : cam1_t          ← conditioning latent 0（第三视角）
    Frames 1–4 : zeros           ← 待预测 cam1（latent 1）
  Batch 1:
    Frame 0    : cam2_t          ← conditioning latent 0（腕部）
    Frames 1–4 : zeros           ← 待预测 cam2（latent 1）

文本条件：使用 tasks.jsonl 中的真实任务描述。
  若提供 --t5-emb-path，直接使用预计算嵌入（避免在线加载 T5-11B）；
  否则通过 Video2WorldInference 在线编码 prompt 字符串。

用法：
  # 评估单任务（task 0）
  python scripts/eval_world_model.py \\
      --ckpt /path/to/model_ema_bf16.pt \\
      --task-indices 0 \\
      --experiment ac_libero_lerobot_256_pixels_2b_task0 \\
      [--t5-emb-path lerobot/.../meta/t5_embeddings.pkl] \\
      [--num-steps 10] \\
      [--samples-per-episode 20] \\
      [--output outputs/eval_wm/task0.json]

CUDA_VISIBLE_DEVICES=0 python scripts/eval_world_model.py \
    --ckpt ./outputs/cosmos-predict-output/one_for_all/pi_libero_all/16000/model_ema_bf16.pt \
    --experiment ac_pi_libero_256_pixels_2b_10 \
    --t5-emb-path ./data/physical-intelligence/libero/meta/t5_embeddings.pkl \
    --num-steps 35 \
    --samples-per-episode 5 \
    --save-images ./outputs/eval_wm/pi_libero_10_test_one_for_all_16000/result_images \
    --output ./outputs/eval_wm/pi_libero_10_test_one_for_all_16000/result.json

  # 评估全部 10 个任务
  python scripts/eval_world_model.py \\
      --ckpt /path/to/model_ema_bf16.pt \\
      --experiment ac_libero_lerobot_256_pixels_2b \\
      [--output outputs/eval_wm/all_tasks.json]

python scripts/eval_world_model.py \
    --ckpt .../model_ema_bf16.pt \
    --task-indices 0 \
    --num-steps 35 \
    --output outputs/eval_wm/task0.json


CUDA_VISIBLE_DEVICES=1 python scripts/eval_world_model.py \
    --ckpt ../cosmos-predict2.5/outputs/wm-output/single/libero-spatial_task0/6000/libero-10_task01/10000/model_ema_bf16.pt \
    --task-indices 0 1 \
    --experiment ac_libero_lerobot_256_pixels_2b_task01 \
    --t5-emb-path ./data/lerobot--libero_10_image@v2.0/meta/t5_embeddings.pkl \
    --output outputs/eval_wm/task01.json


注意：需要在 cosmos-predict2.5 根目录下执行，或者把根目录加入 PYTHONPATH。
"""

import argparse
import io
import json
import os
import pathlib
import pickle
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import torch
from PIL import Image

from wm4vla.conditioning import normalize_delay_scalar, pack_masked_action_sequence
from wm4vla.configs.wm_conditioning import (
    BYPASS_WM_WHEN_DELAY_ZERO,
    DEFAULT_EVAL_DELAYS,
    INFER_DELAY_MAX,
    METAWORLD_DEFAULT_EVAL_DELAYS,
    METAWORLD_INFER_DELAY_MAX,
)
from wm4vla.datasets.dataset_pi_libero import PI_LIBERO_BENCHMARK_TASKS

# ── 可选依赖（不影响主要指标）──────────────────────────────────────────────
try:
    from skimage.metrics import structural_similarity as _ssim_fn
    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False
    print("[warn] skimage not found; SSIM will be skipped. pip install scikit-image")

try:
    import lpips as _lpips_lib
    _HAS_LPIPS = True
except ImportError:
    _HAS_LPIPS = False
    print("[warn] lpips not found; LPIPS will be skipped. pip install lpips")


# ── 常量（与训练/数据集一致）───────────────────────────────────────────────
_COLUMN_CANDIDATES = {
    "cam1": ("image", "observation.images.image", "observation.image"),
    "cam2": ("wrist_image", "observation.images.wrist_image"),
    "action": ("actions", "action"),
}

_DEFAULT_PI_LIBERO_DATA_ROOT = os.environ.get(
    "PI_LIBERO_DATA_ROOT",
    #"LEROBOT_LIBERO_DATA_ROOT",
    "./data/physical-intelligence/libero",
)
_DEFAULT_METAWORLD_DATA_ROOT = os.environ.get(
    "METAWORLD_DATA_ROOT",
    "./data/metaworld_mt50",
)
_DEFAULT_EXPERIMENT = "ac_pi_libero_256_pixels_2b_all"
#_DEFAULT_EXPERIMENT = "ac_libero_lerobot_256_pixels_2b"
_EXPERIMENT_TO_BENCHMARK = {
    "ac_pi_libero_256_pixels_2b_all": None,
    "ac_pi_libero_256_pixels_2b_10": "libero_10",
    "ac_pi_libero_256_pixels_2b_goal": "libero_goal",
    "ac_pi_libero_256_pixels_2b_object": "libero_object",
    "ac_pi_libero_256_pixels_2b_spatial": "libero_spatial",
    # 兼容旧实验名，避免脚本回归。
    "ac_libero_lerobot_256_pixels_2b": None,
    "ac_libero_lerobot_256_pixels_2b_task0": None,
    "ac_libero_lerobot_256_pixels_2b_task01": None,
    "ac_metaworld_mt50_256_pixels_2b": None,
    "ac_metaworld_mt50_256_pixels_2b_task0": None,
}
_CONFIG_FILE      = "wm4vla/configs/action_conditioned/config.py"
_NUM_LATENT_COND  = 1    # state_t=2 → 1 conditioning latent frame
_NUM_VIDEO_FRAMES = 5    # 1 + (2-1)×4 = 5 pixel frames
_RESOLUTION       = "256,256"
_MAX_DELAY        = INFER_DELAY_MAX
_BILINEAR = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR


# ══════════════════════════════════════════════════════════════════════════════
# 图像解码 / 编码工具
# ══════════════════════════════════════════════════════════════════════════════

def _is_metaworld_experiment(experiment_name: str) -> bool:
    return experiment_name.startswith("ac_metaworld_")


def _default_data_root_for_experiment(experiment_name: str) -> str:
    if _is_metaworld_experiment(experiment_name):
        return _DEFAULT_METAWORLD_DATA_ROOT
    return _DEFAULT_PI_LIBERO_DATA_ROOT


def _decode_image(cell, image_size: Optional[int] = None) -> np.ndarray:
    """LeRobot v2.0 parquet 图像列 → (H, W, 3) uint8。"""
    if isinstance(cell, dict):
        raw = cell.get("bytes") or cell.get("path")
        if isinstance(raw, (bytes, bytearray)):
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            if image_size is not None and image.size != (image_size, image_size):
                image = image.resize((image_size, image_size), _BILINEAR)
            return np.array(image)
    raise TypeError(f"Unexpected image cell type: {type(cell)}")


def _uint8_to_float(img: np.ndarray) -> np.ndarray:
    """uint8 [0,255] → float32 [0,1]。"""
    return img.astype(np.float32) / 255.0


def _tensor_to_uint8(t: torch.Tensor) -> np.ndarray:
    """(C, H, W) float in [-1, 1] → (H, W, 3) uint8。"""
    img = ((t.float() + 1.0) / 2.0).clamp(0, 1)  # → [0, 1]
    img = (img * 255.0).to(torch.uint8)
    return img.permute(1, 2, 0).cpu().numpy()  # → (H, W, 3)


def resolve_episode_schema(columns: Sequence[str], single_view: bool = False) -> Dict[str, str]:
    """Infer camera/action column names for either PI-LIBERO or LeRobot LIBERO parquet."""
    resolved: Dict[str, str] = {}
    available = set(columns)
    logical_names = ("cam1", "action") if single_view else tuple(_COLUMN_CANDIDATES)
    for logical_name in logical_names:
        candidates = _COLUMN_CANDIDATES[logical_name]
        for candidate in candidates:
            if candidate in available:
                resolved[logical_name] = candidate
                break
        else:
            raise KeyError(
                f"Missing required column for {logical_name!r}. "
                f"Tried {candidates}, available columns: {sorted(available)}"
            )
    return resolved


def resolve_task_filter(
    benchmark: Optional[str],
    task_indices: Optional[Sequence[int]],
) -> Optional[set[int]]:
    """Combine benchmark-level and explicit task filtering."""
    benchmark_tasks = None
    if benchmark is not None:
        if benchmark not in PI_LIBERO_BENCHMARK_TASKS:
            valid = ", ".join(["all", *sorted(PI_LIBERO_BENCHMARK_TASKS)])
            raise ValueError(f"Unknown benchmark {benchmark!r}; valid: {valid}")
        benchmark_tasks = set(PI_LIBERO_BENCHMARK_TASKS[benchmark])

    explicit_tasks = set(int(t) for t in task_indices) if task_indices is not None else None
    if benchmark_tasks is None:
        return explicit_tasks
    if explicit_tasks is None:
        return benchmark_tasks
    return benchmark_tasks & explicit_tasks


def resolve_experiment_and_filter(
    experiment: Optional[str],
    benchmark: Optional[str],
    task_indices: Optional[Sequence[int]],
) -> tuple[str, Optional[str], Optional[List[int]]]:
    """Resolve experiment / benchmark / task subset into a consistent evaluation config."""
    experiment_name = experiment or _DEFAULT_EXPERIMENT
    if experiment_name not in _EXPERIMENT_TO_BENCHMARK:
        valid = ", ".join(sorted(_EXPERIMENT_TO_BENCHMARK))
        raise ValueError(
            f"Unsupported experiment {experiment_name!r}. "
            f"Supported experiments: {valid}"
        )

    inferred_benchmark = _EXPERIMENT_TO_BENCHMARK[experiment_name]
    if benchmark == "all":
        benchmark = None
    if inferred_benchmark is not None and benchmark is not None and inferred_benchmark != benchmark:
        raise ValueError(
            f"Experiment {experiment_name} expects benchmark={inferred_benchmark!r}, "
            f"but got --benchmark {benchmark!r}"
        )

    effective_benchmark = inferred_benchmark if inferred_benchmark is not None else benchmark
    task_filter = resolve_task_filter(effective_benchmark, task_indices)
    if task_filter is not None and len(task_filter) == 0:
        raise ValueError(
            f"No tasks left after combining benchmark={effective_benchmark!r} "
            f"and task_indices={list(task_indices)}"
        )
    resolved_task_indices = sorted(task_filter) if task_filter is not None else None
    return experiment_name, effective_benchmark, resolved_task_indices


def build_action_inputs(
    action_rows: np.ndarray,
    delay: int,
    batch_size: int,
    max_delay: int = _MAX_DELAY,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack the action prefix and global delay scalar for inference."""
    packed = pack_masked_action_sequence(
        actions=action_rows,
        delay=delay,
        chunk_len=max_delay,
    )
    delay_scalar = normalize_delay_scalar(delay=delay, max_delay=max_delay)
    action = torch.from_numpy(packed).float().unsqueeze(0).repeat(batch_size, 1, 1)
    delay_tensor = torch.from_numpy(delay_scalar).float().unsqueeze(0).repeat(batch_size, 1)
    return action, delay_tensor


# ══════════════════════════════════════════════════════════════════════════════
# 指标计算
# ══════════════════════════════════════════════════════════════════════════════

def compute_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    """(H, W, 3) uint8 → PSNR (dB)。"""
    mse = np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def compute_ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    """(H, W, 3) uint8 → SSIM ∈ [0, 1]。需要 skimage。"""
    if not _HAS_SKIMAGE:
        return float("nan")
    return float(_ssim_fn(pred, gt, channel_axis=-1, data_range=255))


# ══════════════════════════════════════════════════════════════════════════════
# Val 数据集采样（与训练一致）
# ══════════════════════════════════════════════════════════════════════════════

def load_task_descriptions(data_root: str) -> Dict[int, str]:
    """
    从 tasks.jsonl 读取 task_index → language_instruction 映射。

    Returns:
        {task_index: description_string}
    """
    tasks_file = pathlib.Path(data_root) / "meta" / "tasks.jsonl"
    if not tasks_file.exists():
        print(f"[warn] tasks.jsonl not found at {tasks_file}. Will use generic prompts.")
        return {}
    task_map: Dict[int, str] = {}
    with open(tasks_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            idx = int(obj.get("task_index", obj.get("index", -1)))
            desc = obj.get("task", obj.get("language_instruction", obj.get("description", "")))
            if idx >= 0 and desc:
                task_map[idx] = desc
    print(f"[data] Loaded {len(task_map)} task descriptions from tasks.jsonl")
    return task_map


def load_t5_embeddings(t5_emb_path: str) -> Optional[Dict[str, torch.Tensor]]:
    """
    加载预计算的 T5 embeddings（pkl 格式）。

    Returns:
        {task_index_str: tensor (512, 1024)} 或 None（若文件不存在）
    """
    p = pathlib.Path(t5_emb_path)
    if not p.exists():
        print(f"[warn] T5 embedding file not found: {p}. Will use online encoding.")
        return None
    with open(p, "rb") as f:
        emb_dict = pickle.load(f)
    print(f"[data] Loaded T5 embeddings for {len(emb_dict)} tasks from {p}")
    return emb_dict


def limit_episode_samples(
    episode_samples: Sequence[tuple],
    max_samples: Optional[int],
    seed: int,
) -> List[tuple]:
    """Select a deterministic, episode-balanced global sample subset."""
    if max_samples is None:
        return list(episode_samples)
    if max_samples < 1:
        raise ValueError(f"max_samples must be positive, got {max_samples}")

    total_samples = sum(len(item[3]) for item in episode_samples)
    if total_samples <= max_samples:
        return list(episode_samples)

    rng = random.Random(seed)
    episode_positions = list(range(len(episode_samples)))
    rng.shuffle(episode_positions)

    starts_by_episode: Dict[int, List[int]] = defaultdict(list)
    remaining = max_samples
    for episode_position in episode_positions:
        starts = episode_samples[episode_position][3]
        if len(starts) <= remaining:
            starts_by_episode[episode_position].extend(starts)
            remaining -= len(starts)
        if remaining == 0:
            break

    if remaining:
        candidates = [
            (episode_position, start_t)
            for episode_position in episode_positions
            if episode_position not in starts_by_episode
            for start_t in episode_samples[episode_position][3]
        ]
        for episode_position, start_t in rng.sample(candidates, remaining):
            starts_by_episode[episode_position].append(start_t)

    return [
        (item[0], item[1], item[2], sorted(starts_by_episode[episode_position]))
        for episode_position, item in enumerate(episode_samples)
        if episode_position in starts_by_episode
    ]


def build_val_episode_samples(
    data_root: str,
    val_ratio: float = 0.1,
    split_seed: int = 0,
    max_delay: int = 5,
    samples_per_episode: int = 20,
    sample_seed: int = 42,
    benchmark: Optional[str] = None,
    task_indices: Optional[Sequence[int]] = None,
    dataset_kind: str = "libero",
    max_samples: Optional[int] = None,
) -> List[tuple]:
    """
    构建 val episode 采样表，返回 val 集。

    Args:
        task_indices: 若指定，只保留 task_index 在此列表中的 episode（单任务评估）。
                      None 表示使用全部 val episodes。
        max_samples: 全局最多保留的 (episode, start_t) 窗口数。采样仍先按
                     ``samples_per_episode`` 执行，再确定性随机选取全局子集。

    Returns:
        list of (parquet_file_path, episode_index_or_none, task_index, [start_t, ...]) per episode
    """
    data_dir = pathlib.Path(data_root) / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    task_filter = resolve_task_filter(benchmark=benchmark, task_indices=task_indices)

    if dataset_kind == "metaworld":
        all_files = sorted(data_dir.glob("chunk-*/*.parquet"))
        if not all_files:
            raise FileNotFoundError(f"No MetaWorld parquet files in {data_dir}/chunk-*")

        episode_infos = []
        for fp in all_files:
            df_meta = pd.read_parquet(fp, columns=["episode_index", "frame_index", "task_index"])
            for ep_index, ep_df in df_meta.groupby("episode_index", sort=False):
                ep_task = int(ep_df["task_index"].iloc[0])
                episode_infos.append((fp, int(ep_index), ep_task, len(ep_df)))

        rng_split = np.random.default_rng(split_seed)
        perm = rng_split.permutation(len(episode_infos))
        n_val = max(1, int(len(episode_infos) * val_ratio))
        val_set = set(perm[:n_val].tolist())

        val_infos = [
            info for i, info in enumerate(episode_infos)
            if i in val_set and (task_filter is None or info[2] in task_filter)
        ]
        print(
            f"[data] MetaWorld total episodes: {len(episode_infos)}, "
            f"val episodes: {len(val_infos)}"
        )
        if task_filter is not None:
            print(f"[data] MetaWorld task filter: {sorted(task_filter)}")

        rng_sample = random.Random(sample_seed)
        result = []
        for file_path, ep_index, ep_task_index, T in val_infos:
            valid_starts = list(range(T - max_delay))
            if not valid_starts:
                print(f"[warn] Episode {ep_index} too short (T={T}), skipped")
                continue
            chosen = rng_sample.sample(valid_starts, min(samples_per_episode, len(valid_starts)))
            result.append((file_path, ep_index, ep_task_index, sorted(chosen)))

        result = limit_episode_samples(result, max_samples, sample_seed)

        total_windows = sum(len(s) for _, _, _, s in result)
        print(f"[data] {len(result)} val episodes, {total_windows} sampled windows")
        if max_samples is not None:
            print(f"[data] max_samples={max_samples}; selected_windows={total_windows}")
        return result

    all_files = sorted(data_dir.glob("chunk-*/episode_*.parquet"))
    if not all_files:
        raise FileNotFoundError(f"No episode parquet files in {data_dir}/chunk-*")

    # physical-intelligence/libero 是 40-task 合并集。若在这里直接沿用
    # “先对全集 split，再按 benchmark 过滤”的逻辑，评到 libero_10 时拿到的
    # episode 子集会和 lerobot--libero_10_image 的 val split 不一致。
    #
    # 为了让 pi_libero_10 与 lerobot_libero_10 在评估时对齐到同一批
    # 10-task episode，这里对 PI benchmark / task 子集采用“先过滤、后切分”。
    data_root_str = str(pathlib.Path(data_root))
    align_subset_before_split = (
        task_filter is not None
        and "physical-intelligence/libero" in data_root_str
    )
    split_candidates = all_files
    if align_subset_before_split:
        filtered = []
        for fp in all_files:
            try:
                df_task = pd.read_parquet(fp, columns=["task_index"])
                ep_task = int(df_task["task_index"].iloc[0])
                if ep_task in task_filter:
                    filtered.append(fp)
            except Exception as e:
                print(f"[warn] Failed to read task_index from {fp.name}: {e}")
        print(
            f"[data] Using subset-aligned split for PI LIBERO: "
            f"benchmark={benchmark!r}, task_indices={sorted(task_filter)} -> "
            f"{len(filtered)}/{len(all_files)} candidate episodes before val split"
        )
        split_candidates = filtered

    if not split_candidates:
        raise RuntimeError(
            f"No candidate episodes found after applying benchmark={benchmark!r}, "
            f"task_indices={sorted(task_filter) if task_filter is not None else None}"
        )

    # ── episode-level val split ───────────────────────────────────────────────
    rng_split = np.random.default_rng(split_seed)
    perm = rng_split.permutation(len(split_candidates))
    n_val = max(1, int(len(split_candidates) * val_ratio))
    val_set = set(perm[:n_val].tolist())

    val_files = [split_candidates[i] for i in range(len(split_candidates)) if i in val_set]
    print(
        f"[data] Total split candidates: {len(split_candidates)}, "
        f"val episodes: {len(val_files)}"
    )

    # 非 PI 子集对齐模式仍保留旧行为：先 split，再按 task 过滤。
    if task_filter is not None and not align_subset_before_split:
        filtered = []
        for fp in val_files:
            try:
                df_task = pd.read_parquet(fp, columns=["task_index"])
                ep_task = int(df_task["task_index"].iloc[0])
                if ep_task in task_filter:
                    filtered.append(fp)
            except Exception as e:
                print(f"[warn] Failed to read task_index from {fp.name}: {e}")
        print(f"[data] After filtering benchmark={benchmark!r}, task_indices={sorted(task_filter)}: "
              f"{len(filtered)}/{len(val_files)} val episodes kept")
        val_files = filtered

    # ── 对每个 val episode 构建合法 start_t 列表，随机采样 ──────────────────
    rng_sample = random.Random(sample_seed)
    result = []
    for file_path in sorted(val_files):
        df_meta = pd.read_parquet(file_path, columns=["frame_index", "task_index"])
        T = len(df_meta)
        ep_task_index = int(df_meta["task_index"].iloc[0])
        # 合法 start_t：start_t + max_delay ≤ T - 1  →  start_t ≤ T - max_delay - 1
        valid_starts = list(range(T - max_delay))
        if not valid_starts:
            print(f"[warn] Episode {file_path.name} too short (T={T}), skipped")
            continue
        chosen = rng_sample.sample(valid_starts, min(samples_per_episode, len(valid_starts)))
        result.append((file_path, None, ep_task_index, sorted(chosen)))

    result = limit_episode_samples(result, max_samples, sample_seed)

    total_windows = sum(len(s) for _, _, _, s in result)
    print(f"[data] {len(result)} val episodes, {total_windows} sampled windows")
    if max_samples is not None:
        print(f"[data] max_samples={max_samples}; selected_windows={total_windows}")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# 构建 WM 输入视频张量（强配对 batch，5 帧布局，state_t=2）
# ══════════════════════════════════════════════════════════════════════════════

def build_input_video(cam1_t: np.ndarray, cam2_t: Optional[np.ndarray] = None) -> torch.Tensor:
    """
    构建 WM 输入的 5 帧视频张量（uint8，值域 [0, 255]）。

    双相机帧布局（与 dataset_lerobot_libero.py 完全一致，state_t=2）：
      Batch 0:
        Frame 0    : cam1_t    ← conditioning latent 0
        Frames 1–4 : zeros     ← 待预测 cam1_{t+d}（latent 1）
      Batch 1:
        Frame 0    : cam2_t    ← conditioning latent 0
        Frames 1–4 : zeros     ← 待预测 cam2_{t+d}（latent 1）

    Returns:
        [V, 3, 5, H, W] uint8 tensor（CPU），V=1 或 2。
    """
    H, W = cam1_t.shape[:2]
    blank = np.zeros((H, W, 3), dtype=np.uint8)

    cam1_frames = np.stack([cam1_t, blank, blank, blank, blank], axis=0)
    if cam2_t is None:
        frames = cam1_frames[None]  # [1, 5, H, W, 3]
    else:
        cam2_frames = np.stack([cam2_t, blank, blank, blank, blank], axis=0)
        frames = np.stack([cam1_frames, cam2_frames], axis=0)  # [2, 5, H, W, 3]

    video = torch.from_numpy(frames).permute(0, 4, 1, 2, 3)
    return video


# ══════════════════════════════════════════════════════════════════════════════
# 主评估流程
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── 解析评估模式 ──────────────────────────────────────────────────────────
    raw_task_indices: Optional[List[int]] = (
        [int(t) for t in args.task_indices] if args.task_indices else None
    )
    experiment_name, benchmark_name, task_indices = resolve_experiment_and_filter(
        experiment=args.experiment,
        benchmark=args.benchmark,
        task_indices=raw_task_indices,
    )
    dataset_kind = "metaworld" if _is_metaworld_experiment(experiment_name) else "libero"
    single_view = dataset_kind == "metaworld"
    eval_max_delay = METAWORLD_INFER_DELAY_MAX if single_view else _MAX_DELAY
    default_eval_delays = METAWORLD_DEFAULT_EVAL_DELAYS if single_view else DEFAULT_EVAL_DELAYS

    # ── 1. 加载 WM ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("加载 World Model …")
    print(f"  ckpt        : {args.ckpt}")
    print(f"  experiment  : {experiment_name}")
    print(f"  dataset     : {dataset_kind}")
    print(f"  benchmark   : {benchmark_name if benchmark_name is not None else 'all'}")
    print(f"  task_indices: {task_indices if task_indices is not None else 'all'}")
    print(f"{'='*60}\n")

    from wm4vla.inference.video2world import Video2WorldInference, resolve_tokenizer_overrides

    tokenizer_backend, tokenizer_vae_pth, experiment_opts = resolve_tokenizer_overrides(
        tokenizer_backend=args.tokenizer_backend,
        tokenizer_vae_pth=args.tokenizer_vae_pth,
        lightx2v_root=args.lightx2v_root,
        use_lightvae=args.use_lightvae,
        lightvae_pth=args.lightvae_pth,
        experiment_opts=args.experiment_opts,
    )
    if tokenizer_backend == "lightvae":
        print(f"[info] Tokenizer backend=lightvae, overrides: {experiment_opts}")
    elif experiment_opts:
        print(f"[info] Tokenizer backend=wan2pt1, overrides: {experiment_opts}")
    if tokenizer_backend != "lightvae" and args.lightx2v_root:
        print("[warn] --lightx2v-root is ignored when tokenizer backend is wan2pt1")

    wm = Video2WorldInference(
        experiment_name=experiment_name,
        ckpt_path=str(args.ckpt),
        s3_credential_path="",
        context_parallel_size=1,
        config_file=_CONFIG_FILE,
        experiment_opts=experiment_opts,
    )
    wm.model.eval()

    # ── 2. 可选：LPIPS 损失网络 ────────────────────────────────────────────
    lpips_fn = None
    if _HAS_LPIPS:
        lpips_fn = _lpips_lib.LPIPS(net="alex").cuda().eval()
        print("[info] LPIPS (AlexNet) loaded.")

    # ── 3. 加载任务描述 & T5 嵌入 ────────────────────────────────────────────
    data_root = args.data_root or _default_data_root_for_experiment(experiment_name)
    task_descriptions = load_task_descriptions(data_root)

    # generate_vid2world 内部调用 get_text_embedding(prompt)（全局单例）。
    # 优先使用预计算 pkl：直接查表返回 tensor，完全不需要加载 T5-11B 模型（42 GB）。
    # 若未提供 --t5-emb-path，则回退到加载本地/在线 T5-11B。
    import cosmos_predict2._src.predict2.inference.get_t5_emb as _t5_module
    from cosmos_predict2._src.predict2.inference.get_t5_emb import CosmosT5TextEncoder

    # 加载预计算嵌入 pkl：key = 任务描述字符串, value = tensor (1, 512, 1024)
    t5_emb_by_str: Dict[str, torch.Tensor] = {}
    if args.t5_emb_path:
        emb_dict = load_t5_embeddings(args.t5_emb_path)
        if emb_dict is not None:
            for k, v in emb_dict.items():
                t5_emb_by_str[str(k)] = torch.as_tensor(v, dtype=torch.float32)
            print(f"[info] 预计算 T5 嵌入已加载：{len(t5_emb_by_str)} 个任务")

    if t5_emb_by_str:
        # 用预计算缓存伪装成 CosmosT5TextEncoder，generate_vid2world 无感知
        class _CachedT5Encoder:
            """从预计算 pkl 查表，跳过在线 T5 编码。"""
            def __init__(self, cache: Dict[str, torch.Tensor]):
                self._cache = cache
                self.text_encoder = self   # 满足 offload 代码路径

            def encode_prompts(self, prompts, max_length=512, return_mask=False):
                if isinstance(prompts, str):
                    prompts = [prompts]
                embeddings = []
                for key in prompts:
                    if key not in self._cache:
                        emb = torch.zeros(1, max_length, 1024, dtype=torch.float32, device="cuda")
                    else:
                        emb = self._cache[key].to("cuda")
                    embeddings.append(emb.squeeze(0))
                emb = torch.stack(embeddings, dim=0)
                if return_mask:
                    mask = torch.ones(emb.shape[:2], dtype=torch.bool, device="cuda")
                    return emb, mask
                return emb

            # offload 相关方法（空实现，不报错）
            def to(self, device): return self
            def __call__(self, *a, **kw): return self.encode_prompts(*a, **kw)

        _t5_module.cosmos_encoder = _CachedT5Encoder(t5_emb_by_str)
        print("[info] 已用预计算嵌入替换全局 T5 编码器，推理不需加载 T5-11B")
    else:
        # 没有预计算嵌入：回退加载 T5-11B（本地路径优先）
        if _t5_module.cosmos_encoder is None:
            t5_model_path = getattr(args, "t5_model", None)
            local_path = pathlib.Path(t5_model_path) if t5_model_path else None
            if local_path is not None and local_path.is_dir():
                print(f"[info] 加载 T5-11B（本地）: {local_path}")
                _t5_module.cosmos_encoder = CosmosT5TextEncoder(
                    model_name=str(local_path), device="cuda", local_files_only=True
                )
            else:
                print("[info] 加载 T5-11B（在线）: google-t5/t5-11b …")
                _t5_module.cosmos_encoder = CosmosT5TextEncoder(
                    model_name="google-t5/t5-11b", device="cuda"
                )
        print("[info] T5-11B 编码器就绪，推理时将对 prompt 在线编码。")

    # ── 4. 构建 val 数据集采样表 ───────────────────────────────────────────
    episode_samples = build_val_episode_samples(
        data_root=data_root,
        val_ratio=0.1,
        split_seed=0,           # 与训练一致，固定！
        max_delay=eval_max_delay,
        samples_per_episode=args.samples_per_episode,
        sample_seed=args.seed,
        benchmark=benchmark_name,
        task_indices=task_indices,
        dataset_kind=dataset_kind,
        max_samples=args.max_samples,
    )

    # ── 5. 初始化指标容器 ─────────────────────────────────────────────────
    delays = list(args.delays) if args.delays is not None else list(default_eval_delays)
    # 汇总指标：results[d]
    results = {d: defaultdict(list) for d in delays}
    # 按任务细分：results_per_task[task_idx][d]（多任务评估时展示各任务独立指标）
    all_task_indices_seen: set = set()
    results_per_task: Dict[int, Dict[int, defaultdict]] = {}

    # 可选：保存预测帧图片
    if args.save_images:
        pathlib.Path(args.save_images).mkdir(parents=True, exist_ok=True)

    # ── 6. 评估主循环 ──────────────────────────────────────────────────────
    total_windows = sum(len(s) for _, _, _, s in episode_samples)
    if args.require_exact_samples:
        if args.max_samples is None:
            raise ValueError("--require-exact-samples requires --max-samples")
        if total_windows != args.max_samples:
            raise RuntimeError(
                f"Requested exactly {args.max_samples} evaluation windows, "
                f"but the validation split supplied only {total_windows}."
            )
    done = 0
    done_evaluations = 0
    t_start = time.time()

    print(f"\n开始评估，共 {total_windows} 个 (episode, start_t) × {len(delays)} delays = "
          f"{total_windows * len(delays)} 次评估 …\n")

    for ep_idx, (file_path, episode_index, ep_task_index, start_ts) in enumerate(episode_samples):
        ep_name = (
            f"episode_{episode_index:06d}" if episode_index is not None else file_path.stem
        )

        # 确定 prompt（real task description from tasks.jsonl）
        # generate_vid2world 内部使用全局 cosmos_encoder 对 prompt 编码
        prompt = task_descriptions.get(
            ep_task_index,
            f"metaworld task {ep_task_index}" if single_view else f"libero task {ep_task_index}",
        )

        # 初始化该 task 的指标容器（首次出现时）
        if ep_task_index not in results_per_task:
            results_per_task[ep_task_index] = {d: defaultdict(list) for d in delays}
        all_task_indices_seen.add(ep_task_index)

        # 读取整个 episode（~10-15 MB per parquet）
        df = pd.read_parquet(file_path)
        if episode_index is not None:
            df = (
                df[df["episode_index"] == episode_index]
                .sort_values("frame_index")
                .reset_index(drop=True)
            )
        schema = resolve_episode_schema(df.columns, single_view=single_view)
        T = len(df)

        for start_t in start_ts:
            # 解码当前帧
            cam1_t = _decode_image(df[schema["cam1"]].iloc[start_t], image_size=256 if single_view else None)
            cam2_t = None if single_view else _decode_image(df[schema["cam2"]].iloc[start_t])

            # 构建 WM 输入（一次构建，各 delay 复用）
            vid_input = build_input_video(cam1_t, cam2_t)
            batch_size = 1 if single_view else 2
            prompt_batch = [prompt] * batch_size

            for d in delays:
                pred_t = start_t + d
                if pred_t >= T:
                    # 理论上 valid_starts 已保证合法，双重保险
                    continue

                # GT 帧
                cam1_gt = _decode_image(df[schema["cam1"]].iloc[pred_t], image_size=256 if single_view else None)
                cam2_gt = None if single_view else _decode_image(df[schema["cam2"]].iloc[pred_t])

                inference_seconds = 0.0
                if d == 0 and BYPASS_WM_WHEN_DELAY_ZERO:
                    cam1_pred_t = cam1_t.copy()
                    cam2_pred_t = None if single_view else cam2_t.copy()
                    video_out = None
                else:
                    action_rows = np.stack(
                        [
                            np.asarray(
                                df[schema["action"]].iloc[start_t + offset],
                                dtype=np.float32,
                            )
                            for offset in range(d)
                        ],
                        axis=0,
                    )
                    action, delay_scalar = build_action_inputs(
                        action_rows,
                        delay=d,
                        batch_size=batch_size,
                        max_delay=eval_max_delay,
                    )

                    time_video_start = time.time()
                    with torch.no_grad():
                        video_out = wm.generate_vid2world(
                            prompt=prompt_batch,
                            input_path=vid_input,
                            action=action,
                            delay_scalar=delay_scalar,
                            guidance=args.guidance,
                            num_video_frames=_NUM_VIDEO_FRAMES,
                            num_latent_conditional_frames=_NUM_LATENT_COND,
                            resolution=_RESOLUTION,
                            seed=args.seed,
                            num_steps=args.num_steps,
                        )
                    time_video_end = time.time()
                    inference_seconds = time_video_end - time_video_start
                    cam1_pred_t = _tensor_to_uint8(video_out[0, :, 1])
                    cam2_pred_t = None if single_view else _tensor_to_uint8(video_out[1, :, 1])

                # ── 计算指标 ────────────────────────────────────────────
                psnr1 = compute_psnr(cam1_pred_t, cam1_gt)
                results[d]["cam1_psnr"].append(psnr1)
                results_per_task[ep_task_index][d]["cam1_psnr"].append(psnr1)
                if not single_view:
                    psnr2 = compute_psnr(cam2_pred_t, cam2_gt)
                    results[d]["cam2_psnr"].append(psnr2)
                    results_per_task[ep_task_index][d]["cam2_psnr"].append(psnr2)

                ssim1 = compute_ssim(cam1_pred_t, cam1_gt)
                results[d]["cam1_ssim"].append(ssim1)
                results_per_task[ep_task_index][d]["cam1_ssim"].append(ssim1)
                if not single_view:
                    ssim2 = compute_ssim(cam2_pred_t, cam2_gt)
                    results[d]["cam2_ssim"].append(ssim2)
                    results_per_task[ep_task_index][d]["cam2_ssim"].append(ssim2)

                if lpips_fn is not None and video_out is not None:
                    with torch.no_grad():
                        # LPIPS 输入：[-1, 1] float，(1, 3, H, W)
                        t1_pred = video_out[0:1, :, 1].float()
                        t1_gt = (torch.from_numpy(cam1_gt).float() / 127.5 - 1).permute(2, 0, 1).unsqueeze(0).cuda()
                        lp1 = float(lpips_fn(t1_pred, t1_gt).item())
                        if not single_view:
                            t2_pred = video_out[1:2, :, 1].float()
                            t2_gt = (
                                torch.from_numpy(cam2_gt).float() / 127.5 - 1
                            ).permute(2, 0, 1).unsqueeze(0).cuda()
                            lp2 = float(lpips_fn(t2_pred, t2_gt).item())
                    results[d]["cam1_lpips"].append(lp1)
                    results_per_task[ep_task_index][d]["cam1_lpips"].append(lp1)
                    if not single_view:
                        results[d]["cam2_lpips"].append(lp2)
                        results_per_task[ep_task_index][d]["cam2_lpips"].append(lp2)

                done_evaluations += 1
                print(
                    f"[eval] {done_evaluations}/{total_windows * len(delays)} "
                    f"episode={ep_name} task={ep_task_index} start_t={start_t} "
                    f"delay={d} inference_sec={inference_seconds:.3f} "
                    f"psnr={psnr1:.4f} ssim={ssim1:.4f}",
                    flush=True,
                )

                # ── 可选：保存预测 vs GT 对比图 ─────────────────────────
                if args.save_images:
                    tag = f"{ep_name}_t{start_t:04d}_d{d}"
                    Image.fromarray(np.hstack([cam1_pred_t, cam1_gt])).save(
                        f"{args.save_images}/{tag}_cam1_pred_vs_gt.png"
                    )
                    if not single_view:
                        Image.fromarray(np.hstack([cam2_pred_t, cam2_gt])).save(
                            f"{args.save_images}/{tag}_cam2_pred_vs_gt.png"
                        )

            done += 1
            if done % 10 == 0 or done == total_windows:
                elapsed = time.time() - t_start
                eta = elapsed / done * (total_windows - done)
                print(f"  [{done}/{total_windows}] elapsed={elapsed/60:.1f}min  "
                      f"ETA={eta/60:.1f}min")

    # ── 辅助函数：从指标字典计算一行汇总 ─────────────────────────────────────
    def _summarize(r: defaultdict) -> dict:
        n = len(r["cam1_psnr"])
        if n == 0:
            return {}
        c1p = float(np.nanmean(r["cam1_psnr"]))
        cam2_psnr = r.get("cam2_psnr", [])
        c2p = float(np.nanmean(cam2_psnr)) if cam2_psnr else None
        s = {
            "n": n,
            "cam1_psnr": round(c1p, 4),
            "avg_psnr": round(((c1p + c2p) / 2) if c2p is not None else c1p, 4),
        }
        if c2p is not None:
            s["cam2_psnr"] = round(c2p, 4)
        if _HAS_SKIMAGE and r["cam1_ssim"]:
            c1s = float(np.nanmean(r["cam1_ssim"]))
            cam2_ssim = r.get("cam2_ssim", [])
            c2s = float(np.nanmean(cam2_ssim)) if cam2_ssim else None
            s.update({
                "cam1_ssim": round(c1s, 4),
                "avg_ssim": round(((c1s + c2s) / 2) if c2s is not None else c1s, 4),
            })
            if c2s is not None:
                s["cam2_ssim"] = round(c2s, 4)
        if _HAS_LPIPS and r["cam1_lpips"]:
            s["cam1_lpips"] = round(float(np.nanmean(r["cam1_lpips"])), 4)
            cam2_lpips = r.get("cam2_lpips", [])
            if cam2_lpips:
                s["cam2_lpips"] = round(float(np.nanmean(cam2_lpips)), 4)
        return s

    def _print_table(title: str, results_dict: Dict[int, defaultdict]):
        print(f"\n{'='*60}")
        print(title)
        print(f"{'='*60}")
        if single_view:
            header = f"{'d':>4} | {'PSNR':>10}"
        else:
            header = f"{'d':>4} | {'cam1_PSNR':>10} {'cam2_PSNR':>10} {'avg_PSNR':>10}"
        if _HAS_SKIMAGE:
            if single_view:
                header += f" | {'SSIM':>10}"
            else:
                header += f" | {'cam1_SSIM':>10} {'cam2_SSIM':>10} {'avg_SSIM':>10}"
        if _HAS_LPIPS:
            if single_view:
                header += f" | {'LPIPS':>10}"
            else:
                header += f" | {'cam1_LPIPS':>10} {'cam2_LPIPS':>10}"
        header += f" | {'N':>5}"
        print(header)
        print("-" * len(header))
        for d in delays:
            r = results_dict[d]
            s = _summarize(r)
            if not s:
                continue
            if single_view:
                row = f"{d:>4} | {s['cam1_psnr']:>10.3f}"
            else:
                row = (f"{d:>4} | {s['cam1_psnr']:>10.3f} {s['cam2_psnr']:>10.3f} "
                       f"{s['avg_psnr']:>10.3f}")
            if _HAS_SKIMAGE and "cam1_ssim" in s:
                if single_view:
                    row += f" | {s['cam1_ssim']:>10.4f}"
                else:
                    row += (f" | {s['cam1_ssim']:>10.4f} {s['cam2_ssim']:>10.4f} "
                            f"{s['avg_ssim']:>10.4f}")
            if _HAS_LPIPS and "cam1_lpips" in s:
                if single_view:
                    row += f" | {s['cam1_lpips']:>10.4f}"
                else:
                    row += f" | {s['cam1_lpips']:>10.4f} {s['cam2_lpips']:>10.4f}"
            row += f" | {s['n']:>5}"
            print(row)

    # ── 6. 汇总并打印结果 ─────────────────────────────────────────────────
    summary = {}

    # 6a. 整体汇总（所有 task 合并）
    _print_table("评估结果（所有 task 合并，按 delay 分组）", results)
    for d in delays:
        s = _summarize(results[d])
        if s:
            summary[f"d={d}"] = s

    # 6b. 按 task 细分（多任务评估时显示）
    per_task_summary: Dict[str, dict] = {}
    if len(all_task_indices_seen) > 1:
        for tidx in sorted(all_task_indices_seen):
            desc = task_descriptions.get(tidx, f"task {tidx}")
            _print_table(
                f"Task {tidx}  [{desc[:50]}{'…' if len(desc) > 50 else ''}]",
                results_per_task[tidx],
            )
            task_key = f"task{tidx}"
            per_task_summary[task_key] = {}
            for d in delays:
                s = _summarize(results_per_task[tidx][d])
                if s:
                    per_task_summary[task_key][f"d={d}"] = s

    print(f"\n{'='*60}")
    print(f"总耗时: {(time.time()-t_start)/60:.1f} min")

    # ── 7. 保存 JSON 结果 ─────────────────────────────────────────────────
    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "ckpt": str(args.ckpt),
            "data_root": str(data_root),
            "experiment": experiment_name,
            "dataset_kind": dataset_kind,
            "benchmark": benchmark_name,
            "task_indices": task_indices,
            "val_ratio": 0.1,
            "split_seed": 0,
            "sample_seed": args.seed,
            "samples_per_episode": args.samples_per_episode,
            "max_samples": args.max_samples,
            "require_exact_samples": args.require_exact_samples,
            "num_steps": args.num_steps,
            "guidance": args.guidance,
            "t5_emb_path": str(args.t5_emb_path) if args.t5_emb_path else None,
            "delays_evaluated": delays,
        }
        out = {"meta": meta, "results": summary}
        if per_task_summary:
            out["results_per_task"] = per_task_summary
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\n结果已保存至: {out_path}")

    return summary


# ══════════════════════════════════════════════════════════════════════════════
# 命令行入口
# ══════════════════════════════════════════════════════════════════════════════

def parse_args(argv: Optional[Sequence[str]] = None):
    p = argparse.ArgumentParser(
        description="Offline eval of wm4vla World Models (skip-dynamics, 5-frame layout)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--ckpt", type=pathlib.Path, required=True,
        help="Path to model_ema_bf16.pt (or model_ema_fp32.pt)",
    )
    p.add_argument(
        "--data-root", type=str, default=None,
        help=(
            "Override data root. Defaults are inferred from --experiment: "
            f"pi_libero={_DEFAULT_PI_LIBERO_DATA_ROOT}, "
            f"metaworld={_DEFAULT_METAWORLD_DATA_ROOT}"
        ),
    )
    p.add_argument(
        "--experiment", type=str, default=None,
        help=(
            "Experiment name. Supports: "
            "ac_pi_libero_256_pixels_2b_all, "
            "ac_pi_libero_256_pixels_2b_10, "
            "ac_pi_libero_256_pixels_2b_goal, "
            "ac_pi_libero_256_pixels_2b_object, "
            "ac_pi_libero_256_pixels_2b_spatial, "
            "ac_metaworld_mt50_256_pixels_2b, "
            "ac_metaworld_mt50_256_pixels_2b_task0. "
            f"Default: {_DEFAULT_EXPERIMENT}."
        ),
    )
    p.add_argument(
        "--benchmark",
        type=str,
        default=None,
        choices=["all", *sorted(PI_LIBERO_BENCHMARK_TASKS)],
        help=(
            "Optional benchmark subset for pi_libero evaluation. "
            "When --experiment is one of ac_pi_libero_256_pixels_2b_{10,goal,object,spatial}, "
            "the benchmark is inferred automatically."
        ),
    )
    p.add_argument(
        "--task-indices", type=int, nargs="+", default=None, metavar="TASK_IDX",
        help=(
            "Evaluate only these task indices (e.g. --task-indices 0). "
            "Omit to evaluate all tasks."
        ),
    )
    p.add_argument(
        "--t5-emb-path", type=str, default=None,
        help=(
            "Path to pre-computed T5 embedding pkl file "
            "(generated by scripts/precompute_libero_t5.py). "
            "If not given, prompt strings are encoded online by Video2WorldInference."
        ),
    )
    p.add_argument(
        "--num-steps", type=int, default=35,
        help="Diffusion denoising steps (reduce to 10-15 for speed)",
    )
    p.add_argument(
        "--guidance", type=float, default=0.0,
        help="Classifier-free guidance scale (0.0 = no CFG, ~2x faster)",
    )
    p.add_argument(
        "--samples-per-episode", type=int, default=20,
        help="Number of start_t to sample per val episode",
    )
    p.add_argument(
        "--max-samples", type=int, default=None,
        help=(
            "Global upper bound on sampled (episode, start_t) windows after "
            "per-episode sampling. Useful for a fixed-size evaluation set."
        ),
    )
    p.add_argument(
        "--require-exact-samples", action="store_true",
        help="Fail unless exactly --max-samples evaluation windows are selected.",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for start_t sampling (split seed is always 0)",
    )
    p.add_argument(
        "--output", type=str, default=None,
        help="Path to save JSON results (e.g. outputs/eval_wm/task0.json)",
    )
    p.add_argument(
        "--save-images", type=str, default=None,
        help="Directory to save pred vs GT image pairs (optional)",
    )
    p.add_argument(
        "--tokenizer-backend", type=str, choices=["wan2pt1", "lightvae"], default="wan2pt1",
        help="Tokenizer backend for evaluation inference.",
    )
    p.add_argument(
        "--tokenizer-vae-pth", type=str, default="",
        help=(
            "Optional VAE checkpoint path override. "
            "Works for both backends: wan2pt1/lightvae."
        ),
    )
    p.add_argument(
        "--use-lightvae", action="store_true",
        help="Deprecated alias of --tokenizer-backend lightvae.",
    )
    p.add_argument(
        "--lightvae-pth", type=str, default="./checkpoints/lightx2v/lightvaew2_1.pth",
        help="LightVAE checkpoint path when --use-lightvae is enabled.",
    )
    p.add_argument(
        "--lightx2v-root", type=str, default="",
        help="Optional LightX2V repo root (used when lightx2v is not importable from PYTHONPATH).",
    )
    p.add_argument(
        "--experiment-opts", nargs="*", default=[],
        help="Additional Hydra overrides passed to the WM config (optional).",
    )
    p.add_argument(
        "--delays", type=int, nargs="+", default=None,
        help="Which delays to evaluate (0 bypasses WM and uses the real observation)",
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
