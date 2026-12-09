#!/usr/bin/env python3
"""eval_wm_kinetix_pixels.py

离线评估训练好的 Kinetix World Model（model_ema_bf16.pt）。

评估协议：
  - 数据集：val split（seed=0, val_ratio=0.1），与训练时完全相同的分割
  - 固定 d ∈ {1, 2, 3, 4}，各独立统计一组指标
  - 每个 val chunk 随机抽取 samples_per_chunk 个 (env, start_t) 组合
  - 指标：PSNR、SSIM（单视角）
  - 可选：LPIPS（需要 pip install lpips）

视频帧布局（9 帧，state_t=3）：
  Frame 0      : zeros            ← 空白锚帧（latent 0）
  Frames 1–4   : o_t ×4          ← conditioning latent 1
  Frames 5–8   : zeros           ← 待预测 o_{t+d+1}（latent 2）

无文本条件（Kinetix 没有任务描述）。全局 T5 编码器用零张量替代。

用法：
  CUDA_VISIBLE_DEVICES=7 python scripts/eval_wm_kinetix_pixels.py \\
      --ckpt ../cosmos-predict2.5/outputs/wm-output/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/2b_kinetix_pixels_skip_dynamics/transfer_kinetix_pixels_10000/model_ema_bf16.pt \\
      [--data-dir /path/to/data_pixels] \\
      [--num-steps 35] \\
      [--samples-per-chunk 50] \\
      [--output outputs/eval_wm/kinetix.json]


CUDA_VISIBLE_DEVICES=7 python scripts/eval_wm_kinetix_pixels.py \
    --ckpt ../cosmos-predict2.5/outputs/wm-output/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/2b_kinetix_pixels_skip_dynamics/transfer_kinetix_pixels_10000/model_ema_bf16.pt \
    --save-images outputs/eval_wm_test/kinetix_images \
    --num-steps 1 \
    --output outputs/eval_wm_test/kinetix.json
 

注意：需要在 cosmos-predict2.5 根目录下执行，或者把根目录加入 PYTHONPATH。
"""

import argparse
import json
import pathlib
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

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
_DEFAULT_DATA_DIR = "expert/data_pixels"
_EXPERIMENT_NAME  = "ac_kinetix_pixels_2b"
_CONFIG_FILE      = "cosmos_predict2/_src/predict2/action/configs/action_conditioned/config.py"
_NUM_LATENT_COND  = 2    # state_t=3 → 2 conditioning latent frames (blank + cond)
_NUM_VIDEO_FRAMES = 9    # 1 + (3-1)×4 = 9 pixel frames
_RESOLUTION       = "128,128"
_MAX_DELAY        = 5    # d ∈ [0, max_delay-1] during training
_ACTION_DIM       = 6    # Kinetix raw action dim

# Canonical task list (matches dataset_kinetix.py)
KINETIX_TASK_NAMES: tuple = (
    "worlds_l_car_launch",
    "worlds_l_cartpole_thrust",
    "worlds_l_catapult",
    "worlds_l_catcher_v3",
    "worlds_l_chain_lander",
    "worlds_l_grasp_easy",
    "worlds_l_h17_unicycle",
    "worlds_l_hard_lunar_lander",
    "worlds_l_mjc_half_cheetah",
    "worlds_l_mjc_swimmer",
    "worlds_l_mjc_walker",
    "worlds_l_trampoline",
)


# ══════════════════════════════════════════════════════════════════════════════
# 图像工具
# ══════════════════════════════════════════════════════════════════════════════

def _tensor_to_uint8(t: torch.Tensor) -> np.ndarray:
    """(C, H, W) float in [-1, 1] → (H, W, 3) uint8。"""
    img = ((t.float() + 1.0) / 2.0).clamp(0, 1)
    img = (img * 255.0).to(torch.uint8)
    return img.permute(1, 2, 0).cpu().numpy()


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
# Val 数据集采样（与训练时完全相同的 chunk-level split）
# ══════════════════════════════════════════════════════════════════════════════

def build_val_chunk_samples(
    data_dir: str,
    task_names: Sequence[str] = KINETIX_TASK_NAMES,
    val_ratio: float = 0.1,
    split_seed: int = 0,
    max_delay: int = 5,
    samples_per_chunk: int = 50,
    sample_seed: int = 42,
) -> List[dict]:
    """
    复现训练时的 train/val chunk 分割，返回 val 集及其采样信息。

    Returns:
        list of dicts with keys:
          - path: pathlib.Path to the npz chunk
          - task_name: str
          - samples: list of (env_idx, start_t) tuples
          - T, E: chunk dimensions
    """
    data_path = pathlib.Path(data_dir)

    all_chunks: list = []
    for task_name in task_names:
        task_dir = data_path / "trajectories" / task_name
        if not task_dir.exists():
            print(f"[warn] task directory not found: {task_dir}")
            continue
        all_chunks.extend(sorted(task_dir.glob("chunk_*.npz")))

    if not all_chunks:
        raise FileNotFoundError(f"No chunk files found under {data_path}/trajectories/")

    # chunk-level train/val split (same as KinetixPixelDataset.__init__)
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(all_chunks))
    n_val = max(1, int(len(all_chunks) * val_ratio))
    val_set = set(perm[:n_val].tolist())

    val_chunks = [all_chunks[i] for i in range(len(all_chunks)) if i in val_set]
    print(f"[data] Total chunks: {len(all_chunks)}, val chunks: {len(val_chunks)}")

    # read first chunk to get dimensions
    with np.load(val_chunks[0]) as d:
        T0 = int(d["observation_img"].shape[0])
        E0 = int(d["observation_img"].shape[1])

    max_window = max_delay + 1  # = 6
    valid_starts = T0 - max_window + 1
    if valid_starts <= 0:
        raise ValueError(f"Chunk T={T0} too short for max_delay={max_delay}")

    rng_sample = random.Random(sample_seed)
    result = []
    for chunk_path in sorted(val_chunks):
        task_name = chunk_path.parent.name
        # build all valid (env, start_t) pairs
        all_pairs = [(e, t) for e in range(E0) for t in range(valid_starts)]
        chosen = rng_sample.sample(all_pairs, min(samples_per_chunk, len(all_pairs)))
        result.append({
            "path": chunk_path,
            "task_name": task_name,
            "samples": sorted(chosen),
            "T": T0,
            "E": E0,
        })

    total_samples = sum(len(c["samples"]) for c in result)
    print(f"[data] {len(result)} val chunks, {total_samples} sampled (env, start_t) pairs "
          f"(×4 delays = {total_samples * 4} inference calls)")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# 构建 WM 输入视频张量（9 帧布局，state_t=3）
# ══════════════════════════════════════════════════════════════════════════════

def build_input_video(obs_t: np.ndarray) -> torch.Tensor:
    """
    构建 WM 输入的 9 帧视频张量（uint8，值域 [0, 255]）。

    帧布局（与 dataset_kinetix.py 完全一致，state_t=3）：
      Frame 0      : zeros     ← 空白锚帧（latent 0）
      Frames 1–4   : o_t ×4   ← conditioning latent 1
      Frames 5–8   : zeros    ← 待预测 o_{t+d+1}（latent 2）

    Returns:
        [1, 3, 9, H, W] uint8 tensor（CPU）
    """
    H, W = obs_t.shape[:2]
    blank = np.zeros((H, W, 3), dtype=np.uint8)

    frames = np.stack([
        blank,   # 0  : 空白锚帧
        obs_t,   # 1  : conditioning
        obs_t,   # 2
        obs_t,   # 3
        obs_t,   # 4
        blank,   # 5  : 待预测
        blank,   # 6
        blank,   # 7
        blank,   # 8
    ], axis=0)  # [9, H, W, 3]

    video = torch.from_numpy(frames).permute(3, 0, 1, 2).unsqueeze(0)
    return video


# ══════════════════════════════════════════════════════════════════════════════
# 主评估流程
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    experiment_name = args.experiment or _EXPERIMENT_NAME

    # ── 1. 加载 WM ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("加载 World Model …")
    print(f"  ckpt       : {args.ckpt}")
    print(f"  experiment : {experiment_name}")
    print(f"{'='*60}\n")

    from cosmos_predict2._src.predict2.inference.video2world import Video2WorldInference

    wm = Video2WorldInference(
        experiment_name=experiment_name,
        ckpt_path=str(args.ckpt),
        s3_credential_path="",
        context_parallel_size=1,
        config_file=_CONFIG_FILE,
    )
    wm.model.eval()

    # ── 2. 可选：LPIPS 损失网络 ────────────────────────────────────────────
    lpips_fn = None
    if _HAS_LPIPS:
        lpips_fn = _lpips_lib.LPIPS(net="alex").cuda().eval()
        print("[info] LPIPS (AlexNet) loaded.")

    # ── 3. 全局 T5 编码器用零张量替代（Kinetix 无文本条件）──────────────────
    import cosmos_predict2._src.predict2.inference.get_t5_emb as _t5_module

    class _ZeroT5Encoder:
        """返回全零嵌入，Kinetix 无需真实文本编码。"""
        def __init__(self):
            self.text_encoder = self

        def encode_prompts(self, prompts, max_length=512, return_mask=False):
            emb = torch.zeros(1, max_length, 1024, dtype=torch.float32, device="cuda")
            if return_mask:
                mask = torch.ones(1, max_length, dtype=torch.bool, device="cuda")
                return emb, mask
            return emb

        def to(self, device):
            return self

        def __call__(self, *a, **kw):
            return self.encode_prompts(*a, **kw)

    _t5_module.cosmos_encoder = _ZeroT5Encoder()
    print("[info] 全局 T5 编码器已替换为零张量（Kinetix 无文本条件）")

    # ── 4. 构建 val 数据集采样表 ───────────────────────────────────────────
    data_dir = args.data_dir or _DEFAULT_DATA_DIR
    chunk_samples = build_val_chunk_samples(
        data_dir=data_dir,
        val_ratio=0.1,
        split_seed=0,
        max_delay=_MAX_DELAY,
        samples_per_chunk=args.samples_per_chunk,
        sample_seed=args.seed,
    )

    # ── 5. 初始化指标容器 ─────────────────────────────────────────────────
    delays = [1, 2, 3, 4]
    results = {d: defaultdict(list) for d in delays}
    # 按 task 分组
    results_per_task: Dict[str, Dict[int, defaultdict]] = {}

    if args.save_images:
        pathlib.Path(args.save_images).mkdir(parents=True, exist_ok=True)

    # ── 6. 评估主循环 ──────────────────────────────────────────────────────
    total_samples = sum(len(c["samples"]) for c in chunk_samples)
    done = 0
    t_start = time.time()

    print(f"\n开始评估，共 {total_samples} 个 (chunk, env, start_t) × 4 delays = "
          f"{total_samples * 4} 次推理 …\n")

    for chunk_info in chunk_samples:
        chunk_path = chunk_info["path"]
        task_name = chunk_info["task_name"]
        samples = chunk_info["samples"]

        # init per-task container
        if task_name not in results_per_task:
            results_per_task[task_name] = {d: defaultdict(list) for d in delays}

        # Kinetix prompt: task name as readable string
        prompt = task_name.removeprefix("worlds_l_").replace("_", " ")

        # load entire chunk
        with np.load(chunk_path) as data:
            obs_all = data["observation_img"]   # [T, E, H, W, 3]
            act_all = data["action"]            # [T, E, 6]
            done_all = data["done"]             # [T, E]

        for env_idx, start_t in samples:
            obs_t = obs_all[start_t, env_idx]  # [H, W, 3] uint8

            vid_input = build_input_video(obs_t)

            for d in delays:
                pred_t = start_t + d + 1
                T = obs_all.shape[0]
                if pred_t >= T:
                    continue

                # check done boundary
                if done_all[start_t:start_t + d + 1, env_idx].any():
                    continue

                # GT frame
                obs_gt = obs_all[pred_t, env_idx]  # [H, W, 3]

                # action: a_{t+d}, shape [6]
                act_raw = act_all[start_t + d, env_idx].astype(np.float32)
                d_norm = float(d) / float(max(_MAX_DELAY - 1, 1))
                action_vec = np.concatenate([act_raw, [d_norm]])          # [7]
                action = torch.from_numpy(action_vec).unsqueeze(0).float()  # [1, 7]

                # ── WM 推理 ─────────────────────────────────────────────
                
                time_video_start = time.time()
                with torch.no_grad():
                    video_out = wm.generate_vid2world(
                        prompt=prompt,
                        input_path=vid_input,
                        action=action,
                        guidance=args.guidance,
                        num_video_frames=_NUM_VIDEO_FRAMES,
                        num_latent_conditional_frames=_NUM_LATENT_COND,
                        resolution=_RESOLUTION,
                        seed=args.seed,
                        num_steps=args.num_steps,
                    )
                # video_out: [1, 3, 9, 128, 128]，值域 [-1, 1]

                time_video_end = time.time()
                print(f"Time taken for video generation: {time_video_end - time_video_start} seconds")
                time_extract_start = time.time()
                # ── 提取预测帧 ──────────────────────────────────────────
                # 9-frame layout: latent 2 → pixel frames 5-8, take frame 5
                obs_pred = _tensor_to_uint8(video_out[0, :, 5])  # (H, W, 3)
                time_extract_end = time.time()
                print(f"Time taken for video extraction: {time_extract_end - time_extract_start} seconds")

                # ── 计算指标 ────────────────────────────────────────────
                psnr = compute_psnr(obs_pred, obs_gt)
                results[d]["psnr"].append(psnr)
                results_per_task[task_name][d]["psnr"].append(psnr)

                ssim = compute_ssim(obs_pred, obs_gt)
                results[d]["ssim"].append(ssim)
                results_per_task[task_name][d]["ssim"].append(ssim)

                if lpips_fn is not None:
                    with torch.no_grad():
                        t_pred = video_out[0:1, :, 5].float()
                        t_gt = (torch.from_numpy(obs_gt).float() / 127.5 - 1
                                ).permute(2, 0, 1).unsqueeze(0).cuda()
                        lp = float(lpips_fn(t_pred, t_gt).item())
                    results[d]["lpips"].append(lp)
                    results_per_task[task_name][d]["lpips"].append(lp)

                # ── 可选：保存预测 vs GT 对比图 ─────────────────────────
                if args.save_images:
                    from PIL import Image
                    tag = f"{task_name}_e{env_idx}_t{start_t:04d}_d{d}"
                    Image.fromarray(np.hstack([obs_pred, obs_gt])).save(
                        f"{args.save_images}/{tag}_pred_vs_gt.png"
                    )

            done += 1
            if done % 20 == 0 or done == total_samples:
                elapsed = time.time() - t_start
                eta = elapsed / done * (total_samples - done) if done else 0
                print(f"  [{done}/{total_samples}] elapsed={elapsed/60:.1f}min  "
                      f"ETA={eta/60:.1f}min")

    # ── 辅助函数：从指标字典计算一行汇总 ─────────────────────────────────────
    def _summarize(r: defaultdict) -> dict:
        n = len(r["psnr"])
        if n == 0:
            return {}
        s = {
            "n": n,
            "psnr": round(float(np.nanmean(r["psnr"])), 4),
        }
        if _HAS_SKIMAGE and r["ssim"]:
            s["ssim"] = round(float(np.nanmean(r["ssim"])), 4)
        if _HAS_LPIPS and r["lpips"]:
            s["lpips"] = round(float(np.nanmean(r["lpips"])), 4)
        return s

    def _print_table(title: str, results_dict: Dict[int, defaultdict]):
        print(f"\n{'='*60}")
        print(title)
        print(f"{'='*60}")
        header = f"{'d':>4} | {'PSNR':>10}"
        if _HAS_SKIMAGE:
            header += f" {'SSIM':>10}"
        if _HAS_LPIPS:
            header += f" {'LPIPS':>10}"
        header += f" | {'N':>6}"
        print(header)
        print("-" * len(header))
        for d in delays:
            s = _summarize(results_dict[d])
            if not s:
                continue
            row = f"{d:>4} | {s['psnr']:>10.3f}"
            if _HAS_SKIMAGE and "ssim" in s:
                row += f" {s['ssim']:>10.4f}"
            if _HAS_LPIPS and "lpips" in s:
                row += f" {s['lpips']:>10.4f}"
            row += f" | {s['n']:>6}"
            print(row)

    # ── 7. 汇总并打印结果 ─────────────────────────────────────────────────
    summary: dict = {}

    _print_table("评估结果（所有 task 合并，按 delay 分组）", results)
    for d in delays:
        s = _summarize(results[d])
        if s:
            summary[f"d={d}"] = s

    # 按 task 细分
    per_task_summary: Dict[str, dict] = {}
    if len(results_per_task) > 1:
        for tname in sorted(results_per_task.keys()):
            readable = tname.removeprefix("worlds_l_").replace("_", " ")
            _print_table(f"Task: {readable}", results_per_task[tname])
            per_task_summary[tname] = {}
            for d in delays:
                s = _summarize(results_per_task[tname][d])
                if s:
                    per_task_summary[tname][f"d={d}"] = s

    print(f"\n{'='*60}")
    print(f"总耗时: {(time.time()-t_start)/60:.1f} min")

    # ── 8. 保存 JSON 结果 ─────────────────────────────────────────────────
    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "ckpt": str(args.ckpt),
            "data_dir": str(data_dir),
            "experiment": experiment_name,
            "val_ratio": 0.1,
            "split_seed": 0,
            "sample_seed": args.seed,
            "samples_per_chunk": args.samples_per_chunk,
            "num_steps": args.num_steps,
            "guidance": args.guidance,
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

def parse_args():
    p = argparse.ArgumentParser(
        description="Offline eval of Kinetix World Model (skip-dynamics, 9-frame layout, 128×128)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--ckpt", type=pathlib.Path, required=True,
        help="Path to model_ema_bf16.pt (or model_ema_fp32.pt)",
    )
    p.add_argument(
        "--data-dir", type=str, default=None,
        help=f"Override data_pixels directory. Default: {_DEFAULT_DATA_DIR}",
    )
    p.add_argument(
        "--experiment", type=str, default=None,
        help=f"Experiment name. Default: {_EXPERIMENT_NAME}",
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
        "--samples-per-chunk", type=int, default=50,
        help="Number of (env, start_t) to sample per val chunk",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for sampling (split seed is always 0)",
    )
    p.add_argument(
        "--output", type=str, default=None,
        help="Path to save JSON results (e.g. outputs/eval_wm/kinetix.json)",
    )
    p.add_argument(
        "--save-images", type=str, default=None,
        help="Directory to save pred vs GT image pairs (optional)",
    )
    return p.parse_args()


if __name__ == "__main__":
    _root = pathlib.Path(__file__).parent.parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    args = parse_args()
    evaluate(args)
