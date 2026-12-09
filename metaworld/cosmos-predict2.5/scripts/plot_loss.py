"""绘制训练 Loss 曲线

用法:
    python scripts/plot_loss.py <console.log路径> [--smooth 50] [--out loss.png]

示例:
    python3 scripts/plot_loss.py \
    "../cosmos-predict2.5/outputs/wm-output/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/2b_libero_10_lerobot_256_skip_dynamics_dual_cam_task0/console.log" \
    --skip 100 --stride 1 --smooth 5\
    --out ../cosmos-predict2.5/outputs/wm-output/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/2b_kinetix_pixels_skip_dynamics/loss_curve.png
"""

import re
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_log(log_path: str) -> tuple[list[int], list[float]]:
    # 格式1 (iter 1~100): Iteration 42: Hit counter: 42/100 | Loss: 0.1040 | Time: 2.19s
    pat1 = re.compile(r"Iteration (\d+):.*?Loss: ([\d.]+)")
    # 格式2 (iter 100+):  400 : iter_speed 2.16 seconds per iteration | Loss: 0.0240
    pat2 = re.compile(r"\]\s+(\d+)\s*:\s+iter_speed.*?Loss: ([\d.]+)")
    iters, losses = [], []
    with open(log_path) as f:
        for line in f:
            m = pat1.search(line) or pat2.search(line)
            if m:
                iters.append(int(m.group(1)))
                losses.append(float(m.group(2)))
    return iters, losses


def smooth(values: list[float], window: int) -> np.ndarray:
    if window <= 1:
        return np.array(values)
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window - window // 2 - 1), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def main():
    parser = argparse.ArgumentParser(description="绘制训练 Loss 曲线")
    parser.add_argument("log", help="console.log 路径")
    parser.add_argument("--smooth", type=int, default=50, help="平滑窗口大小 (默认 50)")
    parser.add_argument("--out", default="", help="输出图片路径 (默认与 log 同目录)")
    parser.add_argument("--skip", type=int, default=100, help="跳过前 N 个 iteration (默认 100)")
    parser.add_argument("--stride", type=int, default=200, help="每隔 N 个 iteration 取一个点 (默认 200)")
    args = parser.parse_args()

    log_path = Path(args.log)
    iters, losses = parse_log(log_path)

    if not iters:
        print("未在日志中找到 Loss 记录，请确认日志格式。")
        return

    print(f"共解析到 {len(iters)} 条记录，iter {iters[0]}~{iters[-1]}")

    # 跳过前 --skip 个 iteration
    skip_count = sum(1 for it in iters if it <= args.skip)
    iters = iters[skip_count:]
    losses = losses[skip_count:]
    print(f"跳过前 {args.skip} iter 后剩余 {len(iters)} 条 (从 iter {iters[0]} 开始)")

    # 每 --stride 个取一个点
    iters = iters[::args.stride]
    losses = losses[::args.stride]
    print(f"每 {args.stride} 步取样后共 {len(iters)} 个点")
    print(f"Loss 范围: {min(losses):.4f} ~ {max(losses):.4f}")

    # 取样后点数少时自动缩小平滑窗口
    win = min(args.smooth, max(1, len(losses) // 5))
    smoothed = smooth(losses, win)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(iters, losses, color="#aac4e0", linewidth=0.8, alpha=0.6, label="Raw Loss")
    ax.plot(iters, smoothed, color="#1f77b4", linewidth=2.0,
            label=f"Smoothed (window={win})")

    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title(f"Training Loss — {log_path.parent.name}", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 标注最低 loss 点
    min_idx = int(np.argmin(smoothed))
    ax.annotate(
        f"min={smoothed[min_idx]:.4f}\n@iter {iters[min_idx]}",
        xy=(iters[min_idx], smoothed[min_idx]),
        xytext=(iters[min_idx], smoothed[min_idx] * 1.3),
        arrowprops=dict(arrowstyle="->", color="red"),
        color="red", fontsize=9,
    )

    plt.tight_layout()

    out_path = Path(args.out) if args.out else log_path.parent / "loss_curve.png"
    fig.savefig(out_path, dpi=150)
    print(f"图片已保存到: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
