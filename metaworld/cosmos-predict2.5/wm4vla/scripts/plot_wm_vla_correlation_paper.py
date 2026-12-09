#!/usr/bin/env python3
"""Create the paper-ready WM-quality versus VLA-success correlation figure."""

from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


CHECKPOINTS = ("4k", "8k", "12k", "16k", "20k")
WM_DELAYS = (1, 2, 3, 4, 5, 6)
VLA_SUCCESS_SEED0 = {
    "4k": (61.04, 62.06, 54.39, 54.85),
    "8k": (62.39, 64.29, 55.64, 53.68),
    "12k": (64.74, 62.12, 58.40, 59.02),
    "16k": (66.91, 60.05, 59.98, 60.51),
    "20k": (68.98, 69.63, 62.10, 60.77),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teacher-eval-root",
        type=Path,
        default=Path(
            "outputs/eval_wm/metaworld_mixed_delay1_6_main_teacher_steps"
        ),
        help="Directory containing <checkpoint>/delayN.json teacher metrics.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/eval_wm/metaworld_mixed_delay1_6_main_teacher_steps/"
            "correlation/paper"
        ),
    )
    return parser.parse_args()


def load_means(root: Path) -> tuple[np.ndarray, np.ndarray]:
    wm_means = []
    vla_means = []
    for checkpoint in CHECKPOINTS:
        psnr = []
        for delay in WM_DELAYS:
            result_path = root / checkpoint / f"delay{delay}.json"
            with result_path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            result = payload["results"][f"d={delay}"]
            if result["n"] != 528:
                raise ValueError(f"Unexpected sample count in {result_path}: {result['n']}")
            psnr.append(float(result["avg_psnr"]))
        wm_means.append(np.mean(psnr))
        vla_means.append(np.mean(VLA_SUCCESS_SEED0[checkpoint]))
    return np.asarray(wm_means), np.asarray(vla_means)


def exact_spearman_p(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    rho = float(stats.spearmanr(x, y).statistic)
    permuted = [
        float(stats.spearmanr(x, y[list(order)]).statistic)
        for order in permutations(range(len(y)))
    ]
    p_value = float(np.mean(np.abs(permuted) >= abs(rho) - 1e-12))
    return rho, p_value


def plot_figure(wm: np.ndarray, vla: np.ndarray, output_dir: Path) -> None:
    rho, p_value = exact_spearman_p(wm, vla)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "dejavusans",
        }
    )

    fig, ax = plt.subplots(figsize=(3.45, 2.72), dpi=200, constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="both", color="#D9DEE3", linewidth=0.55, alpha=0.8)

    ax.plot(wm, vla, color="#9EC3E0", linewidth=1.35, zorder=1)
    ax.scatter(
        wm,
        vla,
        s=43,
        color="#2878B5",
        edgecolor="#154C79",
        linewidth=0.8,
        zorder=2,
    )

    offsets = ((4, -11), (4, -11), (4, 6), (-24, 6), (-25, -11))
    for x, y, checkpoint, offset in zip(wm, vla, CHECKPOINTS, offsets):
        ax.annotate(
            checkpoint,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
            color="#154C79",
        )

    ax.text(
        0.04,
        0.95,
        rf"Spearman $\rho={rho:.2f}$, $p={p_value:.3f}$",
        transform=ax.transAxes,
        va="top",
        fontsize=7.5,
        color="#222222",
    )
    ax.set_xlabel("WM PSNR (dB)")
    ax.set_ylabel("VLA success (%)")
    ax.set_xlim(34.40, 35.55)
    ax.set_ylim(57.2, 66.0)
    ax.set_xticks(np.arange(34.5, 35.51, 0.2))
    ax.set_yticks(np.arange(58, 66.1, 2))
    ax.tick_params(direction="out", length=3, width=0.7)

    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(
            output_dir / f"wm_vla_correlation_paper.{extension}",
            dpi=600,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    print(f"Spearman rho={rho:.6f}, exact two-sided p={p_value:.6f}")
    print(f"Saved paper figure to {output_dir.resolve()}")


def main() -> None:
    args = parse_args()
    wm, vla = load_means(args.teacher_eval_root)
    plot_figure(wm, vla, args.output_dir)


if __name__ == "__main__":
    main()
