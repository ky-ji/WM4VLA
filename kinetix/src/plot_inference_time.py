"""
uv run src/plot_inference_time.py \
  --config.output-dir eval_output/action_sequence_temporal_mlp_wm4vla+/paper/inference_time
"""


import dataclasses
import pathlib

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import tyro


@dataclasses.dataclass(frozen=True)
class PlotConfig:
    output_dir: str = "eval_output/inference_time"
    figure_dpi: int = 300
    log_y: bool = True


METHODS = [
    "Teacher\n& WanVae",
    "Student\n& WanVae",
    "Student\n& LightVAE",
]
INFERENCE_TIME_MS = np.array([1736.0, 129.2, 87.9])


def _format_y_tick(value: float, _position: int) -> str:
    if value >= 1000:
        return f"{value / 1000:g}k"
    return f"{value:g}"


def _plot_inference_time(output_path: pathlib.Path, dpi: int, log_y: bool) -> None:
    x = np.arange(len(METHODS))
    colors = ["#C85A17", "#F28E2B", "#F6C27A"]

    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    bars = ax.bar(
        x,
        INFERENCE_TIME_MS,
        width=0.58,
        color=colors,
        edgecolor="white",
        linewidth=1.0,
    )

    ax.set_title("World Model Inference Time Comparison")
    ax.set_ylabel("Time / ms")
    ax.set_xticks(x)
    ax.set_xticklabels(METHODS)

    if log_y:
        ax.set_yscale("log")
        ax.set_ylim(60, 2500)
        ax.yaxis.set_major_locator(mticker.FixedLocator([100, 200, 500, 1000, 2000]))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_y_tick))
        label_offset_factor = 1.08
    else:
        ax.set_ylim(0, INFERENCE_TIME_MS.max() * 1.18)
        label_offset_factor = 1.02

    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D6D6D6", alpha=0.45, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    for spine in ax.spines.values():
        spine.set_color("#CFCFCF")
        spine.set_linewidth(1.0)

    for bar, value in zip(bars, INFERENCE_TIME_MS):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value * label_offset_factor,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    fig.tight_layout()
    fig.savefig(output_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main(config: PlotConfig) -> None:
    output_dir = pathlib.Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_inference_time(
        output_path=output_dir / "inference_time_bar",
        dpi=config.figure_dpi,
        log_y=config.log_y,
    )


if __name__ == "__main__":
    tyro.cli(main)
