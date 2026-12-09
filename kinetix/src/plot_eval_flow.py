"""
python src/plot_eval_flow.py --config.results-csv eval_output/bc/results.csv --config.output-dir eval_output/bc/plots
"""


import dataclasses
import pathlib

import matplotlib.pyplot as plt
import pandas as pd
import tyro


@dataclasses.dataclass(frozen=True)
class PlotConfig:
    results_csv: str
    output_dir: str = "eval_output/plots"
    fixed_inference_delay: int = 1
    figure_dpi: int = 200


METHOD_ORDER = ["naive", "hard_masking", "realtime", "bid"]
METHOD_LABELS = {
    "naive": "Naive",
    "hard_masking": "Hard Masking",
    "realtime": "Realtime",
    "bid": "BID",
}


def _validate_columns(df: pd.DataFrame) -> None:
    required = {"delay", "execute_horizon", "method", "returned_episode_solved"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in results.csv: {sorted(missing)}")


def _method_sort_key(method: str) -> tuple[int, str]:
    if method in METHOD_ORDER:
        return (METHOD_ORDER.index(method), method)
    return (len(METHOD_ORDER), method)


def _plot_lines(
    df: pd.DataFrame,
    x_col: str,
    title: str,
    x_label: str,
    output_path: pathlib.Path,
    dpi: int,
) -> None:
    if df.empty:
        raise ValueError(f"No rows available for plot: {title}")

    summary = (
        df.groupby(["method", x_col], as_index=False)["returned_episode_solved"]
        .mean()
        .sort_values(by=["method", x_col], key=lambda col: col.map(_method_sort_key) if col.name == "method" else col)
    )

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for method in sorted(summary["method"].unique(), key=_method_sort_key):
        method_df = summary[summary["method"] == method].sort_values(x_col)
        ax.plot(
            method_df[x_col],
            method_df["returned_episode_solved"],
            marker="o",
            linewidth=2,
            markersize=5,
            label=METHOD_LABELS.get(method, method),
        )

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Solve rate")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main(config: PlotConfig) -> None:
    results_path = pathlib.Path(config.results_csv)
    output_dir = pathlib.Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_path)
    _validate_columns(df)

    df["delay"] = df["delay"].astype(int)
    df["execute_horizon"] = df["execute_horizon"].astype(int)
    df["returned_episode_solved"] = df["returned_episode_solved"].astype(float)

    fixed_delay_df = df[df["delay"] == config.fixed_inference_delay].copy()
    _plot_lines(
        fixed_delay_df,
        x_col="execute_horizon",
        title=f"Execution horizon vs solve rate (inference delay = {config.fixed_inference_delay})",
        x_label="Execution horizon",
        output_path=output_dir / f"execution_horizon_vs_solve_rate_delay_{config.fixed_inference_delay}.png",
        dpi=config.figure_dpi,
    )

    dynamic_horizon_df = df[df["execute_horizon"] == df["delay"].clip(lower=1)].copy()
    _plot_lines(
        dynamic_horizon_df,
        x_col="delay",
        title="Inference delay vs solve rate (execution horizon = max(delay, 1))",
        x_label="Inference delay",
        output_path=output_dir / "inference_delay_vs_solve_rate_horizon_max_delay_1.png",
        dpi=config.figure_dpi,
    )


if __name__ == "__main__":
    tyro.cli(main)
