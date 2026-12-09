"""
python src/plot_wm4vla.py --config.results-csv ./outputs/eval/action_sequence_temporal_mlp_wm4vla+_epoch19/results.csv --config.output-dir ./outputs/eval/action_sequence_temporal_mlp_wm4vla+/plot_epoch19 --config.vlash-results-csv ./outputs/vlash_eval/vlash_rtc_align_x18/results.csv

  uv run src/plot_wm4vla.py \
    --config.results-csv ./outputs/eval/action_sequence_temporal_mlp_wm4vla+_chunk16_d0_12_epoch31_sweep/results.csv \
    --config.flow-results-csv ./outputs/eval/flow_chunk16_naive_rtc_delay_0_8_sweep/results.csv \
    --config.flow-methods naive realtime \
    --config.vlash-results-csv ./outputs/eval/vlash_chunk16_async9/results.csv \
    --config.output-dir ./outputs/eval/action_sequence_temporal_mlp_wm4vla+/paper/v20
"""


import dataclasses
import pathlib
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tyro


METHOD_ORDER = ["naive", "hard_masking", "realtime", "bid", "vlash"]
METHOD_LABELS = {
    "naive": "Naive",
    "hard_masking": "Hard masking",
    "realtime": "RTC",
    "bid": "BID",
    "vlash": "VLASH",
}
MAX_COMPARE_POLICY_LATENCY = 8


@dataclasses.dataclass(frozen=True)
class PlotConfig:
    results_csv: str
    vlash_results_csv: str | None = None
    flow_results_csv: str | None = None
    flow_methods: Sequence[str] = ("naive", "realtime")
    output_dir: str = "eval_output/wm4vla/plots"
    figure_dpi: int = 200


def _validate_columns(df: pd.DataFrame) -> None:
    required = {
        "wm_latency",
        "policy_latency",
        "execute_horizon",
        "returned_episode_solved",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in results.csv: {sorted(missing)}")


def _method_sort_key(method: str) -> tuple[int, str]:
    if method in METHOD_ORDER:
        return (METHOD_ORDER.index(method), method)
    return (len(METHOD_ORDER), method)


def _method_label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def _level_stem(level: str) -> str:
    return pathlib.Path(str(level)).stem


def _level_title(level: str) -> str:
    return _level_stem(level).replace("_", " ").title()


def _validate_baseline_columns(df: pd.DataFrame, name: str, require_method: bool) -> None:
    required = {
        "delay",
        "execute_horizon",
        "returned_episode_solved",
    }
    if require_method:
        required.add("method")
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {name}: {sorted(missing)}")


def _normalize_baseline_df(df: pd.DataFrame, name: str, require_method: bool) -> pd.DataFrame:
    _validate_baseline_columns(df, name=name, require_method=require_method)
    df = df.copy()
    df["delay"] = df["delay"].astype(int)
    df["execute_horizon"] = df["execute_horizon"].astype(int)
    df["returned_episode_solved"] = df["returned_episode_solved"].astype(float)
    if "method" in df.columns:
        df["method"] = df["method"].astype(str)
    if "level" in df.columns:
        df["level"] = df["level"].astype(str)
    return df


def _plot_lines(
    df: pd.DataFrame,
    x_col: str,
    group_col: str | None,
    title: str,
    x_label: str,
    output_path: pathlib.Path,
    dpi: int,
) -> None:
    if df.empty:
        raise ValueError(f"No rows available for plot: {title}")

    group_columns = [x_col] if group_col is None else [group_col, x_col]
    summary = (
        df.groupby(group_columns, as_index=False)["returned_episode_solved"]
        .mean()
        .sort_values(group_columns)
    )

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    if group_col is None:
        line_df = summary.sort_values(x_col)
        ax.plot(
            line_df[x_col],
            line_df["returned_episode_solved"],
            marker="o",
            linewidth=2,
            markersize=5,
        )
    else:
        for group_value in sorted(summary[group_col].unique()):
            line_df = summary[summary[group_col] == group_value].sort_values(x_col)
            ax.plot(
                line_df[x_col],
                line_df["returned_episode_solved"],
                marker="o",
                linewidth=2,
                markersize=5,
                label=f"policy_latency = {group_value}",
        )

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Solve rate")
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.arange(0.0, 1.0 + 0.05, 0.05))
    ax.grid(True, alpha=0.3)
    if group_col is not None:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_compare_execution_horizon(
    wm_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    wm_latency: int,
    output_path: pathlib.Path,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    compare_policy_latency = 1
    wm_line_df = wm_df[wm_df["policy_latency"] == compare_policy_latency].sort_values("execute_horizon")
    wm_line_df = wm_line_df[wm_line_df["execute_horizon"].between(1, MAX_COMPARE_POLICY_LATENCY)]
    if wm_line_df.empty:
        raise ValueError(
            f"No WM4VLA rows available for execution-horizon comparison at "
            f"wm_latency={wm_latency}, policy_latency={compare_policy_latency}"
        )
    ax.plot(
        wm_line_df["execute_horizon"],
        wm_line_df["returned_episode_solved"],
        marker="o",
        linewidth=2,
        markersize=5,
        label=f"WM4VLA policy_latency = {compare_policy_latency}",
    )

    baseline_line_df = baseline_df[baseline_df["delay"] == compare_policy_latency].sort_values("execute_horizon")
    baseline_line_df = baseline_line_df[baseline_line_df["execute_horizon"].between(1, MAX_COMPARE_POLICY_LATENCY)]
    if baseline_line_df.empty:
        raise ValueError(f"No baseline rows available for execution-horizon comparison at delay={compare_policy_latency}")
    baseline_summary = (
        baseline_line_df.groupby(["method", "execute_horizon"], as_index=False)["returned_episode_solved"]
        .mean()
        .sort_values(
            by=["method", "execute_horizon"],
            key=lambda col: col.map(_method_sort_key) if col.name == "method" else col,
        )
    )
    for method in sorted(baseline_summary["method"].unique(), key=_method_sort_key):
        line_df = baseline_summary[baseline_summary["method"] == method].sort_values("execute_horizon")
        ax.plot(
            line_df["execute_horizon"],
            line_df["returned_episode_solved"],
            marker="x",
            linewidth=2,
            markersize=5,
            linestyle="--",
            label=f"{_method_label(method)} delay = {compare_policy_latency}",
        )

    ax.set_title(
        f"Execution horizon vs solve rate "
        f"(WM4VLA wm_latency = {wm_latency}, policy_latency = 1; baselines delay = 1)"
    )
    ax.set_xlabel("Execution horizon")
    ax.set_ylabel("Solve rate")
    ax.set_xlim(1, MAX_COMPARE_POLICY_LATENCY)
    ax.set_xticks(range(1, MAX_COMPARE_POLICY_LATENCY + 1))
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.arange(0.0, 1.0 + 0.05, 0.05))
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, ncols=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_compare_dynamic_horizon(
    wm_df: pd.DataFrame,
    baseline_df: pd.DataFrame | None,
    title: str,
    output_path: pathlib.Path,
    dpi: int,
) -> None:
    wm_dynamic_df = wm_df[
        (wm_df["policy_latency"] <= MAX_COMPARE_POLICY_LATENCY)
        & (wm_df["execute_horizon"] == wm_df["policy_latency"].clip(lower=1))
    ].copy()
    if wm_dynamic_df.empty:
        raise ValueError("No WM4VLA rows available for dynamic-horizon comparison")
    wm_dynamic_df["compare_delay"] = wm_dynamic_df["policy_latency"]

    wm_summary = (
        wm_dynamic_df.groupby(["wm_latency", "compare_delay"], as_index=False)
        .agg(
            solve_rate=("returned_episode_solved", "mean"),
        )
        .sort_values(["wm_latency", "compare_delay"])
    )

    baseline_summary = None
    if baseline_df is not None:
        baseline_dynamic_df = baseline_df[
            (baseline_df["delay"] <= MAX_COMPARE_POLICY_LATENCY)
            & (baseline_df["execute_horizon"] == baseline_df["delay"].clip(lower=1))
        ].copy()
        if baseline_dynamic_df.empty:
            raise ValueError("No baseline rows available for dynamic-horizon comparison")
        baseline_dynamic_df["compare_delay"] = baseline_dynamic_df["delay"]
        baseline_summary = (
            baseline_dynamic_df.groupby(["method", "compare_delay"], as_index=False)
            .agg(
                solve_rate=("returned_episode_solved", "mean"),
            )
            .sort_values(
                by=["method", "compare_delay"],
                key=lambda col: col.map(_method_sort_key) if col.name == "method" else col,
            )
        )

    y_min, y_max = 0.35, 0.95
    wm_latencies = sorted(wm_summary["wm_latency"].unique())
    colors = plt.cm.Blues(np.linspace(0.9, 0.45, len(wm_latencies)))
    baseline_colors = {
        "naive": "#E35D5B",
        "realtime": "#5DBE61",
        "vlash": "#8E67B8",
    }
    band_half_width = 0.02

    def _plot_paper_line(line_df: pd.DataFrame, label: str, color: str) -> None:
        x = line_df["compare_delay"].to_numpy(dtype=float)
        y = line_df["solve_rate"].to_numpy(dtype=float)
        ax.fill_between(
            x,
            np.clip(y - band_half_width, y_min, y_max),
            np.clip(y + band_half_width, y_min, y_max),
            color=color,
            alpha=0.16,
            linewidth=0,
        )
        ax.plot(
            x,
            y,
            color=color,
            marker="o",
            linewidth=1.6,
            markersize=4.5,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=label,
        )

    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for wm_latency, color in zip(wm_latencies, colors):
        line_df = wm_summary[wm_summary["wm_latency"] == wm_latency].sort_values("compare_delay")
        _plot_paper_line(line_df, label=f"WM4VLA(WM_D = {wm_latency})", color=color)
    if baseline_summary is not None:
        baseline_legend_order = ["vlash", "realtime", "naive"]
        available_methods = set(baseline_summary["method"].unique())
        ordered_methods = [method for method in baseline_legend_order if method in available_methods]
        ordered_methods.extend(
            method for method in sorted(available_methods, key=_method_sort_key) if method not in baseline_legend_order
        )
        for method in ordered_methods:
            line_df = baseline_summary[baseline_summary["method"] == method].sort_values("compare_delay")
            color = baseline_colors.get(method, "#7A7A7A")
            _plot_paper_line(line_df, label=_method_label(method), color=color)

    ax.set_title(title)
    ax.set_xlabel("Policy Latency")
    ax.set_ylabel("Solve Rate")
    ax.set_xlim(0, MAX_COMPARE_POLICY_LATENCY)
    ax.set_xticks(range(0, MAX_COMPARE_POLICY_LATENCY + 1))
    ax.set_ylim(y_min, y_max)
    ax.set_yticks(np.arange(y_min, y_max + 0.01, 0.10))
    ax.set_axisbelow(True)
    ax.grid(True, color="#D6D6D6", alpha=0.45, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#CFCFCF")
        spine.set_linewidth(1.0)
    legend = ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, -0.01),
        frameon=True,
        framealpha=0.78,
        ncols=1,
        borderaxespad=0.0,
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#CFCFCF")
    legend.get_frame().set_linewidth(1.0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main(config: PlotConfig) -> None:
    results_path = pathlib.Path(config.results_csv)
    output_dir = pathlib.Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_path)
    _validate_columns(df)

    df["wm_latency"] = df["wm_latency"].astype(int)
    df["policy_latency"] = df["policy_latency"].astype(int)
    df["execute_horizon"] = df["execute_horizon"].astype(int)
    df["returned_episode_solved"] = df["returned_episode_solved"].astype(float)
    df["total_latency"] = (df["wm_latency"] + df["policy_latency"]).astype(int)
    if "level" in df.columns:
        df["level"] = df["level"].astype(str)

    baseline_dfs = []
    if config.vlash_results_csv is not None:
        vlash_df = pd.read_csv(config.vlash_results_csv)
        vlash_df = _normalize_baseline_df(vlash_df, name="vlash results.csv", require_method=False)
        if "method" in vlash_df.columns:
            vlash_df = vlash_df[vlash_df["method"] == "vlash"].copy()
        else:
            vlash_df["method"] = "vlash"
        baseline_dfs.append(vlash_df)

    if config.flow_results_csv is not None:
        flow_df = pd.read_csv(config.flow_results_csv)
        flow_df = _normalize_baseline_df(flow_df, name="flow results.csv", require_method=True)
        flow_df = flow_df[flow_df["method"].isin(config.flow_methods)].copy()
        if flow_df.empty:
            raise ValueError(f"No rows found in flow results.csv for methods: {tuple(config.flow_methods)}")
        baseline_dfs.append(flow_df)

    baseline_df = pd.concat(baseline_dfs, ignore_index=True) if baseline_dfs else None

    for wm_latency in sorted(df["wm_latency"].unique()):
        wm_df = df[
            (df["wm_latency"] == wm_latency)
            & (df["policy_latency"] <= MAX_COMPARE_POLICY_LATENCY)
        ].copy()

        _plot_lines(
            wm_df,
            x_col="execute_horizon",
            group_col="policy_latency",
            title=f"Execution horizon vs solve rate (wm_latency = {wm_latency})",
            x_label="Execution horizon",
            output_path=output_dir / f"execution_horizon_vs_solve_rate_wm_latency_{wm_latency}.png",
            dpi=config.figure_dpi,
        )

        dynamic_horizon_df = wm_df[
            (wm_df["policy_latency"] <= MAX_COMPARE_POLICY_LATENCY)
            & (wm_df["execute_horizon"] == wm_df["policy_latency"].clip(lower=1))
        ].copy()
        _plot_lines(
            dynamic_horizon_df,
            x_col="policy_latency",
            group_col=None,
            title=(
                "Policy latency vs solve rate "
                f"(wm_latency = {wm_latency}, execution_horizon = max(policy_latency, 1))"
            ),
            x_label="Policy latency",
            output_path=output_dir / f"policy_latency_vs_solve_rate_wm_latency_{wm_latency}.png",
            dpi=config.figure_dpi,
        )

        if baseline_df is None:
            continue

        _plot_compare_execution_horizon(
            wm_df,
            baseline_df,
            wm_latency=wm_latency,
            output_path=output_dir / f"compare_execution_horizon_vs_solve_rate_wm_latency_{wm_latency}.png",
            dpi=config.figure_dpi,
        )

    _plot_compare_dynamic_horizon(
        df,
        baseline_df,
        title="Average Over Environments",
        output_path=output_dir / "compare_policy_latency_vs_solve_rate_all_wm_latency.png",
        dpi=config.figure_dpi,
    )

    if "level" in df.columns:
        env_output_dir = output_dir / "compare_policy_latency_by_env"
        env_output_dir.mkdir(parents=True, exist_ok=True)
        for level in sorted(df["level"].unique()):
            level_baseline_df = (
                baseline_df[baseline_df["level"] == level].copy()
                if baseline_df is not None and "level" in baseline_df.columns
                else None
            )
            _plot_compare_dynamic_horizon(
                df[df["level"] == level].copy(),
                level_baseline_df,
                title=_level_title(level),
                output_path=env_output_dir / f"compare_policy_latency_vs_solve_rate_{_level_stem(level)}.png",
                dpi=config.figure_dpi,
            )


if __name__ == "__main__":
    tyro.cli(main)
