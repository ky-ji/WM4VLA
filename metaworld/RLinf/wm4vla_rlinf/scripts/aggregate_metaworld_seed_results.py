#!/usr/bin/env python3
"""Aggregate validated MetaWorld comparison tables across evaluation seeds."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

from wm4vla_rlinf.benchmarks.metaworld_results import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    episode_seed,
    paired_task_cluster_bootstrap,
    rollout_pairing_key,
    task_cluster_bootstrap_rate,
    validate_rollout_records,
    wilson_score_interval,
    write_json_atomic,
)

CANONICAL_EVAL_SEEDS = (0, 1, 2)


def canonical_condition_order(delay: int) -> tuple[str, ...]:
    if delay <= 0:
        raise ValueError(f"Canonical visual delay must be positive, got {delay}.")
    return (
        "base-current",
        "posttrained-current",
        f"posttrained-stale-d{delay}",
        f"posttrained-wm-d{delay}",
    )


def canonical_paired_contrasts(
    delay: int,
) -> tuple[tuple[str, str, str], ...]:
    order = canonical_condition_order(delay)
    return (
        ("posttraining_gain", order[1], order[0]),
        (f"stale_d{delay}_penalty", order[2], order[1]),
        (f"wm_d{delay}_vs_stale_d{delay}", order[3], order[2]),
        (f"wm_d{delay}_vs_current", order[3], order[1]),
    )


CANONICAL_CONDITION_ORDER = canonical_condition_order(8)
PAIRED_CONTRASTS = canonical_paired_contrasts(8)


def _condition_delay(condition_order: tuple[str, ...]) -> int:
    if len(condition_order) != 4:
        raise ValueError("Canonical comparison must contain four conditions.")
    prefix = "posttrained-stale-d"
    stale_name = condition_order[2]
    if not stale_name.startswith(prefix):
        raise ValueError("Canonical stale condition name is malformed.")
    delay = int(stale_name.removeprefix(prefix))
    if condition_order != canonical_condition_order(delay) or delay not in {6, 8}:
        raise ValueError("Canonical condition IDs/order are inconsistent.")
    return delay


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="Per-seed comparison JSON files.")
    parser.add_argument("--output-json", required=True, help="Aggregate JSON path.")
    parser.add_argument("--output-csv", help="Optional aggregate CSV path.")
    parser.add_argument("--output-markdown", help="Optional aggregate Markdown path.")
    return parser.parse_args()


def _pooled_result(results: list[dict[str, Any]]) -> dict[str, Any]:
    successes = sum(int(result["successes"]) for result in results)
    episodes = sum(int(result["episodes"]) for result in results)
    ci95_low, ci95_high = wilson_score_interval(successes, episodes)
    return {
        "successes": successes,
        "episodes": episodes,
        "success_rate": successes / episodes,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
    }


def build_seed_aggregate(
    comparisons: list[dict[str, Any]],
    *,
    source_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Validate per-seed tables and pool their condition metrics."""
    if not comparisons:
        raise ValueError("No seed comparisons were provided.")
    if any(not item.get("completed", False) for item in comparisons):
        raise ValueError("All seed comparisons must be complete.")

    canonical_presence = [bool(item.get("canonical", False)) for item in comparisons]
    if any(canonical_presence) and not all(canonical_presence):
        raise ValueError("Cannot mix canonical and non-canonical seed comparisons.")
    canonical = all(canonical_presence)
    comparisons = sorted(comparisons, key=lambda item: int(item["eval_seed"]))
    eval_seeds = [int(item["eval_seed"]) for item in comparisons]
    if len(set(eval_seeds)) != len(eval_seeds):
        raise ValueError(f"Duplicate evaluation seeds: {eval_seeds}")
    if canonical and tuple(eval_seeds) != CANONICAL_EVAL_SEEDS:
        raise ValueError(
            "Canonical aggregation requires exactly evaluation seeds "
            f"{CANONICAL_EVAL_SEEDS}, got {tuple(eval_seeds)}."
        )
    num_tasks = {int(item["num_tasks"]) for item in comparisons}
    trial_counts = {int(item["num_trials_per_task"]) for item in comparisons}
    task_lists = {tuple(item["tasks"]) for item in comparisons}
    difficulty_orders = {
        tuple(item["difficulty_order"]) for item in comparisons
    }
    condition_orders = {
        tuple(row.get("condition_id", row["experiment"]) for row in item["conditions"])
        for item in comparisons
    }
    if len(num_tasks) != 1 or len(task_lists) != 1:
        raise ValueError("Seed comparisons use different MetaWorld task sets.")
    if len(trial_counts) != 1:
        raise ValueError("Seed comparisons use different trial counts.")
    if len(difficulty_orders) != 1:
        raise ValueError("Seed comparisons use different difficulty groups.")
    if len(condition_orders) != 1:
        raise ValueError("Seed comparisons use different condition orders.")
    if canonical:
        if num_tasks != {50} or trial_counts != {10}:
            raise ValueError("Canonical aggregation requires MT50 with 10 trials/task.")
        canonical_delay = _condition_delay(next(iter(condition_orders)))
    else:
        canonical_delay = None

    difficulty_order = list(next(iter(difficulty_orders)))
    condition_order = list(next(iter(condition_orders)))
    rows_by_seed = {
        int(comparison["eval_seed"]): {
            row.get("condition_id", row["experiment"]): row
            for row in comparison["conditions"]
        }
        for comparison in comparisons
    }

    all_rollouts_by_condition: dict[str, list[dict[str, Any]]] = {
        condition: [] for condition in condition_order
    }
    for comparison in comparisons:
        for row in comparison["conditions"]:
            condition = row.get("condition_id", row["experiment"])
            rollouts = row.get("rollouts")
            if canonical and rollouts is None:
                raise ValueError("Canonical aggregation requires rollout records.")
            if rollouts is not None:
                normalized = validate_rollout_records(
                    rollouts,
                    selected_tasks=comparison["tasks"],
                    eval_seed=int(comparison["eval_seed"]),
                    num_trials_per_task=int(comparison["num_trials_per_task"]),
                    require_complete=True,
                )
                successes = sum(int(record["success"]) for record in normalized)
                if successes != int(row["overall"]["successes"]) or len(
                    normalized
                ) != int(row["overall"]["episodes"]):
                    raise ValueError(
                        f"Condition {condition!r} counts do not match its rollouts."
                    )
                if canonical:
                    for record in normalized:
                        expected_reset = episode_seed(
                            int(comparison["eval_seed"]),
                            comparison["tasks"],
                            str(record["task"]),
                            int(record["trial_id"]),
                        )
                        if int(record["reset_seed"]) != expected_reset:
                            raise ValueError(
                                f"Condition {condition!r} has a reset-seed mismatch."
                            )
                all_rollouts_by_condition[condition].extend(normalized)

    if canonical:
        reference_condition = condition_order[0]
        reference = {
            rollout_pairing_key(record): int(record["reset_seed"])
            for record in all_rollouts_by_condition[reference_condition]
        }
        expected_pairs = len(CANONICAL_EVAL_SEEDS) * 50 * 10
        if (
            len(all_rollouts_by_condition[reference_condition]) != expected_pairs
            or len(reference) != expected_pairs
        ):
            raise ValueError(
                f"Canonical pairing coverage is {len(reference)}, expected {expected_pairs}."
            )
        if len(set(reference.values())) != expected_pairs:
            raise ValueError(
                "Canonical reset seeds are not globally unique across 3x50x10 rollouts."
            )
        for condition in condition_order[1:]:
            if len(all_rollouts_by_condition[condition]) != expected_pairs:
                raise ValueError(
                    f"Condition {condition!r} does not contain {expected_pairs} rollouts."
                )
            current = {
                rollout_pairing_key(record): int(record["reset_seed"])
                for record in all_rollouts_by_condition[condition]
            }
            if current != reference:
                raise ValueError(
                    f"Condition {condition!r} is not paired to {reference_condition!r}."
                )
    conditions = []
    for condition_name in condition_order:
        seed_rows = [rows_by_seed[seed][condition_name] for seed in eval_seeds]
        descriptors = {
            (
                row["checkpoint"],
                row["visual_input"],
                int(row["delay_steps"]),
            )
            for row in seed_rows
        }
        if len(descriptors) != 1:
            raise ValueError(
                f"Condition descriptor mismatch for {condition_name!r}."
            )
        checkpoint, visual_input, delay_steps = descriptors.pop()
        provenances = {
            json.dumps(row.get("provenance"), sort_keys=True)
            for row in seed_rows
        }
        if canonical and len(provenances) != 1:
            raise ValueError(
                f"Condition {condition_name!r} changes artifact provenance across seeds."
            )
        seed_rates = {
            str(seed): float(rows_by_seed[seed][condition_name]["overall"]["success_rate"])
            for seed in eval_seeds
        }
        rates = list(seed_rates.values())
        pooled = _pooled_result([row["overall"] for row in seed_rows])
        task_macro_bootstrap = (
            task_cluster_bootstrap_rate(all_rollouts_by_condition[condition_name])
            if all_rollouts_by_condition[condition_name]
            else None
        )
        by_difficulty = {
            difficulty: _pooled_result(
                [row["by_difficulty"][difficulty] for row in seed_rows]
            )
            for difficulty in difficulty_order
        }
        scheduled_replans = sum(
            int(row["latency"].get("scheduled_replans", 0)) for row in seed_rows
        )
        world_model_replans = sum(
            int(row["latency"].get("world_model_replans", 0)) for row in seed_rows
        )
        warmup_replans = sum(
            int(row["latency"].get("warmup_replans", 0)) for row in seed_rows
        )
        conditions.append(
            {
                "experiment": condition_name,
                "checkpoint": checkpoint,
                "visual_input": visual_input,
                "delay_steps": delay_steps,
                "seed_success_rates": seed_rates,
                "mean_success_rate": statistics.mean(rates),
                "sample_std_success_rate": (
                    statistics.stdev(rates) if len(rates) > 1 else 0.0
                ),
                "pooled": pooled,
                "task_macro_bootstrap": task_macro_bootstrap,
                "by_difficulty": by_difficulty,
                "provenance": seed_rows[0].get("provenance"),
                "latency": {
                    "scheduled_replans": scheduled_replans,
                    "world_model_replans": world_model_replans,
                    "warmup_replans": warmup_replans,
                    "world_model_utilization": (
                        world_model_replans / scheduled_replans
                        if scheduled_replans
                        else 0.0
                    ),
                },
            }
        )

    paired_contrasts = []
    if canonical:
        assert canonical_delay is not None
        for contrast_id, treatment, control in canonical_paired_contrasts(
            canonical_delay
        ):
            paired_contrasts.append(
                {
                    "contrast_id": contrast_id,
                    "treatment": treatment,
                    "control": control,
                    "estimand": "paired MT50 task-macro success-rate difference",
                    **paired_task_cluster_bootstrap(
                        all_rollouts_by_condition[treatment],
                        all_rollouts_by_condition[control],
                    ),
                }
            )

    return {
        "schema_version": 2 if canonical else 1,
        "completed": True,
        "canonical": canonical,
        "eval_seeds": eval_seeds,
        "num_seeds": len(eval_seeds),
        "num_tasks": num_tasks.pop(),
        "num_trials_per_task_per_seed": trial_counts.pop(),
        "tasks": list(next(iter(task_lists))),
        "difficulty_order": difficulty_order,
        "source_paths": list(source_paths or []),
        "conditions": conditions,
        "paired_contrasts": paired_contrasts,
        "statistical_protocol": {
            "estimand": "MT50 task-macro success rate",
            "pairing_unit": ["eval_seed", "task", "trial_id"],
            "bootstrap_resampling_unit": "task_cluster",
            "bootstrap_cluster_contents": (
                "all 3 evaluation seeds x 10 trials for one task"
            ),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "interval": "two-sided percentile 95%",
        },
    }


def _rate_cell(result: dict[str, Any]) -> str:
    return (
        f'{100.0 * result["success_rate"]:.1f}% '
        f'({result["successes"]}/{result["episodes"]})'
    )


def write_csv(path: str, aggregate: dict[str, Any]) -> None:
    """Write condition estimates and paired contrasts as one tidy CSV."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    seeds = aggregate["eval_seeds"]
    difficulties = aggregate["difficulty_order"]
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        condition_header = [
            "row_type",
            "condition",
            "checkpoint",
            "visual_input",
            "delay_steps",
            *[f"seed_{seed}_success_rate" for seed in seeds],
            "mean_success_rate",
            "sample_std_success_rate",
            *[f"{item}_pooled_success_rate" for item in difficulties],
            "pooled_successes",
            "pooled_episodes",
            "pooled_success_rate",
            "pooled_binomial_wilson_ci95_low",
            "pooled_binomial_wilson_ci95_high",
            "task_macro_bootstrap_ci95_low",
            "task_macro_bootstrap_ci95_high",
            "world_model_replans",
            "world_model_utilization",
        ]
        contrast_header = [
            "contrast_id",
            "treatment",
            "control",
            "paired_task_macro_difference",
            "paired_bootstrap_ci95_low",
            "paired_bootstrap_ci95_high",
            "paired_num_rollouts",
        ]
        writer.writerow([*condition_header, *contrast_header])
        for row in aggregate["conditions"]:
            pooled = row["pooled"]
            bootstrap = row.get("task_macro_bootstrap") or {}
            latency = row["latency"]
            condition_values = [
                    "condition",
                    row["experiment"],
                    row["checkpoint"],
                    row["visual_input"],
                    row["delay_steps"],
                    *[row["seed_success_rates"][str(seed)] for seed in seeds],
                    row["mean_success_rate"],
                    row["sample_std_success_rate"],
                    *[
                        row["by_difficulty"][item]["success_rate"]
                        for item in difficulties
                    ],
                    pooled["successes"],
                    pooled["episodes"],
                    pooled["success_rate"],
                    pooled["ci95_low"],
                    pooled["ci95_high"],
                    bootstrap.get("ci95_low", ""),
                    bootstrap.get("ci95_high", ""),
                    latency["world_model_replans"],
                    latency["world_model_utilization"],
                ]
            writer.writerow([*condition_values, *([""] * len(contrast_header))])
        for contrast in aggregate.get("paired_contrasts", []):
            contrast_values = [
                contrast["contrast_id"],
                contrast["treatment"],
                contrast["control"],
                contrast["estimate"],
                contrast["ci95_low"],
                contrast["ci95_high"],
                contrast["num_pairs"],
            ]
            writer.writerow(
                [
                    "paired_contrast",
                    *([""] * (len(condition_header) - 1)),
                    *contrast_values,
                ]
            )


def write_markdown(path: str, aggregate: dict[str, Any]) -> None:
    """Write a compact cross-seed Markdown success table."""
    seeds = aggregate["eval_seeds"]
    difficulties = aggregate["difficulty_order"]
    headers = [
        "Condition",
        *[f"Seed {seed}" for seed in seeds],
        "Mean ± SD",
        *[item.replace("_", " ").title() for item in difficulties],
        "Task-macro (bootstrap 95% CI)",
        "WM replans",
    ]
    lines = [
        "# Cross-seed MetaWorld success-rate comparison",
        "",
        f'- Evaluation seeds: {", ".join(str(seed) for seed in seeds)}',
        f'- Tasks: {aggregate["num_tasks"]}',
        (
            "- Trials per task per seed: "
            f'{aggregate["num_trials_per_task_per_seed"]}'
        ),
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in aggregate["conditions"]:
        pooled = row["pooled"]
        bootstrap = row.get("task_macro_bootstrap")
        ci_low = bootstrap["ci95_low"] if bootstrap is not None else pooled["ci95_low"]
        ci_high = (
            bootstrap["ci95_high"] if bootstrap is not None else pooled["ci95_high"]
        )
        pooled_cell = (
            f'{100.0 * pooled["success_rate"]:.1f}% '
            f'({pooled["successes"]}/{pooled["episodes"]}; '
            f'{100.0 * ci_low:.1f}–'
            f'{100.0 * ci_high:.1f}%)'
        )
        latency = row["latency"]
        replans = int(latency["world_model_replans"])
        replan_cell = (
            f'{replans} ({100.0 * latency["world_model_utilization"]:.1f}%)'
            if replans
            else "—"
        )
        cells = [
            row["experiment"],
            *[
                f'{100.0 * row["seed_success_rates"][str(seed)]:.1f}%'
                for seed in seeds
            ],
            (
                f'{100.0 * row["mean_success_rate"]:.1f}% ± '
                f'{100.0 * row["sample_std_success_rate"]:.1f}'
            ),
            *[_rate_cell(row["by_difficulty"][item]) for item in difficulties],
            pooled_cell,
            replan_cell,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if aggregate.get("paired_contrasts"):
        lines.extend(
            [
                "",
                "## Paired task-cluster bootstrap contrasts",
                "",
                "| Contrast (treatment − control) | Difference | 95% CI | Pairs |",
                "|---|---:|---:|---:|",
            ]
        )
        for contrast in aggregate["paired_contrasts"]:
            lines.append(
                f'| {contrast["treatment"]} − {contrast["control"]} | '
                f'{100.0 * contrast["estimate"]:.1f} pp | '
                f'{100.0 * contrast["ci95_low"]:.1f} to '
                f'{100.0 * contrast["ci95_high"]:.1f} pp | '
                f'{contrast["num_pairs"]} |'
            )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Read, validate, and aggregate per-seed comparison files."""
    args = parse_args()
    paths = [Path(path) for path in args.inputs]
    comparisons = [json.loads(path.read_text()) for path in paths]
    aggregate = build_seed_aggregate(
        comparisons,
        source_paths=[str(path.resolve()) for path in paths],
    )
    write_json_atomic(args.output_json, aggregate)
    if args.output_csv:
        write_csv(args.output_csv, aggregate)
    if args.output_markdown:
        write_markdown(args.output_markdown, aggregate)


if __name__ == "__main__":
    main()
