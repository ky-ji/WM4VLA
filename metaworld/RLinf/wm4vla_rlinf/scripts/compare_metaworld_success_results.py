#!/usr/bin/env python3
"""Validate comparable MetaWorld runs and emit a success-rate table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from wm4vla_rlinf.benchmarks.metaworld_results import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    episode_seed,
    paired_task_cluster_bootstrap,
    policy_noise_seed,
    rollout_pairing_key,
    task_cluster_bootstrap_rate,
    validate_rollout_records,
    wilson_score_interval,
    write_json_atomic,
)

PREFERRED_DIFFICULTY_ORDER = ("easy", "medium", "hard", "very_hard")


def canonical_condition_order(delay: int) -> tuple[str, ...]:
    if delay <= 0:
        raise ValueError(f"Canonical visual delay must be positive, got {delay}.")
    return (
        "base-current",
        "posttrained-current",
        f"posttrained-stale-d{delay}",
        f"posttrained-wm-d{delay}",
    )


def canonical_condition_contract(delay: int) -> dict[str, tuple[str, str]]:
    order = canonical_condition_order(delay)
    return {
        order[0]: ("base", "current"),
        order[1]: ("posttrained", "current"),
        order[2]: ("posttrained", "stale"),
        order[3]: ("posttrained", "world_model"),
    }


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


# Backward-compatible public constants for the original D=8 paper protocol.
CANONICAL_CONDITION_ORDER = canonical_condition_order(8)
CANONICAL_CONDITION_CONTRACT = canonical_condition_contract(8)
PAIRED_CONTRASTS = canonical_paired_contrasts(8)


def _canonical_delay(payloads: list[dict[str, Any]]) -> int:
    values = set()
    for payload in payloads:
        setup = payload["canonical_setup"]
        value = int(
            setup.get(
                "world_model_max_delay",
                max(
                    int(setup.get("stale_delay", 0)),
                    int(setup.get("world_model_delay", 0)),
                    8,
                ),
            )
        )
        values.add(value)
    if len(values) != 1:
        raise ValueError(f"Canonical conditions disagree on visual delay: {values}.")
    delay = values.pop()
    if delay not in {6, 8}:
        raise ValueError(f"Unsupported canonical visual delay: {delay}.")
    return delay


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="Merged condition JSON files.")
    parser.add_argument("--output-json", required=True, help="Comparison JSON path.")
    parser.add_argument("--output-csv", help="Optional comparison CSV path.")
    parser.add_argument("--output-markdown", help="Optional Markdown table path.")
    return parser.parse_args()


def _condition_row(payload: dict[str, Any]) -> dict[str, Any]:
    if not payload.get("completed", False):
        raise ValueError(f"Incomplete condition: {payload.get('experiment')}")
    tasks = list(payload["tasks"])
    per_task = payload["per_task"]
    if len(per_task) != len(tasks) or set(per_task) != set(tasks):
        raise ValueError(f"Task coverage mismatch in {payload['experiment']!r}.")

    successes = sum(int(result["successes"]) for result in per_task.values())
    episodes = sum(int(result["episodes"]) for result in per_task.values())
    if successes != int(payload["overall"]["successes"]) or episodes != int(
        payload["overall"]["episodes"]
    ):
        raise ValueError(f"Overall counts mismatch in {payload['experiment']!r}.")
    expected_episodes = len(tasks) * int(payload["num_trials_per_task"])
    if episodes != expected_episodes:
        raise ValueError(
            f"Condition {payload['experiment']!r} has {episodes} episodes; "
            f"expected {expected_episodes}."
        )

    by_difficulty = payload.get("by_difficulty", {})
    if sum(int(item["episodes"]) for item in by_difficulty.values()) != episodes:
        raise ValueError(
            f"Difficulty counts do not cover {payload['experiment']!r}."
        )
    ci95_low, ci95_high = wilson_score_interval(successes, episodes)

    rollouts = payload.get("rollouts")
    task_macro_bootstrap = None
    if rollouts is not None:
        rollouts = validate_rollout_records(
            rollouts,
            selected_tasks=tasks,
            eval_seed=int(payload["eval_seed"]),
            num_trials_per_task=int(payload["num_trials_per_task"]),
            require_complete=True,
        )
        rollout_counts = {
            task: {
                "successes": sum(
                    int(record["success"])
                    for record in rollouts
                    if record["task"] == task
                ),
                "episodes": sum(record["task"] == task for record in rollouts),
            }
            for task in tasks
        }
        expected_counts = {
            task: {
                "successes": int(result["successes"]),
                "episodes": int(result["episodes"]),
            }
            for task, result in per_task.items()
        }
        if rollout_counts != expected_counts:
            raise ValueError("Per-task counts do not match rollout records.")
        task_macro_bootstrap = task_cluster_bootstrap_rate(rollouts)

    config = dict(payload.get("config", {}))
    latency = dict(payload.get("latency", {}))
    world_model_replans = int(latency.get("world_model_replans", 0))
    stale_delay = int(config.get("vlash_delay_steps", 0) or 0)
    world_model_delay = int(config.get("wm4vla_delay_steps", 0) or 0)
    canonical_setup = payload.get("canonical_setup")
    if canonical_setup is not None:
        vision_mode = str(canonical_setup["vision_mode"])
        visual_input, delay = {
            "current": ("current observation", 0),
            "stale": ("stale observation", int(canonical_setup["stale_delay"])),
            "world_model": (
                "DMD2 + LightVAE prediction",
                int(canonical_setup["world_model_delay"]),
            ),
        }[vision_mode]
    elif world_model_replans:
        visual_input, delay = "DMD2 + LightVAE prediction", world_model_delay
    elif stale_delay:
        visual_input, delay = "stale observation", stale_delay
    else:
        visual_input, delay = "current observation", 0

    checkpoint_path = str(config.get("pretrained_path", ""))
    return {
        "condition_id": str(payload["experiment"]),
        "experiment": str(payload["experiment"]),
        "checkpoint": Path(checkpoint_path).name if checkpoint_path else "",
        "visual_input": visual_input,
        "delay_steps": delay,
        "by_difficulty": by_difficulty,
        "per_task": per_task,
        "rollouts": rollouts,
        "task_macro_bootstrap": task_macro_bootstrap,
        "overall": {
            "successes": successes,
            "episodes": episodes,
            "success_rate": successes / episodes,
            "ci95_low": ci95_low,
            "ci95_high": ci95_high,
        },
        "latency": latency,
        "provenance": payload.get("provenance"),
        "canonical_setup": canonical_setup,
    }


def _validate_canonical_conditions(payloads: list[dict[str, Any]]) -> bool:
    canonical_presence = [
        "provenance" in payload and "canonical_setup" in payload
        for payload in payloads
    ]
    if any(canonical_presence) and not all(canonical_presence):
        raise ValueError("Cannot mix canonical and non-canonical conditions.")
    if not all(canonical_presence):
        return False

    canonical_delay = _canonical_delay(payloads)
    condition_order = canonical_condition_order(canonical_delay)
    condition_contract = canonical_condition_contract(canonical_delay)
    names = tuple(str(payload["experiment"]) for payload in payloads)
    if names != condition_order:
        raise ValueError(
            "Canonical conditions must have the exact stable order "
            f"{condition_order}, got {names}."
        )
    vision_specific_setup = {"vision_mode", "stale_delay", "world_model_delay"}
    common_setups = [
        {
            key: value
            for key, value in payload["canonical_setup"].items()
            if key not in vision_specific_setup
        }
        for payload in payloads
    ]
    if any(setup != common_setups[0] for setup in common_setups[1:]):
        raise ValueError(
            "Canonical setup fields other than the declared vision mode differ "
            "across conditions."
        )
    if common_setups[0].get("world_model_seed") != "episode_reset_seed":
        raise ValueError(
            "Canonical world-model seed source must be episode_reset_seed."
        )
    for payload in payloads:
        name = str(payload["experiment"])
        expected_policy, expected_vision = condition_contract[name]
        policy = str(payload["provenance"]["policy_label"])
        vision = str(payload["canonical_setup"]["vision_mode"])
        if (policy, vision) != (expected_policy, expected_vision):
            raise ValueError(
                f"Canonical condition {name!r} has policy/vision "
                f"{(policy, vision)}, expected {(expected_policy, expected_vision)}."
            )
        if len(payload["tasks"]) != 50 or int(payload["num_trials_per_task"]) != 10:
            raise ValueError("Canonical comparison requires MT50 with 10 trials/task.")
        if "rollouts" not in payload:
            raise ValueError("Canonical conditions require rollout-level records.")
        expected_delay = (
            canonical_delay if expected_vision in {"stale", "world_model"} else 0
        )
        for record in payload["rollouts"]:
            expected_reset_seed = episode_seed(
                int(payload["eval_seed"]),
                payload["tasks"],
                str(record["task"]),
                int(record["trial_id"]),
            )
            if int(record["reset_seed"]) != expected_reset_seed:
                raise ValueError(
                    f"Canonical reset seed mismatch for "
                    f"{(record['task'], record['trial_id'])}."
                )
            expected_policy_seeds = [
                policy_noise_seed(expected_reset_seed, replan_index)
                for replan_index in range(int(record["policy_replans"]))
            ]
            if list(record["policy_noise_seeds"]) != expected_policy_seeds:
                raise ValueError("Canonical policy-noise seed trace mismatch.")
            expected_world_model_seeds = (
                [expected_reset_seed] * int(record["policy_replans"])
                if expected_vision == "world_model"
                else []
            )
            if list(record["world_model_seeds"]) != expected_world_model_seeds:
                raise ValueError("Canonical world-model seed trace mismatch.")
            if any(int(delay) != expected_delay for delay in record["delay_trace"]):
                raise ValueError(
                    f"Canonical {name!r} rollout contains an incorrect delay."
                )
            if expected_vision != "world_model" and (
                int(record["world_model_replans"])
                or int(record["warmup_replans"])
            ):
                raise ValueError(
                    f"Canonical {name!r} unexpectedly used the world model."
                )

    common_artifact_names = {
        "norm_stats",
        "lightvae",
        "dmd2_checkpoint",
        "t5_embeddings",
        "dreamdojo_cr1_embedding",
        "dataset_snapshot",
        "teacher_lineage",
    }
    reference = payloads[0]["provenance"]
    for payload in payloads[1:]:
        provenance = payload["provenance"]
        for key in (
            "git_commit",
            "dataset_id",
            "dataset_revision",
            "artifact_tree_hash_contract",
        ):
            if provenance.get(key) != reference.get(key):
                raise ValueError(f"Canonical provenance mismatch for {key}.")
        for name in common_artifact_names:
            if provenance["artifacts"].get(name) != reference["artifacts"].get(name):
                raise ValueError(f"Canonical artifact mismatch for {name}.")

    posttrained = payloads[1:]
    for artifact_name in ("pi_weights", "pi_checkpoint_tree"):
        identities = {
            json.dumps(
                payload["provenance"]["artifacts"][artifact_name], sort_keys=True
            )
            for payload in posttrained
        }
        if len(identities) != 1:
            raise ValueError(
                f"Posttrained conditions use different {artifact_name} artifacts."
            )
    return True


def _validate_paired_rollouts(rows: list[dict[str, Any]]) -> None:
    if any(row["rollouts"] is None for row in rows):
        if not all(row["rollouts"] is None for row in rows):
            raise ValueError("Cannot mix rollout-level and count-only conditions.")
        return
    reference = {
        rollout_pairing_key(record): int(record["reset_seed"])
        for record in rows[0]["rollouts"]
    }
    if len(reference) != len(rows[0]["rollouts"]):
        raise ValueError("Duplicate rollout pairing keys in the reference condition.")
    if len(set(reference.values())) != len(reference):
        raise ValueError("Reset seeds collide within one evaluation seed.")
    for row in rows[1:]:
        current = {
            rollout_pairing_key(record): int(record["reset_seed"])
            for record in row["rollouts"]
        }
        if current != reference:
            raise ValueError(
                f"Condition {row['condition_id']!r} is not rollout-paired."
            )


def _paired_contrasts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name = {row["condition_id"]: row for row in rows}
    delayed_values = {
        int(row["delay_steps"])
        for row in rows
        if row["visual_input"] != "current observation"
    }
    if len(delayed_values) != 1:
        return []
    delay = delayed_values.pop()
    condition_order = canonical_condition_order(delay)
    if not set(condition_order).issubset(by_name) or any(
        row["rollouts"] is None for row in rows
    ):
        return []
    contrasts = []
    for contrast_id, treatment, control in canonical_paired_contrasts(delay):
        statistic = paired_task_cluster_bootstrap(
            by_name[treatment]["rollouts"],
            by_name[control]["rollouts"],
        )
        contrasts.append(
            {
                "contrast_id": contrast_id,
                "treatment": treatment,
                "control": control,
                "estimand": "paired MT50 task-macro success-rate difference",
                **statistic,
            }
        )
    return contrasts


def build_comparison(
    payloads: list[dict[str, Any]],
    *,
    source_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Validate condition comparability and return a compact table payload."""
    if not payloads:
        raise ValueError("No condition payloads were provided.")
    canonical = _validate_canonical_conditions(payloads)
    task_lists = {tuple(payload["tasks"]) for payload in payloads}
    eval_seeds = {int(payload["eval_seed"]) for payload in payloads}
    trial_counts = {int(payload["num_trials_per_task"]) for payload in payloads}
    experiment_names = [str(payload["experiment"]) for payload in payloads]
    if len(task_lists) != 1:
        raise ValueError("Conditions use different task lists or task orderings.")
    if len(eval_seeds) != 1:
        raise ValueError(f"Conditions use different seeds: {sorted(eval_seeds)}")
    if len(trial_counts) != 1:
        raise ValueError(
            f"Conditions use different trial counts: {sorted(trial_counts)}"
        )
    if len(set(experiment_names)) != len(experiment_names):
        raise ValueError(f"Duplicate condition names: {experiment_names}")

    rows = [_condition_row(payload) for payload in payloads]
    _validate_paired_rollouts(rows)
    difficulty_names = {
        difficulty for row in rows for difficulty in row["by_difficulty"]
    }
    difficulty_order = [
        difficulty
        for difficulty in PREFERRED_DIFFICULTY_ORDER
        if difficulty in difficulty_names
    ]
    difficulty_order.extend(sorted(difficulty_names - set(difficulty_order)))
    tasks = next(iter(task_lists))
    return {
        "schema_version": 2 if rows[0]["rollouts"] is not None else 1,
        "completed": True,
        "canonical": canonical,
        "eval_seed": eval_seeds.pop(),
        "num_trials_per_task": trial_counts.pop(),
        "num_tasks": len(tasks),
        "tasks": list(tasks),
        "difficulty_order": difficulty_order,
        "source_paths": list(source_paths or []),
        "conditions": rows,
        "paired_contrasts": _paired_contrasts(rows),
        "statistical_protocol": {
            "estimand": "MT50 task-macro success rate",
            "pairing_unit": ["eval_seed", "task", "trial_id"],
            "bootstrap_resampling_unit": "task_cluster",
            "bootstrap_cluster_contents": (
                "all trials for one task in this evaluation seed"
            ),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "interval": "two-sided percentile 95%",
        },
    }


def _rate_cell(result: dict[str, Any] | None) -> str:
    if not result:
        return "—"
    return (
        f'{100.0 * float(result["success_rate"]):.1f}% '
        f'({int(result["successes"])}/{int(result["episodes"])})'
    )


def write_csv(path: str, comparison: dict[str, Any]) -> None:
    """Write a machine-readable condition comparison CSV."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    difficulty_order = comparison["difficulty_order"]
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "condition",
                "checkpoint",
                "visual_input",
                "delay_steps",
                *[f"{item}_success_rate" for item in difficulty_order],
                "successes",
                "episodes",
                "success_rate",
                "ci95_low",
                "ci95_high",
                "task_macro_bootstrap_ci95_low",
                "task_macro_bootstrap_ci95_high",
                "world_model_replans",
                "world_model_utilization",
            ]
        )
        for row in comparison["conditions"]:
            overall = row["overall"]
            latency = row["latency"]
            bootstrap = row.get("task_macro_bootstrap") or {}
            writer.writerow(
                [
                    row["experiment"],
                    row["checkpoint"],
                    row["visual_input"],
                    row["delay_steps"],
                    *[
                        row["by_difficulty"].get(item, {}).get("success_rate", "")
                        for item in difficulty_order
                    ],
                    overall["successes"],
                    overall["episodes"],
                    overall["success_rate"],
                    overall["ci95_low"],
                    overall["ci95_high"],
                    bootstrap.get("ci95_low", ""),
                    bootstrap.get("ci95_high", ""),
                    latency.get("world_model_replans", 0),
                    latency.get("world_model_utilization", 0.0),
                ]
            )


def write_markdown(path: str, comparison: dict[str, Any]) -> None:
    """Write a human-readable condition comparison table."""
    difficulty_order = comparison["difficulty_order"]
    headers = [
        "Condition",
        "VLA checkpoint",
        "Visual input",
        "Delay",
        *[item.replace("_", " ").title() for item in difficulty_order],
        "Task-macro (bootstrap 95% CI)",
        "WM replans",
    ]
    lines = [
        "# MetaWorld success-rate comparison",
        "",
        f'- Evaluation seed: {comparison["eval_seed"]}',
        f'- Tasks: {comparison["num_tasks"]}',
        f'- Trials per task: {comparison["num_trials_per_task"]}',
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in comparison["conditions"]:
        overall = row["overall"]
        bootstrap = row.get("task_macro_bootstrap")
        ci_low = (
            bootstrap["ci95_low"] if bootstrap is not None else overall["ci95_low"]
        )
        ci_high = (
            bootstrap["ci95_high"] if bootstrap is not None else overall["ci95_high"]
        )
        overall_cell = (
            f'{100.0 * overall["success_rate"]:.1f}% '
            f'({overall["successes"]}/{overall["episodes"]}; '
            f'{100.0 * ci_low:.1f}–'
            f'{100.0 * ci_high:.1f}%)'
        )
        latency = row["latency"]
        wm_replans = int(latency.get("world_model_replans", 0))
        wm_cell = (
            f'{wm_replans} ({100.0 * latency.get("world_model_utilization", 0.0):.1f}%)'
            if wm_replans
            else "—"
        )
        cells = [
            row["experiment"],
            row["checkpoint"],
            row["visual_input"],
            str(row["delay_steps"]),
            *[
                _rate_cell(row["by_difficulty"].get(item))
                for item in difficulty_order
            ],
            overall_cell,
            wm_cell,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if comparison.get("paired_contrasts"):
        lines.extend(
            [
                "",
                "## Paired task-cluster bootstrap contrasts",
                "",
                "| Contrast (treatment − control) | Difference | 95% CI | Pairs |",
                "|---|---:|---:|---:|",
            ]
        )
        for contrast in comparison["paired_contrasts"]:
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
    """Read, validate, and compare merged condition results."""
    args = parse_args()
    input_paths = [Path(path) for path in args.inputs]
    payloads = [json.loads(path.read_text()) for path in input_paths]
    comparison = build_comparison(
        payloads,
        source_paths=[str(path.resolve()) for path in input_paths],
    )
    write_json_atomic(args.output_json, comparison)
    if args.output_csv:
        write_csv(args.output_csv, comparison)
    if args.output_markdown:
        write_markdown(args.output_markdown, comparison)


if __name__ == "__main__":
    main()
