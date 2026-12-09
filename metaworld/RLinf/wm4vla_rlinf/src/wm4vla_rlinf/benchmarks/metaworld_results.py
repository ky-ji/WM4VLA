"""Reproducible task sharding and result I/O for MetaWorld evaluation."""

from __future__ import annotations

import json
import math
import os
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20_260_715
ROLLOUT_SCHEMA_VERSION = 1
ROLLOUT_PAIRING_FIELDS = ("eval_seed", "task", "trial_id")


def wilson_score_interval(
    successes: int,
    episodes: int,
    *,
    z_score: float = 1.959963984540054,
) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial success rate."""
    successes = int(successes)
    episodes = int(episodes)
    if episodes <= 0:
        raise ValueError("episodes must be positive.")
    if not 0 <= successes <= episodes:
        raise ValueError(f"successes must be in [0, {episodes}], got {successes}.")
    probability = successes / episodes
    z_squared = z_score**2
    denominator = 1.0 + z_squared / episodes
    center = (probability + z_squared / (2.0 * episodes)) / denominator
    radius = (
        z_score
        * math.sqrt(
            probability * (1.0 - probability) / episodes
            + z_squared / (4.0 * episodes**2)
        )
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def select_eval_tasks(
    all_tasks: Sequence[str],
    task_names: Sequence[str] | None = None,
    num_task_shards: int = 1,
    task_shard_index: int = 0,
) -> list[str]:
    """Select a deterministic round-robin shard of MetaWorld tasks.

    Args:
        all_tasks: Canonical ordered task list.
        task_names: Optional explicit subset, in the requested order.
        num_task_shards: Number of disjoint task shards.
        task_shard_index: Zero-based shard index.

    Returns:
        Tasks assigned to the selected shard.

    Raises:
        ValueError: If task names or shard parameters are invalid.
    """
    canonical = list(all_tasks)
    if len(canonical) != len(set(canonical)):
        raise ValueError("all_tasks contains duplicate task names.")
    if num_task_shards <= 0:
        raise ValueError("num_task_shards must be positive.")
    if not 0 <= task_shard_index < num_task_shards:
        raise ValueError(
            "task_shard_index must be in "
            f"[0, {num_task_shards}), got {task_shard_index}."
        )

    selected = canonical if task_names is None else list(task_names)
    if len(selected) != len(set(selected)):
        raise ValueError("task_names contains duplicate task names.")
    known_tasks = set(canonical)
    unknown = [task for task in selected if task not in known_tasks]
    if unknown:
        raise ValueError(f"Unknown MetaWorld task(s): {', '.join(unknown)}")

    shard = selected[task_shard_index::num_task_shards]
    if not shard:
        raise ValueError(
            f"Task shard {task_shard_index}/{num_task_shards} is empty; "
            f"only {len(selected)} task(s) were selected."
        )
    return shard


def episode_seed(
    base_seed: int,
    canonical_tasks: Sequence[str],
    task_name: str,
    trial_id: int,
) -> int:
    """Return a collision-free task/trial seed shared by all conditions.

    Nested Cantor pairing is a bijection over non-negative integer tuples.  In
    particular, unlike an additive ``base_seed + trial_id`` construction, it
    cannot alias adjacent evaluation seeds with adjacent trial identifiers.
    """
    if base_seed < 0:
        raise ValueError("base_seed must be non-negative.")
    if trial_id < 0:
        raise ValueError("trial_id must be non-negative.")
    try:
        task_index = list(canonical_tasks).index(task_name)
    except ValueError as exc:
        raise ValueError(f"Unknown MetaWorld task: {task_name}") from exc
    return _cantor_pair(_cantor_pair(int(base_seed), task_index), int(trial_id))


def _cantor_pair(left: int, right: int) -> int:
    """Map one ordered pair of non-negative integers to one unique integer."""
    if left < 0 or right < 0:
        raise ValueError("Cantor pairing inputs must be non-negative.")
    total = left + right
    return total * (total + 1) // 2 + right


def policy_noise_seed(episode_rng_seed: int, replan_index: int) -> int:
    """Return a deterministic PyTorch seed for one policy replan."""
    if episode_rng_seed < 0:
        raise ValueError("episode_rng_seed must be non-negative.")
    if replan_index < 0:
        raise ValueError("replan_index must be non-negative.")
    return (int(episode_rng_seed) + (int(replan_index) + 1) * 1_000_003) % (2**63 - 1)


def rollout_pairing_key(record: Mapping[str, Any]) -> tuple[int, str, int]:
    """Return the formal cross-condition rollout pairing key."""
    return (
        int(record["eval_seed"]),
        str(record["task"]),
        int(record["trial_id"]),
    )


def validate_rollout_records(
    records: Sequence[Mapping[str, Any]],
    *,
    selected_tasks: Sequence[str],
    eval_seed: int,
    num_trials_per_task: int,
    require_complete: bool,
) -> list[dict[str, Any]]:
    """Validate and normalize per-rollout records for one result unit."""

    task_order = {str(task): index for index, task in enumerate(selected_tasks)}
    if len(task_order) != len(selected_tasks):
        raise ValueError("selected_tasks contains duplicates.")
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[int, str, int]] = set()
    for raw in records:
        if not isinstance(raw, Mapping):
            raise TypeError("Each rollout record must be an object.")
        missing = {
            "task",
            "trial_id",
            "eval_seed",
            "reset_seed",
            "success",
            "success_step",
            "episode_steps",
            "termination_reason",
            "delay_trace",
            "policy_noise_seeds",
            "world_model_seeds",
            "policy_replans",
            "world_model_replans",
            "warmup_replans",
            "world_model_use_fraction",
            "elapsed_seconds",
        } - set(raw)
        if missing:
            raise ValueError(f"Rollout record is missing fields: {sorted(missing)}")

        record = dict(raw)
        task = str(record["task"])
        if task not in task_order:
            raise ValueError(f"Rollout references an unselected task: {task}")
        trial_id = int(record["trial_id"])
        if not 0 <= trial_id < int(num_trials_per_task):
            raise ValueError(
                f"Rollout trial_id must be in [0, {num_trials_per_task}), got {trial_id}."
            )
        record_eval_seed = int(record["eval_seed"])
        if record_eval_seed != int(eval_seed):
            raise ValueError(
                f"Rollout eval_seed={record_eval_seed} does not match {eval_seed}."
            )
        reset_seed = int(record["reset_seed"])
        if reset_seed < 0:
            raise ValueError("Rollout reset_seed must be non-negative.")
        success = int(record["success"])
        if success not in (0, 1):
            raise ValueError("Rollout success must be 0 or 1.")
        episode_steps = int(record["episode_steps"])
        if episode_steps <= 0:
            raise ValueError("Rollout episode_steps must be positive.")
        success_step = record["success_step"]
        if success_step is not None:
            success_step = int(success_step)
            if success != 1 or not 1 <= success_step <= episode_steps:
                raise ValueError("Rollout success_step is inconsistent with success.")
        elif success:
            raise ValueError("A successful rollout must record success_step.")

        delay_trace = [int(value) for value in record["delay_trace"]]
        if any(value < 0 for value in delay_trace):
            raise ValueError("Rollout delay_trace values must be non-negative.")
        policy_noise_seeds = [int(value) for value in record["policy_noise_seeds"]]
        if any(value < 0 for value in policy_noise_seeds):
            raise ValueError("Rollout policy-noise seeds must be non-negative.")
        world_model_seeds = [int(value) for value in record["world_model_seeds"]]
        if any(value < 0 for value in world_model_seeds):
            raise ValueError("Rollout world-model seeds must be non-negative.")
        policy_replans = int(record["policy_replans"])
        world_model_replans = int(record["world_model_replans"])
        warmup_replans = int(record["warmup_replans"])
        if policy_replans < 0 or len(delay_trace) != policy_replans:
            raise ValueError("Rollout delay_trace must have one value per policy replan.")
        if len(policy_noise_seeds) != policy_replans:
            raise ValueError(
                "Rollout policy_noise_seeds must have one value per policy replan."
            )
        if len(world_model_seeds) > policy_replans:
            raise ValueError("Rollout has more world-model seeds than policy replans.")
        if not 0 <= world_model_replans <= policy_replans:
            raise ValueError("Rollout world_model_replans is invalid.")
        if not 0 <= warmup_replans <= policy_replans:
            raise ValueError("Rollout warmup_replans is invalid.")
        utilization = float(record["world_model_use_fraction"])
        expected_utilization = (
            world_model_replans / policy_replans if policy_replans else 0.0
        )
        if not math.isclose(utilization, expected_utilization, abs_tol=1e-12):
            raise ValueError("Rollout world_model_use_fraction is inconsistent.")
        elapsed = float(record["elapsed_seconds"])
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Rollout elapsed_seconds must be finite and non-negative.")

        key = (record_eval_seed, task, trial_id)
        if key in seen:
            raise ValueError(f"Duplicate rollout pairing key: {key}")
        seen.add(key)
        record.update(
            {
                "task": task,
                "trial_id": trial_id,
                "eval_seed": record_eval_seed,
                "reset_seed": reset_seed,
                "success": success,
                "success_step": success_step,
                "episode_steps": episode_steps,
                "termination_reason": str(record["termination_reason"]),
                "delay_trace": delay_trace,
                "policy_noise_seeds": policy_noise_seeds,
                "world_model_seeds": world_model_seeds,
                "policy_replans": policy_replans,
                "world_model_replans": world_model_replans,
                "warmup_replans": warmup_replans,
                "world_model_use_fraction": utilization,
                "elapsed_seconds": elapsed,
            }
        )
        normalized.append(record)

    if require_complete:
        expected = {
            (int(eval_seed), task, trial_id)
            for task in task_order
            for trial_id in range(int(num_trials_per_task))
        }
        missing = sorted(expected - seen)
        extra = sorted(seen - expected)
        if missing or extra:
            raise ValueError(
                f"Rollout pairing-key coverage mismatch; missing={missing}, extra={extra}."
            )

    normalized.sort(
        key=lambda item: (task_order[item["task"]], int(item["trial_id"]))
    )
    return normalized


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot compute a percentile of an empty sample.")
    position = (len(sorted_values) - 1) * float(probability)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def task_cluster_bootstrap_rate(
    rollouts: Sequence[Mapping[str, Any]],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Bootstrap task-macro success while keeping all task rollouts clustered."""

    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive.")
    successes_by_task: dict[str, list[int]] = {}
    for record in rollouts:
        successes_by_task.setdefault(str(record["task"]), []).append(
            int(record["success"])
        )
    if not successes_by_task:
        raise ValueError("No rollout records were provided.")
    tasks = sorted(successes_by_task)
    task_rates = {
        task: sum(values) / len(values) for task, values in successes_by_task.items()
    }
    observed = sum(task_rates.values()) / len(task_rates)
    generator = random.Random(int(seed))
    samples = []
    for _ in range(int(replicates)):
        sampled = [tasks[generator.randrange(len(tasks))] for _ in tasks]
        samples.append(sum(task_rates[task] for task in sampled) / len(tasks))
    samples.sort()
    return {
        "estimate": observed,
        "ci95_low": _percentile(samples, 0.025),
        "ci95_high": _percentile(samples, 0.975),
        "num_tasks": len(tasks),
        "num_rollouts": len(rollouts),
        "resampling_unit": "task_cluster",
        "bootstrap_seed": int(seed),
        "bootstrap_replicates": int(replicates),
    }


def paired_task_cluster_bootstrap(
    treatment_rollouts: Sequence[Mapping[str, Any]],
    control_rollouts: Sequence[Mapping[str, Any]],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Bootstrap a paired task-macro success-rate difference.

    Pairing is exact on ``(eval_seed, task, trial_id)``.  Bootstrap resampling
    occurs over tasks, so all seeds and trials for a sampled task stay together
    and treatment/control pairing is never broken.
    """

    treatment = {rollout_pairing_key(item): item for item in treatment_rollouts}
    control = {rollout_pairing_key(item): item for item in control_rollouts}
    if len(treatment) != len(treatment_rollouts) or len(control) != len(control_rollouts):
        raise ValueError("Duplicate rollout pairing keys are not allowed.")
    if treatment.keys() != control.keys():
        raise ValueError("Treatment and control rollout pairing keys differ.")
    if not treatment:
        raise ValueError("No paired rollout records were provided.")
    for key in treatment:
        if int(treatment[key]["reset_seed"]) != int(control[key]["reset_seed"]):
            raise ValueError(f"Paired rollout reset seeds differ for {key}.")

    differences_by_task: dict[str, list[int]] = {}
    treatment_only = 0
    control_only = 0
    both_success = 0
    both_failure = 0
    for key in sorted(treatment):
        treatment_success = int(treatment[key]["success"])
        control_success = int(control[key]["success"])
        difference = treatment_success - control_success
        differences_by_task.setdefault(key[1], []).append(difference)
        treatment_only += int(difference == 1)
        control_only += int(difference == -1)
        both_success += int(treatment_success == control_success == 1)
        both_failure += int(treatment_success == control_success == 0)

    tasks = sorted(differences_by_task)
    task_differences = {
        task: sum(values) / len(values)
        for task, values in differences_by_task.items()
    }
    observed = sum(task_differences.values()) / len(task_differences)
    generator = random.Random(int(seed))
    samples = []
    for _ in range(int(replicates)):
        sampled = [tasks[generator.randrange(len(tasks))] for _ in tasks]
        samples.append(
            sum(task_differences[task] for task in sampled) / len(tasks)
        )
    samples.sort()
    return {
        "estimate": observed,
        "ci95_low": _percentile(samples, 0.025),
        "ci95_high": _percentile(samples, 0.975),
        "num_tasks": len(tasks),
        "num_pairs": len(treatment),
        "pairing_unit": list(ROLLOUT_PAIRING_FIELDS),
        "resampling_unit": "task_cluster",
        "cluster_contents": "all evaluation seeds and trials for one task",
        "bootstrap_seed": int(seed),
        "bootstrap_replicates": int(replicates),
        "discordance": {
            "treatment_only_success": treatment_only,
            "control_only_success": control_only,
            "both_success": both_success,
            "both_failure": both_failure,
        },
    }


def build_result_payload(
    *,
    experiment: str,
    selected_tasks: Sequence[str],
    task_results: Mapping[str, Mapping[str, Any]],
    num_trials_per_task: int,
    task_shard_index: int,
    num_task_shards: int,
    eval_seed: int,
    completed: bool,
    difficulty_to_tasks: Mapping[str, Sequence[str]],
    rollouts: Sequence[Mapping[str, Any]] | None = None,
    latency: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
    runtime: Mapping[str, Any] | None = None,
    canonical_setup: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the machine-readable result payload for one task shard."""
    normalized_results: dict[str, dict[str, Any]] = {}
    total_successes = 0
    total_episodes = 0
    for task_name in selected_tasks:
        if task_name not in task_results:
            continue
        result = task_results[task_name]
        successes = int(result["successes"])
        episodes = int(result["episodes"])
        if successes < 0 or episodes <= 0 or successes > episodes:
            raise ValueError(f"Invalid counts for {task_name}: {successes}/{episodes}.")
        normalized_results[task_name] = {
            "successes": successes,
            "episodes": episodes,
            "success_rate": successes / episodes,
        }
        total_successes += successes
        total_episodes += episodes

    difficulty_results: dict[str, dict[str, Any]] = {}
    for difficulty, tasks in difficulty_to_tasks.items():
        completed_tasks = [task for task in tasks if task in normalized_results]
        if not completed_tasks:
            continue
        successes = sum(
            normalized_results[task]["successes"] for task in completed_tasks
        )
        episodes = sum(normalized_results[task]["episodes"] for task in completed_tasks)
        difficulty_results[difficulty] = {
            "tasks": completed_tasks,
            "successes": successes,
            "episodes": episodes,
            "success_rate": successes / episodes,
        }

    normalized_rollouts = None
    if rollouts is not None:
        normalized_rollouts = validate_rollout_records(
            rollouts,
            selected_tasks=selected_tasks,
            eval_seed=eval_seed,
            num_trials_per_task=num_trials_per_task,
            require_complete=bool(completed),
        )
        rollout_counts: dict[str, dict[str, int]] = {}
        for record in normalized_rollouts:
            counts = rollout_counts.setdefault(
                record["task"], {"successes": 0, "episodes": 0}
            )
            counts["successes"] += int(record["success"])
            counts["episodes"] += 1
        if rollout_counts != {
            task: {
                "successes": int(result["successes"]),
                "episodes": int(result["episodes"]),
            }
            for task, result in normalized_results.items()
        }:
            raise ValueError("Per-task counts do not match rollout records.")

    payload = {
        "schema_version": 2 if normalized_rollouts is not None else 1,
        "experiment": experiment,
        "completed": bool(completed),
        "task_shard": {
            "index": int(task_shard_index),
            "count": int(num_task_shards),
        },
        "eval_seed": int(eval_seed),
        "num_trials_per_task": int(num_trials_per_task),
        "selected_tasks": list(selected_tasks),
        "completed_tasks": list(normalized_results),
        "per_task": normalized_results,
        "by_difficulty": difficulty_results,
        "overall": {
            "successes": total_successes,
            "episodes": total_episodes,
            "success_rate": (
                total_successes / total_episodes if total_episodes else 0.0
            ),
        },
        "latency": dict(latency or {}),
        "config": dict(config or {}),
    }
    if normalized_rollouts is not None:
        payload["rollout_schema"] = {
            "version": ROLLOUT_SCHEMA_VERSION,
            "pairing_key": list(ROLLOUT_PAIRING_FIELDS),
            "success_step_indexing": "one_based_executed_environment_action",
            "elapsed_seconds_clock": "monotonic_wall",
        }
        payload["rollouts"] = normalized_rollouts
    if provenance is not None:
        payload["provenance"] = dict(provenance)
    if runtime is not None:
        payload["runtime"] = dict(runtime)
    if canonical_setup is not None:
        payload["canonical_setup"] = dict(canonical_setup)
    return payload


def write_json_atomic(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> None:
    """Atomically write a JSON payload, creating parent directories as needed."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def merge_result_payloads(
    payloads: Iterable[Mapping[str, Any]],
    *,
    expected_tasks: Sequence[str] | None = None,
    require_complete_shards: bool = True,
    experiment_name: str | None = None,
) -> dict[str, Any]:
    """Validate and merge disjoint MetaWorld result shard payloads."""
    shards = list(payloads)
    if not shards:
        raise ValueError("No result payloads were provided.")
    if require_complete_shards:
        incomplete = [
            str(payload.get("experiment", "unknown"))
            for payload in shards
            if not payload.get("completed", False)
        ]
        if incomplete:
            raise ValueError(f"Incomplete result shard(s): {', '.join(incomplete)}")

    experiment_names = {str(payload.get("experiment", "")) for payload in shards}
    trial_counts = {int(payload["num_trials_per_task"]) for payload in shards}
    eval_seeds = {int(payload["eval_seed"]) for payload in shards}
    declared_shard_counts = {int(payload["task_shard"]["count"]) for payload in shards}
    shard_indices = [int(payload["task_shard"]["index"]) for payload in shards]
    if len(trial_counts) != 1:
        raise ValueError(f"Mixed trial counts: {sorted(trial_counts)}")
    if len(eval_seeds) != 1:
        raise ValueError(f"Mixed evaluation seeds: {sorted(eval_seeds)}")
    if len(declared_shard_counts) != 1:
        raise ValueError(f"Mixed shard counts: {sorted(declared_shard_counts)}")
    eval_seed = next(iter(eval_seeds))
    if experiment_name is None and len(experiment_names) != 1:
        raise ValueError(f"Mixed experiments: {sorted(experiment_names)}")
    if experiment_name is not None:
        invalid_names = []
        for payload in shards:
            name = str(payload.get("experiment", ""))
            shard_index = int(payload["task_shard"]["index"])
            allowed = {
                experiment_name,
                f"{experiment_name}-shard-{shard_index}",
                f"{experiment_name}-seed-{eval_seed}-shard-{shard_index}",
            }
            if name not in allowed:
                invalid_names.append(name)
        if invalid_names:
            raise ValueError(
                f"Experiments do not belong to {experiment_name!r}: "
                f"{sorted(invalid_names)}"
            )

    declared_shard_count = declared_shard_counts.pop()
    if len(set(shard_indices)) != len(shard_indices):
        raise ValueError(f"Duplicate shard indices: {sorted(shard_indices)}")
    if require_complete_shards and sorted(shard_indices) != list(
        range(declared_shard_count)
    ):
        raise ValueError(
            "Shard coverage mismatch; "
            f"expected={list(range(declared_shard_count))}, "
            f"actual={sorted(shard_indices)}."
        )

    num_trials_per_task = trial_counts.pop()

    per_task: dict[str, dict[str, Any]] = {}
    for payload in shards:
        payload_tasks = set(payload["per_task"])
        selected_tasks = set(payload.get("selected_tasks", []))
        completed_tasks = set(payload.get("completed_tasks", []))
        if completed_tasks != payload_tasks or (
            require_complete_shards and selected_tasks != payload_tasks
        ):
            raise ValueError(
                f"Shard {payload['task_shard']['index']} task metadata mismatch."
            )
        for task_name, result in payload["per_task"].items():
            if task_name in per_task:
                raise ValueError(f"Duplicate result for task: {task_name}")
            successes = int(result["successes"])
            episodes = int(result["episodes"])
            if episodes != num_trials_per_task:
                raise ValueError(
                    f"Task {task_name} has {episodes} episodes; "
                    f"expected {num_trials_per_task}."
                )
            if not 0 <= successes <= episodes:
                raise ValueError(
                    f"Task {task_name} has invalid successes={successes}, "
                    f"episodes={episodes}."
                )
            per_task[task_name] = dict(result)

    if expected_tasks is not None:
        expected = list(expected_tasks)
        expected_set = set(expected)
        missing = [task for task in expected if task not in per_task]
        extra = [task for task in per_task if task not in expected_set]
        if missing or extra:
            raise ValueError(
                f"Task coverage mismatch; missing={missing}, extra={extra}."
            )
        per_task = {task: per_task[task] for task in expected}

    canonical_keys = {"provenance", "runtime", "canonical_setup"}
    canonical_present = [canonical_keys.issubset(payload) for payload in shards]
    rollout_present = ["rollouts" in payload for payload in shards]
    if any(rollout_present) and not all(rollout_present):
        raise ValueError("Cannot mix rollout-level and count-only result shards.")
    if any(canonical_present) and not all(rollout_present):
        raise ValueError("Canonical result shards require rollout-level records.")

    merged_rollouts: list[dict[str, Any]] | None = None
    if all(rollout_present):
        merged_rollouts = []
        for payload in shards:
            normalized = validate_rollout_records(
                payload["rollouts"],
                selected_tasks=list(payload["selected_tasks"]),
                eval_seed=eval_seed,
                num_trials_per_task=num_trials_per_task,
                require_complete=require_complete_shards,
            )
            merged_rollouts.extend(normalized)
        merged_rollouts = validate_rollout_records(
            merged_rollouts,
            selected_tasks=list(per_task),
            eval_seed=eval_seed,
            num_trials_per_task=num_trials_per_task,
            require_complete=require_complete_shards,
        )
        reset_seeds = [int(record["reset_seed"]) for record in merged_rollouts]
        if len(set(reset_seeds)) != len(reset_seeds):
            raise ValueError("Reset seeds collide within the merged result unit.")
        rollout_counts: dict[str, dict[str, int]] = {}
        for record in merged_rollouts:
            counts = rollout_counts.setdefault(
                record["task"], {"successes": 0, "episodes": 0}
            )
            counts["successes"] += int(record["success"])
            counts["episodes"] += 1
        expected_counts = {
            task: {
                "successes": int(result["successes"]),
                "episodes": int(result["episodes"]),
            }
            for task, result in per_task.items()
        }
        if rollout_counts != expected_counts:
            raise ValueError("Merged per-task counts do not match rollout records.")

    successes = sum(int(result["successes"]) for result in per_task.values())
    episodes = sum(int(result["episodes"]) for result in per_task.values())
    difficulty_counts: dict[str, dict[str, Any]] = {}
    delay_histogram: Counter[int] = Counter()
    scheduled_replans = 0
    world_model_replans = 0
    warmup_replans = 0
    for payload in shards:
        for difficulty, result in payload.get("by_difficulty", {}).items():
            aggregate = difficulty_counts.setdefault(
                str(difficulty), {"tasks": [], "successes": 0, "episodes": 0}
            )
            aggregate["tasks"].extend(str(task) for task in result.get("tasks", []))
            aggregate["successes"] += int(result["successes"])
            aggregate["episodes"] += int(result["episodes"])
        latency = payload.get("latency", {})
        delay_histogram.update(
            {
                int(delay): int(count)
                for delay, count in latency.get("delay_histogram", {}).items()
            }
        )
        scheduled_replans += int(latency.get("scheduled_replans", 0))
        world_model_replans += int(latency.get("world_model_replans", 0))
        warmup_replans += int(latency.get("warmup_replans", 0))

    task_order = {task: index for index, task in enumerate(per_task)}
    by_difficulty = {}
    difficulty_tasks: list[str] = []
    for difficulty, aggregate in difficulty_counts.items():
        difficulty_episodes = aggregate["episodes"]
        difficulty_tasks.extend(aggregate["tasks"])
        by_difficulty[difficulty] = {
            "tasks": sorted(set(aggregate["tasks"]), key=task_order.__getitem__),
            "successes": aggregate["successes"],
            "episodes": difficulty_episodes,
            "success_rate": (
                aggregate["successes"] / difficulty_episodes
                if difficulty_episodes
                else 0.0
            ),
        }
    if difficulty_counts:
        duplicate_difficulty_tasks = sorted(
            task for task, count in Counter(difficulty_tasks).items() if count != 1
        )
        missing_difficulty_tasks = [
            task for task in per_task if task not in set(difficulty_tasks)
        ]
        if duplicate_difficulty_tasks or missing_difficulty_tasks:
            raise ValueError(
                "Difficulty coverage mismatch; "
                f"duplicates={duplicate_difficulty_tasks}, "
                f"missing={missing_difficulty_tasks}."
            )
        if sum(item["successes"] for item in by_difficulty.values()) != successes:
            raise ValueError("Difficulty successes do not match overall successes.")
        if sum(item["episodes"] for item in by_difficulty.values()) != episodes:
            raise ValueError("Difficulty episodes do not match overall episodes.")

    configs = [dict(payload.get("config", {})) for payload in shards]
    if configs and any(item != configs[0] for item in configs[1:]):
        raise ValueError("Mixed evaluation configs across result shards.")
    config = configs[0] if configs else {}
    merged = {
        "schema_version": 2 if merged_rollouts is not None else 1,
        "experiment": experiment_name or experiment_names.pop(),
        "completed": True,
        "eval_seed": eval_seed,
        "num_trials_per_task": num_trials_per_task,
        "num_shards_merged": len(shards),
        "tasks": list(per_task),
        "per_task": per_task,
        "by_difficulty": by_difficulty,
        "overall": {
            "successes": successes,
            "episodes": episodes,
            "success_rate": successes / episodes if episodes else 0.0,
        },
        "latency": {
            "delay_histogram": dict(sorted(delay_histogram.items())),
            "scheduled_replans": scheduled_replans,
            "world_model_replans": world_model_replans,
            "warmup_replans": warmup_replans,
            "world_model_utilization": (
                world_model_replans / scheduled_replans if scheduled_replans else 0.0
            ),
        },
        "config": config,
    }
    if merged_rollouts is not None:
        merged["rollout_schema"] = {
            "version": ROLLOUT_SCHEMA_VERSION,
            "pairing_key": list(ROLLOUT_PAIRING_FIELDS),
            "success_step_indexing": "one_based_executed_environment_action",
            "elapsed_seconds_clock": "monotonic_wall",
        }
        merged["rollouts"] = merged_rollouts
    _merge_canonical_metadata(shards, merged)
    return merged


def _merge_canonical_metadata(
    shards: Sequence[Mapping[str, Any]],
    merged: dict[str, Any],
) -> None:
    """Validate canonical lineage and retain per-shard runtime identities."""

    canonical_keys = {"provenance", "runtime", "canonical_setup"}
    presence = [canonical_keys.issubset(payload) for payload in shards]
    partial = [
        int(payload["task_shard"]["index"])
        for payload in shards
        if canonical_keys.intersection(payload) and not canonical_keys.issubset(payload)
    ]
    if partial:
        raise ValueError(
            f"Canonical result shard(s) have incomplete metadata: {sorted(partial)}."
        )
    if not any(presence):
        return
    if not all(presence):
        missing = [
            int(payload["task_shard"]["index"])
            for payload, present in zip(shards, presence, strict=True)
            if not present
        ]
        raise ValueError(
            f"Cannot mix canonical and non-canonical shards: {sorted(missing)}."
        )

    lineages = [
        _portable_canonical_provenance(payload["provenance"]) for payload in shards
    ]
    if any(lineage != lineages[0] for lineage in lineages[1:]):
        raise ValueError("Mixed canonical artifact provenance across result shards.")
    setups = [
        _portable_canonical_setup(payload["canonical_setup"]) for payload in shards
    ]
    if any(setup != setups[0] for setup in setups[1:]):
        raise ValueError("Mixed canonical evaluation setups across result shards.")
    expected_task_count = int(setups[0]["task_count"])
    if len(merged["per_task"]) != expected_task_count:
        raise ValueError(
            "Canonical merged task coverage mismatch: "
            f"actual={len(merged['per_task'])}, expected={expected_task_count}."
        )
    if int(setups[0]["trials_per_task"]) != int(merged["num_trials_per_task"]):
        raise ValueError(
            "Canonical trials_per_task does not match result shard counts."
        )
    if "eval_seed" in setups[0] and int(setups[0]["eval_seed"]) != int(
        merged["eval_seed"]
    ):
        raise ValueError("Canonical eval_seed does not match result shards.")

    merged["provenance"] = lineages[0]
    merged["canonical_setup"] = setups[0]
    merged["runtime"] = {
        "shards": [
            {
                "task_shard": dict(payload["task_shard"]),
                "identity": dict(payload["runtime"]),
            }
            for payload in sorted(
                shards, key=lambda item: int(item["task_shard"]["index"])
            )
        ]
    }
    merged["shard_metadata"] = [
        {
            "task_shard": dict(payload["task_shard"]),
            "experiment": str(payload["experiment"]),
            "provenance": dict(payload["provenance"]),
            "canonical_setup": dict(payload["canonical_setup"]),
        }
        for payload in sorted(shards, key=lambda item: int(item["task_shard"]["index"]))
    ]


def _portable_canonical_provenance(provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Keep lineage identities while dropping host-specific absolute paths."""

    portable = {
        key: value
        for key, value in provenance.items()
        if key
        not in {
            "git_root",
            "normalization_stats_root",
            "distillation_code_root",
            "lightx2v_root",
        }
    }
    artifacts = {}
    for name, record in provenance.get("artifacts", {}).items():
        artifacts[str(name)] = (
            None if record is None else {"sha256": str(record["sha256"])}
        )
    portable["artifacts"] = artifacts
    return portable


def _portable_canonical_setup(setup: Mapping[str, Any]) -> dict[str, Any]:
    """Drop shard allocation fields while retaining experiment semantics."""

    shard_specific = {
        "task_shard_index",
        "results_json",
        "log_dir",
        "experiment",
        "policy_gpu_index",
        "world_model_gpu_index",
        "rlinf_python",
        "world_model_python",
        "world_model_server",
    }
    return {key: value for key, value in setup.items() if key not in shard_specific}
