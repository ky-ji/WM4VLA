"""Paper-grade tests for canonical paired MetaWorld statistics."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from wm4vla_rlinf.benchmarks.metaworld_results import episode_seed, policy_noise_seed

SCRIPT_ROOT = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

import aggregate_metaworld_seed_results as aggregate_module  # noqa: E402
import compare_metaworld_success_results as compare_module  # noqa: E402

TASKS = [f"task-{index:02d}" for index in range(50)]
CONDITIONS = (
    "base-current",
    "posttrained-current",
    "posttrained-stale-d8",
    "posttrained-wm-d8",
)


def _provenance(policy_label: str) -> dict:
    policy_digest = "b" * 64 if policy_label == "base" else "p" * 64
    return {
        "git_commit": "c" * 40,
        "git_worktree_clean": True,
        "dataset_id": "lerobot/metaworld_mt50",
        "dataset_revision": "d" * 40,
        "artifact_tree_hash_contract": "wm4vla-tree-sha256-v1",
        "policy_label": policy_label,
        "artifacts": {
            "pi_weights": {"sha256": policy_digest},
            "pi_checkpoint_tree": {"sha256": policy_digest},
            "norm_stats": {"sha256": "n" * 64},
            "lightvae": {"sha256": "l" * 64},
            "dmd2_checkpoint": {"sha256": "m" * 64},
            "t5_embeddings": {"sha256": "t" * 64},
            "dataset_snapshot": {"sha256": "s" * 64},
            "teacher_lineage": {"sha256": "w" * 64},
        },
    }


def _condition_payload(condition: str, eval_seed: int) -> dict:
    policy_label, vision_mode = compare_module.CANONICAL_CONDITION_CONTRACT[
        condition
    ]
    success_tasks = {
        "base-current": 0,
        "posttrained-current": 10,
        "posttrained-stale-d8": 5,
        "posttrained-wm-d8": 8,
    }[condition]
    rollouts = []
    per_task = {}
    for task_index, task in enumerate(TASKS):
        success = int(task_index < success_tasks)
        per_task[task] = {
            "successes": success * 10,
            "episodes": 10,
            "success_rate": float(success),
        }
        for trial_id in range(10):
            reset_seed = episode_seed(eval_seed, TASKS, task, trial_id)
            rollouts.append(
                {
                    "task": task,
                    "trial_id": trial_id,
                    "eval_seed": eval_seed,
                    "reset_seed": reset_seed,
                    "success": success,
                    "success_step": 5 if success else None,
                    "episode_steps": 5 if success else 160,
                    "termination_reason": "success" if success else "horizon",
                    "delay_trace": [8, 8] if vision_mode != "current" else [0, 0],
                    "policy_noise_seeds": [
                        policy_noise_seed(reset_seed, 0),
                        policy_noise_seed(reset_seed, 1),
                    ],
                    "world_model_seeds": (
                        [reset_seed, reset_seed]
                        if vision_mode == "world_model"
                        else []
                    ),
                    "policy_replans": 2,
                    "world_model_replans": 1 if vision_mode == "world_model" else 0,
                    "warmup_replans": 0,
                    "world_model_use_fraction": (
                        0.5 if vision_mode == "world_model" else 0.0
                    ),
                    "elapsed_seconds": 1.0,
                }
            )
    successes = success_tasks * 10
    return {
        "schema_version": 2,
        "experiment": condition,
        "completed": True,
        "eval_seed": eval_seed,
        "num_trials_per_task": 10,
        "tasks": TASKS,
        "per_task": per_task,
        "by_difficulty": {
            "all": {
                "tasks": TASKS,
                "successes": successes,
                "episodes": 500,
                "success_rate": successes / 500,
            }
        },
        "overall": {
            "successes": successes,
            "episodes": 500,
            "success_rate": successes / 500,
        },
        "rollouts": rollouts,
        "latency": {
            "scheduled_replans": 1000 if vision_mode == "world_model" else 0,
            "world_model_replans": 500 if vision_mode == "world_model" else 0,
            "warmup_replans": 0,
            "world_model_utilization": 0.5 if vision_mode == "world_model" else 0.0,
        },
        "config": {
            "pretrained_path": "/checkpoint/base"
            if policy_label == "base"
            else "/checkpoint/global_step_30000",
            "vlash_delay_steps": 8 if vision_mode == "stale" else 0,
            "wm4vla_delay_steps": 8 if vision_mode == "world_model" else 0,
        },
        "provenance": _provenance(policy_label),
        "canonical_setup": {
            "vision_mode": vision_mode,
            "stale_delay": 8 if vision_mode == "stale" else 0,
            "world_model_delay": 8 if vision_mode == "world_model" else 0,
            "delay_schedule_seed": eval_seed,
            "world_model_seed": "episode_reset_seed",
        },
    }


def _comparison(eval_seed: int) -> dict:
    return compare_module.build_comparison(
        [_condition_payload(condition, eval_seed) for condition in CONDITIONS]
    )


def _dreamdojo_comparison(eval_seed: int) -> dict:
    old_to_new = dict(
        zip(CONDITIONS, compare_module.canonical_condition_order(6))
    )
    payloads = []
    for old_condition in CONDITIONS:
        payload = _condition_payload(old_condition, eval_seed)
        new_condition = old_to_new[old_condition]
        payload["experiment"] = new_condition
        setup = payload["canonical_setup"]
        setup["world_model_max_delay"] = 6
        setup["world_model_conditioning_contract"] = "dreamdojo_cr1_union_v1"
        setup["stale_delay"] = 6 if setup["vision_mode"] == "stale" else 0
        setup["world_model_delay"] = (
            6 if setup["vision_mode"] == "world_model" else 0
        )
        payload["config"]["vlash_delay_steps"] = setup["stale_delay"]
        payload["config"]["wm4vla_delay_steps"] = setup["world_model_delay"]
        if setup["vision_mode"] != "current":
            for record in payload["rollouts"]:
                record["delay_trace"] = [6, 6]
        artifacts = payload["provenance"]["artifacts"]
        artifacts["t5_embeddings"] = None
        artifacts["dreamdojo_cr1_embedding"] = {"sha256": "r" * 64}
        payloads.append(payload)
    return compare_module.build_comparison(payloads)


def test_canonical_comparison_emits_stable_ids_and_paired_bootstrap():
    comparison = _comparison(0)

    assert [row["condition_id"] for row in comparison["conditions"]] == list(
        CONDITIONS
    )
    contrast = {
        row["contrast_id"]: row for row in comparison["paired_contrasts"]
    }["wm_d8_vs_stale_d8"]
    assert contrast["estimate"] == pytest.approx(0.06)
    assert contrast["num_pairs"] == 500
    assert contrast["num_tasks"] == 50
    assert contrast["resampling_unit"] == "task_cluster"
    assert comparison["statistical_protocol"]["bootstrap_replicates"] == 10_000


def test_dreamdojo_comparison_uses_d6_condition_and_contrast_ids():
    comparison = _dreamdojo_comparison(0)

    assert [
        row["condition_id"] for row in comparison["conditions"]
    ] == list(compare_module.canonical_condition_order(6))
    contrast = {
        row["contrast_id"]: row for row in comparison["paired_contrasts"]
    }["wm_d6_vs_stale_d6"]
    assert contrast["estimate"] == pytest.approx(0.06)
    assert aggregate_module._condition_delay(
        tuple(
            row["condition_id"] for row in comparison["conditions"]
        )
    ) == 6


def test_canonical_comparison_rejects_setup_or_world_model_seed_drift():
    payloads = [_condition_payload(condition, 0) for condition in CONDITIONS]
    payloads[1]["canonical_setup"]["policy_denoise_steps"] = 6
    with pytest.raises(ValueError, match="setup fields"):
        compare_module.build_comparison(payloads)

    payloads = [_condition_payload(condition, 0) for condition in CONDITIONS]
    payloads[-1]["rollouts"][0]["world_model_seeds"] = [123, 123]
    with pytest.raises(ValueError, match="world-model seed trace"):
        compare_module.build_comparison(payloads)


def test_canonical_aggregate_requires_three_seeds_and_keeps_task_clusters(tmp_path):
    comparisons = [_comparison(seed) for seed in (0, 1, 2)]
    aggregate = aggregate_module.build_seed_aggregate(comparisons)

    assert aggregate["eval_seeds"] == [0, 1, 2]
    assert aggregate["num_seeds"] == 3
    contrast = {
        row["contrast_id"]: row for row in aggregate["paired_contrasts"]
    }["wm_d8_vs_stale_d8"]
    assert contrast["estimate"] == pytest.approx(0.06)
    assert contrast["num_pairs"] == 3 * 50 * 10
    assert contrast["cluster_contents"] == (
        "all evaluation seeds and trials for one task"
    )
    assert aggregate["statistical_protocol"]["bootstrap_cluster_contents"] == (
        "all 3 evaluation seeds x 10 trials for one task"
    )

    csv_path = tmp_path / "aggregate.csv"
    markdown_path = tmp_path / "aggregate.md"
    aggregate_module.write_csv(csv_path, aggregate)
    aggregate_module.write_markdown(markdown_path, aggregate)
    csv_text = csv_path.read_text()
    markdown_text = markdown_path.read_text()
    assert "task_macro_bootstrap_ci95_low" in csv_text
    assert "paired_contrast" in csv_text
    assert "wm_d8_vs_stale_d8" in csv_text
    assert "Paired task-cluster bootstrap contrasts" in markdown_text
    assert "posttrained-wm-d8 − posttrained-stale-d8" in markdown_text

    with pytest.raises(ValueError, match="exactly evaluation seeds"):
        aggregate_module.build_seed_aggregate(comparisons[:2])


def test_canonical_aggregate_rejects_cross_seed_reset_collision():
    comparisons = [_comparison(seed) for seed in (0, 1, 2)]
    colliding_seed = comparisons[0]["conditions"][0]["rollouts"][0]["reset_seed"]
    pairing_key = (1, TASKS[0], 0)
    for condition in comparisons[1]["conditions"]:
        record = {
            (item["eval_seed"], item["task"], item["trial_id"]): item
            for item in condition["rollouts"]
        }[pairing_key]
        record["reset_seed"] = colliding_seed

    with pytest.raises(ValueError, match="reset-seed mismatch"):
        aggregate_module.build_seed_aggregate(comparisons)
