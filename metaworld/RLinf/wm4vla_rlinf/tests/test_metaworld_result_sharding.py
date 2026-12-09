"""Tests for reproducible MetaWorld task sharding and result aggregation."""

from __future__ import annotations

import json

import pytest
from wm4vla_rlinf.benchmarks.metaworld_results import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    build_result_payload,
    episode_seed,
    merge_result_payloads,
    paired_task_cluster_bootstrap,
    policy_noise_seed,
    select_eval_tasks,
    wilson_score_interval,
    write_json_atomic,
)

TASKS = ["task-a", "task-b", "task-c", "task-d", "task-e"]


def _payload(index, tasks, results, *, completed=True):
    return build_result_payload(
        experiment="posttrained-delay8",
        selected_tasks=tasks,
        task_results=results,
        num_trials_per_task=2,
        task_shard_index=index,
        num_task_shards=2,
        eval_seed=17,
        completed=completed,
        difficulty_to_tasks={"easy": TASKS[:2], "hard": TASKS[2:]},
        latency={"delay_histogram": {"8": 12}},
    )


def _canonicalize(payload, *, gpu_offset=0):
    payload["provenance"] = {
        "git_commit": "c" * 40,
        "git_worktree_clean": True,
        "git_root": f"/host-{gpu_offset}/wm4vla",
        "dataset_id": "lerobot/metaworld_mt50",
        "dataset_revision": "d" * 40,
        "artifact_tree_hash_contract": "wm4vla-tree-sha256-v1",
        "policy_label": "posttrained",
        "artifacts": {
            "pi_weights": {
                "path": f"/host-{gpu_offset}/full_weights.pt",
                "sha256": "a" * 64,
            },
            "teacher_lineage": None,
        },
        "normalization_stats_root": f"/host-{gpu_offset}/assets",
        "distillation_code_root": f"/host-{gpu_offset}/distill",
        "lightx2v_root": f"/host-{gpu_offset}/lightx2v",
    }
    payload["runtime"] = {
        "host": {"hostname": f"host-{gpu_offset}"},
        "gpus": [{"index": gpu_offset, "name": "NVIDIA L20"}],
    }
    payload["canonical_setup"] = {
        "benchmark": "MetaWorld MT50",
        "task_count": 5,
        "trials_per_task": 2,
        "eval_seed": 17,
        "task_shard_count": 2,
        "task_shard_index": payload["task_shard"]["index"],
        "vision_mode": "world_model",
        "settle_steps": 15,
        "max_episode_steps": 160,
        "policy_gpu_index": gpu_offset,
        "world_model_gpu_index": gpu_offset + 1,
        "rlinf_python": f"/host-{gpu_offset}/rlinf/bin/python",
        "world_model_python": f"/host-{gpu_offset}/wm/bin/python",
        "world_model_server": f"/host-{gpu_offset}/wm4vla_world_model_server.py",
        "results_json": f"/host-{gpu_offset}/shard.json",
        "log_dir": f"/host-{gpu_offset}/logs",
        "experiment": payload["experiment"],
    }
    payload["schema_version"] = 2
    payload["rollout_schema"] = {
        "version": 1,
        "pairing_key": ["eval_seed", "task", "trial_id"],
    }
    payload["rollouts"] = []
    for task, result in payload["per_task"].items():
        for trial_id in range(result["episodes"]):
            success = int(trial_id < result["successes"])
            payload["rollouts"].append(
                _rollout(task, trial_id, success=success)
            )
    return payload


def _rollout(task, trial_id, *, success, eval_seed=17, delay=8):
    return {
        "task": task,
        "trial_id": trial_id,
        "eval_seed": eval_seed,
        "reset_seed": episode_seed(eval_seed, TASKS, task, trial_id),
        "success": success,
        "success_step": 3 if success else None,
        "episode_steps": 3 if success else 10,
        "termination_reason": "success" if success else "horizon",
        "delay_trace": [delay, delay],
        "policy_noise_seeds": [
            policy_noise_seed(episode_seed(eval_seed, TASKS, task, trial_id), 0),
            policy_noise_seed(episode_seed(eval_seed, TASKS, task, trial_id), 1),
        ],
        "world_model_seeds": [
            episode_seed(eval_seed, TASKS, task, trial_id),
            episode_seed(eval_seed, TASKS, task, trial_id),
        ],
        "policy_replans": 2,
        "world_model_replans": 1,
        "warmup_replans": 1,
        "world_model_use_fraction": 0.5,
        "elapsed_seconds": 1.0,
    }


def test_select_eval_tasks_produces_disjoint_round_robin_shards():
    first = select_eval_tasks(TASKS, num_task_shards=2, task_shard_index=0)
    second = select_eval_tasks(TASKS, num_task_shards=2, task_shard_index=1)

    assert first == ["task-a", "task-c", "task-e"]
    assert second == ["task-b", "task-d"]
    assert sorted(first + second) == sorted(TASKS)


def test_select_eval_tasks_validates_subset_and_empty_shards():
    with pytest.raises(ValueError, match="Unknown MetaWorld"):
        select_eval_tasks(TASKS, ["task-a", "missing"])
    with pytest.raises(ValueError, match="empty"):
        select_eval_tasks(TASKS[:1], num_task_shards=2, task_shard_index=1)


def test_episode_seed_is_task_stable_across_sharding():
    expected = episode_seed(17, TASKS, "task-c", 3)
    assert expected >= 0
    assert episode_seed(17, TASKS, "task-c", 3) == episode_seed(
        17, list(TASKS), "task-c", 3
    )


def test_formal_reset_seed_matrix_is_globally_collision_free():
    tasks = [f"task-{index}" for index in range(50)]
    seeds = {
        episode_seed(eval_seed, tasks, task, trial_id)
        for eval_seed in (0, 1, 2)
        for task in tasks
        for trial_id in range(10)
    }

    assert len(seeds) == 3 * 50 * 10


def test_policy_noise_seed_is_episode_and_replan_stable():
    assert policy_noise_seed(17, 0) == 1_000_020
    assert policy_noise_seed(17, 1) == 2_000_023
    assert policy_noise_seed(17, 0) == policy_noise_seed(17, 0)
    with pytest.raises(ValueError, match="replan_index"):
        policy_noise_seed(17, -1)


def test_wilson_score_interval_handles_boundaries():
    assert wilson_score_interval(0, 10) == pytest.approx((0.0, 0.2775328))
    assert wilson_score_interval(10, 10) == pytest.approx((0.7224672, 1.0))
    low, high = wilson_score_interval(5, 10)
    assert low < 0.5 < high
    with pytest.raises(ValueError, match="positive"):
        wilson_score_interval(0, 0)


def test_result_payload_and_atomic_json_preserve_integer_counts(tmp_path):
    payload = _payload(
        0,
        ["task-a", "task-c"],
        {
            "task-a": {"successes": 2, "episodes": 2},
            "task-c": {"successes": 1, "episodes": 2},
        },
    )
    path = tmp_path / "nested" / "shard.json"
    write_json_atomic(path, payload)
    restored = json.loads(path.read_text())

    assert restored["overall"] == {
        "episodes": 4,
        "success_rate": 0.75,
        "successes": 3,
    }
    assert restored["per_task"]["task-c"]["successes"] == 1


def test_result_payload_records_canonical_provenance_runtime_and_setup():
    payload = build_result_payload(
        experiment="formal",
        selected_tasks=["task-a"],
        task_results={"task-a": {"successes": 1, "episodes": 2}},
        num_trials_per_task=2,
        task_shard_index=0,
        num_task_shards=1,
        eval_seed=17,
        completed=True,
        difficulty_to_tasks={"easy": ["task-a"]},
        rollouts=[_rollout("task-a", 0, success=1), _rollout("task-a", 1, success=0)],
        provenance={"git_commit": "c" * 40},
        runtime={"gpus": [{"name": "NVIDIA L20"}]},
        canonical_setup={"settle_steps": 15, "max_episode_steps": 160},
    )

    assert payload["provenance"]["git_commit"] == "c" * 40
    assert payload["runtime"]["gpus"][0]["name"] == "NVIDIA L20"
    assert payload["canonical_setup"] == {
        "settle_steps": 15,
        "max_episode_steps": 160,
    }
    assert payload["schema_version"] == 2
    assert payload["rollout_schema"]["pairing_key"] == [
        "eval_seed",
        "task",
        "trial_id",
    ]


def test_merge_result_payloads_checks_coverage_and_duplicates():
    first = _payload(
        0,
        ["task-a", "task-c", "task-e"],
        {
            task: {"successes": 1, "episodes": 2}
            for task in ["task-a", "task-c", "task-e"]
        },
    )
    second = _payload(
        1,
        ["task-b", "task-d"],
        {task: {"successes": 2, "episodes": 2} for task in ["task-b", "task-d"]},
    )

    merged = merge_result_payloads([first, second], expected_tasks=TASKS)

    assert merged["tasks"] == TASKS
    assert merged["overall"] == {
        "successes": 7,
        "episodes": 10,
        "success_rate": 0.7,
    }
    with pytest.raises(ValueError, match="Duplicate shard"):
        merge_result_payloads([first, first])
    with pytest.raises(ValueError, match="coverage mismatch"):
        merge_result_payloads([first], expected_tasks=TASKS)


def test_merge_result_payloads_can_canonicalize_shard_experiment_names():
    first = _payload(
        0,
        TASKS[::2],
        {task: {"successes": 1, "episodes": 2} for task in TASKS[::2]},
    )
    second = _payload(
        1,
        TASKS[1::2],
        {task: {"successes": 0, "episodes": 2} for task in TASKS[1::2]},
    )
    first["experiment"] = "condition-shard-0"
    second["experiment"] = "condition-shard-1"

    merged = merge_result_payloads(
        [first, second],
        expected_tasks=TASKS,
        experiment_name="condition",
    )

    assert merged["experiment"] == "condition"
    assert merged["overall"] == {
        "successes": 3,
        "episodes": 10,
        "success_rate": 0.3,
    }
    assert merged["by_difficulty"] == {
        "easy": {
            "tasks": TASKS[:2],
            "successes": 1,
            "episodes": 4,
            "success_rate": 0.25,
        },
        "hard": {
            "tasks": TASKS[2:],
            "successes": 2,
            "episodes": 6,
            "success_rate": 1 / 3,
        },
    }
    assert merged["latency"] == {
        "delay_histogram": {8: 24},
        "scheduled_replans": 0,
        "world_model_replans": 0,
        "warmup_replans": 0,
        "world_model_utilization": 0.0,
    }


def test_merge_accepts_seeded_shard_names_but_emits_stable_condition_id():
    first = _payload(
        0,
        TASKS[::2],
        {task: {"successes": 1, "episodes": 2} for task in TASKS[::2]},
    )
    second = _payload(
        1,
        TASKS[1::2],
        {task: {"successes": 0, "episodes": 2} for task in TASKS[1::2]},
    )
    first["experiment"] = "condition-seed-17-shard-0"
    second["experiment"] = "condition-seed-17-shard-1"

    merged = merge_result_payloads(
        [first, second], expected_tasks=TASKS, experiment_name="condition"
    )

    assert merged["experiment"] == "condition"


def test_paired_task_cluster_bootstrap_is_deterministic_and_preserves_pairing():
    control = []
    treatment = []
    for task in TASKS:
        for trial_id in range(2):
            control.append(_rollout(task, trial_id, success=0))
            treatment.append(
                _rollout(task, trial_id, success=int(task in TASKS[:2]))
            )

    first = paired_task_cluster_bootstrap(
        treatment, control, replicates=500, seed=BOOTSTRAP_SEED
    )
    second = paired_task_cluster_bootstrap(
        treatment, control, replicates=500, seed=BOOTSTRAP_SEED
    )

    assert first == second
    assert first["estimate"] == pytest.approx(2 / 5)
    assert first["num_pairs"] == 10
    assert first["pairing_unit"] == ["eval_seed", "task", "trial_id"]
    assert first["resampling_unit"] == "task_cluster"
    assert BOOTSTRAP_REPLICATES == 10_000


def test_merge_canonical_shards_preserves_lineage_and_per_shard_runtime():
    first = _canonicalize(
        _payload(
            0,
            TASKS[::2],
            {task: {"successes": 1, "episodes": 2} for task in TASKS[::2]},
        ),
        gpu_offset=0,
    )
    second = _canonicalize(
        _payload(
            1,
            TASKS[1::2],
            {task: {"successes": 0, "episodes": 2} for task in TASKS[1::2]},
        ),
        gpu_offset=2,
    )

    merged = merge_result_payloads([first, second], expected_tasks=TASKS)

    assert merged["provenance"]["artifacts"]["pi_weights"] == {"sha256": "a" * 64}
    assert "git_root" not in merged["provenance"]
    assert merged["canonical_setup"]["settle_steps"] == 15
    assert "task_shard_index" not in merged["canonical_setup"]
    assert [
        shard["identity"]["host"]["hostname"] for shard in merged["runtime"]["shards"]
    ] == ["host-0", "host-2"]
    assert len(merged["shard_metadata"]) == 2


def test_merge_canonical_shards_rejects_mixed_checkpoint_hashes():
    first = _canonicalize(
        _payload(
            0,
            TASKS[::2],
            {task: {"successes": 1, "episodes": 2} for task in TASKS[::2]},
        )
    )
    second = _canonicalize(
        _payload(
            1,
            TASKS[1::2],
            {task: {"successes": 0, "episodes": 2} for task in TASKS[1::2]},
        )
    )
    second["provenance"]["artifacts"]["pi_weights"]["sha256"] = "b" * 64

    with pytest.raises(ValueError, match="Mixed canonical artifact provenance"):
        merge_result_payloads([first, second], expected_tasks=TASKS)
