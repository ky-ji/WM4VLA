from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from wm4vla_rlinf.benchmarks.causal_temporal import (
    BenchmarkSample,
    run_causal_temporal_benchmark,
)
from wm4vla_rlinf.benchmarks.baselines import PersistenceWorldModel


class _ActionSensitiveWorldModel:
    def predict_for_eval(
        self,
        image,
        action,
        inference_delay,
        task_description="",
        seed=0,
    ):
        del task_description, seed
        actions = np.asarray(action)
        weights = np.arange(1, len(actions) + 1, dtype=np.float32)
        value = int(
            np.sum(weights * actions[:, 0]) + 10 * int(inference_delay)
        )
        return np.full_like(image, value)


class _ActionIgnoringWorldModel:
    def predict_for_eval(
        self,
        image,
        action,
        inference_delay,
        task_description="",
        seed=0,
    ):
        del action, inference_delay, task_description, seed
        return np.full_like(image, 7)


def _samples() -> list[BenchmarkSample]:
    samples = []
    for sample_index in range(3):
        actions = np.asarray(
            [
                [1 + sample_index, 0, 0, 0],
                [3 + sample_index, 0, 0, 0],
                [6 + sample_index, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        correct_value = int(actions[0, 0] + 2 * actions[1, 0] + 20)
        samples.append(
            BenchmarkSample(
                sample_id=f"sample-{sample_index}",
                condition_image=np.zeros((4, 4, 3), dtype=np.uint8),
                target_image=np.full((4, 4, 3), correct_value, dtype=np.uint8),
                actions=actions,
                delay=2,
                task_description="push the puck",
            )
        )
    return samples


def test_sensitive_model_wins_counterfactual_ranking():
    report = run_causal_temporal_benchmark(
        adapter=_ActionSensitiveWorldModel(),
        samples=_samples(),
        counterfactuals=("zero", "shuffle"),
        delay_offsets=(-1, 0, 1),
        seed=13,
    )

    assert report.summary["num_samples"] == 3
    assert report.summary["causal_rank_accuracy"] == 1.0
    assert report.summary["counterfactual_advantage_mse"] > 0
    assert report.summary["action_sensitivity_mse"] > 0
    assert report.summary["temporal_calibration_mse"]["0"] == 0.0
    assert len(report.records) == 3


def test_action_ignoring_model_has_zero_sensitivity_and_tied_rank():
    report = run_causal_temporal_benchmark(
        adapter=_ActionIgnoringWorldModel(),
        samples=_samples(),
        counterfactuals=("zero", "shuffle"),
        delay_offsets=(0,),
    )

    assert report.summary["action_sensitivity_mse"] == 0.0
    assert report.summary["causal_rank_accuracy"] == pytest.approx(1.0 / 3.0)


def test_persistence_baseline_exposes_action_ignoring_shortcut():
    report = run_causal_temporal_benchmark(
        adapter=PersistenceWorldModel(),
        samples=_samples(),
        counterfactuals=("zero", "shuffle"),
        delay_offsets=(0,),
    )

    assert report.summary["action_sensitivity_mse"] == 0.0
    assert report.summary["causal_rank_accuracy"] == pytest.approx(1.0 / 3.0)


def test_counterfactual_generation_is_reproducible():
    kwargs = {
        "adapter": _ActionSensitiveWorldModel(),
        "samples": _samples(),
        "counterfactuals": ("shuffle",),
        "delay_offsets": (0,),
        "seed": 91,
    }

    first = run_causal_temporal_benchmark(**kwargs)
    second = run_causal_temporal_benchmark(**kwargs)

    assert first.records == second.records
    assert first.summary == second.summary


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"counterfactuals": (), "delay_offsets": (0,)}, "counterfactual"),
        ({"counterfactuals": ("zero",), "delay_offsets": ()}, "offset"),
    ],
)
def test_benchmark_requires_nonempty_diagnostic_axes(kwargs, message):
    with pytest.raises(ValueError, match=message):
        run_causal_temporal_benchmark(
            adapter=_ActionSensitiveWorldModel(),
            samples=_samples(),
            **kwargs,
        )


@pytest.mark.parametrize(
    "sample, message",
    [
        (
            BenchmarkSample(
                sample_id="bad-image",
                condition_image=np.zeros((4, 4), dtype=np.uint8),
                target_image=np.zeros((4, 4), dtype=np.uint8),
                actions=np.zeros((2, 4), dtype=np.float32),
                delay=2,
            ),
            "image",
        ),
        (
            BenchmarkSample(
                sample_id="bad-actions",
                condition_image=np.zeros((4, 4, 3), dtype=np.uint8),
                target_image=np.zeros((4, 4, 3), dtype=np.uint8),
                actions=np.zeros((4,), dtype=np.float32),
                delay=2,
            ),
            "actions",
        ),
        (
            BenchmarkSample(
                sample_id="short-actions",
                condition_image=np.zeros((4, 4, 3), dtype=np.uint8),
                target_image=np.zeros((4, 4, 3), dtype=np.uint8),
                actions=np.zeros((1, 4), dtype=np.float32),
                delay=2,
            ),
            "delay",
        ),
    ],
)
def test_malformed_samples_are_rejected(sample, message):
    with pytest.raises(ValueError, match=message):
        run_causal_temporal_benchmark(
            adapter=_ActionSensitiveWorldModel(),
            samples=[sample],
            counterfactuals=("zero",),
            delay_offsets=(0,),
        )


def test_causal_temporal_cli_writes_standard_json(tmp_path):
    condition_path = tmp_path / "condition.npy"
    target_path = tmp_path / "target.npy"
    actions_path = tmp_path / "actions.npy"
    np.save(condition_path, np.zeros((2, 2, 3), dtype=np.uint8))
    np.save(target_path, np.full((2, 2, 3), 5, dtype=np.uint8))
    np.save(actions_path, np.asarray([[1, 0, 0, 0]], dtype=np.float32))

    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "sample_id": "sample-0",
                "condition_image": str(condition_path),
                "target_image": str(target_path),
                "actions": str(actions_path),
                "delay": 1,
            }
        )
        + "\n"
    )
    fake_module = tmp_path / "fake_adapter.py"
    fake_module.write_text(
        "\n".join(
            [
                "import numpy as np",
                "class FakeWM:",
                "    def predict_for_eval(self, image, action, inference_delay, task_description='', seed=0):",
                "        return np.full_like(image, 5)",
            ]
        )
    )

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    script = repo_root / "wm4vla_rlinf" / "scripts" / "benchmark_causal_temporal.py"
    summary_path = tmp_path / "summary.json"
    records_path = tmp_path / "records.jsonl"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(tmp_path),
            str(repo_root / "wm4vla_rlinf" / "src"),
            env.get("PYTHONPATH", ""),
        ]
    )

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--adapter-class",
            "fake_adapter.FakeWM",
            "--manifest",
            str(manifest_path),
            "--summary",
            str(summary_path),
            "--records",
            str(records_path),
            "--counterfactuals",
            "zero,shuffle",
            "--delay-offsets",
            "0",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    summary = json.loads(summary_path.read_text())
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    assert summary["num_samples"] == 1
    assert summary["correct_psnr"] == "inf"
    assert records[0]["sample_id"] == "sample-0"
    assert not list(tmp_path.glob("*.tmp"))
