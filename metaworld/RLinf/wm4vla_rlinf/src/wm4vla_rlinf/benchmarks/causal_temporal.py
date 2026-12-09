"""Causal action and temporal-calibration diagnostics for visual world models."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BenchmarkSample:
    """One action-conditioned target-state prediction example."""

    sample_id: str
    condition_image: np.ndarray
    target_image: np.ndarray
    actions: np.ndarray
    delay: int
    task_description: str = ""


@dataclass(frozen=True)
class BenchmarkReport:
    """Per-sample diagnostics and their aggregate statistics."""

    records: tuple[dict[str, Any], ...]
    summary: dict[str, Any]


def _validate_sample(sample: BenchmarkSample, maximum_delay: int) -> None:
    condition = np.asarray(sample.condition_image)
    target = np.asarray(sample.target_image)
    actions = np.asarray(sample.actions)
    if condition.ndim != 3 or condition.shape[-1] != 3:
        raise ValueError(
            f"condition image must have shape [H,W,3], got {condition.shape}"
        )
    if target.shape != condition.shape:
        raise ValueError(
            f"target image shape must match condition image: {target.shape} != "
            f"{condition.shape}"
        )
    if actions.ndim != 2:
        raise ValueError(f"actions must have shape [T,D], got {actions.shape}")
    if int(sample.delay) < 1:
        raise ValueError(f"delay must be positive, got {sample.delay}")
    if len(actions) < maximum_delay:
        raise ValueError(
            f"actions contain {len(actions)} steps but delay evaluation needs "
            f"{maximum_delay}"
        )


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("Cannot aggregate an empty metric sequence.")
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _mse(first: np.ndarray, second: np.ndarray) -> float:
    first_float = np.asarray(first, dtype=np.float64)
    second_float = np.asarray(second, dtype=np.float64)
    if first_float.shape != second_float.shape:
        raise ValueError(
            f"Prediction shape must match target shape: {first_float.shape} != "
            f"{second_float.shape}"
        )
    return float(np.mean(np.square(first_float - second_float), dtype=np.float64))


def _psnr(mse: float) -> float:
    if mse == 0.0:
        return math.inf
    return float(20.0 * math.log10(255.0) - 10.0 * math.log10(mse))


def _stable_rotation(sample_id: str, seed: int, length: int) -> int:
    if length <= 1:
        return 0
    digest = hashlib.blake2b(
        f"{seed}\x1f{sample_id}\x1fshuffle".encode(), digest_size=8
    ).digest()
    return 1 + int.from_bytes(digest, "big") % (length - 1)


def _counterfactual_actions(
    actions: np.ndarray,
    *,
    mode: str,
    sample_id: str,
    seed: int,
) -> np.ndarray:
    if mode == "zero":
        return np.zeros_like(actions)
    if mode == "shuffle":
        return np.roll(
            actions,
            shift=_stable_rotation(sample_id, seed, len(actions)),
            axis=0,
        ).copy()
    raise ValueError(
        f"Unknown counterfactual {mode!r}; expected 'zero' or 'shuffle'."
    )


def _predict(
    adapter: Any,
    sample: BenchmarkSample,
    actions: np.ndarray,
    delay: int,
    seed: int,
) -> np.ndarray:
    prediction = np.asarray(
        adapter.predict_for_eval(
            image=np.asarray(sample.condition_image),
            action=np.asarray(actions[:delay], dtype=np.float32),
            inference_delay=int(delay),
            task_description=str(sample.task_description),
            seed=int(seed),
        )
    )
    if prediction.shape != np.asarray(sample.target_image).shape:
        raise ValueError(
            f"Prediction shape must match target image for {sample.sample_id!r}: "
            f"{prediction.shape} != {np.asarray(sample.target_image).shape}"
        )
    return prediction


def _rank_credit(correct_mse: float, counterfactual_mses: Sequence[float]) -> float:
    candidates = np.asarray([correct_mse, *counterfactual_mses], dtype=np.float64)
    winners = np.flatnonzero(np.isclose(candidates, candidates.min()))
    if 0 not in winners:
        return 0.0
    return 1.0 / float(len(winners))


def run_causal_temporal_benchmark(
    *,
    adapter: Any,
    samples: Iterable[BenchmarkSample],
    counterfactuals: Sequence[str] = ("zero", "shuffle"),
    delay_offsets: Sequence[int] = (-1, 0, 1),
    seed: int = 0,
) -> BenchmarkReport:
    """Measure target fidelity, action causality, and delay calibration."""

    sample_list = list(samples)
    if not sample_list:
        raise ValueError("Causal temporal benchmark requires at least one sample.")
    counterfactuals = tuple(str(mode) for mode in counterfactuals)
    if not counterfactuals:
        raise ValueError("At least one counterfactual mode is required.")
    if len(set(counterfactuals)) != len(counterfactuals):
        raise ValueError("Counterfactual modes must be unique.")
    for mode in counterfactuals:
        if mode not in {"zero", "shuffle"}:
            raise ValueError(f"Unknown counterfactual mode: {mode!r}")
    offsets = tuple(int(offset) for offset in delay_offsets)
    if not offsets:
        raise ValueError("At least one delay offset is required.")
    if len(set(offsets)) != len(offsets):
        raise ValueError("Delay offsets must be unique.")

    records = []
    correct_mses = []
    correct_psnrs = []
    advantages = []
    sensitivities = []
    rank_credits = []
    temporal_mses: dict[int, list[float]] = {offset: [] for offset in offsets}

    for sample in sample_list:
        true_delay = int(sample.delay)
        candidate_delays = [true_delay + offset for offset in offsets]
        if any(delay < 1 for delay in candidate_delays):
            raise ValueError(
                f"delay offsets create a non-positive delay for {sample.sample_id!r}"
            )
        maximum_delay = max([true_delay, *candidate_delays])
        _validate_sample(sample, maximum_delay=maximum_delay)
        correct_actions = np.asarray(sample.actions[:true_delay], dtype=np.float32)
        correct_prediction = _predict(
            adapter, sample, correct_actions, true_delay, seed
        )
        target = np.asarray(sample.target_image)
        correct_mse = _mse(correct_prediction, target)
        correct_psnr = _psnr(correct_mse)

        counterfactual_metrics = {}
        counterfactual_mses = []
        for mode in counterfactuals:
            variant_actions = _counterfactual_actions(
                correct_actions,
                mode=mode,
                sample_id=sample.sample_id,
                seed=seed,
            )
            variant_prediction = _predict(
                adapter, sample, variant_actions, true_delay, seed
            )
            variant_mse = _mse(variant_prediction, target)
            sensitivity_mse = _mse(variant_prediction, correct_prediction)
            counterfactual_metrics[mode] = {
                "target_mse": variant_mse,
                "target_psnr": _psnr(variant_mse),
                "advantage_mse": variant_mse - correct_mse,
                "sensitivity_mse": sensitivity_mse,
            }
            counterfactual_mses.append(variant_mse)
            advantages.append(variant_mse - correct_mse)
            sensitivities.append(sensitivity_mse)

        temporal_metrics = {}
        for offset, candidate_delay in zip(offsets, candidate_delays, strict=True):
            if offset == 0:
                prediction = correct_prediction
            else:
                prediction = _predict(
                    adapter,
                    sample,
                    np.asarray(sample.actions, dtype=np.float32),
                    candidate_delay,
                    seed,
                )
            temporal_mse = _mse(prediction, target)
            temporal_metrics[str(offset)] = {
                "delay": candidate_delay,
                "target_mse": temporal_mse,
                "target_psnr": _psnr(temporal_mse),
            }
            temporal_mses[offset].append(temporal_mse)

        credit = _rank_credit(correct_mse, counterfactual_mses)
        records.append(
            {
                "sample_id": sample.sample_id,
                "delay": true_delay,
                "correct_mse": correct_mse,
                "correct_psnr": correct_psnr,
                "counterfactuals": counterfactual_metrics,
                "causal_rank_credit": credit,
                "temporal": temporal_metrics,
            }
        )
        correct_mses.append(correct_mse)
        correct_psnrs.append(correct_psnr)
        rank_credits.append(credit)

    summary = {
        "num_samples": len(sample_list),
        "counterfactuals": list(counterfactuals),
        "delay_offsets": list(offsets),
        "correct_mse": _mean(correct_mses),
        "correct_psnr": _mean(correct_psnrs),
        "counterfactual_advantage_mse": _mean(advantages),
        "action_sensitivity_mse": _mean(sensitivities),
        "causal_rank_accuracy": _mean(rank_credits),
        "temporal_calibration_mse": {
            str(offset): _mean(values) for offset, values in temporal_mses.items()
        },
    }
    return BenchmarkReport(records=tuple(records), summary=summary)


__all__ = [
    "BenchmarkReport",
    "BenchmarkSample",
    "run_causal_temporal_benchmark",
]
