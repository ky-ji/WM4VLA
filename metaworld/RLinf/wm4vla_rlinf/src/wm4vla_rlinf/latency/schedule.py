"""Deterministic delay schedules for latency-robustness experiments."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class DelaySchedule(Protocol):
    """Stateful source of environment-step delays."""

    @property
    def max_delay(self) -> int:
        """Largest delay that this schedule can emit."""
        ...

    def next_delay(self, env_index: int, replan_index: int) -> int:
        """Return the delay for one environment and replan index."""
        ...

    def reset(self, env_index: int) -> None:
        """Reset state when an evaluator reuses an environment slot."""
        ...


def _validate_delay(value: Any, name: str) -> int:
    delay = int(value)
    if delay < 0:
        raise ValueError(f"{name} must be non-negative, got {delay}")
    return delay


def _validate_range(config: Mapping[str, Any]) -> tuple[int, int]:
    minimum = _validate_delay(config.get("min_delay", 0), "min_delay")
    maximum = _validate_delay(config.get("max_delay", minimum), "max_delay")
    if minimum > maximum:
        raise ValueError(
            f"min_delay must be <= max_delay, got {minimum} > {maximum}"
        )
    return minimum, maximum


def _validate_probability(value: Any, name: str) -> float:
    probability = float(value)
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"{name} probability must be in [0, 1], got {probability}")
    return probability


def _hash_uint64(*parts: object) -> int:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def _sample_integer(
    minimum: int,
    maximum: int,
    *,
    seed: int,
    env_index: int,
    replan_index: int,
    stream: str,
) -> int:
    width = maximum - minimum + 1
    return minimum + _hash_uint64(
        seed, env_index, replan_index, stream
    ) % width


def _sample_unit_interval(
    *, seed: int, env_index: int, replan_index: int, stream: str
) -> float:
    return _hash_uint64(seed, env_index, replan_index, stream) / float(2**64)


@dataclass(frozen=True)
class _FixedDelaySchedule:
    delay: int

    @property
    def max_delay(self) -> int:
        return self.delay

    def next_delay(self, env_index: int, replan_index: int) -> int:
        del env_index, replan_index
        return self.delay

    def reset(self, env_index: int) -> None:
        del env_index


@dataclass(frozen=True)
class _UniformDelaySchedule:
    min_delay: int
    max_delay: int
    seed: int

    def next_delay(self, env_index: int, replan_index: int) -> int:
        return _sample_integer(
            self.min_delay,
            self.max_delay,
            seed=self.seed,
            env_index=int(env_index),
            replan_index=int(replan_index),
            stream="uniform-delay",
        )

    def reset(self, env_index: int) -> None:
        del env_index


@dataclass
class _BurstyDelaySchedule:
    min_delay: int
    normal_max_delay: int
    burst_min_delay: int
    max_delay: int
    enter_probability: float
    exit_probability: float
    seed: int
    _states: dict[int, tuple[int, bool, int]] = field(default_factory=dict)

    def next_delay(self, env_index: int, replan_index: int) -> int:
        env_index = int(env_index)
        replan_index = int(replan_index)
        previous = self._states.get(env_index)
        if previous is None:
            if replan_index != 0:
                raise ValueError(
                    "Bursty schedule must start at replan_index=0 for each environment."
                )
            in_burst = False
        else:
            previous_index, in_burst, previous_delay = previous
            if replan_index == previous_index:
                return previous_delay
            if replan_index < previous_index:
                raise ValueError(
                    "Bursty schedule requires nondecreasing replan indices."
                )
            if replan_index != previous_index + 1:
                raise ValueError(
                    "Bursty schedule requires contiguous replan indices."
                )

        transition = _sample_unit_interval(
            seed=self.seed,
            env_index=env_index,
            replan_index=replan_index,
            stream="burst-transition",
        )
        if in_burst:
            in_burst = not (transition < self.exit_probability)
        else:
            in_burst = transition < self.enter_probability

        if in_burst:
            minimum, maximum = self.burst_min_delay, self.max_delay
            stream = "burst-delay"
        else:
            minimum, maximum = self.min_delay, self.normal_max_delay
            stream = "normal-delay"
        delay = _sample_integer(
            minimum,
            maximum,
            seed=self.seed,
            env_index=env_index,
            replan_index=replan_index,
            stream=stream,
        )
        self._states[env_index] = (replan_index, in_burst, delay)
        return delay

    def reset(self, env_index: int) -> None:
        self._states.pop(int(env_index), None)


@dataclass(frozen=True)
class _TraceDelaySchedule:
    values: tuple[int, ...]
    cycle: bool

    @property
    def max_delay(self) -> int:
        return max(self.values)

    def next_delay(self, env_index: int, replan_index: int) -> int:
        del env_index
        replan_index = int(replan_index)
        if replan_index < 0:
            raise ValueError("replan_index must be non-negative")
        if self.cycle:
            return self.values[replan_index % len(self.values)]
        if replan_index >= len(self.values):
            raise IndexError(
                f"Latency trace exhausted at replan_index={replan_index}."
            )
        return self.values[replan_index]

    def reset(self, env_index: int) -> None:
        del env_index


def _parse_trace_values(value: Any) -> tuple[int, ...]:
    if isinstance(value, str):
        raw_values: Sequence[Any] = [part.strip() for part in value.split(",")]
        if any(part == "" for part in raw_values):
            raise ValueError("Latency trace contains an empty value.")
    elif isinstance(value, Sequence):
        raw_values = value
    else:
        raise TypeError("Latency trace values must be a sequence or comma-separated string.")

    values = tuple(_validate_delay(item, "trace delay") for item in raw_values)
    if not values:
        raise ValueError("Latency trace must not be empty.")
    return values


def _load_trace(path: str | Path) -> tuple[int, ...]:
    trace_path = Path(path).expanduser()
    payload = json.loads(trace_path.read_text())
    if isinstance(payload, Mapping):
        if "delays" not in payload:
            raise ValueError("Latency trace JSON object must contain a 'delays' field.")
        payload = payload["delays"]
    return _parse_trace_values(payload)


def build_delay_schedule(config: Mapping[str, Any]) -> DelaySchedule:
    """Build a validated delay schedule from a plain mapping."""

    if not isinstance(config, Mapping):
        raise TypeError("Delay schedule config must be a mapping.")
    kind = str(config.get("kind", "fixed")).strip().lower()

    if kind == "fixed":
        delay = _validate_delay(config.get("delay", 0), "fixed delay")
        return _FixedDelaySchedule(delay=delay)

    if kind == "uniform":
        minimum, maximum = _validate_range(config)
        return _UniformDelaySchedule(
            min_delay=minimum,
            max_delay=maximum,
            seed=int(config.get("seed", 0)),
        )

    if kind == "bursty":
        minimum, normal_maximum = _validate_range(config)
        burst_minimum = _validate_delay(
            config.get("burst_min_delay", normal_maximum), "burst_min_delay"
        )
        burst_maximum = _validate_delay(
            config.get("burst_max_delay", burst_minimum), "burst_max_delay"
        )
        if burst_minimum > burst_maximum:
            raise ValueError(
                "burst_min_delay must be <= burst_max_delay, "
                f"got {burst_minimum} > {burst_maximum}"
            )
        return _BurstyDelaySchedule(
            min_delay=minimum,
            normal_max_delay=normal_maximum,
            burst_min_delay=burst_minimum,
            max_delay=burst_maximum,
            enter_probability=_validate_probability(
                config.get("burst_enter_prob", 0.05), "burst_enter_prob"
            ),
            exit_probability=_validate_probability(
                config.get("burst_exit_prob", 0.25), "burst_exit_prob"
            ),
            seed=int(config.get("seed", 0)),
        )

    if kind == "trace":
        has_values = config.get("values") is not None
        has_path = config.get("path") not in (None, "")
        if has_values == has_path:
            raise ValueError(
                "Trace schedule requires either 'values' or 'path', but not both."
            )
        values = (
            _parse_trace_values(config["values"])
            if has_values
            else _load_trace(config["path"])
        )
        return _TraceDelaySchedule(
            values=values,
            cycle=bool(config.get("cycle", True)),
        )

    raise ValueError(
        f"Unknown delay schedule kind {kind!r}; expected fixed, uniform, bursty, or trace."
    )


__all__ = ["DelaySchedule", "build_delay_schedule"]
