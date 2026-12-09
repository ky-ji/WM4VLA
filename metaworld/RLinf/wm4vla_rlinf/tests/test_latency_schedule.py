from __future__ import annotations

import json

import pytest

from wm4vla_rlinf.latency.schedule import build_delay_schedule


def _trace(config: dict, *, env_index: int = 0, length: int = 32) -> list[int]:
    schedule = build_delay_schedule(config)
    return [schedule.next_delay(env_index, index) for index in range(length)]


def test_fixed_schedule_returns_one_delay():
    schedule = build_delay_schedule({"kind": "fixed", "delay": 7})

    assert schedule.max_delay == 7
    assert [schedule.next_delay(3, index) for index in range(4)] == [7] * 4


def test_uniform_schedule_is_bounded_and_reproducible():
    config = {"kind": "uniform", "min_delay": 5, "max_delay": 8, "seed": 17}

    first = _trace(config, env_index=2)
    second = _trace(config, env_index=2)

    assert first == second
    assert set(first).issubset({5, 6, 7, 8})
    assert len(set(first)) > 1


def test_uniform_schedule_uses_independent_environment_streams():
    config = {"kind": "uniform", "min_delay": 5, "max_delay": 8, "seed": 17}

    assert _trace(config, env_index=1) != _trace(config, env_index=2)


def test_bursty_schedule_persists_state_until_exit():
    schedule = build_delay_schedule(
        {
            "kind": "bursty",
            "min_delay": 1,
            "max_delay": 2,
            "burst_min_delay": 7,
            "burst_max_delay": 8,
            "burst_enter_prob": 1.0,
            "burst_exit_prob": 0.0,
            "seed": 3,
        }
    )

    values = [schedule.next_delay(0, index) for index in range(8)]

    assert schedule.max_delay == 8
    assert all(value in {7, 8} for value in values)


def test_bursty_schedule_rejects_out_of_order_calls():
    schedule = build_delay_schedule(
        {
            "kind": "bursty",
            "min_delay": 1,
            "max_delay": 2,
            "burst_min_delay": 7,
            "burst_max_delay": 8,
        }
    )
    schedule.next_delay(0, 0)
    schedule.next_delay(0, 1)

    with pytest.raises(ValueError, match="nondecreasing"):
        schedule.next_delay(0, 0)


def test_bursty_schedule_can_reset_a_reused_environment_slot():
    schedule = build_delay_schedule(
        {
            "kind": "bursty",
            "min_delay": 1,
            "max_delay": 2,
            "burst_min_delay": 7,
            "burst_max_delay": 8,
            "seed": 13,
        }
    )
    first_episode = [schedule.next_delay(4, index) for index in range(3)]

    schedule.reset(4)
    second_episode = [schedule.next_delay(4, index) for index in range(3)]

    assert second_episode == first_episode


def test_trace_schedule_cycles_inline_values():
    schedule = build_delay_schedule(
        {"kind": "trace", "values": "5,8,6", "cycle": True}
    )

    assert schedule.max_delay == 8
    assert [schedule.next_delay(9, index) for index in range(7)] == [
        5,
        8,
        6,
        5,
        8,
        6,
        5,
    ]


def test_trace_schedule_reads_json_file_without_cycling(tmp_path):
    path = tmp_path / "latency.json"
    path.write_text(json.dumps({"delays": [5, 6, 8]}))
    schedule = build_delay_schedule(
        {"kind": "trace", "path": str(path), "cycle": False}
    )

    assert [schedule.next_delay(0, index) for index in range(3)] == [5, 6, 8]
    with pytest.raises(IndexError, match="exhausted"):
        schedule.next_delay(0, 3)


@pytest.mark.parametrize(
    "config, message",
    [
        ({"kind": "fixed", "delay": -1}, "non-negative"),
        (
            {"kind": "uniform", "min_delay": 8, "max_delay": 5},
            "min_delay",
        ),
        (
            {
                "kind": "bursty",
                "min_delay": 1,
                "max_delay": 2,
                "burst_min_delay": 7,
                "burst_max_delay": 8,
                "burst_enter_prob": 1.1,
            },
            "probability",
        ),
        ({"kind": "trace", "values": []}, "empty"),
        (
            {"kind": "trace", "values": [5], "path": "trace.json"},
            "either",
        ),
        ({"kind": "unknown"}, "kind"),
    ],
)
def test_invalid_schedule_configurations_are_rejected(config, message):
    with pytest.raises((TypeError, ValueError), match=message):
        build_delay_schedule(config)
