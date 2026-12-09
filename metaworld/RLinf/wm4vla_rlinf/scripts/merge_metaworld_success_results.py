#!/usr/bin/env python3
"""Merge MetaWorld result shards and emit JSON, CSV, and Markdown summaries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from wm4vla_rlinf.benchmarks.metaworld_results import (
    merge_result_payloads,
    write_json_atomic,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="Shard result JSON files.")
    parser.add_argument("--output-json", required=True, help="Merged JSON path.")
    parser.add_argument("--output-csv", help="Optional per-task CSV path.")
    parser.add_argument("--output-markdown", help="Optional Markdown summary path.")
    parser.add_argument(
        "--experiment-name",
        default=None,
        help="Optional canonical condition name when shard experiment names differ.",
    )
    parser.add_argument(
        "--expected-tasks",
        nargs="+",
        default=None,
        help="Expected complete task list, in canonical order.",
    )
    return parser.parse_args()


def write_csv(path: str, merged: dict) -> None:
    """Write a per-task success-rate CSV."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "successes", "episodes", "success_rate"])
        for task_name, result in merged["per_task"].items():
            writer.writerow(
                [
                    task_name,
                    result["successes"],
                    result["episodes"],
                    f'{100.0 * result["success_rate"]:.2f}%',
                ]
            )
        overall = merged["overall"]
        writer.writerow(
            [
                "OVERALL",
                overall["successes"],
                overall["episodes"],
                f'{100.0 * overall["success_rate"]:.2f}%',
            ]
        )


def write_markdown(path: str, merged: dict) -> None:
    """Write a concise Markdown success summary."""
    overall = merged["overall"]
    lines = [
        f'# {merged["experiment"]}',
        "",
        "| Metric | Value |",
        "|---|---:|",
        f'| Tasks | {len(merged["tasks"])} |',
        f'| Trials per task | {merged["num_trials_per_task"]} |',
        f'| Successes | {overall["successes"]}/{overall["episodes"]} |',
        f'| Success rate | {100.0 * overall["success_rate"]:.2f}% |',
        "",
        "| Task | Successes | Episodes | Success rate |",
        "|---|---:|---:|---:|",
    ]
    for task_name, result in merged["per_task"].items():
        lines.append(
            f'| {task_name} | {result["successes"]} | {result["episodes"]} | '
            f'{100.0 * result["success_rate"]:.2f}% |'
        )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Merge shards and write requested artifacts."""
    args = parse_args()
    payloads = [json.loads(Path(path).read_text()) for path in args.inputs]
    merged = merge_result_payloads(
        payloads,
        expected_tasks=args.expected_tasks,
        experiment_name=args.experiment_name,
    )
    write_json_atomic(args.output_json, merged)
    if args.output_csv:
        write_csv(args.output_csv, merged)
    if args.output_markdown:
        write_markdown(args.output_markdown, merged)


if __name__ == "__main__":
    main()
